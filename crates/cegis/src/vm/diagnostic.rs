//! Exact concrete `DiagnosticInspector` for `revm 42` verification & deterministic replay.

use alloy_primitives::{Address, Log, U256};
use revm::bytecode::opcode;
use revm::context_interface::{ContextTr, Database, JournalTr};
use revm::inspector::Inspector;
use revm::interpreter::interpreter_types::{Jumps, LoopControl, MemoryTr};
use revm::interpreter::{
    CallInputs, CallOutcome, CallScheme, CreateInputs, CreateOutcome, CreateScheme, Interpreter,
    InterpreterAction, InterpreterResult,
};
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};

use crate::types::{
    CallEvent, CallKind, LogEvent, StorageReadEvent, StorageWriteEvent, FALLBACK_SELECTOR,
};

#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    storage_addr: Address,
    selector: u32,
    is_victim_code: bool,
    last_pc: Option<u32>,
}

fn selector_from_bytes(input: &[u8]) -> u32 {
    if input.len() >= 4 {
        u32::from_be_bytes([input[0], input[1], input[2], input[3]])
    } else {
        FALLBACK_SELECTOR
    }
}

/// Captures exact frame-accurate calls, storage reads/writes (with pre-write `old_value`),
/// touched codes, logs, and target PC arrivals without altering EVM gas semantics.
pub struct DiagnosticInspector {
    victim_code_addr: Address,
    victim_storage_addr: Address,
    hit_selector: u32,
    target_pcs: BTreeSet<u32>,
    step_cap: u64,
    pub step_index: u32,
    pub steps: u64,
    pub step_capped: bool,
    frames: Vec<Frame>,
    pub calls: Vec<CallEvent>,
    pub storage_writes: Vec<StorageWriteEvent>,
    pub storage_reads: Vec<StorageReadEvent>,
    pub touched_codes: BTreeMap<Address, Vec<u8>>,
    pub visited_pcs: BTreeSet<u32>,
    pub logs: Vec<LogEvent>,
    pub reached: bool,
    pub arrival_pc: Option<u32>,
    pub last_victim_jumpi_pc: Option<u32>,
    pub keccak_preimages: Vec<(U256, U256, U256)>,
    pub keccak_raw_preimages: Vec<(Vec<u8>, U256)>,
    pub ext_codesizes: BTreeMap<Address, u64>,
    pub ext_codehashes: BTreeMap<Address, U256>,
    pub observed_balances: BTreeMap<Address, U256>,
    open_call_idx: Vec<Option<usize>>,
    pending_sload: Option<(Address, U256)>,
    pending_keccak_raw: Option<Vec<u8>>,
    pending_extcodesize: Option<Address>,
    pending_extcodehash: Option<Address>,
    pending_balance: Option<Address>,
    in_tx_storage: FxHashMap<(Address, U256), U256>,
}

impl DiagnosticInspector {
    pub fn new(
        victim_code_addr: Address,
        victim_storage_addr: Address,
        hit_selector: u32,
        target_pcs: &[u32],
        step_cap: u64,
        step_index: u32,
    ) -> Self {
        Self {
            victim_code_addr,
            victim_storage_addr,
            hit_selector,
            target_pcs: target_pcs.iter().copied().collect(),
            step_cap,
            step_index,
            steps: 0,
            step_capped: false,
            frames: Vec::with_capacity(8),
            calls: Vec::new(),
            storage_writes: Vec::new(),
            storage_reads: Vec::new(),
            touched_codes: BTreeMap::new(),
            visited_pcs: BTreeSet::new(),
            logs: Vec::new(),
            reached: false,
            arrival_pc: None,
            last_victim_jumpi_pc: None,
            keccak_preimages: Vec::new(),
            keccak_raw_preimages: Vec::new(),
            ext_codesizes: BTreeMap::new(),
            ext_codehashes: BTreeMap::new(),
            observed_balances: BTreeMap::new(),
            open_call_idx: Vec::new(),
            pending_sload: None,
            pending_keccak_raw: None,
            pending_extcodesize: None,
            pending_extcodehash: None,
            pending_balance: None,
            in_tx_storage: FxHashMap::default(),
        }
    }

    fn read_storage_passive<CTX: ContextTr>(
        &self,
        context: &mut CTX,
        contract: Address,
        slot: U256,
    ) -> U256 {
        if let Some(&v) = self.in_tx_storage.get(&(contract, slot)) {
            return v;
        }
        context
            .db_mut()
            .storage(contract, slot)
            .unwrap_or(U256::ZERO)
    }

    fn record_code_passive<CTX: ContextTr>(&mut self, context: &mut CTX, addr: Address) {
        if self.touched_codes.contains_key(&addr) {
            return;
        }
        if let Ok(Some(info)) = context.db_mut().basic(addr) {
            if let Some(code) = info.code {
                if !code.is_empty() {
                    self.touched_codes
                        .insert(addr, code.original_bytes().to_vec());
                }
            } else if info.code_hash != revm::primitives::KECCAK_EMPTY {
                if let Ok(code) = context.db_mut().code_by_hash(info.code_hash) {
                    if !code.is_empty() {
                        self.touched_codes
                            .insert(addr, code.original_bytes().to_vec());
                    }
                }
            }
        }
    }
}

impl<CTX: ContextTr> Inspector<CTX> for DiagnosticInspector {
    fn call(&mut self, context: &mut CTX, inputs: &mut CallInputs) -> Option<CallOutcome> {
        let input_bytes = inputs.input.bytes(context).to_vec();
        let selector = selector_from_bytes(&input_bytes);
        let parent_pc = self.frames.last().and_then(|f| f.last_pc);
        let parent_depth = self.frames.len();

        let known_bytes = inputs.known_bytecode.1.original_bytes();
        if !known_bytes.is_empty() {
            self.touched_codes
                .entry(inputs.bytecode_address)
                .or_insert_with(|| known_bytes.to_vec());
        } else {
            self.record_code_passive(context, inputs.bytecode_address);
        }

        if parent_depth > 0 {
            let kind = match inputs.scheme {
                CallScheme::Call => CallKind::Call,
                CallScheme::CallCode => CallKind::CallCode,
                CallScheme::DelegateCall => CallKind::DelegateCall,
                CallScheme::StaticCall => CallKind::StaticCall,
            };
            let idx = self.calls.len();
            self.calls.push(CallEvent {
                step: self.step_index,
                depth: parent_depth as u16,
                kind,
                from: inputs.caller,
                to: inputs.target_address,
                code_addr: inputs.bytecode_address,
                value: inputs.value.get(),
                input: input_bytes,
                output: Vec::new(),
                pc: parent_pc,
                success: false,
            });
            self.open_call_idx.push(Some(idx));
        } else {
            self.open_call_idx.push(None);
        }

        let is_victim_code = inputs.bytecode_address == self.victim_code_addr
            || (inputs.target_address == self.victim_storage_addr
                && self.victim_code_addr == self.victim_storage_addr);
        self.frames.push(Frame {
            storage_addr: inputs.target_address,
            selector,
            is_victim_code,
            last_pc: None,
        });
        None
    }

    fn call_end(&mut self, _context: &mut CTX, _inputs: &CallInputs, outcome: &mut CallOutcome) {
        if let Some(Some(idx)) = self.open_call_idx.pop() {
            if let Some(ev) = self.calls.get_mut(idx) {
                ev.success = outcome.result.result.is_ok();
                ev.output = outcome.result.output.to_vec();
            }
        }
        self.frames.pop();
    }

    fn create(&mut self, context: &mut CTX, inputs: &mut CreateInputs) -> Option<CreateOutcome> {
        let parent_pc = self.frames.last().and_then(|f| f.last_pc);
        let parent_depth = self.frames.len();
        if parent_depth > 0 {
            let kind = match inputs.scheme() {
                CreateScheme::Create2 { .. } => CallKind::Create2,
                _ => CallKind::Create,
            };
            let nonce = context
                .journal_mut()
                .load_account(inputs.caller())
                .map(|a| a.data.info.nonce)
                .unwrap_or(0);
            let target = inputs.created_address(nonce);
            let idx = self.calls.len();
            self.calls.push(CallEvent {
                step: self.step_index,
                depth: parent_depth as u16,
                kind,
                from: inputs.caller(),
                to: target,
                code_addr: target,
                value: inputs.value(),
                input: inputs.init_code().to_vec(),
                output: Vec::new(),
                pc: parent_pc,
                success: false,
            });
            self.open_call_idx.push(Some(idx));
        } else {
            self.open_call_idx.push(None);
        }
        self.frames.push(Frame::default());
        None
    }

    fn create_end(
        &mut self,
        _context: &mut CTX,
        _inputs: &CreateInputs,
        outcome: &mut CreateOutcome,
    ) {
        if let Some(Some(idx)) = self.open_call_idx.pop() {
            if let Some(ev) = self.calls.get_mut(idx) {
                ev.success = outcome.result.result.is_ok();
                if let Some(addr) = outcome.address {
                    ev.to = addr;
                    ev.code_addr = addr;
                }
                ev.output = outcome.result.output.to_vec();
            }
        }
        self.frames.pop();
    }

    fn selfdestruct(&mut self, contract: Address, target: Address, value: U256) {
        let parent_pc = self.frames.last().and_then(|f| f.last_pc);
        self.calls.push(CallEvent {
            step: self.step_index,
            depth: self.frames.len() as u16,
            kind: CallKind::SelfDestruct,
            from: contract,
            to: target,
            code_addr: target,
            value,
            input: Vec::new(),
            output: Vec::new(),
            pc: parent_pc,
            success: true,
        });
    }

    fn log(&mut self, _context: &mut CTX, log: Log) {
        self.logs.push(LogEvent {
            step: self.step_index,
            contract: log.address,
            topics: log
                .topics()
                .iter()
                .map(|t| U256::from_be_bytes(t.0))
                .collect(),
            data: log.data.data.to_vec(),
        });
    }

    fn step(&mut self, interp: &mut Interpreter, context: &mut CTX) {
        self.steps += 1;
        if self.steps >= self.step_cap {
            self.step_capped = true;
            let result = InterpreterResult::new_oog(interp.gas.limit(), 0);
            interp
                .bytecode
                .set_action(InterpreterAction::Return(result));
            return;
        }
        let pc = interp.bytecode.pc() as u32;
        let op = interp.bytecode.opcode();
        let Some(frame) = self.frames.last_mut() else {
            return;
        };
        frame.last_pc = Some(pc);
        let storage_addr = frame.storage_addr;
        let is_victim = frame.is_victim_code;
        let matches_sel =
            self.hit_selector == FALLBACK_SELECTOR || frame.selector == self.hit_selector;

        if is_victim {
            self.visited_pcs.insert(pc);
            if matches_sel && self.target_pcs.contains(&pc) {
                self.reached = true;
                if self.arrival_pc.is_none() {
                    self.arrival_pc = Some(pc);
                }
            }
        }

        match op {
            opcode::JUMPI if is_victim => {
                self.last_victim_jumpi_pc = Some(pc);
            }
            opcode::KECCAK256 => {
                if let (Ok(off_u), Ok(len_u)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                    if let (Ok(off), Ok(len)) = (usize::try_from(off_u), usize::try_from(len_u)) {
                        if len <= 256 && off.saturating_add(len) <= interp.memory.size() {
                            let slice = interp.memory.slice_len(off, len);
                            self.pending_keccak_raw = Some(slice.to_vec());
                        }
                    }
                }
            }
            opcode::SSTORE => {
                if let (Ok(slot), Ok(value)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                    let old_value = self.read_storage_passive(context, storage_addr, slot);
                    self.in_tx_storage.insert((storage_addr, slot), value);
                    self.storage_writes.push(StorageWriteEvent {
                        step: self.step_index,
                        contract: storage_addr,
                        slot,
                        old_value,
                        value,
                        pc,
                    });
                }
            }
            opcode::SLOAD => {
                if let Ok(slot) = interp.stack.peek(0) {
                    self.pending_sload = Some((storage_addr, slot));
                }
            }
            opcode::EXTCODESIZE => {
                if let Ok(addr_word) = interp.stack.peek(0) {
                    let bytes = addr_word.to_be_bytes::<32>();
                    let target = Address::from_slice(&bytes[12..32]);
                    self.record_code_passive(context, target);
                    self.pending_extcodesize = Some(target);
                }
            }
            opcode::EXTCODEHASH => {
                if let Ok(addr_word) = interp.stack.peek(0) {
                    let bytes = addr_word.to_be_bytes::<32>();
                    let target = Address::from_slice(&bytes[12..32]);
                    self.record_code_passive(context, target);
                    self.pending_extcodehash = Some(target);
                }
            }
            opcode::EXTCODECOPY => {
                if let Ok(addr_word) = interp.stack.peek(0) {
                    let bytes = addr_word.to_be_bytes::<32>();
                    let target = Address::from_slice(&bytes[12..32]);
                    self.record_code_passive(context, target);
                }
            }
            opcode::BALANCE => {
                if let Ok(addr_word) = interp.stack.peek(0) {
                    let bytes = addr_word.to_be_bytes::<32>();
                    let target = Address::from_slice(&bytes[12..32]);
                    self.pending_balance = Some(target);
                }
            }
            opcode::SELFBALANCE => {
                self.pending_balance = Some(storage_addr);
            }
            _ => {}
        }
    }

    fn step_end(&mut self, interp: &mut Interpreter, _context: &mut CTX) {
        if let Some((contract, slot)) = self.pending_sload.take() {
            if let Ok(value) = interp.stack.peek(0) {
                self.storage_reads.push(StorageReadEvent {
                    step: self.step_index,
                    contract,
                    slot,
                    value,
                });
            }
        }
        if let Some(raw) = self.pending_keccak_raw.take() {
            if let Ok(digest) = interp.stack.peek(0) {
                if raw.len() == 64 && self.keccak_preimages.len() < 128 {
                    let key = U256::from_be_slice(&raw[0..32]);
                    let base = U256::from_be_slice(&raw[32..64]);
                    let entry = (key, base, digest);
                    if !self.keccak_preimages.contains(&entry) {
                        self.keccak_preimages.push(entry);
                    }
                }
                if self.keccak_raw_preimages.len() < 128 {
                    let raw_entry = (raw, digest);
                    if !self.keccak_raw_preimages.contains(&raw_entry) {
                        self.keccak_raw_preimages.push(raw_entry);
                    }
                }
            }
        }
        if let Some(target) = self.pending_extcodesize.take() {
            if let Ok(sz) = interp.stack.peek(0) {
                self.ext_codesizes
                    .insert(target, u64::try_from(sz).unwrap_or(u64::MAX));
            }
        }
        if let Some(target) = self.pending_extcodehash.take() {
            if let Ok(h) = interp.stack.peek(0) {
                self.ext_codehashes.insert(target, h);
            }
        }
        if let Some(target) = self.pending_balance.take() {
            if let Ok(bal) = interp.stack.peek(0) {
                self.observed_balances.insert(target, bal);
            }
        }
    }
}
