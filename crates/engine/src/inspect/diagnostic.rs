//! Full on-demand `DiagnosticInspector` for target-hit verification and replay.
//!
//! Never runs in the hot fuzz loop — invoked ONLY after `FastInspector` detects
//! a target arrival or during deterministic `replay`.
//!
//! Captures:
//! - Frame-accurate `CallEvent`s (`from`, `to`, `code_addr`, `kind`, `value`, `input`, `output`, `pc`, `depth`, `success`)
//! - `StorageWriteEvent`s with exact pre-`SSTORE` **`old_value`** (without altering EVM cold/warm gas!)
//! - `StorageReadEvent`s (`SLOAD`ed `(contract, slot) -> value`) for concrete fork oracle verification
//! - `touched_codes: BTreeMap<Address, Vec<u8>>` for every contract touched via CALL / EXTCODESIZE / EXTCODEHASH
//! - `visited_pcs: BTreeSet<u32>` inside the victim frame

use alloy_primitives::{Address, Log, U256};
use revm::bytecode::opcode;
use revm::context_interface::{ContextTr, Database, JournalTr};
use revm::inspector::Inspector;
use revm::interpreter::interpreter_types::{Jumps, LoopControl};
use revm::interpreter::{
    CallInputs, CallOutcome, CallScheme, CreateInputs, CreateOutcome, CreateScheme, Interpreter,
    InterpreterAction, InterpreterResult,
};
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};

use crate::inspect::frame::{selector_from_bytes, FrameCtx, FrameStack};
use crate::types::{
    CallEvent, CallKind, LogEvent, ReturnValueConstraint, StorageReadEvent, StorageWriteEvent,
};

#[derive(Clone, Copy, Debug)]
struct RetOrigin {
    callee: Address,
    selector: u32,
    word_offset: u16,
}

#[derive(Clone, Debug, Default)]
struct DiagRetShadow {
    stack: Vec<Option<RetOrigin>>,
    memory: FxHashMap<usize, RetOrigin>,
    last_ret_origin: Option<(Address, u32)>,
}

/// Captures complete, frame-accurate calls, storage reads/writes, codes, logs, and arrival metadata.
pub struct DiagnosticInspector {
    victim_code_addr: Address,
    victim_storage_addr: Address,
    hit_selector: u32,
    target_pcs: BTreeSet<u32>,
    step_cap: u64,
    pub step_index: u32,
    pub steps: u64,
    pub step_capped: bool,
    pub frames: FrameStack,
    pub calls: Vec<CallEvent>,
    pub storage_writes: Vec<StorageWriteEvent>,
    pub storage_reads: Vec<StorageReadEvent>,
    pub touched_codes: BTreeMap<Address, Vec<u8>>,
    pub visited_pcs: BTreeSet<u32>,
    pub last_cmp: Option<(u32, U256, U256)>,
    pub return_constraints: Vec<ReturnValueConstraint>,
    pub logs: Vec<LogEvent>,
    pub reached: bool,
    pub arrival_pc: Option<u32>,
    /// Stack of open call event indices for filling `output` & `success` in `call_end`.
    open_call_idx: Vec<Option<usize>>,
    /// Stack of open calls' `(callee, selector, return_memory_offset)` for return-value taint.
    open_ret_calls: Vec<(Address, u32, std::ops::Range<usize>)>,
    /// Per-frame return-value origin taint shadow (1:1 with `frames`).
    ret_shadows: Vec<DiagRetShadow>,
    pending_ret_op: Option<u8>,
    pending_ret_origin: Option<RetOrigin>,
    /// Stashed `(contract, slot)` from `SLOAD` in `step` to pair with loaded value in `step_end`.
    pending_sload: Option<(Address, U256)>,
    /// Shadow of storage slots written earlier within the same tx (for exact pre-`SSTORE` `old_value`
    /// without altering EVM cold/warm gas accounting).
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
            frames: FrameStack::default(),
            calls: Vec::new(),
            storage_writes: Vec::new(),
            storage_reads: Vec::new(),
            touched_codes: BTreeMap::new(),
            visited_pcs: BTreeSet::new(),
            last_cmp: None,
            return_constraints: Vec::new(),
            logs: Vec::new(),
            reached: false,
            arrival_pc: None,
            open_call_idx: Vec::new(),
            open_ret_calls: Vec::new(),
            ret_shadows: Vec::with_capacity(8),
            pending_ret_op: None,
            pending_ret_origin: None,
            pending_sload: None,
            in_tx_storage: FxHashMap::default(),
        }
    }

    fn sync_ret_stack(shadow: &mut DiagRetShadow, actual_len: usize) {
        while shadow.stack.len() < actual_len {
            shadow.stack.push(None);
        }
        if shadow.stack.len() > actual_len {
            shadow.stack.truncate(actual_len);
        }
    }

    fn peek_ret_origin(shadow: &DiagRetShadow, depth_from_top: usize) -> Option<RetOrigin> {
        let len = shadow.stack.len();
        if depth_from_top < len {
            shadow.stack[len - 1 - depth_from_top]
        } else {
            None
        }
    }

    /// Reads the current value of `(contract, slot)` WITHOUT modifying EVM warm/cold gas state!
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

    /// Records the bytecode of `addr` passively (without warming the account in the journal!).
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
        let parent_pc = self.frames.top().and_then(|f| f.last_pc);
        let parent_depth = self.frames.depth();

        // Capture callee bytecode for concrete `code_size`/`code_hash` oracle guard checks.
        let known_bytes = inputs.known_bytecode.1.original_bytes();
        if !known_bytes.is_empty() {
            self.touched_codes
                .entry(inputs.bytecode_address)
                .or_insert_with(|| known_bytes.to_vec());
        } else {
            self.record_code_passive(context, inputs.bytecode_address);
        }

        // Top-level tx frame has depth == 0 (not a CALL instruction); record only inner CALLs.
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
        self.open_ret_calls.push((
            inputs.target_address,
            selector,
            inputs.return_memory_offset.clone(),
        ));
        self.ret_shadows.push(DiagRetShadow::default());
        self.frames.push(FrameCtx {
            code_addr: inputs.bytecode_address,
            storage_addr: inputs.target_address,
            caller: inputs.caller,
            selector,
            is_victim_code,
            ..Default::default()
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
        self.ret_shadows.pop();
        if let Some((callee, selector, ret_mem)) = self.open_ret_calls.pop() {
            if outcome.result.result.is_ok() {
                if let Some(parent_shadow) = self.ret_shadows.last_mut() {
                    parent_shadow.last_ret_origin = Some((callee, selector));
                    let written = ret_mem.len().min(outcome.result.output.len()).min(1024);
                    let mut off = 0usize;
                    while off < written {
                        let mem_word = (ret_mem.start + off) / 32;
                        parent_shadow.memory.insert(
                            mem_word,
                            RetOrigin {
                                callee,
                                selector,
                                word_offset: (off / 32) as u16,
                            },
                        );
                        off += 32;
                    }
                }
            }
        }
    }

    fn create(&mut self, context: &mut CTX, inputs: &mut CreateInputs) -> Option<CreateOutcome> {
        let parent_pc = self.frames.top().and_then(|f| f.last_pc);
        let parent_depth = self.frames.depth();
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
        self.ret_shadows.push(DiagRetShadow::default());
        self.frames.push(FrameCtx {
            caller: inputs.caller(),
            ..Default::default()
        });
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
        self.ret_shadows.pop();
    }

    fn selfdestruct(&mut self, contract: Address, target: Address, value: U256) {
        let parent_pc = self.frames.top().and_then(|f| f.last_pc);
        self.calls.push(CallEvent {
            step: self.step_index,
            depth: self.frames.depth() as u16,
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
        let Some(frame) = self.frames.top_mut() else {
            return;
        };
        frame.last_pc = Some(pc);
        let storage_addr = frame.storage_addr;
        let is_victim = frame.is_victim_code;
        let matches_sel = frame.matches_selector(self.hit_selector);

        if is_victim {
            self.visited_pcs.insert(pc);
            if matches_sel && self.target_pcs.contains(&pc) {
                self.reached = true;
                if self.arrival_pc.is_none() {
                    self.arrival_pc = Some(pc);
                }
            }
        }

        // Maintain cross-call return-value origin taint shadow for this frame.
        self.pending_ret_op = Some(op);
        self.pending_ret_origin = None;
        let mut cmp_origins: (Option<RetOrigin>, Option<RetOrigin>) = (None, None);
        if let Some(shadow) = self.ret_shadows.last_mut() {
            Self::sync_ret_stack(shadow, interp.stack.len());
            match op {
                opcode::RETURNDATACOPY => {
                    if let Some((callee, sel)) = shadow.last_ret_origin {
                        if let (Ok(dest_u), Ok(off_u), Ok(size_u)) = (
                            interp.stack.peek(0),
                            interp.stack.peek(1),
                            interp.stack.peek(2),
                        ) {
                            if let (Ok(dest), Ok(ret_off), Ok(size)) = (
                                usize::try_from(dest_u),
                                usize::try_from(off_u),
                                usize::try_from(size_u),
                            ) {
                                let clamped = size.min(1024);
                                let mut k = 0usize;
                                while k < clamped {
                                    let mem_word = (dest + k) / 32;
                                    shadow.memory.insert(
                                        mem_word,
                                        RetOrigin {
                                            callee,
                                            selector: sel,
                                            word_offset: ((ret_off + k) / 32) as u16,
                                        },
                                    );
                                    k += 32;
                                }
                            }
                        }
                    }
                }
                opcode::MLOAD => {
                    if let Ok(off_u) = interp.stack.peek(0) {
                        if let Ok(off) = usize::try_from(off_u) {
                            self.pending_ret_origin = shadow.memory.get(&(off / 32)).copied();
                        }
                    }
                }
                opcode::MSTORE => {
                    if let Ok(off_u) = interp.stack.peek(0) {
                        if let Ok(off) = usize::try_from(off_u) {
                            let val_orig = Self::peek_ret_origin(shadow, 1);
                            if let Some(orig) = val_orig {
                                shadow.memory.insert(off / 32, orig);
                            } else {
                                shadow.memory.remove(&(off / 32));
                            }
                        }
                    }
                }
                opcode::DUP1..=opcode::DUP16 => {
                    let idx = (op - opcode::DUP1) as usize;
                    self.pending_ret_origin = Self::peek_ret_origin(shadow, idx);
                }
                opcode::SWAP1..=opcode::SWAP16 => {
                    let idx = (op - opcode::SWAP1 + 1) as usize;
                    let len = shadow.stack.len();
                    if idx < len {
                        shadow.stack.swap(len - 1, len - 1 - idx);
                    }
                }
                opcode::AND
                | opcode::OR
                | opcode::SHL
                | opcode::SHR
                | opcode::SAR
                | opcode::SIGNEXTEND => {
                    let o0 = Self::peek_ret_origin(shadow, 0);
                    let o1 = Self::peek_ret_origin(shadow, 1);
                    self.pending_ret_origin = match (o0, o1) {
                        (Some(o), None) | (None, Some(o)) => Some(o),
                        _ => None,
                    };
                }
                opcode::LT | opcode::GT | opcode::SLT | opcode::SGT | opcode::EQ => {
                    cmp_origins = (
                        Self::peek_ret_origin(shadow, 0),
                        Self::peek_ret_origin(shadow, 1),
                    );
                }
                _ => {}
            }
        }

        match op {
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
            opcode::LT | opcode::GT | opcode::SLT | opcode::SGT | opcode::EQ if is_victim => {
                if let (Ok(a), Ok(b)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                    self.last_cmp = Some((pc, a, b));
                    if self.return_constraints.len() < 64 {
                        match cmp_origins {
                            (Some(orig), None) => {
                                self.return_constraints.push(ReturnValueConstraint {
                                    pc,
                                    callee: orig.callee,
                                    selector: orig.selector,
                                    word_offset: orig.word_offset,
                                    opcode: op,
                                    observed: a,
                                    expected: b,
                                });
                            }
                            (None, Some(orig)) => {
                                let swapped_op = match op {
                                    opcode::LT => opcode::GT,
                                    opcode::GT => opcode::LT,
                                    opcode::SLT => opcode::SGT,
                                    opcode::SGT => opcode::SLT,
                                    other => other,
                                };
                                self.return_constraints.push(ReturnValueConstraint {
                                    pc,
                                    callee: orig.callee,
                                    selector: orig.selector,
                                    word_offset: orig.word_offset,
                                    opcode: swapped_op,
                                    observed: b,
                                    expected: a,
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }
            opcode::EXTCODESIZE | opcode::EXTCODEHASH | opcode::EXTCODECOPY => {
                if let Ok(addr_word) = interp.stack.peek(0) {
                    let bytes = addr_word.to_be_bytes::<32>();
                    let target = Address::from_slice(&bytes[12..32]);
                    self.record_code_passive(context, target);
                }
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
        if let Some(op) = self.pending_ret_op.take() {
            let orig = self.pending_ret_origin.take();
            if let Some(shadow) = self.ret_shadows.last_mut() {
                let new_len = interp.stack.len();
                match op {
                    opcode::SWAP1..=opcode::SWAP16 => {
                        Self::sync_ret_stack(shadow, new_len);
                    }
                    opcode::DUP1..=opcode::DUP16 => {
                        if new_len == shadow.stack.len() + 1 {
                            shadow.stack.push(orig);
                        } else {
                            Self::sync_ret_stack(shadow, new_len);
                        }
                    }
                    opcode::MLOAD
                    | opcode::AND
                    | opcode::OR
                    | opcode::SHL
                    | opcode::SHR
                    | opcode::SAR
                    | opcode::SIGNEXTEND => {
                        if new_len > 0 {
                            if shadow.stack.len() >= new_len {
                                shadow.stack.truncate(new_len - 1);
                                shadow.stack.push(orig);
                            } else {
                                Self::sync_ret_stack(shadow, new_len);
                                if let Some(top) = shadow.stack.last_mut() {
                                    *top = orig;
                                }
                            }
                        } else {
                            shadow.stack.clear();
                        }
                    }
                    _ => {
                        Self::sync_ret_stack(shadow, new_len);
                    }
                }
            }
        }
    }
}
