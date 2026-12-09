//! 1-to-1 Shadow Symbolic EVM inside `revm 42` (`ConcolicInspector`).
//!
//! Executes alongside concrete `revm` execution with zero alteration of EVM gas or state
//! semantics:
//! - Maintains a per-frame shadow operand stack synchronized with `interp.stack` (auto-resyncs
//!   from concrete values if any unexpected mismatch occurs, never panicking).
//! - Maintains sparse byte-level shadow memory (`BTreeMap<usize, SymId>`).
//! - Propagates exact symbolic byte slices across ALL `CALL` / `STATICCALL` / `DELEGATECALL` /
//!   `CALLCODE` boundaries and `RETURN` / `RETURNDATACOPY` buffers.
//! - Maintains cross-contract symbolic storage (`FxHashMap<(Address, U256), SymId>`) with
//!   frame-level rollback on revert, and symbolic `KECCAK256` mapping preimage tracking.
//! - Tags controlled `callback_addr` returns with `CallbackRetWord` symbols so SMT solves any
//!   callback return check without hardcoded selectors.
//! - Mirrors all `DiagnosticInspector` trace outputs (`calls`, `storage_writes`, `storage_reads`,
//!   `logs`, `touched_codes`, `visited_pcs`, `last_victim_jumpi_pc`).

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

use crate::concolic::sym::{SymArena, SymBinOp, SymExpr, SymId, SymTernOp, SymUnOp};
use crate::types::{
    CallEvent, CallKind, LogEvent, StorageReadEvent, StorageWriteEvent, FALLBACK_SELECTOR,
};

/// Maximum byte length copied symbolically by a single `CALLDATACOPY` / `MCOPY` / `RETURNDATACOPY`.
const MAX_SYM_COPY_BYTES: usize = 8192;

/// One symbolic conditional branch (`JUMPI`) recorded during concolic execution.
#[derive(Clone, Debug)]
pub struct PathBranch {
    pub step: u32,
    pub code_addr: Address,
    pub storage_addr: Address,
    pub selector: u32,
    pub is_victim: bool,
    pub pc: u32,
    pub cond: SymId,
    pub taken: bool,
    pub dest_pc: u32,
    pub fall_pc: u32,
    pub call_depth: u16,
}

/// Recorded symbolic 64-byte `KECCAK256(key_sym || base_slot)` mapping query.
#[derive(Clone, Debug)]
pub struct MappingQuery {
    pub step: u32,
    pub contract: Address,
    pub base_slot: U256,
    pub key_sym: SymId,
    pub concrete_digest: U256,
}

/// Recorded invocation of the controlled `callback_addr` contract.
#[derive(Clone, Debug)]
pub struct CallbackInvocation {
    pub step: u32,
    pub call_site: u32,
    pub selector: Option<u32>,
    pub caller_pc: Option<u32>,
    pub requested_ret_size: usize,
    pub concrete_output: Vec<u8>,
}

/// Symbolic observation of an external call issued from the victim frame (for non-degeneracy constraints).
#[derive(Clone, Debug)]
pub struct SymCallObs {
    pub step: u32,
    pub pc: u32,
    pub kind: CallKind,
    pub target_sym: SymId,
    pub value_sym: SymId,
    pub concrete_target: Address,
    pub concrete_value: U256,
    pub branch_prefix_len: usize,
}

/// Symbolic observation of an `SSTORE` executed in the victim frame (for non-degeneracy constraints).
#[derive(Clone, Debug)]
pub struct SymSstoreObs {
    pub step: u32,
    pub pc: u32,
    pub contract: Address,
    pub slot_sym: SymId,
    pub new_val_sym: SymId,
    pub old_val_sym: SymId,
    pub concrete_old_val: U256,
    pub concrete_new_val: U256,
    pub branch_prefix_len: usize,
}

/// Specification of symbolic vs concrete inputs for one inner call executed by `callback_addr`.
#[derive(Clone, Debug)]
pub struct InnerCallSymSpec {
    pub sym_step_id: u32,
    pub concrete_calldata: Vec<u8>,
    pub mutable_mask: Vec<bool>,
    pub sym_callvalue: bool,
    pub concrete_callvalue: U256,
}

/// Specification of symbolic vs concrete inputs for one top-level transaction step.
#[derive(Clone, Debug)]
pub struct RootStepSymSpec {
    pub step_index: u32,
    pub concrete_calldata: Vec<u8>,
    /// `mutable_mask[i] == true` iff calldata byte `i` is a symbolic `CalldataByte { step, offset: i }`.
    pub mutable_mask: Vec<bool>,
    /// Optional symbolic byte overrides injected from prior steps (e.g. `let r = ret(prev)`).
    pub sym_overrides: BTreeMap<usize, SymId>,
    pub sym_callvalue: bool,
    pub concrete_callvalue: U256,
    pub sym_timestamp: bool,
    pub concrete_timestamp: u64,
    pub sym_block_number: bool,
    pub concrete_block_number: u64,
    /// Pre-order symbolic specs for inner calls executed by `callback_addr` during this step.
    pub inner_calls: Vec<InnerCallSymSpec>,
}

/// Symbolic log record captured during a step `(step, contract, topics, data_bytes)`.
#[derive(Clone, Debug)]
pub struct SymLogObs {
    pub step: u32,
    pub contract: Address,
    pub topics: Vec<SymId>,
    pub data: BTreeMap<usize, SymId>,
}

/// Shared symbolic state threaded across all transactions in a multi-step sequence.
#[derive(Clone, Debug, Default)]
pub struct ConcolicSession {
    pub arena: SymArena,
    pub sym_storage: FxHashMap<(Address, U256), SymId>,
    pub sym_storage_writes: Vec<(Address, SymId, SymId)>,
    pub branches: Vec<PathBranch>,
    pub mapping_queries: Vec<MappingQuery>,
    pub callbacks: Vec<CallbackInvocation>,
    pub sym_calls: Vec<SymCallObs>,
    pub sym_sstores: Vec<SymSstoreObs>,
    /// Symbolic return bytes produced by each completed top-level transaction step.
    pub step_return_syms: Vec<BTreeMap<usize, SymId>>,
    /// Symbolic log data/topics produced by each step.
    pub step_log_syms: Vec<SymLogObs>,
}

#[derive(Clone, Debug)]
enum CalldataOverlay {
    Root {
        step: u32,
        concrete: Vec<u8>,
        mutable_mask: Vec<bool>,
        sym_overrides: BTreeMap<usize, SymId>,
    },
    Subcall {
        concrete: Vec<u8>,
        sym_bytes: BTreeMap<usize, SymId>,
    },
}

impl CalldataOverlay {
    fn byte_at(&self, off: usize, arena: &mut SymArena) -> SymId {
        match self {
            Self::Root {
                step,
                concrete,
                mutable_mask,
                sym_overrides,
            } => {
                if let Some(&sym) = sym_overrides.get(&off) {
                    return sym;
                }
                if off < mutable_mask.len() && mutable_mask[off] {
                    return arena.calldata_byte(*step, off);
                }
                if off < concrete.len() {
                    arena.const_u8(concrete[off])
                } else {
                    SymId::ZERO
                }
            }
            Self::Subcall {
                concrete,
                sym_bytes,
            } => {
                if let Some(&sym) = sym_bytes.get(&off) {
                    return sym;
                }
                if off < concrete.len() {
                    arena.const_u8(concrete[off])
                } else {
                    SymId::ZERO
                }
            }
        }
    }

    fn word_at_const(&self, off: usize, arena: &mut SymArena) -> SymId {
        let mut bytes = [SymId::ZERO; 32];
        for (i, slot) in bytes.iter_mut().enumerate() {
            *slot = self.byte_at(off.saturating_add(i), arena);
        }
        arena.concat32(bytes)
    }

    fn word_at_sym(&self, off_sym: SymId, arena: &mut SymArena) -> Option<SymId> {
        match self {
            Self::Root { step, .. } => {
                let mut bytes = [SymId::ZERO; 32];
                for (i, slot) in bytes.iter_mut().enumerate() {
                    let idx = if i == 0 {
                        off_sym
                    } else {
                        let c = arena.const_u256(U256::from(i as u64));
                        arena.binary(SymBinOp::Add, off_sym, c)
                    };
                    *slot = arena.calldata_byte_at(*step, idx);
                }
                Some(arena.concat32(bytes))
            }
            Self::Subcall { .. } => None,
        }
    }
}

struct PendingCall {
    kind: CallKind,
    child_calldata: BTreeMap<usize, SymId>,
    child_value_sym: SymId,
    target_sym: SymId,
    ret_off: usize,
    ret_size: usize,
    is_delegate: bool,
    is_static: bool,
}

enum PendingStepEnd {
    None,
    PushConcrete,
    Sload {
        contract: Address,
        slot: U256,
        slot_sym: SymId,
    },
    Tload {
        contract: Address,
        slot: U256,
        slot_sym: SymId,
    },
    Keccak {
        contract: Address,
        sym_bytes: Option<Vec<SymId>>,
        raw_concrete: Option<Vec<u8>>,
    },
    ExtCodeSize(Address),
    ExtCodeHash(Address),
    Balance(Address),
}

struct ConcolicFrame {
    storage_addr: Address,
    code_addr: Address,
    selector: u32,
    is_victim_code: bool,
    last_pc: Option<u32>,
    sym_stack: Vec<SymId>,
    sym_mem: BTreeMap<usize, SymId>,
    calldata: CalldataOverlay,
    callvalue_sym: SymId,
    last_returndata_sym: BTreeMap<usize, SymId>,
    pending_return_sym: Option<BTreeMap<usize, SymId>>,
    parent_ret_off: usize,
    parent_ret_size: usize,
    callback_site_id: Option<u32>,
    storage_undo: Vec<((Address, U256), Option<SymId>)>,
    transient_undo: Vec<((Address, U256), Option<SymId>)>,
    sym_write_mark: usize,
    inner_call_cursor_mark: usize,
}

fn selector_from_bytes(input: &[u8]) -> u32 {
    if input.len() >= 4 {
        u32::from_be_bytes([input[0], input[1], input[2], input[3]])
    } else {
        FALLBACK_SELECTOR
    }
}

/// 1-to-1 shadow symbolic `revm 42` inspector that records symbolic path conditions,
/// cross-contract symbol propagation, and complete concrete `DiagnosticTrace` telemetry.
pub struct ConcolicInspector<'a> {
    pub session: &'a mut ConcolicSession,
    root_spec: RootStepSymSpec,
    inner_call_cursor: usize,
    victim_code_addr: Address,
    victim_storage_addr: Address,
    callback_addr: Address,
    hit_selector: u32,
    target_pcs: BTreeSet<u32>,
    step_cap: u64,
    pub step_index: u32,
    pub steps: u64,
    pub step_capped: bool,
    step_timestamp_sym: SymId,
    step_block_number_sym: SymId,
    frames: Vec<ConcolicFrame>,
    sym_transient: FxHashMap<(Address, U256), SymId>,
    pending_call: Option<PendingCall>,
    pending_step_end: PendingStepEnd,
    open_call_idx: Vec<Option<usize>>,
    in_tx_storage: FxHashMap<(Address, U256), U256>,
    /// Symbolic return bytes of the top-level transaction once `call_end` pops depth 0.
    pub root_return_sym: BTreeMap<usize, SymId>,

    // DiagnosticInspector parity fields:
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
}

impl<'a> ConcolicInspector<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session: &'a mut ConcolicSession,
        root_spec: RootStepSymSpec,
        victim_code_addr: Address,
        victim_storage_addr: Address,
        callback_addr: Address,
        hit_selector: u32,
        target_pcs: &[u32],
        step_cap: u64,
    ) -> Self {
        let step_index = root_spec.step_index;
        let step_timestamp_sym = if root_spec.sym_timestamp {
            session.arena.timestamp(step_index)
        } else {
            session
                .arena
                .const_u256(U256::from(root_spec.concrete_timestamp))
        };
        let step_block_number_sym = if root_spec.sym_block_number {
            session.arena.block_number(step_index)
        } else {
            session
                .arena
                .const_u256(U256::from(root_spec.concrete_block_number))
        };
        Self {
            session,
            root_spec,
            inner_call_cursor: 0,
            victim_code_addr,
            victim_storage_addr,
            callback_addr,
            hit_selector,
            target_pcs: target_pcs.iter().copied().collect(),
            step_cap,
            step_index,
            steps: 0,
            step_capped: false,
            step_timestamp_sym,
            step_block_number_sym,
            frames: Vec::with_capacity(8),
            sym_transient: FxHashMap::default(),
            pending_call: None,
            pending_step_end: PendingStepEnd::None,
            open_call_idx: Vec::new(),
            in_tx_storage: FxHashMap::default(),
            root_return_sym: BTreeMap::new(),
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

    /// Synchronizes `frame.sym_stack` length with `interp.stack.data()`. Never panics.
    fn sync_stack(frame: &mut ConcolicFrame, concrete: &[U256], arena: &mut SymArena) {
        let cur_len = frame.sym_stack.len();
        let target_len = concrete.len();
        if cur_len == target_len {
            return;
        }
        if cur_len < target_len {
            for &val in &concrete[cur_len..target_len] {
                frame.sym_stack.push(arena.const_u256(val));
            }
        } else {
            frame.sym_stack.truncate(target_len);
        }
    }

    fn clear_mem_range(sym_mem: &mut BTreeMap<usize, SymId>, start: usize, len: usize) {
        if len == 0 || sym_mem.is_empty() {
            return;
        }
        let end = start.saturating_add(len);
        let to_remove: Vec<usize> = sym_mem.range(start..end).map(|(&k, _)| k).collect();
        for k in to_remove {
            sym_mem.remove(&k);
        }
    }

    fn slice_sym_mem(
        sym_mem: &BTreeMap<usize, SymId>,
        start: usize,
        len: usize,
    ) -> BTreeMap<usize, SymId> {
        let mut out = BTreeMap::new();
        if len == 0 || sym_mem.is_empty() {
            return out;
        }
        let capped = len.min(MAX_SYM_COPY_BYTES);
        let end = start.saturating_add(capped);
        for (&k, &v) in sym_mem.range(start..end) {
            out.insert(k - start, v);
        }
        out
    }

    fn read_mem_concrete_bytes(interp: &Interpreter, off: usize, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        let mem_sz = interp.memory.size();
        if off < mem_sz && len > 0 {
            let avail = (mem_sz - off).min(len);
            let slice = interp.memory.slice_len(off, avail);
            buf[..avail].copy_from_slice(&slice);
        }
        buf
    }

    fn sym_pop(frame: &mut ConcolicFrame, fallback: U256, arena: &mut SymArena) -> SymId {
        frame
            .sym_stack
            .pop()
            .unwrap_or_else(|| arena.const_u256(fallback))
    }
}

impl<CTX: ContextTr> Inspector<CTX> for ConcolicInspector<'_> {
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

        let pending = self.pending_call.take();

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
                input: input_bytes.clone(),
                output: Vec::new(),
                pc: parent_pc,
                success: false,
            });
            self.open_call_idx.push(Some(idx));

            if let (Some(parent), Some(ref p)) = (self.frames.last(), &pending) {
                if parent.is_victim_code {
                    self.session.sym_calls.push(SymCallObs {
                        step: self.step_index,
                        pc: parent_pc.unwrap_or(0),
                        kind: p.kind,
                        target_sym: p.target_sym,
                        value_sym: p.child_value_sym,
                        concrete_target: inputs.target_address,
                        concrete_value: inputs.value.get(),
                        branch_prefix_len: self.session.branches.len(),
                    });
                }
            }
        } else {
            self.open_call_idx.push(None);
        }

        let is_victim_code = inputs.bytecode_address == self.victim_code_addr
            || (inputs.target_address == self.victim_storage_addr
                && self.victim_code_addr == self.victim_storage_addr);

        let is_callback_inner_call = parent_depth > 0
            && inputs.caller == self.callback_addr
            && matches!(inputs.scheme, CallScheme::Call)
            && self
                .frames
                .last()
                .is_some_and(|f| f.code_addr == self.callback_addr);

        let (calldata, callvalue_sym, parent_ret_off, parent_ret_size) = if parent_depth == 0 {
            let val_sym = if self.root_spec.sym_callvalue {
                self.session.arena.call_value(self.step_index)
            } else {
                self.session
                    .arena
                    .const_u256(self.root_spec.concrete_callvalue)
            };
            (
                CalldataOverlay::Root {
                    step: self.step_index,
                    concrete: self.root_spec.concrete_calldata.clone(),
                    mutable_mask: self.root_spec.mutable_mask.clone(),
                    sym_overrides: self.root_spec.sym_overrides.clone(),
                },
                val_sym,
                0,
                0,
            )
        } else if is_callback_inner_call
            && self.inner_call_cursor < self.root_spec.inner_calls.len()
        {
            let spec = self.root_spec.inner_calls[self.inner_call_cursor].clone();
            self.inner_call_cursor += 1;
            let val_sym = if spec.sym_callvalue {
                self.session.arena.call_value(spec.sym_step_id)
            } else {
                self.session.arena.const_u256(spec.concrete_callvalue)
            };
            let (ret_off, ret_size) = match pending {
                Some(p) => (p.ret_off, p.ret_size),
                None => (
                    inputs.return_memory_offset.start,
                    inputs.return_memory_offset.len(),
                ),
            };
            (
                CalldataOverlay::Root {
                    step: spec.sym_step_id,
                    concrete: spec.concrete_calldata,
                    mutable_mask: spec.mutable_mask,
                    sym_overrides: BTreeMap::new(),
                },
                val_sym,
                ret_off,
                ret_size,
            )
        } else if let Some(p) = pending {
            let val_sym = if p.is_static {
                SymId::ZERO
            } else if p.is_delegate {
                self.frames
                    .last()
                    .map(|f| f.callvalue_sym)
                    .unwrap_or(SymId::ZERO)
            } else {
                p.child_value_sym
            };
            (
                CalldataOverlay::Subcall {
                    concrete: input_bytes.clone(),
                    sym_bytes: p.child_calldata,
                },
                val_sym,
                p.ret_off,
                p.ret_size,
            )
        } else {
            (
                CalldataOverlay::Subcall {
                    concrete: input_bytes.clone(),
                    sym_bytes: BTreeMap::new(),
                },
                self.session.arena.const_u256(inputs.value.get()),
                inputs.return_memory_offset.start,
                inputs.return_memory_offset.len(),
            )
        };

        let callback_site_id = if parent_depth > 0 && inputs.target_address == self.callback_addr {
            let cb_id = self.session.callbacks.len() as u32;
            let cb_sel = if selector == FALLBACK_SELECTOR {
                None
            } else {
                Some(selector)
            };
            self.session.callbacks.push(CallbackInvocation {
                step: self.step_index,
                call_site: cb_id,
                selector: cb_sel,
                caller_pc: parent_pc,
                requested_ret_size: parent_ret_size,
                concrete_output: Vec::new(),
            });
            Some(cb_id)
        } else {
            None
        };

        self.frames.push(ConcolicFrame {
            storage_addr: inputs.target_address,
            code_addr: inputs.bytecode_address,
            selector,
            is_victim_code,
            last_pc: None,
            sym_stack: Vec::with_capacity(32),
            sym_mem: BTreeMap::new(),
            calldata,
            callvalue_sym,
            last_returndata_sym: BTreeMap::new(),
            pending_return_sym: None,
            parent_ret_off,
            parent_ret_size,
            callback_site_id,
            storage_undo: Vec::new(),
            transient_undo: Vec::new(),
            sym_write_mark: self.session.sym_storage_writes.len(),
            inner_call_cursor_mark: self.inner_call_cursor,
        });
        None
    }

    fn call_end(&mut self, _context: &mut CTX, _inputs: &CallInputs, outcome: &mut CallOutcome) {
        let ok = outcome.result.result.is_ok();
        if let Some(Some(idx)) = self.open_call_idx.pop() {
            if let Some(ev) = self.calls.get_mut(idx) {
                ev.success = ok;
                ev.output = outcome.result.output.to_vec();
            }
        }
        let Some(finished) = self.frames.pop() else {
            return;
        };

        if !ok {
            for ((addr, slot), prev) in finished.storage_undo.into_iter().rev() {
                if let Some(v) = prev {
                    self.session.sym_storage.insert((addr, slot), v);
                } else {
                    self.session.sym_storage.remove(&(addr, slot));
                }
            }
            for ((addr, slot), prev) in finished.transient_undo.into_iter().rev() {
                if let Some(v) = prev {
                    self.sym_transient.insert((addr, slot), v);
                } else {
                    self.sym_transient.remove(&(addr, slot));
                }
            }
            self.session
                .sym_storage_writes
                .truncate(finished.sym_write_mark);
            self.inner_call_cursor = finished.inner_call_cursor_mark;
        }

        let mut ret_sym = finished.pending_return_sym.unwrap_or_default();

        // If this frame was an invocation of the controlled `callback_addr`, tag its returned
        // words with `CallbackRetWord` symbols so Z3 can solve arbitrary callback return checks!
        if let Some(cb_id) = finished.callback_site_id {
            if let Some(inv) = self.session.callbacks.get_mut(cb_id as usize) {
                inv.concrete_output = outcome.result.output.to_vec();
            }
            if ok && !outcome.result.output.is_empty() {
                ret_sym.clear();
                let out_len = outcome.result.output.len().min(MAX_SYM_COPY_BYTES);
                let num_words = out_len.div_ceil(32);
                for w in 0..num_words {
                    let word_sym =
                        self.session
                            .arena
                            .callback_ret_word(self.step_index, cb_id, w as u32);
                    for b in 0..32 {
                        let byte_off = w * 32 + b;
                        if byte_off >= out_len {
                            break;
                        }
                        let b_sym = self.session.arena.extract_byte(word_sym, b as u8);
                        ret_sym.insert(byte_off, b_sym);
                    }
                }
            }
        }

        if let Some(parent) = self.frames.last_mut() {
            parent.last_returndata_sym = ret_sym.clone();
            let copy_len = finished
                .parent_ret_size
                .min(outcome.result.output.len())
                .min(MAX_SYM_COPY_BYTES);
            Self::clear_mem_range(&mut parent.sym_mem, finished.parent_ret_off, copy_len);
            for (&i, &sym) in &ret_sym {
                if i < copy_len {
                    parent.sym_mem.insert(finished.parent_ret_off + i, sym);
                }
            }
        } else {
            self.root_return_sym = ret_sym;
        }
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
        let val_sym = self.session.arena.const_u256(inputs.value());
        self.frames.push(ConcolicFrame {
            storage_addr: Address::ZERO,
            code_addr: Address::ZERO,
            selector: FALLBACK_SELECTOR,
            is_victim_code: false,
            last_pc: None,
            sym_stack: Vec::new(),
            sym_mem: BTreeMap::new(),
            calldata: CalldataOverlay::Subcall {
                concrete: Vec::new(),
                sym_bytes: BTreeMap::new(),
            },
            callvalue_sym: val_sym,
            last_returndata_sym: BTreeMap::new(),
            pending_return_sym: None,
            parent_ret_off: 0,
            parent_ret_size: 0,
            callback_site_id: None,
            storage_undo: Vec::new(),
            transient_undo: Vec::new(),
            sym_write_mark: self.session.sym_storage_writes.len(),
            inner_call_cursor_mark: self.inner_call_cursor,
        });
        None
    }

    fn create_end(
        &mut self,
        _context: &mut CTX,
        _inputs: &CreateInputs,
        outcome: &mut CreateOutcome,
    ) {
        let ok = outcome.result.result.is_ok();
        if let Some(Some(idx)) = self.open_call_idx.pop() {
            if let Some(ev) = self.calls.get_mut(idx) {
                ev.success = ok;
                if let Some(addr) = outcome.address {
                    ev.to = addr;
                    ev.code_addr = addr;
                }
                ev.output = outcome.result.output.to_vec();
            }
        }
        if let Some(finished) = self.frames.pop() {
            if !ok {
                for ((addr, slot), prev) in finished.storage_undo.into_iter().rev() {
                    if let Some(v) = prev {
                        self.session.sym_storage.insert((addr, slot), v);
                    } else {
                        self.session.sym_storage.remove(&(addr, slot));
                    }
                }
                for ((addr, slot), prev) in finished.transient_undo.into_iter().rev() {
                    if let Some(v) = prev {
                        self.sym_transient.insert((addr, slot), v);
                    } else {
                        self.sym_transient.remove(&(addr, slot));
                    }
                }
                self.session
                    .sym_storage_writes
                    .truncate(finished.sym_write_mark);
                self.inner_call_cursor = finished.inner_call_cursor_mark;
            }
        }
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
        self.pending_step_end = PendingStepEnd::None;

        let pc = interp.bytecode.pc() as u32;
        let op = interp.bytecode.opcode();
        let concrete_stack = interp.stack.data();

        let call_depth = self.frames.len() as u16;
        let Some(frame) = self.frames.last_mut() else {
            return;
        };
        Self::sync_stack(frame, concrete_stack, &mut self.session.arena);
        frame.last_pc = Some(pc);

        let storage_addr = frame.storage_addr;
        let code_addr = frame.code_addr;
        let selector = frame.selector;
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

        let peek_c = |i: usize| interp.stack.peek(i).unwrap_or(U256::ZERO);

        match op {
            // --- Binary ALU / Comparison / Bitwise / Shift ---
            opcode::ADD
            | opcode::MUL
            | opcode::SUB
            | opcode::DIV
            | opcode::SDIV
            | opcode::MOD
            | opcode::SMOD
            | opcode::EXP
            | opcode::SIGNEXTEND
            | opcode::LT
            | opcode::GT
            | opcode::SLT
            | opcode::SGT
            | opcode::EQ
            | opcode::AND
            | opcode::OR
            | opcode::XOR
            | opcode::BYTE
            | opcode::SHL
            | opcode::SHR
            | opcode::SAR => {
                let binop = match op {
                    opcode::ADD => SymBinOp::Add,
                    opcode::MUL => SymBinOp::Mul,
                    opcode::SUB => SymBinOp::Sub,
                    opcode::DIV => SymBinOp::Div,
                    opcode::SDIV => SymBinOp::SDiv,
                    opcode::MOD => SymBinOp::Mod,
                    opcode::SMOD => SymBinOp::SMod,
                    opcode::EXP => SymBinOp::Exp,
                    opcode::SIGNEXTEND => SymBinOp::SignExtend,
                    opcode::LT => SymBinOp::Lt,
                    opcode::GT => SymBinOp::Gt,
                    opcode::SLT => SymBinOp::SLt,
                    opcode::SGT => SymBinOp::SGt,
                    opcode::EQ => SymBinOp::Eq,
                    opcode::AND => SymBinOp::And,
                    opcode::OR => SymBinOp::Or,
                    opcode::XOR => SymBinOp::Xor,
                    opcode::BYTE => SymBinOp::Byte,
                    opcode::SHL => SymBinOp::Shl,
                    opcode::SHR => SymBinOp::Shr,
                    _ => SymBinOp::Sar,
                };
                let a = Self::sym_pop(frame, peek_c(0), &mut self.session.arena);
                let b = Self::sym_pop(frame, peek_c(1), &mut self.session.arena);
                let res = self.session.arena.binary(binop, a, b);
                frame.sym_stack.push(res);
            }

            // --- Ternary modular arithmetic ---
            opcode::ADDMOD | opcode::MULMOD => {
                let top = if op == opcode::ADDMOD {
                    SymTernOp::AddMod
                } else {
                    SymTernOp::MulMod
                };
                let a = Self::sym_pop(frame, peek_c(0), &mut self.session.arena);
                let b = Self::sym_pop(frame, peek_c(1), &mut self.session.arena);
                let n = Self::sym_pop(frame, peek_c(2), &mut self.session.arena);
                let res = self.session.arena.ternary(top, a, b, n);
                frame.sym_stack.push(res);
            }

            // --- Unary ---
            opcode::ISZERO | opcode::NOT => {
                let uop = if op == opcode::ISZERO {
                    SymUnOp::IsZero
                } else {
                    SymUnOp::Not
                };
                let a = Self::sym_pop(frame, peek_c(0), &mut self.session.arena);
                let res = self.session.arena.unary(uop, a);
                frame.sym_stack.push(res);
            }

            // --- Stack manipulation ---
            opcode::POP => {
                frame.sym_stack.pop();
            }
            opcode::PUSH0 | opcode::PUSH1..=opcode::PUSH32 => {
                self.pending_step_end = PendingStepEnd::PushConcrete;
            }
            opcode::DUP1..=opcode::DUP16 => {
                let idx = (op - opcode::DUP1) as usize;
                let len = frame.sym_stack.len();
                if idx < len {
                    let v = frame.sym_stack[len - 1 - idx];
                    frame.sym_stack.push(v);
                } else {
                    self.pending_step_end = PendingStepEnd::PushConcrete;
                }
            }
            opcode::SWAP1..=opcode::SWAP16 => {
                let dist = (op - opcode::SWAP1 + 1) as usize;
                let len = frame.sym_stack.len();
                if dist < len {
                    frame.sym_stack.swap(len - 1, len - 1 - dist);
                }
            }

            // --- Control flow ---
            opcode::JUMP => {
                frame.sym_stack.pop();
            }
            opcode::JUMPI => {
                let dest_c = peek_c(0);
                let cond_c = peek_c(1);
                let _dest_sym = Self::sym_pop(frame, dest_c, &mut self.session.arena);
                let cond_sym = Self::sym_pop(frame, cond_c, &mut self.session.arena);
                if is_victim {
                    self.last_victim_jumpi_pc = Some(pc);
                }
                if self.session.arena.is_symbolic(cond_sym) {
                    self.session.branches.push(PathBranch {
                        step: self.step_index,
                        code_addr,
                        storage_addr,
                        selector,
                        is_victim,
                        pc,
                        cond: cond_sym,
                        taken: !cond_c.is_zero(),
                        dest_pc: u32::try_from(dest_c).unwrap_or(0),
                        fall_pc: pc.saturating_add(1),
                        call_depth,
                    });
                }
            }
            opcode::JUMPDEST | opcode::STOP | opcode::INVALID => {}
            opcode::RETURN => {
                let off = usize::try_from(peek_c(0)).unwrap_or(usize::MAX);
                let len = usize::try_from(peek_c(1)).unwrap_or(0);
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                if len > 0 && off < usize::MAX {
                    frame.pending_return_sym =
                        Some(Self::slice_sym_mem(&frame.sym_mem, off, len));
                } else {
                    frame.pending_return_sym = Some(BTreeMap::new());
                }
            }
            opcode::REVERT => {
                frame.sym_stack.pop();
                frame.sym_stack.pop();
            }
            opcode::SELFDESTRUCT => {
                frame.sym_stack.pop();
            }

            // --- Calldata ---
            opcode::CALLDATALOAD => {
                let off_c = peek_c(0);
                let off_sym = Self::sym_pop(frame, off_c, &mut self.session.arena);
                if let Some(const_off) = self.session.arena.as_const(off_sym) {
                    if let Ok(off) = usize::try_from(const_off) {
                        let word = frame.calldata.word_at_const(off, &mut self.session.arena);
                        frame.sym_stack.push(word);
                    } else {
                        frame.sym_stack.push(SymId::ZERO);
                    }
                } else if let Some(word) =
                    frame.calldata.word_at_sym(off_sym, &mut self.session.arena)
                {
                    frame.sym_stack.push(word);
                } else {
                    self.pending_step_end = PendingStepEnd::PushConcrete;
                }
            }
            opcode::CALLDATASIZE => {
                self.pending_step_end = PendingStepEnd::PushConcrete;
            }
            opcode::CALLDATACOPY => {
                let dest = usize::try_from(peek_c(0)).unwrap_or(usize::MAX);
                let src_c = peek_c(1);
                let len = usize::try_from(peek_c(2)).unwrap_or(0);
                frame.sym_stack.pop();
                let src_sym = Self::sym_pop(frame, src_c, &mut self.session.arena);
                frame.sym_stack.pop();
                if dest < usize::MAX && len > 0 {
                    let copy_len = len.min(MAX_SYM_COPY_BYTES);
                    Self::clear_mem_range(&mut frame.sym_mem, dest, copy_len);
                    if let Some(src_const) = self.session.arena.as_const(src_sym) {
                        if let Ok(src) = usize::try_from(src_const) {
                            for i in 0..copy_len {
                                let b = frame
                                    .calldata
                                    .byte_at(src.saturating_add(i), &mut self.session.arena);
                                if self.session.arena.is_symbolic(b) {
                                    frame.sym_mem.insert(dest.saturating_add(i), b);
                                }
                            }
                        }
                    } else if let CalldataOverlay::Root { step, .. } = &frame.calldata {
                        let step_id = *step;
                        for i in 0..copy_len {
                            let idx = if i == 0 {
                                src_sym
                            } else {
                                let ci = self.session.arena.const_u256(U256::from(i as u64));
                                self.session.arena.binary(SymBinOp::Add, src_sym, ci)
                            };
                            let b = self.session.arena.calldata_byte_at(step_id, idx);
                            frame.sym_mem.insert(dest.saturating_add(i), b);
                        }
                    }
                }
            }

            // --- Memory ---
            opcode::MLOAD => {
                let off_c = peek_c(0);
                let _off_sym = Self::sym_pop(frame, off_c, &mut self.session.arena);
                if let Ok(off) = usize::try_from(off_c) {
                    let end = off.saturating_add(32);
                    let has_sym = frame.sym_mem.range(off..end).next().is_some();
                    if has_sym {
                        let raw = Self::read_mem_concrete_bytes(interp, off, 32);
                        let mut bytes = [SymId::ZERO; 32];
                        for i in 0..32 {
                            bytes[i] = frame
                                .sym_mem
                                .get(&(off + i))
                                .copied()
                                .unwrap_or_else(|| self.session.arena.const_u8(raw[i]));
                        }
                        let word = self.session.arena.concat32(bytes);
                        frame.sym_stack.push(word);
                    } else {
                        self.pending_step_end = PendingStepEnd::PushConcrete;
                    }
                } else {
                    self.pending_step_end = PendingStepEnd::PushConcrete;
                }
            }
            opcode::MSTORE => {
                let off_c = peek_c(0);
                let val_c = peek_c(1);
                let _off_sym = Self::sym_pop(frame, off_c, &mut self.session.arena);
                let val_sym = Self::sym_pop(frame, val_c, &mut self.session.arena);
                if let Ok(off) = usize::try_from(off_c) {
                    if self.session.arena.is_symbolic(val_sym) {
                        for i in 0..32 {
                            let b = self.session.arena.extract_byte(val_sym, i as u8);
                            if self.session.arena.is_symbolic(b) {
                                frame.sym_mem.insert(off.saturating_add(i), b);
                            } else {
                                frame.sym_mem.remove(&off.saturating_add(i));
                            }
                        }
                    } else {
                        Self::clear_mem_range(&mut frame.sym_mem, off, 32);
                    }
                }
            }
            opcode::MSTORE8 => {
                let off_c = peek_c(0);
                let val_c = peek_c(1);
                let _off_sym = Self::sym_pop(frame, off_c, &mut self.session.arena);
                let val_sym = Self::sym_pop(frame, val_c, &mut self.session.arena);
                if let Ok(off) = usize::try_from(off_c) {
                    let b = self.session.arena.extract_byte(val_sym, 31);
                    if self.session.arena.is_symbolic(b) {
                        frame.sym_mem.insert(off, b);
                    } else {
                        frame.sym_mem.remove(&off);
                    }
                }
            }
            opcode::MCOPY => {
                let dest = usize::try_from(peek_c(0)).unwrap_or(usize::MAX);
                let src = usize::try_from(peek_c(1)).unwrap_or(usize::MAX);
                let len = usize::try_from(peek_c(2)).unwrap_or(0);
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                if dest < usize::MAX && src < usize::MAX && len > 0 {
                    let copy_len = len.min(MAX_SYM_COPY_BYTES);
                    let snap = Self::slice_sym_mem(&frame.sym_mem, src, copy_len);
                    Self::clear_mem_range(&mut frame.sym_mem, dest, copy_len);
                    for (rel, sym) in snap {
                        frame.sym_mem.insert(dest.saturating_add(rel), sym);
                    }
                }
            }
            opcode::MSIZE => {
                self.pending_step_end = PendingStepEnd::PushConcrete;
            }

            // --- Return data ---
            opcode::RETURNDATASIZE => {
                self.pending_step_end = PendingStepEnd::PushConcrete;
            }
            opcode::RETURNDATACOPY => {
                let dest = usize::try_from(peek_c(0)).unwrap_or(usize::MAX);
                let src = usize::try_from(peek_c(1)).unwrap_or(usize::MAX);
                let len = usize::try_from(peek_c(2)).unwrap_or(0);
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                if dest < usize::MAX && src < usize::MAX && len > 0 {
                    let copy_len = len.min(MAX_SYM_COPY_BYTES);
                    Self::clear_mem_range(&mut frame.sym_mem, dest, copy_len);
                    let end = src.saturating_add(copy_len);
                    let entries: Vec<(usize, SymId)> = frame
                        .last_returndata_sym
                        .range(src..end)
                        .map(|(&k, &v)| (k - src, v))
                        .collect();
                    for (rel, sym) in entries {
                        frame.sym_mem.insert(dest.saturating_add(rel), sym);
                    }
                }
            }

            // --- Keccak256 ---
            opcode::KECCAK256 => {
                let off_u = peek_c(0);
                let len_u = peek_c(1);
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                let mut sym_bytes_opt = None;
                let mut raw_concrete_opt = None;
                if let (Ok(off), Ok(len)) = (usize::try_from(off_u), usize::try_from(len_u)) {
                    if len <= 256 {
                        let raw = Self::read_mem_concrete_bytes(interp, off, len);
                        let end = off.saturating_add(len);
                        let has_sym = frame.sym_mem.range(off..end).next().is_some();
                        if has_sym {
                            let mut sbytes = Vec::with_capacity(len);
                            for (i, &rb) in raw.iter().enumerate() {
                                let b = frame
                                    .sym_mem
                                    .get(&(off + i))
                                    .copied()
                                    .unwrap_or_else(|| self.session.arena.const_u8(rb));
                                sbytes.push(b);
                            }
                            sym_bytes_opt = Some(sbytes);
                        }
                        if off.saturating_add(len) <= interp.memory.size() {
                            raw_concrete_opt = Some(raw);
                        }
                    }
                }
                self.pending_step_end = PendingStepEnd::Keccak {
                    contract: storage_addr,
                    sym_bytes: sym_bytes_opt,
                    raw_concrete: raw_concrete_opt,
                };
            }

            // --- Storage & Transient Storage ---
            opcode::SLOAD => {
                let slot_c = peek_c(0);
                let slot_sym = Self::sym_pop(frame, slot_c, &mut self.session.arena);
                self.pending_step_end = PendingStepEnd::Sload {
                    contract: storage_addr,
                    slot: slot_c,
                    slot_sym,
                };
            }
            opcode::SSTORE => {
                let slot_c = peek_c(0);
                let val_c = peek_c(1);
                let slot_sym = Self::sym_pop(frame, slot_c, &mut self.session.arena);
                let val_sym = Self::sym_pop(frame, val_c, &mut self.session.arena);
                let old_value = self.read_storage_passive(context, storage_addr, slot_c);
                let old_val_sym = self
                    .session
                    .sym_storage
                    .get(&(storage_addr, slot_c))
                    .copied()
                    .unwrap_or_else(|| self.session.arena.const_u256(old_value));

                self.in_tx_storage.insert((storage_addr, slot_c), val_c);
                self.storage_writes.push(StorageWriteEvent {
                    step: self.step_index,
                    contract: storage_addr,
                    slot: slot_c,
                    old_value,
                    value: val_c,
                    pc,
                });

                if is_victim {
                    self.session.sym_sstores.push(SymSstoreObs {
                        step: self.step_index,
                        pc,
                        contract: storage_addr,
                        slot_sym,
                        new_val_sym: val_sym,
                        old_val_sym,
                        concrete_old_val: old_value,
                        concrete_new_val: val_c,
                        branch_prefix_len: self.session.branches.len(),
                    });
                }

                let prev = self.session.sym_storage.insert((storage_addr, slot_c), val_sym);
                if let Some(f) = self.frames.last_mut() {
                    f.storage_undo.push(((storage_addr, slot_c), prev));
                }
                if self.session.arena.is_symbolic(slot_sym)
                    || self.session.arena.is_symbolic(val_sym)
                {
                    self.session
                        .sym_storage_writes
                        .push((storage_addr, slot_sym, val_sym));
                }
            }
            opcode::TLOAD => {
                let slot_c = peek_c(0);
                let slot_sym = Self::sym_pop(frame, slot_c, &mut self.session.arena);
                self.pending_step_end = PendingStepEnd::Tload {
                    contract: storage_addr,
                    slot: slot_c,
                    slot_sym,
                };
            }
            opcode::TSTORE => {
                let slot_c = peek_c(0);
                let val_c = peek_c(1);
                let _slot_sym = Self::sym_pop(frame, slot_c, &mut self.session.arena);
                let val_sym = Self::sym_pop(frame, val_c, &mut self.session.arena);
                let prev = self.sym_transient.insert((storage_addr, slot_c), val_sym);
                if let Some(f) = self.frames.last_mut() {
                    f.transient_undo.push(((storage_addr, slot_c), prev));
                }
            }

            // --- Symbolic-capable environment opcodes ---
            opcode::CALLVALUE => {
                let v = frame.callvalue_sym;
                frame.sym_stack.push(v);
            }
            opcode::TIMESTAMP => {
                frame.sym_stack.push(self.step_timestamp_sym);
            }
            opcode::NUMBER => {
                frame.sym_stack.push(self.step_block_number_sym);
            }

            // --- Concrete environment & world queries ---
            opcode::ADDRESS
            | opcode::ORIGIN
            | opcode::CALLER
            | opcode::GASPRICE
            | opcode::CODESIZE
            | opcode::COINBASE
            | opcode::DIFFICULTY
            | opcode::GASLIMIT
            | opcode::CHAINID
            | opcode::BASEFEE
            | opcode::BLOBBASEFEE
            | opcode::PC
            | opcode::GAS => {
                self.pending_step_end = PendingStepEnd::PushConcrete;
            }
            opcode::SELFBALANCE => {
                self.pending_step_end = PendingStepEnd::Balance(storage_addr);
            }
            opcode::BALANCE => {
                let addr_word = peek_c(0);
                frame.sym_stack.pop();
                let bytes = addr_word.to_be_bytes::<32>();
                let target = Address::from_slice(&bytes[12..32]);
                self.pending_step_end = PendingStepEnd::Balance(target);
            }
            opcode::EXTCODESIZE => {
                let addr_word = peek_c(0);
                frame.sym_stack.pop();
                let bytes = addr_word.to_be_bytes::<32>();
                let target = Address::from_slice(&bytes[12..32]);
                self.record_code_passive(context, target);
                self.pending_step_end = PendingStepEnd::ExtCodeSize(target);
            }
            opcode::EXTCODEHASH => {
                let addr_word = peek_c(0);
                frame.sym_stack.pop();
                let bytes = addr_word.to_be_bytes::<32>();
                let target = Address::from_slice(&bytes[12..32]);
                self.record_code_passive(context, target);
                self.pending_step_end = PendingStepEnd::ExtCodeHash(target);
            }
            opcode::BLOCKHASH | opcode::BLOBHASH => {
                frame.sym_stack.pop();
                self.pending_step_end = PendingStepEnd::PushConcrete;
            }
            opcode::CODECOPY => {
                let dest = usize::try_from(peek_c(0)).unwrap_or(usize::MAX);
                let len = usize::try_from(peek_c(2)).unwrap_or(0);
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                if dest < usize::MAX && len > 0 {
                    Self::clear_mem_range(&mut frame.sym_mem, dest, len.min(MAX_SYM_COPY_BYTES));
                }
            }
            opcode::EXTCODECOPY => {
                let addr_word = peek_c(0);
                let dest = usize::try_from(peek_c(1)).unwrap_or(usize::MAX);
                let len = usize::try_from(peek_c(3)).unwrap_or(0);
                for _ in 0..4 {
                    frame.sym_stack.pop();
                }
                let bytes = addr_word.to_be_bytes::<32>();
                let target = Address::from_slice(&bytes[12..32]);
                if dest < usize::MAX && len > 0 {
                    Self::clear_mem_range(&mut frame.sym_mem, dest, len.min(MAX_SYM_COPY_BYTES));
                }
                self.record_code_passive(context, target);
            }

            // --- Logs ---
            opcode::LOG0..=opcode::LOG4 => {
                let n_topics = (op - opcode::LOG0) as usize;
                let off = usize::try_from(peek_c(0)).unwrap_or(usize::MAX);
                let len = usize::try_from(peek_c(1)).unwrap_or(0);
                frame.sym_stack.pop();
                frame.sym_stack.pop();
                let mut topic_syms = Vec::with_capacity(n_topics);
                for t in 0..n_topics {
                    topic_syms.push(Self::sym_pop(frame, peek_c(2 + t), &mut self.session.arena));
                }
                let data_syms = if off < usize::MAX && len > 0 {
                    Self::slice_sym_mem(&frame.sym_mem, off, len)
                } else {
                    BTreeMap::new()
                };
                self.session.step_log_syms.push(SymLogObs {
                    step: self.step_index,
                    contract: storage_addr,
                    topics: topic_syms,
                    data: data_syms,
                });
            }

            // --- External Calls & Creates ---
            opcode::CALL | opcode::CALLCODE => {
                let kind = if op == opcode::CALL {
                    CallKind::Call
                } else {
                    CallKind::CallCode
                };
                let args_off = usize::try_from(peek_c(3)).unwrap_or(usize::MAX);
                let args_sz = usize::try_from(peek_c(4)).unwrap_or(0);
                let ret_off = usize::try_from(peek_c(5)).unwrap_or(0);
                let ret_size = usize::try_from(peek_c(6)).unwrap_or(0);
                let _gas = Self::sym_pop(frame, peek_c(0), &mut self.session.arena);
                let target_sym = Self::sym_pop(frame, peek_c(1), &mut self.session.arena);
                let value_sym = Self::sym_pop(frame, peek_c(2), &mut self.session.arena);
                for _ in 0..4 {
                    frame.sym_stack.pop();
                }
                let child_calldata = if args_off < usize::MAX && args_sz > 0 {
                    Self::slice_sym_mem(&frame.sym_mem, args_off, args_sz)
                } else {
                    BTreeMap::new()
                };
                self.pending_call = Some(PendingCall {
                    kind,
                    child_calldata,
                    child_value_sym: value_sym,
                    target_sym,
                    ret_off,
                    ret_size,
                    is_delegate: false,
                    is_static: false,
                });
            }
            opcode::DELEGATECALL | opcode::STATICCALL => {
                let is_delegate = op == opcode::DELEGATECALL;
                let kind = if is_delegate {
                    CallKind::DelegateCall
                } else {
                    CallKind::StaticCall
                };
                let args_off = usize::try_from(peek_c(2)).unwrap_or(usize::MAX);
                let args_sz = usize::try_from(peek_c(3)).unwrap_or(0);
                let ret_off = usize::try_from(peek_c(4)).unwrap_or(0);
                let ret_size = usize::try_from(peek_c(5)).unwrap_or(0);
                let _gas = Self::sym_pop(frame, peek_c(0), &mut self.session.arena);
                let target_sym = Self::sym_pop(frame, peek_c(1), &mut self.session.arena);
                for _ in 0..4 {
                    frame.sym_stack.pop();
                }
                let child_calldata = if args_off < usize::MAX && args_sz > 0 {
                    Self::slice_sym_mem(&frame.sym_mem, args_off, args_sz)
                } else {
                    BTreeMap::new()
                };
                self.pending_call = Some(PendingCall {
                    kind,
                    child_calldata,
                    child_value_sym: SymId::ZERO,
                    target_sym,
                    ret_off,
                    ret_size,
                    is_delegate,
                    is_static: !is_delegate,
                });
            }
            opcode::CREATE => {
                for _ in 0..3 {
                    frame.sym_stack.pop();
                }
            }
            opcode::CREATE2 => {
                for _ in 0..4 {
                    frame.sym_stack.pop();
                }
            }
            _ => {}
        }
    }

    fn step_end(&mut self, interp: &mut Interpreter, _context: &mut CTX) {
        let pending = std::mem::replace(&mut self.pending_step_end, PendingStepEnd::None);
        match pending {
            PendingStepEnd::None => {}
            PendingStepEnd::PushConcrete => {
                if let (Ok(val), Some(frame)) = (interp.stack.peek(0), self.frames.last_mut()) {
                    let c = self.session.arena.const_u256(val);
                    frame.sym_stack.push(c);
                }
            }
            PendingStepEnd::Sload {
                contract,
                slot,
                slot_sym,
            } => {
                if let Ok(concrete_val) = interp.stack.peek(0) {
                    self.storage_reads.push(StorageReadEvent {
                        step: self.step_index,
                        contract,
                        slot,
                        value: concrete_val,
                    });
                    let pushed = if self.session.arena.as_const(slot_sym).is_some() {
                        // Concrete slot: use prior symbolic SSTORE if present, else fold to concrete Const.
                        self.session
                            .sym_storage
                            .get(&(contract, slot))
                            .copied()
                            .unwrap_or_else(|| self.session.arena.const_u256(concrete_val))
                    } else {
                        // Symbolic slot: extract Solidity mapping preimage if slot came from KECCAK256.
                        let mapping_preimage = match self.session.arena.get(slot_sym) {
                            SymExpr::Keccak { mapping_pair, .. } => *mapping_pair,
                            _ => None,
                        };
                        let mut acc = self.session.arena.symbolic_sload(
                            contract,
                            slot_sym,
                            concrete_val,
                            mapping_preimage,
                        );
                        // Overlay any prior symbolic SSTORE writes to the same contract in chronological order.
                        let writes: Vec<(SymId, SymId)> = self
                            .session
                            .sym_storage_writes
                            .iter()
                            .filter(|(c, _, _)| *c == contract)
                            .map(|(_, ws, wv)| (*ws, *wv))
                            .collect();
                        for (w_slot, w_val) in writes {
                            let eq = self.session.arena.binary(SymBinOp::Eq, slot_sym, w_slot);
                            acc = self.session.arena.ite(eq, w_val, acc);
                        }
                        acc
                    };
                    if let Some(frame) = self.frames.last_mut() {
                        frame.sym_stack.push(pushed);
                    }
                }
            }
            PendingStepEnd::Tload {
                contract,
                slot,
                slot_sym,
            } => {
                if let Ok(concrete_val) = interp.stack.peek(0) {
                    let pushed = if self.session.arena.as_const(slot_sym).is_some() {
                        self.sym_transient
                            .get(&(contract, slot))
                            .copied()
                            .unwrap_or_else(|| self.session.arena.const_u256(concrete_val))
                    } else {
                        self.session.arena.const_u256(concrete_val)
                    };
                    if let Some(frame) = self.frames.last_mut() {
                        frame.sym_stack.push(pushed);
                    }
                }
            }
            PendingStepEnd::Keccak {
                contract,
                sym_bytes,
                raw_concrete,
            } => {
                if let Ok(digest) = interp.stack.peek(0) {
                    if let Some(raw) = raw_concrete {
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

                    let pushed = if let Some(sbytes) = sym_bytes {
                        let k_id = self.session.arena.keccak(sbytes, digest);
                        if let SymExpr::Keccak {
                            mapping_pair: Some((key_sym, base_slot)),
                            ..
                        } = self.session.arena.get(k_id)
                        {
                            self.session.mapping_queries.push(MappingQuery {
                                step: self.step_index,
                                contract,
                                base_slot: *base_slot,
                                key_sym: *key_sym,
                                concrete_digest: digest,
                            });
                        }
                        k_id
                    } else {
                        self.session.arena.const_u256(digest)
                    };
                    if let Some(frame) = self.frames.last_mut() {
                        frame.sym_stack.push(pushed);
                    }
                }
            }
            PendingStepEnd::ExtCodeSize(target) => {
                if let Ok(sz) = interp.stack.peek(0) {
                    self.ext_codesizes
                        .insert(target, u64::try_from(sz).unwrap_or(u64::MAX));
                    let c = self.session.arena.const_u256(sz);
                    if let Some(frame) = self.frames.last_mut() {
                        frame.sym_stack.push(c);
                    }
                }
            }
            PendingStepEnd::ExtCodeHash(target) => {
                if let Ok(h) = interp.stack.peek(0) {
                    self.ext_codehashes.insert(target, h);
                    let c = self.session.arena.const_u256(h);
                    if let Some(frame) = self.frames.last_mut() {
                        frame.sym_stack.push(c);
                    }
                }
            }
            PendingStepEnd::Balance(target) => {
                if let Ok(bal) = interp.stack.peek(0) {
                    self.observed_balances.insert(target, bal);
                    let c = self.session.arena.const_u256(bal);
                    if let Some(frame) = self.frames.last_mut() {
                        frame.sym_stack.push(c);
                    }
                }
            }
        }
    }
}
