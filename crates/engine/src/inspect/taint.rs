//! Precision-tier dynamic byte/word-level taint tracker (`TaintInspector`).
//!
//! Triggered ONLY when a frontier branch stalls in the Fast Tier. Tracks how
//! calldata words/bytes and `msg.value` flow through the EVM stack, memory,
//! `KECCAK256`, and storage (`SLOAD`/`SSTORE` across multi-tx steps!) to identify
//! the exact input words/bytes controlling a stalled guard.

use alloy_primitives::{Address, U256};
use revm::bytecode::opcode;
use revm::context_interface::ContextTr;
use revm::inspector::Inspector;
use revm::interpreter::interpreter_types::{Jumps, LoopControl};
use revm::interpreter::{CallInputs, CallOutcome, Interpreter, InterpreterAction, InterpreterResult};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::sync::Arc;

use crate::inspect::branch::{branch_distance, CmpOp};
use crate::inspect::fast::{FastGuidance, FLAG_TARGET, HINT_NONE, HINT_WANT_TAKEN};
use crate::inspect::frame::{selector_from_bytes, FrameCtx, FrameStack};

/// Compact taint set tracking which calldata 32-byte argument words (0..62)
/// and/or `msg.value` (bit 63) influence a runtime EVM word, plus exact byte
/// intervals `(offset, len)` for sub-word precision.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TaintSet {
    /// Bit `i` (0..63) = argument word `i` (calldata offset `4 + 32*i`).
    /// Bit `63` = `msg.value`.
    pub word_mask: u64,
    pub byte_ranges: SmallVec<[(u16, u16); 4]>,
}

impl TaintSet {
    pub const EMPTY: Self = Self {
        word_mask: 0,
        byte_ranges: SmallVec::new_const(),
    };

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.word_mask == 0 && self.byte_ranges.is_empty()
    }

    pub fn from_calldata(offset: usize, len: usize) -> Self {
        let mut t = Self::default();
        if len == 0 || offset.saturating_add(len) <= 4 {
            return t;
        }
        let start = offset.max(4);
        let end = offset.saturating_add(len);
        let first_word = (start - 4) / 32;
        let last_word = (end - 4 - 1) / 32;
        for w in first_word..=last_word.min(62) {
            t.word_mask |= 1u64 << w;
        }
        if start <= u16::MAX as usize && len <= u16::MAX as usize {
            t.byte_ranges.push((start as u16, len as u16));
        }
        t
    }

    pub fn msg_value() -> Self {
        Self {
            word_mask: 1u64 << 63,
            byte_ranges: SmallVec::new(),
        }
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        let mut ranges = self.byte_ranges.clone();
        for &r in &other.byte_ranges {
            if ranges.len() < 8 && !ranges.contains(&r) {
                ranges.push(r);
            }
        }
        Self {
            word_mask: self.word_mask | other.word_mask,
            byte_ranges: ranges,
        }
    }

    /// Returns indices of tainted 32-byte argument words (excluding `msg.value`).
    pub fn tainted_arg_words(&self) -> SmallVec<[usize; 8]> {
        let mut out = SmallVec::new();
        let mut m = self.word_mask & !(1u64 << 63);
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            out.push(idx);
            m &= m - 1;
        }
        out
    }

    #[inline]
    pub fn includes_msg_value(&self) -> bool {
        (self.word_mask & (1u64 << 63)) != 0
    }
}

/// Taint-annotated frontier branch record for Stage A/B solvers & taint-scoped mutators.
#[derive(Clone, Debug)]
pub struct TaintedBranch {
    pub pc: u32,
    pub op: CmpOp,
    pub a: U256,
    pub b: U256,
    pub want_true: bool,
    pub dist: f32,
    pub taint: TaintSet,
}

#[derive(Clone, Debug)]
struct TaintedLastCmp {
    op: CmpOp,
    a: U256,
    b: U256,
    taint: TaintSet,
    inverted: bool,
    step_at: u64,
}

#[derive(Clone, Debug, Default)]
struct FrameShadow {
    stack: Vec<TaintSet>,
    /// Word-indexed shadow memory (offset / 32 -> taint).
    memory: FxHashMap<usize, TaintSet>,
    last_cmp: Option<TaintedLastCmp>,
}

/// Dynamic byte/word taint inspector (Precision Tier).
pub struct TaintInspector {
    guidance: Arc<FastGuidance>,
    step_cap: u64,
    steps: u64,
    frames: FrameStack,
    shadows: Vec<FrameShadow>,
    /// Persistent shadow storage across multi-tx steps: `(contract, slot) -> TaintSet`.
    pub shadow_storage: FxHashMap<(Address, U256), TaintSet>,
    pub tainted_branches: Vec<TaintedBranch>,
    pub reached: bool,
    pending_op: Option<u8>,
    pending_taint: TaintSet,
}

impl TaintInspector {
    pub fn new(guidance: Arc<FastGuidance>, step_cap: u64) -> Self {
        Self {
            guidance,
            step_cap,
            steps: 0,
            frames: FrameStack::default(),
            shadows: Vec::with_capacity(8),
            shadow_storage: FxHashMap::default(),
            tainted_branches: Vec::new(),
            reached: false,
            pending_op: None,
            pending_taint: TaintSet::default(),
        }
    }

    pub fn reset_tx(&mut self) {
        self.steps = 0;
        self.frames.reset();
        self.shadows.clear();
        self.tainted_branches.clear();
        self.reached = false;
        self.pending_op = None;
        self.pending_taint = TaintSet::default();
    }

    fn sync_stack_len(shadow: &mut FrameShadow, actual_len: usize) {
        while shadow.stack.len() < actual_len {
            shadow.stack.push(TaintSet::default());
        }
        if shadow.stack.len() > actual_len {
            shadow.stack.truncate(actual_len);
        }
    }

    fn peek_taint(shadow: &FrameShadow, depth_from_top: usize) -> TaintSet {
        let len = shadow.stack.len();
        if depth_from_top < len {
            shadow.stack[len - 1 - depth_from_top].clone()
        } else {
            TaintSet::default()
        }
    }
}

impl<CTX: ContextTr> Inspector<CTX> for TaintInspector {
    fn call(&mut self, context: &mut CTX, inputs: &mut CallInputs) -> Option<CallOutcome> {
        let input_bytes = inputs.input.bytes(context);
        let selector = selector_from_bytes(&input_bytes);
        let is_victim_code = inputs.bytecode_address == self.guidance.victim_code_addr
            || (inputs.target_address == self.guidance.victim_storage_addr
                && self.guidance.victim_code_addr == self.guidance.victim_storage_addr);
        self.frames.push(FrameCtx {
            code_addr: inputs.bytecode_address,
            storage_addr: inputs.target_address,
            caller: inputs.caller,
            selector,
            is_victim_code,
            ..Default::default()
        });
        self.shadows.push(FrameShadow::default());
        None
    }

    fn call_end(&mut self, _context: &mut CTX, _inputs: &CallInputs, _outcome: &mut CallOutcome) {
        self.frames.pop();
        self.shadows.pop();
    }

    fn step(&mut self, interp: &mut Interpreter, _context: &mut CTX) {
        self.steps += 1;
        if self.steps >= self.step_cap {
            let result = InterpreterResult::new_oog(interp.gas.limit(), 0);
            interp
                .bytecode
                .set_action(InterpreterAction::Return(result));
            return;
        }
        let Some(frame) = self.frames.top().copied() else {
            return;
        };
        let Some(shadow) = self.shadows.last_mut() else {
            return;
        };
        let actual_len = interp.stack.len();
        Self::sync_stack_len(shadow, actual_len);

        let pc = interp.bytecode.pc();
        let op = interp.bytecode.opcode();
        self.pending_op = Some(op);
        self.pending_taint = TaintSet::default();

        if frame.is_victim_code
            && frame.matches_selector(self.guidance.hit_selector)
            && (self.guidance.pc_flags.get(pc).copied().unwrap_or(0) & FLAG_TARGET) != 0
        {
            self.reached = true;
        }

        match op {
            opcode::CALLDATALOAD => {
                if let Ok(off_u) = interp.stack.peek(0) {
                    if let Ok(off) = usize::try_from(off_u) {
                        self.pending_taint = TaintSet::from_calldata(off, 32);
                    }
                }
            }
            opcode::CALLDATACOPY => {
                if let (Ok(mem_u), Ok(cd_u), Ok(len_u)) = (
                    interp.stack.peek(0),
                    interp.stack.peek(1),
                    interp.stack.peek(2),
                ) {
                    if let (Ok(mem_off), Ok(cd_off), Ok(len)) = (
                        usize::try_from(mem_u),
                        usize::try_from(cd_u),
                        usize::try_from(len_u),
                    ) {
                        let t = TaintSet::from_calldata(cd_off, len.min(1024));
                        if !t.is_empty() {
                            let start_w = mem_off / 32;
                            let end_w = (mem_off + len.min(1024)).div_ceil(32);
                            for w in start_w..end_w {
                                shadow.memory.insert(w, t.clone());
                            }
                        }
                    }
                }
            }
            opcode::CALLVALUE => {
                self.pending_taint = TaintSet::msg_value();
            }
            opcode::MLOAD => {
                if let Ok(off_u) = interp.stack.peek(0) {
                    if let Ok(off) = usize::try_from(off_u) {
                        let w0 = off / 32;
                        let mut t = shadow.memory.get(&w0).cloned().unwrap_or_default();
                        if !off.is_multiple_of(32) {
                            if let Some(t1) = shadow.memory.get(&(w0 + 1)) {
                                t = t.union(t1);
                            }
                        }
                        self.pending_taint = t;
                    }
                }
            }
            opcode::MSTORE | opcode::MSTORE8 => {
                if let Ok(off_u) = interp.stack.peek(0) {
                    if let Ok(off) = usize::try_from(off_u) {
                        let val_taint = Self::peek_taint(shadow, 1);
                        let w0 = off / 32;
                        if val_taint.is_empty() {
                            shadow.memory.remove(&w0);
                        } else {
                            shadow.memory.insert(w0, val_taint);
                        }
                    }
                }
            }
            opcode::SLOAD => {
                let key_taint = Self::peek_taint(shadow, 0);
                let stored_taint = interp
                    .stack
                    .peek(0)
                    .ok()
                    .and_then(|slot| self.shadow_storage.get(&(frame.storage_addr, slot)))
                    .cloned()
                    .unwrap_or_default();
                self.pending_taint = key_taint.union(&stored_taint);
            }
            opcode::SSTORE => {
                if let Ok(slot) = interp.stack.peek(0) {
                    let key_taint = Self::peek_taint(shadow, 0);
                    let val_taint = Self::peek_taint(shadow, 1);
                    let combined = key_taint.union(&val_taint);
                    if combined.is_empty() {
                        self.shadow_storage.remove(&(frame.storage_addr, slot));
                    } else {
                        self.shadow_storage.insert((frame.storage_addr, slot), combined);
                    }
                }
            }
            opcode::KECCAK256 => {
                if let (Ok(off_u), Ok(len_u)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                    if let (Ok(off), Ok(len)) = (usize::try_from(off_u), usize::try_from(len_u)) {
                        let start_w = off / 32;
                        let end_w = (off + len.min(1024)).div_ceil(32);
                        let mut acc = TaintSet::default();
                        for w in start_w..end_w {
                            if let Some(t) = shadow.memory.get(&w) {
                                acc = acc.union(t);
                            }
                        }
                        self.pending_taint = acc;
                    }
                }
            }
            opcode::DUP1..=opcode::DUP16 => {
                let idx = (op - opcode::DUP1) as usize;
                self.pending_taint = Self::peek_taint(shadow, idx);
            }
            opcode::SWAP1..=opcode::SWAP16 => {
                let idx = (op - opcode::SWAP1 + 1) as usize;
                let len = shadow.stack.len();
                if idx < len {
                    shadow.stack.swap(len - 1, len - 1 - idx);
                }
            }
            opcode::ISZERO | opcode::NOT => {
                let t = Self::peek_taint(shadow, 0);
                self.pending_taint = t.clone();
                if op == opcode::ISZERO {
                    if let Some(ref mut prev) = shadow.last_cmp {
                        if self.steps.saturating_sub(prev.step_at) <= 2 {
                            prev.inverted = !prev.inverted;
                            prev.step_at = self.steps;
                        } else if let Ok(a) = interp.stack.peek(0) {
                            shadow.last_cmp = Some(TaintedLastCmp {
                                op: CmpOp::IsZero,
                                a,
                                b: U256::ZERO,
                                taint: t,
                                inverted: false,
                                step_at: self.steps,
                            });
                        }
                    } else if let Ok(a) = interp.stack.peek(0) {
                        shadow.last_cmp = Some(TaintedLastCmp {
                            op: CmpOp::IsZero,
                            a,
                            b: U256::ZERO,
                            taint: t,
                            inverted: false,
                            step_at: self.steps,
                        });
                    }
                }
            }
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
                let t0 = Self::peek_taint(shadow, 0);
                let t1 = Self::peek_taint(shadow, 1);
                let combined = t0.union(&t1);
                self.pending_taint = combined.clone();
                if let Some(cmp_op) = CmpOp::from_opcode(op) {
                    if let (Ok(a), Ok(b)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                        shadow.last_cmp = Some(TaintedLastCmp {
                            op: cmp_op,
                            a,
                            b,
                            taint: combined,
                            inverted: false,
                            step_at: self.steps,
                        });
                    }
                }
            }
            opcode::ADDMOD | opcode::MULMOD => {
                let t0 = Self::peek_taint(shadow, 0);
                let t1 = Self::peek_taint(shadow, 1);
                let t2 = Self::peek_taint(shadow, 2);
                self.pending_taint = t0.union(&t1).union(&t2);
            }
            opcode::JUMPI if frame.is_victim_code && frame.matches_selector(self.guidance.hit_selector) => {
                let hint = if self.reached {
                    self.guidance
                        .post_frontier_hints
                        .get(pc)
                        .copied()
                        .unwrap_or(HINT_NONE)
                } else {
                    self.guidance
                        .frontier_hints
                        .get(pc)
                        .copied()
                        .unwrap_or(HINT_NONE)
                };
                if hint != HINT_NONE {
                    if let Ok(cond) = interp.stack.peek(1) {
                        let will_take = !cond.is_zero();
                        let want_taken = hint == HINT_WANT_TAKEN;
                        if will_take != want_taken {
                            let cond_taint = Self::peek_taint(shadow, 1);
                            let (cmp_op, a, b, want_true, taint) = match &shadow.last_cmp {
                                Some(lc) if self.steps.saturating_sub(lc.step_at) <= 8 => {
                                    let wt = if lc.inverted { !want_taken } else { want_taken };
                                    (lc.op, lc.a, lc.b, wt, lc.taint.union(&cond_taint))
                                }
                                _ => (CmpOp::IsZero, cond, U256::ZERO, !want_taken, cond_taint),
                            };
                            let dist = branch_distance(cmp_op, a, b, want_true);
                            self.tainted_branches.push(TaintedBranch {
                                pc: pc as u32,
                                op: cmp_op,
                                a,
                                b,
                                want_true,
                                dist,
                                taint,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn step_end(&mut self, interp: &mut Interpreter, _context: &mut CTX) {
        let Some(op) = self.pending_op.take() else {
            return;
        };
        let Some(shadow) = self.shadows.last_mut() else {
            return;
        };
        let new_len = interp.stack.len();
        let taint = std::mem::take(&mut self.pending_taint);

        match op {
            opcode::SWAP1..=opcode::SWAP16 => {
                // Already swapped in `step`.
                Self::sync_stack_len(shadow, new_len);
            }
            opcode::DUP1..=opcode::DUP16 => {
                if new_len == shadow.stack.len() + 1 {
                    shadow.stack.push(taint);
                } else {
                    Self::sync_stack_len(shadow, new_len);
                }
            }
            opcode::CALLDATALOAD
            | opcode::CALLVALUE
            | opcode::MLOAD
            | opcode::SLOAD
            | opcode::KECCAK256
            | opcode::ISZERO
            | opcode::NOT
            | opcode::ADD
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
            | opcode::SAR
            | opcode::ADDMOD
            | opcode::MULMOD => {
                if new_len > 0 {
                    if shadow.stack.len() >= new_len {
                        shadow.stack.truncate(new_len - 1);
                        shadow.stack.push(taint);
                    } else {
                        Self::sync_stack_len(shadow, new_len);
                        if let Some(top) = shadow.stack.last_mut() {
                            *top = taint;
                        }
                    }
                } else {
                    shadow.stack.clear();
                }
            }
            _ => {
                Self::sync_stack_len(shadow, new_len);
            }
        }
    }
}
