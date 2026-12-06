//! Reusable, zero-alloc hot-loop `FastInspector`.
//!
//! Performance design:
//! - Uses a 1-byte dense `pc_flags[pc]` table indexed directly by `pc`:
//!   `if flags == 0 { return; }` exits in ~2 CPU cycles for >90% of opcodes!
//! - Zero `BTreeSet`, zero `String`, zero per-step heap allocations; every buffer
//!   is pre-allocated and cleared via `.clear()` in `reset()`.
//! - Handles Solidity's `CMP; ISZERO; PUSH dest; JUMPI` idiom by fusing `ISZERO`
//!   polarity inversions onto the preceding binary comparison without losing `(a, b)`.
//! - Records `KECCAK256` preimages ($\le 128$ bytes) for dynamic mapping-slot inversion.
//! - Harvests `LOG` topics and data words into `artifacts` for multi-tx Def-Use flow.

use alloy_primitives::{Address, Log, B256, U256};
use revm::bytecode::opcode;
use revm::context_interface::ContextTr;
use revm::inspector::Inspector;
use revm::interpreter::interpreter_types::{Jumps, LoopControl, MemoryTr};
use revm::interpreter::{
    CallInputs, CallOutcome, CreateInputs, CreateOutcome, Interpreter, InterpreterAction,
    InterpreterResult,
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::sync::Arc;

use crate::inspect::branch::{branch_distance, BranchMiss, CmpOp};
use crate::inspect::frame::{selector_from_bytes, FrameCtx, FrameStack};
use crate::types::OutcomeKind;

/// Bit flags packed into `FastGuidance::pc_flags[pc]` (1 byte per PC).
pub const FLAG_TARGET: u8 = 1 << 0;
pub const FLAG_FRONTIER_JUMPI: u8 = 1 << 1;
pub const FLAG_CMP: u8 = 1 << 2;
pub const FLAG_JUMPDEST: u8 = 1 << 3;
pub const FLAG_SSTORE: u8 = 1 << 4;
pub const FLAG_SLOAD: u8 = 1 << 5;
pub const FLAG_KECCAK: u8 = 1 << 6;
pub const FLAG_CALLSITE: u8 = 1 << 7;

/// Desired direction at a frontier `JUMPI` (`pc`).
pub const HINT_NONE: u8 = 0;
pub const HINT_WANT_TAKEN: u8 = 1;
pub const HINT_WANT_FALLTHROUGH: u8 = 2;

/// Immutable, shared per-target guidance tables loaded into every worker's `FastInspector`.
#[derive(Clone, Debug)]
pub struct FastGuidance {
    pub victim_code_addr: Address,
    pub victim_storage_addr: Address,
    pub hit_selector: u32,
    /// 1-byte per-PC dispatch bitmap (length == victim bytecode length).
    pub pc_flags: Vec<u8>,
    /// Precomputed ICFG harmonic distance per PC (`f32::INFINITY` if unreachable).
    pub pc_dist: Vec<f32>,
    /// Precomputed suffix ICFG distance to `NormalExit = {STOP, RETURN}` (`f32::INFINITY` if revert-only).
    pub pc_post_dist: Vec<f32>,
    /// Context-sensitive ICFG overrides `(internal_ctx_hash, pc) -> f32`.
    pub ctx_dist: FxHashMap<(u16, u32), f32>,
    /// Dense pre-target frontier branch direction hint per PC (`HINT_*`).
    pub frontier_hints: Vec<u8>,
    /// Dense post-target non-reverting exit branch direction hint per PC (`HINT_*`).
    pub post_frontier_hints: Vec<u8>,
    /// Block index per JUMPDEST / block-start PC (for compact bitset coverage).
    pub pc_to_block: Vec<u16>,
    /// Inverse map: basic block index -> starting PC in victim bytecode.
    pub block_to_pc: Vec<u32>,
    pub num_blocks: usize,
    /// Internal Solidity call site PC -> expected return continuation PC.
    pub callsite_continuations: FxHashMap<u32, u32>,
}

impl FastGuidance {
    /// Returns the context-sensitive ICFG distance at `(ctx_hash, pc)`.
    #[inline]
    pub fn distance(&self, ctx_hash: u16, pc: usize) -> f32 {
        if !self.ctx_dist.is_empty() {
            if let Some(&d) = self.ctx_dist.get(&(ctx_hash, pc as u32)) {
                return d;
            }
        }
        self.pc_dist.get(pc).copied().unwrap_or(f32::INFINITY)
    }

    /// Returns the suffix ICFG distance from `pc` to `NormalExit = {STOP, RETURN}`.
    #[inline]
    pub fn post_distance(&self, pc: usize) -> f32 {
        self.pc_post_dist.get(pc).copied().unwrap_or(f32::INFINITY)
    }
}

/// Recorded `KECCAK256` preimage (up to 128 bytes, inline up to 64 bytes).
#[derive(Clone, Debug)]
pub struct KeccakPreimage {
    pub digest: B256,
    pub preimage: SmallVec<[u8; 64]>,
}

#[derive(Clone, Copy, Debug)]
struct LastCmp {
    op: CmpOp,
    a: U256,
    b: U256,
    inverted: bool,
    step_at: u64,
}

/// Reusable hot-loop `revm` Inspector.
pub struct FastInspector {
    guidance: Arc<FastGuidance>,
    step_cap: u64,
    pub steps: u64,
    pub step_capped: bool,
    pub frames: FrameStack,
    /// Compact bitset of visited basic blocks inside the victim frame (L1-cache resident).
    pub visited_blocks: Vec<u64>,
    pub min_icfg_dist: f32,
    pub min_post_dist: f32,
    pub reached: bool,
    pub arrival_pc: Option<u32>,
    pub best_miss: Option<BranchMiss>,
    pub best_post_miss: Option<BranchMiss>,
    pub missed_branches: Vec<BranchMiss>,
    pub cmp_observed: Vec<[U256; 2]>,
    pub sload_observed: Vec<(U256, U256)>,
    pub sstore_observed: Vec<(U256, U256)>,
    pub keccak_preimages: Vec<KeccakPreimage>,
    pub artifacts: SmallVec<[U256; 16]>,
    /// Temporal operands compared against `block.timestamp` / `block.number` (e.g. `unlockTime`).
    pub temporal_targets: SmallVec<[U256; 8]>,
    last_cmp: Option<LastCmp>,
    pending_sload: Option<U256>,
    pending_keccak: Option<SmallVec<[u8; 64]>>,
    last_time_step: u64,
}

impl FastInspector {
    pub fn new(guidance: Arc<FastGuidance>, step_cap: u64) -> Self {
        let words = guidance.num_blocks.div_ceil(64).max(1);
        Self {
            guidance,
            step_cap,
            steps: 0,
            step_capped: false,
            frames: FrameStack::default(),
            visited_blocks: vec![0u64; words],
            min_icfg_dist: f32::INFINITY,
            min_post_dist: f32::INFINITY,
            reached: false,
            arrival_pc: None,
            best_miss: None,
            best_post_miss: None,
            missed_branches: Vec::with_capacity(16),
            cmp_observed: Vec::with_capacity(32),
            sload_observed: Vec::with_capacity(16),
            sstore_observed: Vec::with_capacity(16),
            keccak_preimages: Vec::with_capacity(16),
            artifacts: SmallVec::new(),
            temporal_targets: SmallVec::new(),
            last_cmp: None,
            pending_sload: None,
            pending_keccak: None,
            last_time_step: 0,
        }
    }

    /// Resets all per-run state in O(1) without freeing heap capacities.
    #[inline]
    pub fn reset(&mut self) {
        self.steps = 0;
        self.step_capped = false;
        self.frames.reset();
        self.visited_blocks.fill(0);
        self.min_icfg_dist = f32::INFINITY;
        self.min_post_dist = f32::INFINITY;
        self.reached = false;
        self.arrival_pc = None;
        self.best_miss = None;
        self.best_post_miss = None;
        self.missed_branches.clear();
        self.cmp_observed.clear();
        self.sload_observed.clear();
        self.sstore_observed.clear();
        self.keccak_preimages.clear();
        self.artifacts.clear();
        self.temporal_targets.clear();
        self.last_cmp = None;
        self.pending_sload = None;
        self.pending_keccak = None;
        self.last_time_step = 0;
    }

    /// Two-phase strictly ordered continuous Lyapunov potential:
    /// - Before target hit: `1000.0 + d_pre + delta(b_pre)`
    /// - After target hit (reverted/halted): `d_post + delta(b_post)` in `[1e-3, 999.999]`
    /// - After target hit (non-reverting, pending oracle): `1e-4` (`0.0` reserved for confirmed)
    #[inline]
    pub fn lyapunov_potential(&self, outcome: OutcomeKind) -> f32 {
        if !self.reached {
            if !self.min_icfg_dist.is_finite() {
                return f32::INFINITY;
            }
            let delta_pre = self.best_miss.map_or(0.9999, |m| m.dist);
            return 1000.0 + self.min_icfg_dist + delta_pre;
        }
        if outcome.is_success() {
            return 1e-4;
        }
        let d_post = if self.min_post_dist.is_finite() {
            self.min_post_dist
        } else {
            500.0
        };
        let delta_post = self.best_post_miss.map_or(0.9999, |m| m.dist);
        (d_post + delta_post).clamp(1e-3, 999.999)
    }

    /// Composite continuous fitness (pre-outcome view; prefers `lyapunov_potential(outcome)`).
    #[inline]
    pub fn fitness(&self) -> f32 {
        if self.reached {
            let d_post = if self.min_post_dist.is_finite() {
                self.min_post_dist
            } else {
                0.0
            };
            let delta_post = self.best_post_miss.map_or(0.0, |m| m.dist);
            return (d_post + delta_post).min(999.999);
        }
        if !self.min_icfg_dist.is_finite() {
            return f32::INFINITY;
        }
        let branch_term = self.best_miss.map_or(0.9999, |m| m.dist);
        1000.0 + self.min_icfg_dist + branch_term
    }

    /// Fast 64-bit hash of the visited basic-block bitset for novelty tracking.
    #[inline]
    pub fn coverage_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &w in &self.visited_blocks {
            if w != 0 {
                h ^= w;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }
}

impl<CTX: ContextTr> Inspector<CTX> for FastInspector {
    #[inline]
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
            last_pc: None,
            internal_sp: 0,
            internal_ret: [0; 16],
            internal_ctx_hash: 0,
        });
        self.last_cmp = None;
        None
    }

    #[inline]
    fn call_end(&mut self, _context: &mut CTX, _inputs: &CallInputs, _outcome: &mut CallOutcome) {
        self.frames.pop();
        self.last_cmp = None;
    }

    #[inline]
    fn create(&mut self, _context: &mut CTX, inputs: &mut CreateInputs) -> Option<CreateOutcome> {
        self.frames.push(FrameCtx {
            code_addr: Address::ZERO,
            storage_addr: Address::ZERO,
            caller: inputs.caller(),
            selector: crate::types::FALLBACK_SELECTOR,
            is_victim_code: false,
            ..Default::default()
        });
        self.last_cmp = None;
        None
    }

    #[inline]
    fn create_end(
        &mut self,
        _context: &mut CTX,
        _inputs: &CreateInputs,
        outcome: &mut CreateOutcome,
    ) {
        if let Some(addr) = outcome.address {
            if self.artifacts.len() < 16 {
                self.artifacts.push(U256::from_be_slice(addr.as_slice()));
            }
        }
        self.frames.pop();
        self.last_cmp = None;
    }

    #[inline]
    fn log(&mut self, _context: &mut CTX, log: Log) {
        // Harvest dynamic IDs (e.g. Deposit(id, ...) topics & first data words).
        for topic in log.topics().iter().skip(1) {
            if self.artifacts.len() < 16 {
                let w = U256::from_be_bytes(topic.0);
                if !w.is_zero() && !self.artifacts.contains(&w) {
                    self.artifacts.push(w);
                }
            }
        }
        let data = log.data.data.as_ref();
        let mut off = 0usize;
        while off + 32 <= data.len() && off < 128 && self.artifacts.len() < 16 {
            let w = U256::from_be_slice(&data[off..off + 32]);
            if !w.is_zero() && !self.artifacts.contains(&w) {
                self.artifacts.push(w);
            }
            off += 32;
        }
    }

    #[inline]
    fn step(&mut self, interp: &mut Interpreter, _context: &mut CTX) {
        self.steps += 1;
        if self.steps >= self.step_cap {
            self.step_capped = true;
            let result = InterpreterResult::new_oog(interp.gas.limit(), 0);
            interp
                .bytecode
                .set_action(InterpreterAction::Return(result));
            return;
        }

        let Some(frame) = self.frames.top_mut() else {
            return;
        };
        if !frame.is_victim_code {
            return;
        }

        let pc = interp.bytecode.pc();
        frame.last_pc = Some(pc as u32);
        let flags = self.guidance.pc_flags.get(pc).copied().unwrap_or(0);
        if flags == 0 {
            return;
        }

        // Internal helper return detection on JUMPDEST.
        if (flags & FLAG_JUMPDEST) != 0 {
            frame.maybe_pop_internal(pc as u32);
            if let Some(&blk) = self.guidance.pc_to_block.get(pc) {
                if blk != u16::MAX {
                    let idx = blk as usize;
                    let word = idx >> 6;
                    if word < self.visited_blocks.len() {
                        self.visited_blocks[word] |= 1u64 << (idx & 63);
                    }
                }
            }
            if frame.matches_selector(self.guidance.hit_selector) {
                if !self.reached {
                    let d = self.guidance.distance(frame.internal_ctx_hash, pc);
                    if d < self.min_icfg_dist {
                        self.min_icfg_dist = d;
                    }
                } else {
                    let pd = self.guidance.post_distance(pc);
                    if pd < self.min_post_dist {
                        self.min_post_dist = pd;
                    }
                }
            }
        }

        if (flags & FLAG_CALLSITE) != 0 {
            if let Some(&cont) = self.guidance.callsite_continuations.get(&(pc as u32)) {
                frame.push_internal(cont);
            }
        }

        if (flags & FLAG_TARGET) != 0 && frame.matches_selector(self.guidance.hit_selector) {
            self.reached = true;
            self.min_icfg_dist = 0.0;
            let pd = self.guidance.post_distance(pc);
            if pd < self.min_post_dist {
                self.min_post_dist = pd;
            }
            if self.arrival_pc.is_none() {
                self.arrival_pc = Some(pc as u32);
            }
        }

        if (flags & FLAG_CMP) != 0 {
            let op = interp.bytecode.opcode();
            if op == opcode::ISZERO {
                // Fuse ISZERO onto an immediately preceding comparison (within 2 steps).
                if let Some(ref mut prev) = self.last_cmp {
                    if self.steps.saturating_sub(prev.step_at) <= 2 {
                        prev.inverted = !prev.inverted;
                        prev.step_at = self.steps;
                    } else if let Ok(a) = interp.stack.peek(0) {
                        self.last_cmp = Some(LastCmp {
                            op: CmpOp::IsZero,
                            a,
                            b: U256::ZERO,
                            inverted: false,
                            step_at: self.steps,
                        });
                    }
                } else if let Ok(a) = interp.stack.peek(0) {
                    self.last_cmp = Some(LastCmp {
                        op: CmpOp::IsZero,
                        a,
                        b: U256::ZERO,
                        inverted: false,
                        step_at: self.steps,
                    });
                }
            } else if let Some(cmp_op) = CmpOp::from_opcode(op) {
                if let (Ok(a), Ok(b)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                    if self.cmp_observed.len() < 64 {
                        self.cmp_observed.push([a, b]);
                    }
                    // If `TIMESTAMP`/`NUMBER` executed recently (within 6 steps), record temporal bounds!
                    if self.last_time_step > 0
                        && self.steps.saturating_sub(self.last_time_step) <= 6
                        && self.temporal_targets.len() < 8
                    {
                        for cand in [a, b] {
                            if !cand.is_zero() && !self.temporal_targets.contains(&cand) {
                                self.temporal_targets.push(cand);
                            }
                        }
                    }
                    self.last_cmp = Some(LastCmp {
                        op: cmp_op,
                        a,
                        b,
                        inverted: false,
                        step_at: self.steps,
                    });
                }
            } else if op == opcode::TIMESTAMP || op == opcode::NUMBER {
                self.last_time_step = self.steps;
            }
        }

        if (flags & FLAG_FRONTIER_JUMPI) != 0
            && frame.matches_selector(self.guidance.hit_selector)
        {
            let is_post = self.reached;
            let hint = if is_post {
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
                        let (op, a, b, want_true) = match self.last_cmp {
                            Some(lc) if self.steps.saturating_sub(lc.step_at) <= 8 => {
                                let wt = if lc.inverted { !want_taken } else { want_taken };
                                (lc.op, lc.a, lc.b, wt)
                            }
                            _ => (CmpOp::IsZero, cond, U256::ZERO, !want_taken),
                        };
                        let dist = branch_distance(op, a, b, want_true);
                        let miss = BranchMiss {
                            pc: pc as u32,
                            op,
                            a,
                            b,
                            want_true,
                            dist,
                        };
                        if is_post {
                            if self.best_post_miss.is_none_or(|b| dist < b.dist) {
                                self.best_post_miss = Some(miss);
                            }
                        } else if self.best_miss.is_none_or(|b| dist < b.dist) {
                            self.best_miss = Some(miss);
                        }
                        if self.missed_branches.len() < 32 {
                            self.missed_branches.push(miss);
                        }
                    }
                }
            }
        }

        if (flags & FLAG_SLOAD) != 0 {
            self.pending_sload = interp.stack.peek(0).ok();
        }

        if (flags & FLAG_SSTORE) != 0 {
            if let (Ok(k), Ok(v)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                if self.sstore_observed.len() < 64 {
                    self.sstore_observed.push((k, v));
                }
            }
        }

        if (flags & FLAG_KECCAK) != 0 {
            if let (Ok(off_u), Ok(len_u)) = (interp.stack.peek(0), interp.stack.peek(1)) {
                if let (Ok(off), Ok(len)) = (usize::try_from(off_u), usize::try_from(len_u)) {
                    if len > 0 && len <= 128 && off.saturating_add(len) <= interp.memory.size() {
                        let slice = interp.memory.slice_len(off, len);
                        let mut buf = SmallVec::<[u8; 64]>::with_capacity(len);
                        buf.extend_from_slice(&slice);
                        self.pending_keccak = Some(buf);
                    }
                }
            }
        }
    }

    #[inline]
    fn step_end(&mut self, interp: &mut Interpreter, _context: &mut CTX) {
        if let Some(slot) = self.pending_sload.take() {
            if let Ok(val) = interp.stack.peek(0) {
                if self.sload_observed.len() < 64 {
                    self.sload_observed.push((slot, val));
                }
            }
        }
        if let Some(preimage) = self.pending_keccak.take() {
            if let Ok(digest_u) = interp.stack.peek(0) {
                if self.keccak_preimages.len() < 64 {
                    self.keccak_preimages.push(KeccakPreimage {
                        digest: B256::from(digest_u.to_be_bytes::<32>()),
                        preimage,
                    });
                }
            }
        }
    }
}
