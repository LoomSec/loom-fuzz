//! Exact `QF_ABV` Path-Negation Solver over byte-addressed calldata arrays.
//!
//! Translates a `SymArena` DAG + path branch prefix `b[0..k]` + negated frontier `!b[k]`
//! (plus optional non-degeneracy postconditions) into SMT-LIB2 over:
//! - `cd_<step>: (Array (_ BitVec 256) (_ BitVec 8))`
//! - `callvalue_<step>: (_ BitVec 256)`
//! - `cb_ret_s<step>_k<call_site>_w<word_idx>: (_ BitVec 256)`
//! - `timestamp_<step>` / `blocknum_<step>` (when symbolic `warp`/`roll` holes exist)
//!
//! Symbolic mapping reads `SLOAD(keccak(key_sym || base_slot))` are grounded directly
//! against real on-chain `BaseState`/`ForkDb` entries as exact `ite(...)` chains,
//! eliminating unconstrained storage fabrication.

use alloy_primitives::{keccak256, Address, U256};
use loom_fuzz_bridge::graph_export::format_canonical_guard_id;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Duration;

use crate::concolic::inspector::PathBranch;
use crate::concolic::sym::{SymArena, SymBinOp, SymExpr, SymId, SymTernOp, SymUnOp};
use crate::smt::{RawSmtResult, SmtFormulaBuilder, SmtSolver, UnsatCore, UnsatGuard};
use crate::types::{ContractUnrollView, FALLBACK_SELECTOR};
use crate::vm::db::BaseState;

/// Extra symbolic constraint appended to a path query (e.g. non-degeneracy postcondition).
#[derive(Clone, Debug)]
pub enum ExtraConstraint {
    /// Assert `sym != 0`.
    NonZero(SymId),
    /// Assert `(sym & 0xff..ff_160) > min_addr` (e.g. target address > `0x0a`).
    AddressGt { expr: SymId, min_addr: u64 },
    /// Assert `lhs != rhs`.
    Distinct(SymId, SymId),
    /// Assert `lhs > rhs` (unsigned).
    Ugt(SymId, SymId),
}

/// Concrete model extracted directly from Z3/Yices for a concolic path flip.
#[derive(Clone, Debug, Default)]
pub struct ConcolicModel {
    /// Byte patches `step -> (byte_offset -> byte_value)`.
    pub calldata_patches: BTreeMap<u32, BTreeMap<usize, u8>>,
    /// Solved transaction ETH value `step -> U256`.
    pub call_values: BTreeMap<u32, U256>,
    /// Solved callback return words `(step, call_site, word_idx) -> U256`.
    pub callback_words: BTreeMap<(u32, u32, u32), U256>,
    /// Solved absolute block timestamps `step -> u64` (for symbolic `warp(?dt)`).
    pub timestamps: BTreeMap<u32, u64>,
    /// Solved absolute block numbers `step -> u64` (for symbolic `roll(?db)`).
    pub block_numbers: BTreeMap<u32, u64>,
}

/// Outcome of one path-negation / postcondition SMT query.
#[derive(Clone, Debug)]
pub enum PathSolveOutcome {
    Sat(ConcolicModel),
    Unsat(UnsatCore),
    Unknown(String),
}

/// Shared on-chain grounding context for symbolic mapping `SLOAD`s and fixed calldata anchoring.
pub struct GroundingContext<'a> {
    pub base: &'a BaseState,
    pub contracts: &'a [ContractUnrollView<'a>],
    /// Candidate mapping keys per contract address (collected from ForkDb logs, low slots, prestate, roles).
    pub candidate_keys_by_addr: BTreeMap<Address, Vec<U256>>,
    /// Concrete step calldata bytes & mutable masks (used if dynamic `CalldataByteAt` is emitted).
    pub step_concrete_calldata: BTreeMap<u32, (Vec<u8>, Vec<bool>)>,
    /// Minimum valid timestamp per step (for symbolic `warp(?dt)`).
    pub step_min_timestamps: BTreeMap<u32, u64>,
    /// Minimum valid block number per step (for symbolic `roll(?db)`).
    pub step_min_block_numbers: BTreeMap<u32, u64>,
    /// Optional per-query timeout override.
    pub timeout_override: Option<Duration>,
}

/// Solves `(prefix_branches[0..flip_idx]) /\ !prefix_branches[flip_idx]` (when `negate_last == true`)
/// OR `(all branches in slice) /\ extra_constraints` (when `negate_last == false`).
#[allow(clippy::too_many_arguments)]
pub fn solve_path_query(
    skeleton_id: &str,
    arena: &SymArena,
    branches: &[PathBranch],
    negate_last: bool,
    extra: &[ExtraConstraint],
    ctx: &GroundingContext<'_>,
    solver: &mut SmtSolver,
) -> PathSolveOutcome {
    let mut enc = PathSmtEncoder::new(arena, ctx);

    let mut branch_assertions: Vec<(String, String, &PathBranch)> =
        Vec::with_capacity(branches.len());
    for (idx, br) in branches.iter().enumerate() {
        let is_last = idx + 1 == branches.len();
        let want_taken = if is_last && negate_last {
            !br.taken
        } else {
            br.taken
        };
        let cond_smt = enc.encode_cond_bool(br.cond, want_taken);
        let label = format!("b_{idx}");
        branch_assertions.push((label, cond_smt, br));
    }

    let mut extra_assertions: Vec<(String, String)> = Vec::with_capacity(extra.len());
    for (idx, ex) in extra.iter().enumerate() {
        let smt_bool = match *ex {
            ExtraConstraint::NonZero(id) => enc.encode_cond_bool(id, true),
            ExtraConstraint::AddressGt { expr, min_addr } => {
                let v = enc.encode_bv256(expr);
                let mask =
                    SmtFormulaBuilder::hex256((U256::from(1u64) << 160usize) - U256::from(1u64));
                let min_hex = SmtFormulaBuilder::hex256(U256::from(min_addr));
                format!("(bvugt (bvand {v} {mask}) {min_hex})")
            }
            ExtraConstraint::Distinct(a, b) => {
                let va = enc.encode_bv256(a);
                let vb = enc.encode_bv256(b);
                format!("(distinct {va} {vb})")
            }
            ExtraConstraint::Ugt(a, b) => {
                let va = enc.encode_bv256(a);
                let vb = enc.encode_bv256(b);
                format!("(bvugt {va} {vb})")
            }
        };
        extra_assertions.push((format!("ex_{idx}"), smt_bool));
    }

    let (query, value_syms) = enc.render_smt2(&branch_assertions, &extra_assertions);

    match solver.solve_raw(&query, &value_syms, ctx.timeout_override) {
        RawSmtResult::Sat(vals) => PathSolveOutcome::Sat(enc.extract_model(&vals)),
        RawSmtResult::Unsat(labels) => {
            let core = build_concolic_unsat_core(
                skeleton_id,
                &labels,
                &branch_assertions,
                ctx.contracts,
            );
            PathSolveOutcome::Unsat(core)
        }
        RawSmtResult::Unknown(msg) => PathSolveOutcome::Unknown(msg),
    }
}

struct PathSmtEncoder<'a> {
    arena: &'a SymArena,
    ctx: &'a GroundingContext<'a>,
    memo256: FxHashMap<SymId, String>,
    node_defs: Vec<(String, String)>,
    cd_arrays: BTreeSet<u32>,
    cd_dynamic_steps: BTreeSet<u32>,
    /// `(step, offset) -> smt_sym_name` (`(_ BitVec 8)`)
    cd_byte_syms: BTreeMap<(u32, usize), String>,
    /// `step -> smt_sym_name` (`(_ BitVec 256)`)
    callvalue_syms: BTreeMap<u32, String>,
    calldatasize_syms: BTreeMap<u32, String>,
    timestamp_syms: BTreeMap<u32, String>,
    blocknum_syms: BTreeMap<u32, String>,
    /// `(step, call_site, word_idx) -> smt_sym_name` (`(_ BitVec 256)`)
    callback_syms: BTreeMap<(u32, u32, u32), String>,
    aux_bv_vars: BTreeSet<String>,
    uses_exp_uf: bool,
    uses_keccak_map_uf: bool,
    keccak_map_groundings: BTreeSet<(U256, U256, U256)>,
    keccak_opaque_syms: FxHashMap<SymId, String>,
    /// Cached grounded mapping entries `(contract, base_slot) -> Vec<(key, val)>` (non-zero only).
    grounded_mapping_cache: BTreeMap<(Address, U256), Vec<(U256, U256)>>,
}

impl<'a> PathSmtEncoder<'a> {
    fn new(arena: &'a SymArena, ctx: &'a GroundingContext<'a>) -> Self {
        Self {
            arena,
            ctx,
            memo256: FxHashMap::default(),
            node_defs: Vec::new(),
            cd_arrays: BTreeSet::new(),
            cd_dynamic_steps: BTreeSet::new(),
            cd_byte_syms: BTreeMap::new(),
            callvalue_syms: BTreeMap::new(),
            calldatasize_syms: BTreeMap::new(),
            timestamp_syms: BTreeMap::new(),
            blocknum_syms: BTreeMap::new(),
            callback_syms: BTreeMap::new(),
            aux_bv_vars: BTreeSet::new(),
            uses_exp_uf: false,
            uses_keccak_map_uf: false,
            keccak_map_groundings: BTreeSet::new(),
            keccak_opaque_syms: FxHashMap::default(),
            grounded_mapping_cache: BTreeMap::new(),
        }
    }

    fn hex8(b: u8) -> String {
        format!("#x{b:02x}")
    }

    fn ensure_cd_byte(&mut self, step: u32, offset: usize) -> String {
        self.cd_arrays.insert(step);
        self.cd_byte_syms
            .entry((step, offset))
            .or_insert_with(|| format!("cd_s{step}_b{offset}"))
            .clone()
    }

    /// Encodes a condition `SymId` directly as an SMT-LIB2 `Bool` expression matching `want_taken`.
    fn encode_cond_bool(&mut self, cond: SymId, want_taken: bool) -> String {
        match self.arena.get(cond) {
            SymExpr::Const(v) => {
                let actual = !v.is_zero();
                if actual == want_taken {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
            }
            SymExpr::Unary(SymUnOp::IsZero, inner) => {
                // `IsZero(x) != 0` iff `x == 0`; `IsZero(x) == 0` iff `x != 0`.
                self.encode_cond_bool(*inner, !want_taken)
            }
            SymExpr::Binary(SymBinOp::Eq, a, b) => {
                // Exact mathematical simplification for Solidity SafeMath / 0.8 checked-mul:
                //   ((x * C) / x == C)  <=>  (x != 0 && x <= U256::MAX / C)   (for C != 0)
                //   ((x * C) / C == x)  <=>  (x <= U256::MAX / C)             (for C != 0)
                // 100% bit-for-bit equivalent, avoiding O(256^2) bit-blasting of bvudiv(bvmul(..)).
                if let Some(simplified) = self.try_encode_checked_mul_eq(*a, *b, want_taken) {
                    return simplified;
                }
                if let Some(simplified) = self.try_encode_checked_mul_eq(*b, *a, want_taken) {
                    return simplified;
                }
                let va = self.encode_bv256(*a);
                let vb = self.encode_bv256(*b);
                let cmp = format!("(= {va} {vb})");
                if want_taken {
                    cmp
                } else {
                    format!("(not {cmp})")
                }
            }
            SymExpr::Binary(op, a, b)
                if matches!(
                    op,
                    SymBinOp::Lt | SymBinOp::Gt | SymBinOp::SLt | SymBinOp::SGt
                ) =>
            {
                let va = self.encode_bv256(*a);
                let vb = self.encode_bv256(*b);
                let cmp = match op {
                    SymBinOp::Lt => format!("(bvult {va} {vb})"),
                    SymBinOp::Gt => format!("(bvugt {va} {vb})"),
                    SymBinOp::SLt => format!("(bvslt {va} {vb})"),
                    SymBinOp::SGt => format!("(bvsgt {va} {vb})"),
                    _ => unreachable!(),
                };
                if want_taken {
                    cmp
                } else {
                    format!("(not {cmp})")
                }
            }
            _ => {
                let v = self.encode_bv256(cond);
                if want_taken {
                    format!("(distinct {v} {})", SmtFormulaBuilder::zero256())
                } else {
                    format!("(= {v} {})", SmtFormulaBuilder::zero256())
                }
            }
        }
    }

    /// Exact iff reduction for Solidity checked-multiplication guards:
    /// - `Div(Mul(x, C), x) == C`  <=>  `x != 0 && x <= U256::MAX / C`
    /// - `Div(Mul(x, C), C) == x`  <=>  `x <= U256::MAX / C`
    fn try_encode_checked_mul_eq(
        &mut self,
        div_side: SymId,
        other_side: SymId,
        want_taken: bool,
    ) -> Option<String> {
        let SymExpr::Binary(SymBinOp::Div, num, den) = self.arena.get(div_side).clone() else {
            return None;
        };
        let SymExpr::Binary(SymBinOp::Mul, m1, m2) = self.arena.get(num).clone() else {
            return None;
        };

        // Pattern 1: Div(Mul(x, C), x) == C (or Mul(C, x))
        if let Some(c) = self.arena.as_const(other_side) {
            if !c.is_zero() {
                let x_opt = if m1 == den && self.arena.as_const(m2) == Some(c) {
                    Some(m1)
                } else if m2 == den && self.arena.as_const(m1) == Some(c) {
                    Some(m2)
                } else {
                    None
                };
                if let Some(x) = x_opt {
                    let max_x = U256::MAX / c;
                    let vx = self.encode_bv256(x);
                    let z = SmtFormulaBuilder::zero256();
                    let mh = SmtFormulaBuilder::hex256(max_x);
                    let ok = format!("(and (distinct {vx} {z}) (bvule {vx} {mh}))");
                    return Some(if want_taken { ok } else { format!("(not {ok})") });
                }
            }
        }

        // Pattern 2: Div(Mul(x, C), C) == x (or Mul(C, x))
        if let Some(c) = self.arena.as_const(den) {
            if !c.is_zero() {
                let matches = (m1 == other_side && self.arena.as_const(m2) == Some(c))
                    || (m2 == other_side && self.arena.as_const(m1) == Some(c));
                if matches {
                    let max_x = U256::MAX / c;
                    let vx = self.encode_bv256(other_side);
                    let mh = SmtFormulaBuilder::hex256(max_x);
                    let ok = format!("(bvule {vx} {mh})");
                    return Some(if want_taken { ok } else { format!("(not {ok})") });
                }
            }
        }

        None
    }

    /// Encodes a byte-level `SymId` directly as an 8-bit `(_ BitVec 8)` expression.
    fn encode_bv8(&mut self, id: SymId) -> String {
        match self.arena.get(id).clone() {
            SymExpr::Const(v) => Self::hex8(v.byte(0)),
            SymExpr::CalldataByte { step, offset } => self.ensure_cd_byte(step, offset),
            SymExpr::CalldataByteAt { step, offset } => {
                self.cd_arrays.insert(step);
                self.cd_dynamic_steps.insert(step);
                let off = self.encode_bv256(offset);
                format!("(select cd_{step} {off})")
            }
            SymExpr::ExtractByte { word, byte_idx } => {
                let w = self.encode_bv256(word);
                let hi = 255usize - (byte_idx as usize) * 8;
                let lo = hi - 7;
                format!("((_ extract {hi} {lo}) {w})")
            }
            _ => {
                let w = self.encode_bv256(id);
                format!("((_ extract 7 0) {w})")
            }
        }
    }

    /// Encodes any `SymId` as a 256-bit `(_ BitVec 256)` expression (memoized as `n_<id>` to avoid DAG blowup).
    fn encode_bv256(&mut self, id: SymId) -> String {
        if let Some(cached) = self.memo256.get(&id) {
            return cached.clone();
        }
        let expr_str = match self.arena.get(id).clone() {
            SymExpr::Const(v) => return SmtFormulaBuilder::hex256(v),
            SymExpr::CalldataByte { step, offset } => {
                let b = self.ensure_cd_byte(step, offset);
                format!("((_ zero_extend 248) {b})")
            }
            SymExpr::CalldataByteAt { step, offset } => {
                self.cd_arrays.insert(step);
                self.cd_dynamic_steps.insert(step);
                let off = self.encode_bv256(offset);
                format!("((_ zero_extend 248) (select cd_{step} {off}))")
            }
            SymExpr::CalldataSize { step } => {
                let sym = self
                    .calldatasize_syms
                    .entry(step)
                    .or_insert_with(|| format!("calldatasize_{step}"))
                    .clone();
                self.memo256.insert(id, sym.clone());
                return sym;
            }
            SymExpr::CallValue { step } => {
                let sym = self
                    .callvalue_syms
                    .entry(step)
                    .or_insert_with(|| format!("callvalue_{step}"))
                    .clone();
                self.memo256.insert(id, sym.clone());
                return sym;
            }
            SymExpr::Timestamp { step } => {
                let sym = self
                    .timestamp_syms
                    .entry(step)
                    .or_insert_with(|| format!("timestamp_{step}"))
                    .clone();
                self.memo256.insert(id, sym.clone());
                return sym;
            }
            SymExpr::BlockNumber { step } => {
                let sym = self
                    .blocknum_syms
                    .entry(step)
                    .or_insert_with(|| format!("blocknum_{step}"))
                    .clone();
                self.memo256.insert(id, sym.clone());
                return sym;
            }
            SymExpr::CallbackRetWord {
                step,
                call_site,
                word_idx,
            } => {
                let sym = self
                    .callback_syms
                    .entry((step, call_site, word_idx))
                    .or_insert_with(|| format!("cb_ret_s{step}_k{call_site}_w{word_idx}"))
                    .clone();
                self.memo256.insert(id, sym.clone());
                return sym;
            }
            SymExpr::ExtractByte { word, byte_idx } => {
                let b = self.encode_bv8(SymId(id.0));
                let _ = (word, byte_idx);
                format!("((_ zero_extend 248) {b})")
            }
            SymExpr::Concat32(bytes) => self.encode_concat32(&bytes),
            SymExpr::SymbolicSload {
                contract,
                slot,
                concrete_val,
                mapping_preimage,
            } => self.encode_symbolic_sload(contract, slot, concrete_val, mapping_preimage),
            SymExpr::Keccak {
                mapping_pair: Some((key_sym, base_slot)),
                ..
            } => {
                self.uses_keccak_map_uf = true;
                let k_bv = self.encode_bv256(key_sym);
                let b_hex = SmtFormulaBuilder::hex256(base_slot);
                // Ground known candidate keys for this base_slot so `keccak_map` matches real digests.
                for keys in self.ctx.candidate_keys_by_addr.values() {
                    for &cand_k in keys.iter().take(16) {
                        let dig = keccak_mapping_slot(cand_k, base_slot);
                        self.keccak_map_groundings.insert((cand_k, base_slot, dig));
                    }
                }
                format!("(keccak_map {k_bv} {b_hex})")
            }
            SymExpr::Keccak { .. } => {
                let sym = self
                    .keccak_opaque_syms
                    .entry(id)
                    .or_insert_with(|| {
                        let s = format!("keccak_u_{}", id.0);
                        self.aux_bv_vars.insert(s.clone());
                        s
                    })
                    .clone();
                self.memo256.insert(id, sym.clone());
                return sym;
            }
            SymExpr::Unary(op, x) => {
                let vx = self.encode_bv256(x);
                match op {
                    SymUnOp::IsZero => format!(
                        "(ite (= {vx} {}) {} {})",
                        SmtFormulaBuilder::zero256(),
                        SmtFormulaBuilder::one256(),
                        SmtFormulaBuilder::zero256()
                    ),
                    SymUnOp::Not => format!("(bvnot {vx})"),
                }
            }
            SymExpr::Binary(op, a, b) => self.encode_binop(op, a, b),
            SymExpr::Ternary(op, a, b, n) => {
                let va = self.encode_bv256(a);
                let vb = self.encode_bv256(b);
                let vn = self.encode_bv256(n);
                let z = SmtFormulaBuilder::zero256();
                match op {
                    SymTernOp::AddMod => format!(
                        "(ite (= {vn} {z}) {z} ((_ extract 255 0) (bvurem (bvadd ((_ zero_extend 1) {va}) ((_ zero_extend 1) {vb})) ((_ zero_extend 1) {vn}))))"
                    ),
                    SymTernOp::MulMod => format!(
                        "(ite (= {vn} {z}) {z} ((_ extract 255 0) (bvurem (bvmul ((_ zero_extend 256) {va}) ((_ zero_extend 256) {vb})) ((_ zero_extend 256) {vn}))))"
                    ),
                }
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let cb = self.encode_cond_bool(cond, true);
                let vt = self.encode_bv256(then_val);
                let ve = self.encode_bv256(else_val);
                format!("(ite {cb} {vt} {ve})")
            }
        };

        let name = format!("n_{}", id.0);
        self.node_defs.push((name.clone(), expr_str));
        self.memo256.insert(id, name.clone());
        name
    }

    /// Encodes `Concat32` by coalescing contiguous concrete byte runs and emitting standard binary `(concat ...)`.
    fn encode_concat32(&mut self, bytes: &[SymId; 32]) -> String {
        let mut chunks: Vec<String> = Vec::with_capacity(32);
        let mut i = 0usize;
        while i < 32 {
            if self.arena.as_const(bytes[i]).is_some() {
                let mut hex = String::from("#x");
                while i < 32 {
                    if let Some(v) = self.arena.as_const(bytes[i]) {
                        let _ = write!(&mut hex, "{:02x}", v.byte(0));
                        i += 1;
                    } else {
                        break;
                    }
                }
                chunks.push(hex);
            } else {
                chunks.push(self.encode_bv8(bytes[i]));
                i += 1;
            }
        }
        debug_assert!(!chunks.is_empty());
        let mut iter = chunks.into_iter().rev();
        let mut acc = iter.next().unwrap();
        for chunk in iter {
            acc = format!("(concat {chunk} {acc})");
        }
        acc
    }

    fn encode_binop(&mut self, op: SymBinOp, a: SymId, b: SymId) -> String {
        let va = self.encode_bv256(a);
        let vb = self.encode_bv256(b);
        let z = SmtFormulaBuilder::zero256();
        let one = SmtFormulaBuilder::one256();
        let all_ones = "#xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        let min_i256 = "#x8000000000000000000000000000000000000000000000000000000000000000";
        let bv256_const = "#x0000000000000000000000000000000000000000000000000000000000000100";

        match op {
            SymBinOp::Add => format!("(bvadd {va} {vb})"),
            SymBinOp::Sub => format!("(bvsub {va} {vb})"),
            SymBinOp::Mul => format!("(bvmul {va} {vb})"),
            SymBinOp::Div => format!("(ite (= {vb} {z}) {z} (bvudiv {va} {vb}))"),
            SymBinOp::SDiv => format!(
                "(ite (= {vb} {z}) {z} (ite (and (= {va} {min_i256}) (= {vb} {all_ones})) {min_i256} (bvsdiv {va} {vb})))"
            ),
            SymBinOp::Mod => format!("(ite (= {vb} {z}) {z} (bvurem {va} {vb}))"),
            SymBinOp::SMod => format!(
                "(ite (= {vb} {z}) {z} (ite (and (= {va} {min_i256}) (= {vb} {all_ones})) {z} (bvsrem {va} {vb})))"
            ),
            SymBinOp::Exp => {
                if let Some(exp_c) = self.arena.as_const(b) {
                    if exp_c <= U256::from(8u64) {
                        let k = exp_c.byte(0);
                        if k == 0 {
                            return one.to_string();
                        }
                        let mut acc = va.clone();
                        for _ in 1..k {
                            acc = format!("(bvmul {acc} {va})");
                        }
                        return acc;
                    }
                }
                if self.arena.as_const(a) == Some(U256::from(2u64)) {
                    return format!("(ite (bvuge {vb} {bv256_const}) {z} (bvshl {one} {vb}))");
                }
                self.uses_exp_uf = true;
                format!("(evm_exp {va} {vb})")
            }
            SymBinOp::SignExtend => {
                if let Some(pos) = self.arena.as_const(a) {
                    if pos >= U256::from(31u64) {
                        return vb;
                    }
                    let hi = (pos.byte(0) as usize) * 8 + 7;
                    let ext = 255 - hi;
                    return format!("((_ sign_extend {ext}) ((_ extract {hi} 0) {vb}))");
                }
                let mut acc = vb.clone();
                for k in (0..31usize).rev() {
                    let hi = k * 8 + 7;
                    let ext = 255 - hi;
                    let kh = SmtFormulaBuilder::hex256(U256::from(k as u64));
                    acc = format!(
                        "(ite (= {va} {kh}) ((_ sign_extend {ext}) ((_ extract {hi} 0) {vb})) {acc})"
                    );
                }
                acc
            }
            SymBinOp::Lt => format!("(ite (bvult {va} {vb}) {one} {z})"),
            SymBinOp::Gt => format!("(ite (bvugt {va} {vb}) {one} {z})"),
            SymBinOp::SLt => format!("(ite (bvslt {va} {vb}) {one} {z})"),
            SymBinOp::SGt => format!("(ite (bvsgt {va} {vb}) {one} {z})"),
            SymBinOp::Eq => format!("(ite (= {va} {vb}) {one} {z})"),
            SymBinOp::And => format!("(bvand {va} {vb})"),
            SymBinOp::Or => format!("(bvor {va} {vb})"),
            SymBinOp::Xor => format!("(bvxor {va} {vb})"),
            SymBinOp::Byte => {
                if let Some(idx_u) = self.arena.as_const(a) {
                    if idx_u >= U256::from(32u64) {
                        return z.to_string();
                    }
                    let hi = 255 - (idx_u.byte(0) as usize) * 8;
                    let lo = hi - 7;
                    return format!("((_ zero_extend 248) ((_ extract {hi} {lo}) {vb}))");
                }
                let c32 = SmtFormulaBuilder::hex256(U256::from(32u64));
                let c31 = SmtFormulaBuilder::hex256(U256::from(31u64));
                let c8 = SmtFormulaBuilder::hex256(U256::from(8u64));
                let mask_ff = SmtFormulaBuilder::hex256(U256::from(0xffu64));
                format!(
                    "(ite (bvult {va} {c32}) (bvand (bvlshr {vb} (bvmul (bvsub {c31} {va}) {c8})) {mask_ff}) {z})"
                )
            }
            // EVM operand order: a = shift, b = value!
            SymBinOp::Shl => format!("(ite (bvuge {va} {bv256_const}) {z} (bvshl {vb} {va}))"),
            SymBinOp::Shr => format!("(ite (bvuge {va} {bv256_const}) {z} (bvlshr {vb} {va}))"),
            SymBinOp::Sar => format!(
                "(ite (bvuge {va} {bv256_const}) (ite (bvslt {vb} {z}) {all_ones} {z}) (bvashr {vb} {va}))"
            ),
        }
    }

    /// Grounds a symbolic `SLOAD` against real on-chain `BaseState`/`ForkDb` values via exact `ite` chains.
    fn encode_symbolic_sload(
        &mut self,
        contract: Address,
        slot: SymId,
        concrete_val: U256,
        mapping_preimage: Option<(SymId, U256)>,
    ) -> String {
        let z = SmtFormulaBuilder::zero256().to_string();

        if let Some((key_sym, base_slot)) = mapping_preimage {
            let entries = self.ground_mapping_entries(contract, base_slot);
            if entries.is_empty() {
                return z;
            }
            let key_bv = self.encode_bv256(key_sym);
            let mut acc = z;
            for (k, v) in entries.into_iter().rev() {
                let kh = SmtFormulaBuilder::hex256(k);
                let vh = SmtFormulaBuilder::hex256(v);
                acc = format!("(ite (= {key_bv} {kh}) {vh} {acc})");
            }
            return acc;
        }

        // General non-mapping symbolic slot: ground against known non-zero slots of `contract`.
        let mut known_slots: Vec<(U256, U256)> = Vec::new();
        for (&(addr, s), &v) in &self.ctx.base.storage {
            if addr == contract && !v.is_zero() && known_slots.len() < 32 {
                known_slots.push((s, v));
            }
        }
        for s_i in 0..=16u64 {
            let s = U256::from(s_i);
            if known_slots.iter().any(|(ex, _)| *ex == s) {
                continue;
            }
            let v = self.ctx.base.read_initial_storage(contract, s);
            if !v.is_zero() {
                known_slots.push((s, v));
            }
        }
        if known_slots.is_empty() && !concrete_val.is_zero() {
            if let SymExpr::Keccak {
                concrete_digest, ..
            } = self.arena.get(slot)
            {
                known_slots.push((*concrete_digest, concrete_val));
            }
        }
        if known_slots.is_empty() {
            return z;
        }
        let slot_bv = self.encode_bv256(slot);
        let mut acc = z;
        for (s, v) in known_slots.into_iter().rev() {
            let sh = SmtFormulaBuilder::hex256(s);
            let vh = SmtFormulaBuilder::hex256(v);
            acc = format!("(ite (= {slot_bv} {sh}) {vh} {acc})");
        }
        acc
    }

    fn ground_mapping_entries(&mut self, contract: Address, base_slot: U256) -> Vec<(U256, U256)> {
        if let Some(cached) = self.grounded_mapping_cache.get(&(contract, base_slot)) {
            return cached.clone();
        }

        let mut candidates: Vec<U256> = Vec::new();
        if let Some(list) = self.ctx.candidate_keys_by_addr.get(&contract) {
            candidates.extend(list.iter().copied());
        }
        // Also pool keys discovered across sibling topology contracts (e.g. token holders / pools).
        for list in self.ctx.candidate_keys_by_addr.values() {
            for &k in list {
                if candidates.len() >= 48 {
                    break;
                }
                if !candidates.contains(&k) {
                    candidates.push(k);
                }
            }
        }

        let mut entries: Vec<(U256, U256)> = Vec::new();
        for k in candidates {
            let digest = keccak_mapping_slot(k, base_slot);
            let val = self.ctx.base.read_initial_storage(contract, digest);
            if !val.is_zero() {
                entries.push((k, val));
            }
        }
        self.grounded_mapping_cache
            .insert((contract, base_slot), entries.clone());
        entries
    }

    fn render_smt2(
        &self,
        branch_assertions: &[(String, String, &PathBranch)],
        extra_assertions: &[(String, String)],
    ) -> (String, Vec<String>) {
        let mut out = String::with_capacity(4096);
        out.push_str("(push 1)\n");

        if self.uses_exp_uf {
            out.push_str("(declare-fun evm_exp ((_ BitVec 256) (_ BitVec 256)) (_ BitVec 256))\n");
        }
        if self.uses_keccak_map_uf {
            out.push_str(
                "(declare-fun keccak_map ((_ BitVec 256) (_ BitVec 256)) (_ BitVec 256))\n",
            );
        }

        for &step in &self.cd_arrays {
            let _ = writeln!(
                &mut out,
                "(declare-const cd_{step} (Array (_ BitVec 256) (_ BitVec 8)))"
            );
        }
        for sym in self.cd_byte_syms.values() {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 8))");
        }
        for sym in self.callvalue_syms.values() {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 256))");
        }
        for sym in self.calldatasize_syms.values() {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 256))");
        }
        for sym in self.timestamp_syms.values() {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 256))");
        }
        for sym in self.blocknum_syms.values() {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 256))");
        }
        for sym in self.callback_syms.values() {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 256))");
        }
        for sym in &self.aux_bv_vars {
            let _ = writeln!(&mut out, "(declare-const {sym} (_ BitVec 256))");
        }

        // Bind every touched concrete-offset calldata byte directly to `cd_<step>`.
        for (&(step, off), sym) in &self.cd_byte_syms {
            let off_hex = SmtFormulaBuilder::hex256(U256::from(off as u64));
            let _ = writeln!(&mut out, "(assert (= {sym} (select cd_{step} {off_hex})))");
        }

        // If dynamic `CalldataByteAt` indexes `cd_<step>`, anchor fixed non-mutable bytes
        // (selector, fixed literals, ABI header offsets) so dynamic reads remain faithful to revm.
        for &step in &self.cd_dynamic_steps {
            if let Some((concrete, mask)) = self.ctx.step_concrete_calldata.get(&step) {
                for (i, &byte) in concrete.iter().enumerate() {
                    let is_mut = mask.get(i).copied().unwrap_or(false);
                    if !is_mut {
                        let off_hex = SmtFormulaBuilder::hex256(U256::from(i as u64));
                        let b_hex = Self::hex8(byte);
                        let _ = writeln!(
                            &mut out,
                            "(assert (= (select cd_{step} {off_hex}) {b_hex}))"
                        );
                    }
                }
            }
        }

        // Anchor symbolic timestamp / block number lower bounds so warp/roll deltas are non-negative.
        for (&step, sym) in &self.timestamp_syms {
            if let Some(&min_ts) = self.ctx.step_min_timestamps.get(&step) {
                let min_h = SmtFormulaBuilder::hex256(U256::from(min_ts));
                let max_h = SmtFormulaBuilder::hex256(U256::from(min_ts.saturating_add(1u64 << 40)));
                let _ = writeln!(&mut out, "(assert (bvuge {sym} {min_h}))");
                let _ = writeln!(&mut out, "(assert (bvule {sym} {max_h}))");
            }
        }
        for (&step, sym) in &self.blocknum_syms {
            if let Some(&min_blk) = self.ctx.step_min_block_numbers.get(&step) {
                let min_h = SmtFormulaBuilder::hex256(U256::from(min_blk));
                let max_h =
                    SmtFormulaBuilder::hex256(U256::from(min_blk.saturating_add(1u64 << 32)));
                let _ = writeln!(&mut out, "(assert (bvuge {sym} {min_h}))");
                let _ = writeln!(&mut out, "(assert (bvule {sym} {max_h}))");
            }
        }

        for &(k, base, dig) in &self.keccak_map_groundings {
            let _ = writeln!(
                &mut out,
                "(assert (= (keccak_map {} {}) {}))",
                SmtFormulaBuilder::hex256(k),
                SmtFormulaBuilder::hex256(base),
                SmtFormulaBuilder::hex256(dig)
            );
        }

        // Memoized DAG definitions in topological order (each `n_<id>` defined once).
        for (name, def_expr) in &self.node_defs {
            let _ = writeln!(&mut out, "(define-fun {name} () (_ BitVec 256) {def_expr})");
        }

        for (label, smt_bool, _) in branch_assertions {
            let _ = writeln!(&mut out, "(assert (! {smt_bool} :named {label}))");
        }
        for (label, smt_bool) in extra_assertions {
            let _ = writeln!(&mut out, "(assert (! {smt_bool} :named {label}))");
        }
        out.push_str("(check-sat)\n");

        // Collect all input symbols to extract via `(get-value (...))`.
        let mut value_syms: Vec<String> = Vec::with_capacity(
            self.cd_byte_syms.len()
                + self.callvalue_syms.len()
                + self.callback_syms.len()
                + self.timestamp_syms.len()
                + self.blocknum_syms.len(),
        );
        for sym in self.cd_byte_syms.values() {
            value_syms.push(sym.clone());
        }
        // If dynamic selects occurred on `step`, also extract all mutable bytes of that step!
        let mut extra_dyn_syms: Vec<(u32, usize, String)> = Vec::new();
        for &step in &self.cd_dynamic_steps {
            if let Some((concrete, mask)) = self.ctx.step_concrete_calldata.get(&step) {
                for (off, &is_mut) in mask.iter().enumerate() {
                    if is_mut
                        && off < concrete.len()
                        && !self.cd_byte_syms.contains_key(&(step, off))
                    {
                        let s = format!("cd_s{step}_b{off}");
                        extra_dyn_syms.push((step, off, s));
                    }
                }
            }
        }
        if !extra_dyn_syms.is_empty() {
            // Insert extra byte bindings right before `(check-sat)` so dynamic-offset reads materialize too.
            let check_pos = out.rfind("(check-sat)\n").unwrap_or(out.len());
            let mut patch = String::new();
            for (step, off, sym) in &extra_dyn_syms {
                let off_hex = SmtFormulaBuilder::hex256(U256::from(*off as u64));
                let _ = writeln!(&mut patch, "(declare-const {sym} (_ BitVec 8))");
                let _ = writeln!(&mut patch, "(assert (= {sym} (select cd_{step} {off_hex})))");
                value_syms.push(sym.clone());
            }
            out.insert_str(check_pos, &patch);
        }

        for sym in self.callvalue_syms.values() {
            value_syms.push(sym.clone());
        }
        for sym in self.callback_syms.values() {
            value_syms.push(sym.clone());
        }
        for sym in self.timestamp_syms.values() {
            value_syms.push(sym.clone());
        }
        for sym in self.blocknum_syms.values() {
            value_syms.push(sym.clone());
        }

        (out, value_syms)
    }

    fn extract_model(&self, raw: &BTreeMap<String, U256>) -> ConcolicModel {
        let mut model = ConcolicModel::default();

        for (sym, &val) in raw {
            if let Some(rest) = sym.strip_prefix("cd_s") {
                if let Some((step_s, off_s)) = rest.split_once("_b") {
                    if let (Ok(step), Ok(off)) = (step_s.parse::<u32>(), off_s.parse::<usize>()) {
                        model
                            .calldata_patches
                            .entry(step)
                            .or_default()
                            .insert(off, val.byte(0));
                    }
                }
            } else if let Some(step_s) = sym.strip_prefix("callvalue_") {
                if let Ok(step) = step_s.parse::<u32>() {
                    model.call_values.insert(step, val);
                }
            } else if let Some(rest) = sym.strip_prefix("cb_ret_s") {
                if let Some((s_str, rest2)) = rest.split_once("_k") {
                    if let Some((k_str, w_str)) = rest2.split_once("_w") {
                        if let (Ok(s), Ok(k), Ok(w)) = (
                            s_str.parse::<u32>(),
                            k_str.parse::<u32>(),
                            w_str.parse::<u32>(),
                        ) {
                            model.callback_words.insert((s, k, w), val);
                        }
                    }
                }
            } else if let Some(step_s) = sym.strip_prefix("timestamp_") {
                if let Ok(step) = step_s.parse::<u32>() {
                    model
                        .timestamps
                        .insert(step, u64::try_from(val).unwrap_or(u64::MAX / 2));
                }
            } else if let Some(step_s) = sym.strip_prefix("blocknum_") {
                if let Ok(step) = step_s.parse::<u32>() {
                    model
                        .block_numbers
                        .insert(step, u64::try_from(val).unwrap_or(u64::MAX / 2));
                }
            }
        }

        model
    }
}

/// Computes exact Solidity mapping slot `keccak256(abi.encode(key, base_slot))`.
pub fn keccak_mapping_slot(key: U256, base_slot: U256) -> U256 {
    let mut pre = [0u8; 64];
    pre[..32].copy_from_slice(&key.to_be_bytes::<32>());
    pre[32..64].copy_from_slice(&base_slot.to_be_bytes::<32>());
    U256::from_be_bytes(keccak256(pre).0)
}

/// Maps SMT `(get-unsat-core)` labels back to canonical `loom-graph@1` `Guard` node IDs.
fn build_concolic_unsat_core(
    skeleton_id: &str,
    labels: &[String],
    branch_assertions: &[(String, String, &PathBranch)],
    contracts: &[ContractUnrollView<'_>],
) -> UnsatCore {
    let mut guards = Vec::new();
    for lbl in labels {
        if let Some((_, _, br)) = branch_assertions.iter().find(|(l, _, _)| l == lbl) {
            guards.push(map_branch_to_unsat_guard(br, contracts));
        }
    }
    if guards.is_empty() {
        if let Some((_, _, last_br)) = branch_assertions.last() {
            guards.push(map_branch_to_unsat_guard(last_br, contracts));
        }
    }
    UnsatCore {
        skeleton_id: skeleton_id.to_string(),
        guards,
    }
}

/// Maps a concrete `(contract_addr, selector, jumpi_pc)` onto the exact canonical
/// `loom-graph@1` `Guard` node ID when present in `ContractUnrollView::operators`.
pub fn map_pc_to_canonical_guard(
    step_idx: u32,
    contract_addr: Address,
    selector_u32: u32,
    jumpi_pc: u32,
    contracts: &[ContractUnrollView<'_>],
    reason: &str,
) -> UnsatGuard {
    let (contract_id, view_opt) = contracts
        .iter()
        .find(|c| c.address == contract_addr)
        .map(|c| (c.contract_id, Some(c)))
        .unwrap_or((0, contracts.first()));

    let sel_bytes = if selector_u32 == FALLBACK_SELECTOR {
        None
    } else {
        Some(selector_u32.to_be_bytes())
    };
    let sel_hex = if selector_u32 == FALLBACK_SELECTOR {
        "0x00000000".to_string()
    } else {
        format!("0x{selector_u32:08x}")
    };

    if let Some(view) = view_opt {
        let entry_iter = view
            .operators
            .get(&sel_bytes)
            .into_iter()
            .chain(view.operators.values());

        let mut exact_callsite: Option<(Option<[u8; 4]>, u32, u32)> = None;
        let mut nearest_path: Option<(u32, Option<[u8; 4]>, u32, u32)> = None;

        for entry in entry_iter {
            for branch in &entry.branches {
                for g in &branch.path_guards {
                    if g.pc == jumpi_pc {
                        let canonical = format_canonical_guard_id(
                            contract_id,
                            branch.selector.or(sel_bytes),
                            g.pc,
                            g.guard_id,
                        );
                        return UnsatGuard {
                            step_idx,
                            contract: contract_id,
                            selector: sel_hex,
                            guard_pc: g.pc,
                            guard_id: canonical,
                            expr: format!("JUMPI pc=0x{jumpi_pc:x}"),
                            reason: reason.to_string(),
                        };
                    }
                    let dist = g.pc.abs_diff(jumpi_pc);
                    if dist <= 16 && nearest_path.is_none_or(|(best, _, _, _)| dist < best) {
                        nearest_path =
                            Some((dist, branch.selector.or(sel_bytes), g.pc, g.guard_id));
                    }
                }
                if exact_callsite.is_none() {
                    for cs in &branch.external_calls {
                        for g in cs.pre_guards.iter().chain(cs.post_guards.iter()) {
                            if g.pc == jumpi_pc {
                                exact_callsite =
                                    Some((branch.selector.or(sel_bytes), g.pc, g.guard_id));
                                break;
                            }
                        }
                    }
                }
            }
        }

        if let Some((_, b_sel, g_pc, g_id)) = nearest_path {
            let canonical = format_canonical_guard_id(contract_id, b_sel, g_pc, g_id);
            return UnsatGuard {
                step_idx,
                contract: contract_id,
                selector: sel_hex,
                guard_pc: g_pc,
                guard_id: canonical,
                expr: format!("JUMPI pc=0x{jumpi_pc:x} (nearest guard pc=0x{g_pc:x})"),
                reason: reason.to_string(),
            };
        }
        if let Some((b_sel, g_pc, g_id)) = exact_callsite {
            let canonical = format_canonical_guard_id(contract_id, b_sel, g_pc, g_id);
            return UnsatGuard {
                step_idx,
                contract: contract_id,
                selector: sel_hex,
                guard_pc: g_pc,
                guard_id: canonical,
                expr: format!("call-site JUMPI pc=0x{jumpi_pc:x}"),
                reason: reason.to_string(),
            };
        }
    }

    let sel_clean = sel_hex.strip_prefix("0x").unwrap_or(&sel_hex);
    UnsatGuard {
        step_idx,
        contract: contract_id,
        selector: sel_hex.clone(),
        guard_pc: jumpi_pc,
        guard_id: format!("c{contract_id}_{sel_clean}_pc{jumpi_pc:x}_guard"),
        expr: format!("JUMPI pc=0x{jumpi_pc:x}"),
        reason: reason.to_string(),
    }
}

fn map_branch_to_unsat_guard(
    br: &PathBranch,
    contracts: &[ContractUnrollView<'_>],
) -> UnsatGuard {
    map_pc_to_canonical_guard(
        br.step,
        br.code_addr,
        br.selector,
        br.pc,
        contracts,
        "concolic QF_ABV path condition unsat at branch guard",
    )
}
