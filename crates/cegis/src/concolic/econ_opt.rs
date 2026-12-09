//! Unified Bilevel Continuous Economic Optimizer for `GoalSpec::Econ`.
//!
//! Replaces ad-hoc 1D protocol heuristics with one general formulation over the
//! joint continuous hole vector $x \in \mathbb{Z}^d$ (covering ALL outer calldata holes,
//! outer `value` holes, inner `Step::Splice` calldata holes, and inner `value` holes,
//! in both unsigned `uint` and two's-complement signed `int` domains):
//!
//! 1. **Symbolic Taint & Guard Bound Extraction**: Reads signedness (`SLt`/`SGt`/`SDiv`/`SMod`)
//!    and exact constant interval bounds `[L, U]` directly from `ConcolicSession.branches`
//!    in `SymArena` — zero hardcoded protocol masks or ranges.
//! 2. **Fast Pure-Concrete `revm 42` Oracle**: Evaluates feasibility (`CallOutcomeInspector`
//!    hooking only `call`/`call_end`, zero opcode stepping) and terminal equity
//!    (`eval_econ_fast` using raw `transact_commit` + cached initial token balances).
//! 3. **Stage 1 — Post-Order Call-Tree Feasibility Projection**: Resolves downstream holes
//!    in post-order against `node_ok(u)`, unifying flat sequential splices and arbitrarily
//!    deep nested splices (in both positive and signed-negative regimes).
//! 4. **Stage 2 — Direct Lexicographic Objective Optimization on $\mathcal{F}$**:
//!    Maximizes `(net_delta_wei(x), -|x_j|)` via bidirectional coordinate refinement
//!    plus scale-invariant dyadic + golden-section search over the root input scale,
//!    strictly bounded inside the caller's time deadline.

use alloy_primitives::{Address, Bytes, TxKind, I256, U256};
use revm::context::{BlockEnv, CfgEnv, Context, ContextTr, TxEnv};
use revm::context_interface::result::ExecutionResult;
use revm::interpreter::{CallInputs, CallOutcome, CallScheme};
use revm::primitives::hardfork::SpecId;
use revm::{ExecuteCommitEvm, InspectCommitEvm, Inspector, MainBuilder, MainContext};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::calculus::{GoalSpec, LetSource};
use crate::cegis_loop::CegisConfig;
use crate::concolic::inspector::ConcolicSession;
use crate::concolic::search::{read_word_padded, CompiledSkeletonPlan, ConcolicInput};
use crate::concolic::sym::{SymArena, SymBinOp, SymExpr, SymId, SymUnOp};
use crate::vm::db::{BaseState, CegisDb};
use crate::vm::econ::{eval_terminal_econ_delta, snapshot_initial_equity, InitialEquitySnapshot};

/// Upper magnitude bound for generic exponential bracketing (`2^120` covers all realistic token units).
const MAX_MAG_PROBE: u128 = 1u128 << 120;

/// Location of one continuous numeric hole in [`ConcolicInput`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HoleLoc {
    OuterCalldata {
        step_idx: usize,
        offset: usize,
    },
    OuterValue {
        step_idx: usize,
    },
    InnerCalldata {
        outer_step_idx: usize,
        stage_idx: usize,
        call_idx: usize,
        step_inner_idx: usize,
        offset: usize,
    },
    InnerValue {
        outer_step_idx: usize,
        stage_idx: usize,
        call_idx: usize,
        step_inner_idx: usize,
    },
}

/// Exact outermost interval guard bounds `[lo_min, hi_max]` extracted from `ConcolicSession.branches`.
#[derive(Clone, Copy, Debug, Default)]
struct GuardBounds {
    lo_min: Option<U256>,
    hi_max: Option<U256>,
}

impl GuardBounds {
    fn tighten_lo(&mut self, v: U256) {
        self.lo_min = Some(self.lo_min.map_or(v, |cur| cur.min(v)));
    }

    fn tighten_hi(&mut self, v: U256) {
        self.hi_max = Some(self.hi_max.map_or(v, |cur| cur.max(v)));
    }

    fn is_two_sided_interior(&self) -> Option<(U256, U256)> {
        let (lo, hi) = (self.lo_min?, self.hi_max?);
        if lo > U256::ZERO && hi > lo.saturating_add(U256::from(16u64)) {
            Some((lo, hi))
        } else {
            None
        }
    }
}

/// Unified descriptor for one hole in the flat optimization vector $x \in \mathbb{Z}^d$.
#[derive(Clone, Debug)]
struct HoleVar {
    loc: HoleLoc,
    sym_step_id: u32,
    is_signed: bool,
    is_dynamic_bytes: bool,
    guard_bounds: GuardBounds,
    /// True iff this hole was relaxed as a two-sided range guard (`L < h < U`).
    is_range_guard: bool,
}

impl HoleVar {
    fn read(&self, input: &ConcolicInput) -> U256 {
        match self.loc {
            HoleLoc::OuterCalldata { step_idx, offset } => input
                .steps
                .get(step_idx)
                .filter(|st| offset + 32 <= st.calldata.len())
                .map(|st| U256::from_be_slice(&st.calldata[offset..offset + 32]))
                .unwrap_or(U256::ZERO),
            HoleLoc::OuterValue { step_idx } => input
                .steps
                .get(step_idx)
                .map(|st| st.value)
                .unwrap_or(U256::ZERO),
            HoleLoc::InnerCalldata {
                stage_idx,
                call_idx,
                offset,
                ..
            } => input
                .inner_stages
                .get(stage_idx)
                .and_then(|st| st.get(call_idx))
                .filter(|ic| offset + 32 <= ic.calldata.len())
                .map(|ic| U256::from_be_slice(&ic.calldata[offset..offset + 32]))
                .unwrap_or(U256::ZERO),
            HoleLoc::InnerValue {
                stage_idx,
                call_idx,
                ..
            } => input
                .inner_stages
                .get(stage_idx)
                .and_then(|st| st.get(call_idx))
                .map(|ic| ic.value)
                .unwrap_or(U256::ZERO),
        }
    }

    fn write(&self, input: &mut ConcolicInput, val: U256) {
        match self.loc {
            HoleLoc::OuterCalldata { step_idx, offset } => {
                if let Some(st) = input.steps.get_mut(step_idx) {
                    if offset + 32 <= st.calldata.len() {
                        st.calldata[offset..offset + 32].copy_from_slice(&val.to_be_bytes::<32>());
                    }
                }
            }
            HoleLoc::OuterValue { step_idx } => {
                if let Some(st) = input.steps.get_mut(step_idx) {
                    st.value = val;
                }
            }
            HoleLoc::InnerCalldata {
                stage_idx,
                call_idx,
                offset,
                ..
            } => {
                if let Some(ic) = input
                    .inner_stages
                    .get_mut(stage_idx)
                    .and_then(|st| st.get_mut(call_idx))
                {
                    if offset + 32 <= ic.calldata.len() {
                        ic.calldata[offset..offset + 32].copy_from_slice(&val.to_be_bytes::<32>());
                    }
                }
            }
            HoleLoc::InnerValue {
                stage_idx,
                call_idx,
                ..
            } => {
                if let Some(ic) = input
                    .inner_stages
                    .get_mut(stage_idx)
                    .and_then(|st| st.get_mut(call_idx))
                {
                    ic.value = val;
                }
            }
        }
    }

    fn outer_step_idx(&self) -> usize {
        match self.loc {
            HoleLoc::OuterCalldata { step_idx, .. } | HoleLoc::OuterValue { step_idx } => step_idx,
            HoleLoc::InnerCalldata { outer_step_idx, .. }
            | HoleLoc::InnerValue { outer_step_idx, .. } => outer_step_idx,
        }
    }

    fn is_value_hole(&self) -> bool {
        matches!(
            self.loc,
            HoleLoc::OuterValue { .. } | HoleLoc::InnerValue { .. }
        )
    }

    /// Splits a raw 256-bit word into `(magnitude, is_negative)` respecting `is_signed`.
    fn split_mag_sign(&self, raw: U256) -> (U256, bool) {
        if self.is_signed {
            let s = I256::from_raw(raw);
            if s.is_negative() {
                (U256::ZERO.wrapping_sub(raw), true)
            } else {
                (raw, false)
            }
        } else {
            (raw, false)
        }
    }

    fn pack_mag_sign(mag: U256, neg: bool) -> U256 {
        if neg {
            U256::ZERO.wrapping_sub(mag)
        } else {
            mag
        }
    }
}

/// Collects the flat hole vector in execution order across all outer and inner calls.
fn collect_hole_vars(plan: &CompiledSkeletonPlan, seed: &ConcolicInput) -> Vec<HoleVar> {
    let mut holes = Vec::new();
    for (step_idx, tp) in plan.tx_plans.iter().enumerate() {
        let sym_step_id = step_idx as u32;
        for h in &tp.holes {
            let loc = HoleLoc::OuterCalldata {
                step_idx,
                offset: h.offset,
            };
            let mut hv = HoleVar {
                loc,
                sym_step_id,
                is_signed: h.is_signed,
                is_dynamic_bytes: h.is_dynamic_bytes,
                guard_bounds: GuardBounds::default(),
                is_range_guard: false,
            };
            if I256::from_raw(hv.read(seed)).is_negative() && !hv.is_dynamic_bytes {
                hv.is_signed = true;
            }
            holes.push(hv);
        }
        if tp.value_hole.is_some() {
            holes.push(HoleVar {
                loc: HoleLoc::OuterValue { step_idx },
                sym_step_id,
                is_signed: false,
                is_dynamic_bytes: false,
                guard_bounds: GuardBounds::default(),
                is_range_guard: false,
            });
        }
        for &icp_idx in &tp.inner_plan_indices {
            let icp = &plan.inner_call_plans[icp_idx];
            for h in &icp.holes {
                let loc = HoleLoc::InnerCalldata {
                    outer_step_idx: step_idx,
                    stage_idx: icp.stage_idx,
                    call_idx: icp.call_idx,
                    step_inner_idx: icp.step_inner_idx,
                    offset: h.offset,
                };
                let mut hv = HoleVar {
                    loc,
                    sym_step_id: icp.sym_step_id,
                    is_signed: h.is_signed,
                    is_dynamic_bytes: h.is_dynamic_bytes,
                    guard_bounds: GuardBounds::default(),
                    is_range_guard: false,
                };
                if I256::from_raw(hv.read(seed)).is_negative() && !hv.is_dynamic_bytes {
                    hv.is_signed = true;
                }
                holes.push(hv);
            }
            if icp.value_hole.is_some() {
                holes.push(HoleVar {
                    loc: HoleLoc::InnerValue {
                        outer_step_idx: step_idx,
                        stage_idx: icp.stage_idx,
                        call_idx: icp.call_idx,
                        step_inner_idx: icp.step_inner_idx,
                    },
                    sym_step_id: icp.sym_step_id,
                    is_signed: false,
                    is_dynamic_bytes: false,
                    guard_bounds: GuardBounds::default(),
                    is_range_guard: false,
                });
            }
        }
    }
    holes
}

/// Identifies whether `id` in `arena` represents a pure (or bitmask-narrowed) hole from `holes`.
fn match_pure_hole(
    arena: &SymArena,
    mut id: SymId,
    cd_lookup: &BTreeMap<(u32, usize), usize>,
    val_lookup: &BTreeMap<u32, usize>,
) -> Option<usize> {
    for _ in 0..4 {
        match arena.get(id) {
            SymExpr::CallValue { step } => return val_lookup.get(step).copied(),
            SymExpr::Concat32(bytes) => {
                // Find any `CalldataByte` inside the 32-byte word; all non-const bytes must belong
                // to the same hole's `[off, off+32)` word (handles address/uint160 masks cleanly).
                let mut matched_hole: Option<usize> = None;
                for &b_id in bytes {
                    match arena.get(b_id) {
                        SymExpr::Const(_) => {}
                        SymExpr::CalldataByte { step, offset } => {
                            let h_idx = cd_lookup
                                .iter()
                                .find(|(&(s, off), _)| {
                                    s == *step && *offset >= off && *offset < off + 32
                                })
                                .map(|(_, &idx)| idx)?;
                            if let Some(prev) = matched_hole {
                                if prev != h_idx {
                                    return None;
                                }
                            } else {
                                matched_hole = Some(h_idx);
                            }
                        }
                        _ => return None,
                    }
                }
                return matched_hole;
            }
            SymExpr::Binary(SymBinOp::And, a, b) => {
                if arena.as_const(*b).is_some() {
                    id = *a;
                } else if arena.as_const(*a).is_some() {
                    id = *b;
                } else {
                    return None;
                }
            }
            SymExpr::Binary(SymBinOp::SignExtend, _, inner) => {
                id = *inner;
            }
            _ => return None,
        }
    }
    None
}

/// Extracts signedness (`SLt`/`SGt`/`SDiv`/`SMod`/`Sar`) and exact constant interval
/// guard bounds `[lo, hi]` directly from `ConcolicSession.branches` in `SymArena`.
fn analyze_holes_from_session(session: &ConcolicSession, holes: &mut [HoleVar]) {
    let mut cd_lookup: BTreeMap<(u32, usize), usize> = BTreeMap::new();
    let mut val_lookup: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, h) in holes.iter().enumerate() {
        match h.loc {
            HoleLoc::OuterCalldata { offset, .. } | HoleLoc::InnerCalldata { offset, .. } => {
                cd_lookup.insert((h.sym_step_id, offset), idx);
            }
            HoleLoc::OuterValue { .. } | HoleLoc::InnerValue { .. } => {
                val_lookup.insert(h.sym_step_id, idx);
            }
        }
    }

    let arena = &session.arena;

    // Pass 1: Detect signed operations (`SLt`/`SGt`/`SDiv`/`SMod`/`Sar`) touching any hole.
    for raw_i in 0..arena.len() {
        let id = SymId(raw_i as u32);
        if let SymExpr::Binary(op, a, b) = *arena.get(id) {
            if matches!(
                op,
                SymBinOp::SLt | SymBinOp::SGt | SymBinOp::SDiv | SymBinOp::SMod | SymBinOp::Sar
            ) {
                for side in [a, b] {
                    if let Some(h_idx) = match_pure_hole(arena, side, &cd_lookup, &val_lookup) {
                        if !holes[h_idx].is_dynamic_bytes && !holes[h_idx].is_value_hole() {
                            holes[h_idx].is_signed = true;
                        }
                    }
                }
            }
        }
    }

    // Pass 2: Extract exact unsigned interval bounds `[lo, hi]` from `session.branches`.
    for br in &session.branches {
        let mut cond = br.cond;
        let mut want_true = br.taken;
        while let SymExpr::Unary(SymUnOp::IsZero, inner) = *arena.get(cond) {
            cond = inner;
            want_true = !want_true;
        }
        let SymExpr::Binary(op, a, b) = *arena.get(cond) else {
            continue;
        };
        if !matches!(op, SymBinOp::Lt | SymBinOp::Gt) {
            continue;
        }
        // Normalize to `(hole_idx, is_lt_const, const_val, want_true)`.
        let normalized = if let (Some(h_idx), Some(c)) = (
            match_pure_hole(arena, a, &cd_lookup, &val_lookup),
            arena.as_const(b),
        ) {
            Some((h_idx, op == SymBinOp::Lt, c))
        } else if let (Some(c), Some(h_idx)) = (
            arena.as_const(a),
            match_pure_hole(arena, b, &cd_lookup, &val_lookup),
        ) {
            // `c < h` <=> `h > c` (`is_lt_const = false`); `c > h` <=> `h < c` (`is_lt_const = true`).
            Some((h_idx, op == SymBinOp::Gt, c))
        } else {
            None
        };
        if let Some((h_idx, is_lt, c)) = normalized {
            if holes[h_idx].is_signed || holes[h_idx].is_dynamic_bytes {
                continue;
            }
            match (is_lt, want_true) {
                // `h < c` is true => `h <= c - 1`
                (true, true) if !c.is_zero() => {
                    holes[h_idx]
                        .guard_bounds
                        .tighten_hi(c.saturating_sub(U256::from(1u64)));
                }
                // `h < c` is false => `h >= c`
                (true, false) => {
                    holes[h_idx].guard_bounds.tighten_lo(c);
                }
                // `h > c` is true => `h >= c + 1`
                (false, true) if c < U256::MAX => {
                    holes[h_idx]
                        .guard_bounds
                        .tighten_lo(c.saturating_add(U256::from(1u64)));
                }
                // `h > c` is false => `h <= c`
                (false, false) => {
                    holes[h_idx].guard_bounds.tighten_hi(c);
                }
                _ => {}
            }
        }
    }
}

/// Minimal `revm` inspector hooking ONLY `call` and `call_end` (zero `step()` overhead)
/// to observe callback entry and per-inner-call success/revert outcomes in pre-order.
struct CallOutcomeInspector {
    callback_addr: Address,
    depth: usize,
    in_callback_depth: usize,
    callback_entries: usize,
    frame_gas_limits: Vec<u64>,
    callback_pre_gas: Vec<u64>,
    inner_outcomes: Vec<bool>,
    open_slot: Vec<Option<usize>>,
}

impl CallOutcomeInspector {
    fn new(callback_addr: Address) -> Self {
        Self {
            callback_addr,
            depth: 0,
            in_callback_depth: 0,
            callback_entries: 0,
            frame_gas_limits: Vec::new(),
            callback_pre_gas: Vec::new(),
            inner_outcomes: Vec::new(),
            open_slot: Vec::new(),
        }
    }
}

impl<CTX: ContextTr> Inspector<CTX> for CallOutcomeInspector {
    fn call(&mut self, _context: &mut CTX, inputs: &mut CallInputs) -> Option<CallOutcome> {
        let parent_depth = self.depth;
        self.depth += 1;
        let slot = if self.in_callback_depth > 0
            && inputs.caller == self.callback_addr
            && matches!(inputs.scheme, CallScheme::Call)
        {
            let idx = self.inner_outcomes.len();
            self.inner_outcomes.push(false);
            Some(idx)
        } else {
            None
        };
        self.open_slot.push(slot);
        if parent_depth > 0 && inputs.target_address == self.callback_addr {
            let parent_gl = self
                .frame_gas_limits
                .last()
                .copied()
                .unwrap_or(inputs.gas_limit);
            self.callback_pre_gas
                .push(parent_gl.saturating_sub(inputs.gas_limit));
            self.callback_entries += 1;
            self.in_callback_depth += 1;
        }
        self.frame_gas_limits.push(inputs.gas_limit);
        None
    }

    fn call_end(&mut self, _context: &mut CTX, inputs: &CallInputs, outcome: &mut CallOutcome) {
        self.frame_gas_limits.pop();
        self.depth = self.depth.saturating_sub(1);
        if self.depth > 0 && inputs.target_address == self.callback_addr {
            self.in_callback_depth = self.in_callback_depth.saturating_sub(1);
        }
        if let Some(Some(slot)) = self.open_slot.pop() {
            if let Some(flag) = self.inner_outcomes.get_mut(slot) {
                *flag = outcome.result.result.is_ok();
            }
        }
    }
}

struct ProbeResult {
    prefix_ok: bool,
    entered_callback: bool,
    callback_entries: usize,
    callback_pre_gas: Vec<u64>,
    inner_outcomes: Vec<bool>,
    target_gas: u64,
}

#[derive(Clone, Copy, Debug)]
struct FastEconResult {
    all_ok: bool,
    gross_delta_wei: I256,
    net_delta_wei: I256,
}

/// Shared pure-concrete `revm 42` execution harness for fast feasibility and equity probes.
struct FastEconOracle<'a> {
    base: Arc<BaseState>,
    plan: &'a CompiledSkeletonPlan,
    attacker: Address,
    callback_addr: Address,
    coalition: &'a [Address],
    tokens: &'a [Address],
    cfg: &'a CegisConfig,
    /// Cached initial token balances + base ETH balances (computed once per optimization call).
    base_init_eq: InitialEquitySnapshot,
    base_coalition_eth: Vec<(Address, U256)>,
}

impl<'a> FastEconOracle<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        base: Arc<BaseState>,
        plan: &'a CompiledSkeletonPlan,
        seed: &ConcolicInput,
        attacker: Address,
        callback_addr: Address,
        coalition: &'a [Address],
        tokens: &'a [Address],
        cfg: &'a CegisConfig,
    ) -> Self {
        let witness = seed.materialize_witness(plan, attacker, callback_addr);
        let mut init_db = CegisDb::new(base.clone());
        for dep in &witness.deployments {
            init_db.install_deployment(dep);
        }
        let base_coalition_eth: Vec<(Address, U256)> = coalition
            .iter()
            .map(|&a| (a, init_db.eth_balance(a)))
            .collect();
        let base_init_eq = snapshot_initial_equity(
            &mut init_db,
            coalition,
            tokens,
            cfg.block_timestamp,
            cfg.block_number,
        );
        Self {
            base,
            plan,
            attacker,
            callback_addr,
            coalition,
            tokens,
            cfg,
            base_init_eq,
            base_coalition_eth,
        }
    }

    /// Computes adjusted `InitialEquitySnapshot` in O(steps) without re-querying ERC-20 `balanceOf`.
    fn initial_equity_for(&self, steps: &[crate::types::TxStep]) -> InitialEquitySnapshot {
        let mut eth_by_addr = self.base_coalition_eth.clone();
        for step in steps {
            let min_bal = step
                .value
                .saturating_add(U256::from(1_000_000_000_000_000_000u128));
            for (addr, bal) in &mut eth_by_addr {
                if *addr == step.caller && *bal < min_bal {
                    *bal = min_bal;
                }
            }
        }
        let total_eth_wei = eth_by_addr
            .iter()
            .fold(U256::ZERO, |acc, (_, b)| acc.saturating_add(*b));
        InitialEquitySnapshot {
            total_eth_wei,
            token_balances: self.base_init_eq.token_balances.clone(),
        }
    }

    /// Applies concrete `LetSource::Ret` bindings into `step` (if any).
    fn inject_concrete_lets(
        &self,
        step_idx: usize,
        step: &mut crate::types::TxStep,
        let_vals: &BTreeMap<String, U256>,
    ) {
        let tp = &self.plan.tx_plans[step_idx];
        for (off, var_name) in &tp.let_arg_refs {
            if let Some(&val) = let_vals.get(var_name) {
                if off + 32 <= step.calldata.len() {
                    step.calldata[*off..*off + 32].copy_from_slice(&val.to_be_bytes::<32>());
                }
            }
        }
        if let Some(ref vref) = tp.let_value_ref {
            if let Some(&val) = let_vals.get(vref) {
                step.value = val;
            }
        }
    }

    fn resolve_concrete_lets(
        &self,
        step_idx: usize,
        step_returns: &[Vec<u8>],
        let_vals: &mut BTreeMap<String, U256>,
    ) {
        for lp in &self.plan.let_plans {
            if lp.after_tx_idx != step_idx {
                continue;
            }
            if let LetSource::Ret {
                step: src_skel,
                word_idx,
            } = &lp.source
            {
                let src_tx = self
                    .plan
                    .skel_to_tx_idx
                    .get(src_skel)
                    .copied()
                    .unwrap_or(*src_skel as usize);
                if let Some(rdata) = step_returns.get(src_tx) {
                    let val = read_word_padded(rdata, (*word_idx as usize) * 32);
                    let_vals.insert(lp.name.clone(), val);
                }
            }
        }
    }

    /// Pure-concrete prefix feasibility probe (no opcode stepping).
    fn probe_prefix(&self, input: &ConcolicInput, up_to: usize, watch_cb: bool) -> ProbeResult {
        self.probe_prefix_capped(input, up_to, watch_cb, None)
    }

    /// Pure-concrete prefix feasibility probe with optional gas cap (prevents multi-million-gas
    /// tick-walking OOG loops during guard relaxation probes).
    fn probe_prefix_capped(
        &self,
        input: &ConcolicInput,
        up_to: usize,
        watch_cb: bool,
        gas_cap: Option<u64>,
    ) -> ProbeResult {
        let mut witness = input.materialize_witness(self.plan, self.attacker, self.callback_addr);
        let mut db = CegisDb::new(self.base.clone());
        for dep in &witness.deployments {
            db.install_deployment(dep);
        }
        let mut cur_ctx = Context::mainnet()
            .with_db(db)
            .modify_cfg_chained(|c: &mut CfgEnv| {
                c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                c.disable_nonce_check = true;
                c.disable_balance_check = false;
                c.disable_eip3607 = true;
            })
            .modify_block_chained(|b: &mut BlockEnv| {
                b.timestamp = U256::from(self.cfg.block_timestamp);
                b.number = U256::from(self.cfg.block_number);
            });

        let mut cur_ts = self.cfg.block_timestamp;
        let mut cur_blk = self.cfg.block_number;
        let mut let_vals = BTreeMap::new();
        let mut step_returns: Vec<Vec<u8>> = Vec::with_capacity(up_to + 1);
        let limit = (up_to + 1).min(witness.sequence.steps.len());
        let tx_gas_limit = gas_cap
            .map(|cap| cap.min(self.cfg.gas_per_tx))
            .unwrap_or(self.cfg.gas_per_tx);

        for idx in 0..limit {
            self.inject_concrete_lets(idx, &mut witness.sequence.steps[idx], &let_vals);
            let step = &witness.sequence.steps[idx];
            cur_ts = cur_ts.saturating_add(step.timestamp_delta);
            cur_blk = cur_blk.saturating_add(step.block_delta);
            cur_ctx.block.timestamp = U256::from(cur_ts);
            cur_ctx.block.number = U256::from(cur_blk);
            let min_bal = step
                .value
                .saturating_add(U256::from(1_000_000_000_000_000_000u128));
            cur_ctx.db_mut().ensure_caller_balance(step.caller, min_bal);

            let Ok(tx) = TxEnv::builder()
                .caller(step.caller)
                .kind(TxKind::Call(step.target))
                .data(Bytes::copy_from_slice(&step.calldata))
                .value(step.value)
                .gas_limit(tx_gas_limit)
                .build()
            else {
                return ProbeResult {
                    prefix_ok: false,
                    entered_callback: false,
                    callback_entries: 0,
                    callback_pre_gas: Vec::new(),
                    inner_outcomes: Vec::new(),
                    target_gas: 0,
                };
            };

            let is_target = idx == up_to;
            if is_target && watch_cb {
                let insp = CallOutcomeInspector::new(self.callback_addr);
                let mut evm = cur_ctx.build_mainnet_with_inspector(insp);
                let res = evm.inspect_tx_commit(tx);
                let (ok, gas) = match res {
                    Ok(ExecutionResult::Success { gas, .. }) => (true, gas.tx_gas_used()),
                    Ok(ExecutionResult::Revert { gas, .. }) => (false, gas.tx_gas_used()),
                    Ok(ExecutionResult::Halt { gas, .. }) => (false, gas.tx_gas_used()),
                    Err(_) => (false, 0),
                };
                return ProbeResult {
                    prefix_ok: ok,
                    entered_callback: evm.inspector.callback_entries > 0,
                    callback_entries: evm.inspector.callback_entries,
                    callback_pre_gas: evm.inspector.callback_pre_gas,
                    inner_outcomes: evm.inspector.inner_outcomes,
                    target_gas: gas,
                };
            } else {
                let mut evm = cur_ctx.build_mainnet();
                let res = evm.transact_commit(tx);
                cur_ctx = evm.ctx;
                let (ok, gas, ret) = match res {
                    Ok(ExecutionResult::Success { gas, output, .. }) => {
                        (true, gas.tx_gas_used(), output.data().to_vec())
                    }
                    Ok(ExecutionResult::Revert { gas, .. }) => {
                        (false, gas.tx_gas_used(), Vec::new())
                    }
                    Ok(ExecutionResult::Halt { gas, .. }) => (false, gas.tx_gas_used(), Vec::new()),
                    Err(_) => (false, 0, Vec::new()),
                };
                if !ok {
                    return ProbeResult {
                        prefix_ok: false,
                        entered_callback: false,
                        callback_entries: 0,
                        callback_pre_gas: Vec::new(),
                        inner_outcomes: Vec::new(),
                        target_gas: gas,
                    };
                }
                step_returns.push(ret);
                self.resolve_concrete_lets(idx, &step_returns, &mut let_vals);
                if is_target {
                    return ProbeResult {
                        prefix_ok: true,
                        entered_callback: false,
                        callback_entries: 0,
                        callback_pre_gas: Vec::new(),
                        inner_outcomes: Vec::new(),
                        target_gas: gas,
                    };
                }
            }
        }
        ProbeResult {
            prefix_ok: true,
            entered_callback: false,
            callback_entries: 0,
            callback_pre_gas: Vec::new(),
            inner_outcomes: Vec::new(),
            target_gas: 0,
        }
    }

    /// Pure-concrete full-sequence evaluator (NO inspector overhead) computing exact `net_delta_wei`.
    fn eval_econ_fast(&self, input: &ConcolicInput) -> FastEconResult {
        let mut witness = input.materialize_witness(self.plan, self.attacker, self.callback_addr);
        let init_eq = self.initial_equity_for(&witness.sequence.steps);

        let mut db = CegisDb::new(self.base.clone());
        for dep in &witness.deployments {
            db.install_deployment(dep);
        }
        let mut cur_ctx = Context::mainnet()
            .with_db(db)
            .modify_cfg_chained(|c: &mut CfgEnv| {
                c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                c.disable_nonce_check = true;
                c.disable_balance_check = false;
                c.disable_eip3607 = true;
            })
            .modify_block_chained(|b: &mut BlockEnv| {
                b.timestamp = U256::from(self.cfg.block_timestamp);
                b.number = U256::from(self.cfg.block_number);
            });

        let mut cur_ts = self.cfg.block_timestamp;
        let mut cur_blk = self.cfg.block_number;
        let mut total_gas = 0u64;
        let mut all_ok = !witness.sequence.steps.is_empty();
        let mut let_vals = BTreeMap::new();
        let mut step_returns: Vec<Vec<u8>> = Vec::with_capacity(witness.sequence.steps.len());

        for idx in 0..witness.sequence.steps.len() {
            self.inject_concrete_lets(idx, &mut witness.sequence.steps[idx], &let_vals);
            let step = &witness.sequence.steps[idx];
            cur_ts = cur_ts.saturating_add(step.timestamp_delta);
            cur_blk = cur_blk.saturating_add(step.block_delta);
            cur_ctx.block.timestamp = U256::from(cur_ts);
            cur_ctx.block.number = U256::from(cur_blk);
            let min_bal = step
                .value
                .saturating_add(U256::from(1_000_000_000_000_000_000u128));
            cur_ctx.db_mut().ensure_caller_balance(step.caller, min_bal);

            let Ok(tx) = TxEnv::builder()
                .caller(step.caller)
                .kind(TxKind::Call(step.target))
                .data(Bytes::copy_from_slice(&step.calldata))
                .value(step.value)
                .gas_limit(self.cfg.gas_per_tx)
                .build()
            else {
                all_ok = false;
                break;
            };
            let mut evm = cur_ctx.build_mainnet();
            let res = evm.transact_commit(tx);
            cur_ctx = evm.ctx;
            match res {
                Ok(ExecutionResult::Success { gas, output, .. }) => {
                    total_gas = total_gas.saturating_add(gas.tx_gas_used());
                    step_returns.push(output.data().to_vec());
                    self.resolve_concrete_lets(idx, &step_returns, &mut let_vals);
                }
                Ok(ExecutionResult::Revert { gas, .. }) | Ok(ExecutionResult::Halt { gas, .. }) => {
                    total_gas = total_gas.saturating_add(gas.tx_gas_used());
                    all_ok = false;
                    break;
                }
                Err(_) => {
                    all_ok = false;
                    break;
                }
            }
        }

        if !all_ok {
            return FastEconResult {
                all_ok: false,
                gross_delta_wei: I256::MIN,
                net_delta_wei: I256::MIN,
            };
        }

        let mut terminal_db = cur_ctx.journaled_state.database;
        let report = eval_terminal_econ_delta(
            &mut terminal_db,
            self.coalition,
            &init_eq,
            self.tokens,
            total_gas,
            self.cfg.gas_price_wei,
            self.cfg.block_timestamp,
            self.cfg.block_number,
        );
        let gas_i = I256::try_from(report.gas_cost_wei).unwrap_or(I256::ZERO);
        FastEconResult {
            all_ok: true,
            gross_delta_wei: report.net_delta_wei.saturating_add(gas_i),
            net_delta_wei: report.net_delta_wei,
        }
    }
}

/// Relaxes range-guarded discrete holes (`L < h < U` extracted directly from `session.branches`)
/// toward whichever endpoint `{L+1, U-1}` unlocks strictly wider execution capacity (measured by
/// callback/step progress and swap execution gas under a probe scale — zero protocol constants).
fn relax_symbolic_range_guards(
    oracle: &FastEconOracle<'_>,
    holes: &mut [HoleVar],
    seed: &mut ConcolicInput,
    deadline: Instant,
) {
    for idx in 0..holes.len() {
        if Instant::now() >= deadline {
            break;
        }
        let Some((lo_min, hi_max)) = holes[idx].guard_bounds.is_two_sided_interior() else {
            continue;
        };
        let candidates = [lo_min, hi_max];
        let step_idx = holes[idx].outer_step_idx();
        let watch_cb = oracle.plan.tx_plans[step_idx].is_splice;
        let min_inner_reached = match holes[idx].loc {
            HoleLoc::InnerCalldata { step_inner_idx, .. }
            | HoleLoc::InnerValue { step_inner_idx, .. } => step_inner_idx + 1,
            _ => 0,
        };
        let orig = holes[idx].read(seed);
        let probe_gas_cap = oracle.cfg.gas_per_tx.min(2_000_000);

        // Find a sibling numeric hole in the same call (same `sym_step_id`) to test capacity.
        let sibling_idx = holes.iter().enumerate().find_map(|(j, other)| {
            if j != idx
                && other.sym_step_id == holes[idx].sym_step_id
                && !other.is_dynamic_bytes
                && other.guard_bounds.is_two_sided_interior().is_none()
            {
                Some(j)
            } else {
                None
            }
        });

        let is_ok = |p: &ProbeResult| -> bool {
            if watch_cb {
                (p.entered_callback || p.prefix_ok) && p.inner_outcomes.len() >= min_inner_reached
            } else {
                p.prefix_ok
            }
        };

        let score_endpoint = |ep: U256| -> (bool, usize, usize, u64) {
            let mut trial = seed.clone();
            holes[idx].write(&mut trial, ep);
            let mut any_ok = false;
            let mut max_cb = 0usize;
            let mut max_reached = 0usize;
            let mut cap_gas = 0u64;

            let mut acc_probe = |p: &ProbeResult| {
                if is_ok(p) {
                    any_ok = true;
                    max_cb = max_cb.max(p.callback_entries);
                    max_reached = max_reached.max(p.inner_outcomes.len());
                    let work_gas = if watch_cb && !p.callback_pre_gas.is_empty() {
                        p.callback_pre_gas.iter().copied().sum::<u64>()
                    } else {
                        p.target_gas
                    };
                    cap_gas = cap_gas.max(work_gas);
                }
            };

            let p1 = oracle.probe_prefix_capped(&trial, step_idx, watch_cb, Some(probe_gas_cap));
            acc_probe(&p1);

            // Probe sibling capacity across ascending dyadic magnitudes (`1, 2^32..2^80`) under
            // a bounded gas cap, stopping a sign ray as soon as substantial work (`>= 800k` gas)
            // or gas saturation is observed. Measuring pre-callback execution gas isolates work
            // strictly inside the guarded call without burning seconds in 10M-gas tick loops.
            if let Some(s_i) = sibling_idx {
                let s_orig = holes[s_i].read(&trial);
                let (_, s_neg) = holes[s_i].split_mag_sign(s_orig);
                let s_signs: &[bool] = if holes[s_i].is_signed {
                    if s_neg {
                        &[true, false]
                    } else {
                        &[false, true]
                    }
                } else {
                    &[false]
                };
                for &sn in s_signs {
                    for &probe_mag in &[
                        U256::from(1u64),
                        U256::from(1u128 << 32),
                        U256::from(1u128 << 40),
                        U256::from(1u128 << 48),
                        U256::from(1u128 << 56),
                        U256::from(1u128 << 64),
                        U256::from(1u128 << 80),
                    ] {
                        if Instant::now() >= deadline {
                            break;
                        }
                        holes[s_i].write(&mut trial, HoleVar::pack_mag_sign(probe_mag, sn));
                        let p2 = oracle.probe_prefix_capped(
                            &trial,
                            step_idx,
                            watch_cb,
                            Some(probe_gas_cap),
                        );
                        acc_probe(&p2);
                        if p2.target_gas >= 800_000 {
                            break;
                        }
                    }
                }
                holes[s_i].write(&mut trial, s_orig);
            }
            (any_ok, max_cb, max_reached, cap_gas)
        };

        let s_orig = score_endpoint(orig);
        let mut best_val = orig;
        let mut best_score = s_orig;
        for ep in candidates {
            if Instant::now() >= deadline {
                break;
            }
            let s_ep = score_endpoint(ep);
            if s_ep > best_score
                || (s_ep == best_score && s_ep.0 && ep.abs_diff(orig) > best_val.abs_diff(orig))
            {
                best_val = ep;
                best_score = s_ep;
            }
        }
        if best_score.0 {
            holes[idx].write(seed, best_val);
            holes[idx].is_range_guard = true;
        } else {
            holes[idx].write(seed, orig);
        }
    }
}

/// Projects ONE continuous hole `h` to its monotone feasibility boundary under `predicate`,
/// handling both unsigned (`+`) and signed (`+` / `-`) domains with zero hardcoded anchors.
fn project_single_hole<P>(
    h: &HoleVar,
    cur: &mut ConcolicInput,
    predicate: &P,
    tol_shift: usize,
    deadline: Instant,
) -> bool
where
    P: Fn(&ConcolicInput) -> bool,
{
    let max_probe = U256::from(MAX_MAG_PROBE);
    let orig = h.read(cur);
    let (orig_mag, orig_neg) = h.split_mag_sign(orig);

    // Determine feasible sign ray (preferring seed sign; if signed, also test opposite sign).
    let signs: &[bool] = if h.is_signed {
        if orig_neg {
            &[true, false]
        } else {
            &[false, true]
        }
    } else {
        &[false]
    };

    for &neg in signs {
        if Instant::now() >= deadline {
            h.write(cur, orig);
            return false;
        }
        h.write(cur, HoleVar::pack_mag_sign(U256::from(1u64), neg));
        if predicate(cur) {
            // Upper-bounded regime: bracket upward by 16× steps (at most 30 probes across 2^120),
            // then binary search to `tol_shift`-bit relative precision.
            let mut lo = U256::from(1u64);
            let mut hi = U256::from(16u64);
            let mut bounded = false;
            while hi <= max_probe && Instant::now() < deadline {
                h.write(cur, HoleVar::pack_mag_sign(hi, neg));
                if predicate(cur) {
                    lo = hi;
                    hi <<= 4usize;
                } else {
                    bounded = true;
                    break;
                }
            }
            if bounded {
                for _ in 0..28 {
                    let diff = hi.saturating_sub(lo);
                    let tol = (lo >> tol_shift).max(U256::from(1u64));
                    if diff <= tol || Instant::now() >= deadline {
                        break;
                    }
                    let mid = lo + (diff >> 1usize);
                    h.write(cur, HoleVar::pack_mag_sign(mid, neg));
                    if predicate(cur) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                h.write(cur, HoleVar::pack_mag_sign(lo, neg));
            } else {
                // Unbounded parameter (e.g. deadline / unused): preserve seed if feasible & same sign.
                let keep = if !orig_mag.is_zero() && orig_neg == neg {
                    orig
                } else {
                    HoleVar::pack_mag_sign(U256::from(1u64), neg)
                };
                h.write(cur, keep);
            }
            return true;
        }
    }

    // If `orig` itself succeeded while `±1` failed, preserve `orig` (discrete/guard constant).
    if !orig.is_zero() {
        h.write(cur, orig);
        if predicate(cur) {
            return true;
        }
    }

    // Check neutral `0` BEFORE running a 30-probe lower-bounded scan (handles zero-balance
    // trailing withdrawals/transfers in 1 probe instead of 31!).
    h.write(cur, U256::ZERO);
    if predicate(cur) {
        return true;
    }

    // Lower-bounded regime: coarse 16× scan (<= 30 probes) until first feasible power, then bisect down.
    for &neg in signs {
        if Instant::now() >= deadline {
            break;
        }
        let mut lo = U256::from(1u64);
        let mut hi = U256::from(16u64);
        let mut found = false;
        while hi <= max_probe && Instant::now() < deadline {
            h.write(cur, HoleVar::pack_mag_sign(hi, neg));
            if predicate(cur) {
                found = true;
                break;
            }
            lo = hi;
            hi <<= 4usize;
        }
        if found {
            for _ in 0..28 {
                let diff = hi.saturating_sub(lo);
                let tol = (hi >> tol_shift).max(U256::from(1u64));
                if diff <= tol || Instant::now() >= deadline {
                    break;
                }
                let mid = lo + (diff >> 1usize);
                h.write(cur, HoleVar::pack_mag_sign(mid, neg));
                if predicate(cur) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            h.write(cur, HoleVar::pack_mag_sign(hi, neg));
            return true;
        }
    }

    h.write(cur, orig);
    false
}

/// Recursively projects `inner_post_order[pos..]` for one `Step::Splice`, cleanly handling
/// 2-hole coupled inner calls (e.g. dual-output `(amount0Out, amount1Out)` swaps) by trying
/// both coordinate projection orders on downstream failure and caching the winning order.
#[allow(clippy::too_many_arguments)]
fn project_inner_post_order_rec(
    oracle: &FastEconOracle<'_>,
    holes: &[HoleVar],
    cur: &ConcolicInput,
    step_idx: usize,
    inner_post_order: &[usize],
    pos: usize,
    fixed_root_hole: Option<usize>,
    tol_shift: usize,
    swap_order_hints: &mut BTreeMap<usize, bool>,
    backtracks_left: &mut usize,
    deadline: Instant,
) -> Option<ConcolicInput> {
    if Instant::now() >= deadline {
        return None;
    }
    if pos >= inner_post_order.len() {
        return oracle
            .probe_prefix(cur, step_idx, false)
            .prefix_ok
            .then(|| cur.clone());
    }

    let icp_idx = inner_post_order[pos];
    let target_inner_idx = oracle.plan.inner_call_plans[icp_idx].step_inner_idx;

    // Reachability check: abort immediately if an earlier revert prevented reaching this call.
    if oracle.probe_prefix(cur, step_idx, true).inner_outcomes.len() <= target_inner_idx {
        return None;
    }

    let inner_pred = |c: &ConcolicInput| -> bool {
        let p = oracle.probe_prefix(c, step_idx, true);
        p.inner_outcomes
            .get(target_inner_idx)
            .copied()
            .unwrap_or(false)
    };

    let icp_holes: Vec<usize> = holes
        .iter()
        .enumerate()
        .filter_map(|(h_idx, h)| {
            if Some(h_idx) == fixed_root_hole || h.is_range_guard || h.is_dynamic_bytes {
                return None;
            }
            let matches_icp = match h.loc {
                HoleLoc::InnerCalldata {
                    outer_step_idx,
                    step_inner_idx,
                    ..
                }
                | HoleLoc::InnerValue {
                    outer_step_idx,
                    step_inner_idx,
                    ..
                } => outer_step_idx == step_idx && step_inner_idx == target_inner_idx,
                _ => false,
            };
            matches_icp.then_some(h_idx)
        })
        .collect();

    if icp_holes.len() == 2 {
        let pref_rev = swap_order_hints.get(&icp_idx).copied().unwrap_or_else(|| {
            holes[icp_holes[0]].read(cur).is_zero() && !holes[icp_holes[1]].read(cur).is_zero()
        });
        let orders = if pref_rev {
            [true, false]
        } else {
            [false, true]
        };
        for (attempt, &rev) in orders.iter().enumerate() {
            if attempt > 0 {
                if *backtracks_left == 0 || Instant::now() >= deadline {
                    break;
                }
                *backtracks_left -= 1;
            }
            let mut branch = cur.clone();
            let (first_i, second_i) = if rev {
                (icp_holes[1], icp_holes[0])
            } else {
                (icp_holes[0], icp_holes[1])
            };
            if attempt > 0 || rev {
                holes[second_i].write(&mut branch, U256::ZERO);
            }
            let _ = project_single_hole(
                &holes[first_i],
                &mut branch,
                &inner_pred,
                tol_shift,
                deadline,
            );
            let _ = project_single_hole(
                &holes[second_i],
                &mut branch,
                &inner_pred,
                tol_shift,
                deadline,
            );
            if !inner_pred(&branch) {
                continue;
            }
            if let Some(sol) = project_inner_post_order_rec(
                oracle,
                holes,
                &branch,
                step_idx,
                inner_post_order,
                pos + 1,
                fixed_root_hole,
                tol_shift,
                swap_order_hints,
                backtracks_left,
                deadline,
            ) {
                swap_order_hints.insert(icp_idx, rev);
                return Some(sol);
            }
        }
        return None;
    }

    let mut next = cur.clone();
    for &h_idx in &icp_holes {
        let _ = project_single_hole(&holes[h_idx], &mut next, &inner_pred, tol_shift, deadline);
    }
    if !icp_holes.is_empty() && !inner_pred(&next) {
        return None;
    }
    project_inner_post_order_rec(
        oracle,
        holes,
        &next,
        step_idx,
        inner_post_order,
        pos + 1,
        fixed_root_hole,
        tol_shift,
        swap_order_hints,
        backtracks_left,
        deadline,
    )
}

/// Stage 1: Post-order call-tree feasibility projection across all steps `0..m`.
///
/// For any `Step::Splice`, projects all inner calls (calldata AND inner `value` holes) in
/// **post-order** (deepest nested children before enclosing splices), unifying flat sequential
/// callbacks and arbitrarily deep nested flash-swaps into one algorithm. Bails out immediately
/// if any inner call is unreached or remains reverting after projection.
#[allow(clippy::too_many_arguments)]
fn project_post_order(
    oracle: &FastEconOracle<'_>,
    holes: &[HoleVar],
    seed: &ConcolicInput,
    fixed_root_hole: Option<usize>,
    tol_shift: usize,
    swap_order_hints: &mut BTreeMap<usize, bool>,
    deadline: Instant,
) -> Option<ConcolicInput> {
    let mut cur = seed.clone();

    for step_idx in 0..oracle.plan.tx_plans.len() {
        if Instant::now() >= deadline {
            return None;
        }
        let tp = &oracle.plan.tx_plans[step_idx];

        if tp.is_splice && !tp.inner_post_order.is_empty() {
            // Confirm the outer splice reaches its callback before projecting inner legs.
            let p0 = oracle.probe_prefix(&cur, step_idx, true);
            if !p0.entered_callback {
                if fixed_root_hole.is_some() {
                    return None;
                }
                for h in holes {
                    if h.is_range_guard || h.is_dynamic_bytes {
                        continue;
                    }
                    if matches!(
                        h.loc,
                        HoleLoc::OuterCalldata { step_idx: s, .. }
                            | HoleLoc::OuterValue { step_idx: s }
                            if s == step_idx
                    ) {
                        let _ = project_single_hole(
                            h,
                            &mut cur,
                            &|c| oracle.probe_prefix(c, step_idx, true).entered_callback,
                            12,
                            deadline,
                        );
                    }
                }
                if !oracle.probe_prefix(&cur, step_idx, true).entered_callback {
                    return None;
                }
            }

            // For nested splices (where `inner_post_order != inner_plan_indices`), ensure any
            // zero-initialized enclosing inner splice amount is nudged to `1` in pre-order so
            // its nested callback stage is entered before post-order projection starts.
            if tp.inner_post_order != tp.inner_plan_indices {
                for (pre_pos, &icp_idx) in tp.inner_plan_indices.iter().enumerate() {
                    let post_pos = tp
                        .inner_post_order
                        .iter()
                        .position(|&x| x == icp_idx)
                        .unwrap_or(pre_pos);
                    if post_pos > pre_pos {
                        let target_inner_idx = oracle.plan.inner_call_plans[icp_idx].step_inner_idx;
                        for h in holes {
                            if h.is_range_guard || h.is_dynamic_bytes {
                                continue;
                            }
                            if matches!(
                                h.loc,
                                HoleLoc::InnerCalldata { outer_step_idx, step_inner_idx, .. }
                                if outer_step_idx == step_idx && step_inner_idx == target_inner_idx
                            ) && h.read(&cur).is_zero()
                            {
                                h.write(&mut cur, U256::from(1u64));
                            }
                        }
                    }
                }
            }

            // Project every inner call in exact post-order (children before parent nested splice!).
            let mut backtracks_left = 8usize;
            cur = project_inner_post_order_rec(
                oracle,
                holes,
                &cur,
                step_idx,
                &tp.inner_post_order,
                0,
                fixed_root_hole,
                tol_shift,
                swap_order_hints,
                &mut backtracks_left,
                deadline,
            )?;
            continue;
        }

        // Non-splice top-level `Step::Call`: project all non-fixed continuous holes on `step_idx`.
        let step_pred = |c: &ConcolicInput| -> bool {
            oracle.probe_prefix(c, step_idx, false).prefix_ok
        };
        for (h_idx, h) in holes.iter().enumerate() {
            if Some(h_idx) == fixed_root_hole || h.is_range_guard || h.is_dynamic_bytes {
                continue;
            }
            if matches!(
                h.loc,
                HoleLoc::OuterCalldata { step_idx: s, .. } | HoleLoc::OuterValue { step_idx: s }
                    if s == step_idx
            ) {
                let _ = project_single_hole(h, &mut cur, &step_pred, tol_shift, deadline);
            }
        }
        if !oracle.probe_prefix(&cur, step_idx, false).prefix_ok {
            return None;
        }
    }
    Some(cur)
}

/// Stage 2: Direct lexicographic coordinate optimization on the feasible manifold $\mathcal{F}$
/// maximizing `(net_delta_wei(x), -|x_j|)` via one reverse sweep + one forward sweep.
///
/// Minimizing `|x_j|` on `net_delta_wei` ties automatically unwinds both:
/// - direct valued-token repayments (`WETH`/`DAI`/`WBTC.transfer`),
/// - unvalued intermediate-token repayments (`stETH.transfer` -> unlocks `Lido.submit(value=?v0)`),
/// - nested splice repayment chains (`c1 -> c2 -> leaf`).
fn refine_feasible_econ(
    oracle: &FastEconOracle<'_>,
    holes: &[HoleVar],
    feasible: ConcolicInput,
    fixed_root_hole: Option<usize>,
    min_profit_wei: I256,
    deadline: Instant,
) -> (ConcolicInput, FastEconResult) {
    let mut best = feasible;
    let mut best_res = oracle.eval_econ_fast(&best);
    if !best_res.all_ok || best_res.net_delta_wei > min_profit_wei {
        return (best, best_res);
    }
    let mut best_net = best.clone();
    let mut best_net_res = best_res;

    let opt_indices: Vec<usize> = holes
        .iter()
        .enumerate()
        .filter(|(i, h)| {
            Some(*i) != fixed_root_hole && !h.is_range_guard && !h.is_dynamic_bytes
        })
        .map(|(i, _)| i)
        .collect();

    // Sweep 1: reverse causal order (flat splice repayments & inner `value` legs).
    // Sweep 2: forward causal order (nested splice chains where outer leg unlocks inner leg).
    // Sweep 3: final reverse cleanup (if Sweep 2 unlocked further shrinking; exits in 0 probes if converged).
    let rev_indices: Vec<usize> = opt_indices.iter().copied().rev().collect();
    let sweep_orders: [Vec<usize>; 3] = [rev_indices.clone(), opt_indices, rev_indices];

    let max_probe = U256::from(MAX_MAG_PROBE);
    let last_step = oracle.plan.tx_plans.len().saturating_sub(1);

    for order in &sweep_orders {
        let mut any_changed = false;
        for &h_idx in order {
            if Instant::now() >= deadline {
                return (best_net, best_net_res);
            }
            let h = &holes[h_idx];
            let cur_raw = h.read(&best);
            let (cur_mag, neg) = h.split_mag_sign(cur_raw);

            // 1. Test `0` first: eliminates redundant transfers/withdrawals in 1 call.
            if !cur_mag.is_zero() {
                let mut cand = best.clone();
                h.write(&mut cand, U256::ZERO);
                let res0 = oracle.eval_econ_fast(&cand);
                if res0.all_ok {
                    if res0.net_delta_wei > best_net_res.net_delta_wei {
                        best_net = cand.clone();
                        best_net_res = res0;
                        if best_net_res.net_delta_wei > min_profit_wei {
                            return (best_net, best_net_res);
                        }
                    }
                    if res0.gross_delta_wei >= best_res.gross_delta_wei {
                        best = cand;
                        best_res = res0;
                        any_changed = true;
                        continue;
                    }
                }
            }

            // 2. Test shrinking via fast feasibility + 1-call gross-equity gradient check:
            //    if shrinking by `eps` strictly decreases `gross_delta_wei` (e.g. a forward
            //    swap output leg), skip bisection immediately instead of burning 20 probes;
            //    otherwise bisect `[0, probe_lo]` via fast `probe_prefix` to 16-bit precision
            //    and confirm equity once at the minimum feasible boundary.
            if cur_mag > U256::from(1u64) {
                let eps = (cur_mag >> 18usize).max(U256::from(1u64));
                let probe_lo = cur_mag.saturating_sub(eps);
                let mut trial = best.clone();
                h.write(&mut trial, HoleVar::pack_mag_sign(probe_lo, neg));
                let res_lo = oracle.eval_econ_fast(&trial);
                if res_lo.all_ok {
                    if res_lo.net_delta_wei > best_net_res.net_delta_wei {
                        best_net = trial.clone();
                        best_net_res = res_lo;
                        if best_net_res.net_delta_wei > min_profit_wei {
                            return (best_net, best_net_res);
                        }
                    }
                    if res_lo.gross_delta_wei >= best_res.gross_delta_wei {
                        let mut hi = probe_lo;
                        let mut lo = U256::ZERO;
                        for _ in 0..22 {
                            let diff = hi.saturating_sub(lo);
                            let tol = (hi >> 20usize).max(U256::from(1u64));
                            if diff <= tol || Instant::now() >= deadline {
                                break;
                            }
                            let mid = lo + (diff >> 1usize);
                            h.write(&mut trial, HoleVar::pack_mag_sign(mid, neg));
                            if oracle.probe_prefix(&trial, last_step, false).prefix_ok {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        h.write(&mut trial, HoleVar::pack_mag_sign(hi, neg));
                        let res_min = oracle.eval_econ_fast(&trial);
                        if res_min.all_ok {
                            if res_min.net_delta_wei > best_net_res.net_delta_wei {
                                best_net = trial.clone();
                                best_net_res = res_min;
                                if best_net_res.net_delta_wei > min_profit_wei {
                                    return (best_net, best_net_res);
                                }
                            }
                            if res_min.gross_delta_wei >= best_res.gross_delta_wei {
                                best = trial;
                                best_res = res_min;
                                any_changed = true;
                                continue;
                            }
                        }
                    }
                }
            }

            // 3. Test growing (`max(cur_mag * 2, 1)`): only accept STRICT `gross_delta_wei` gain.
            let probe_up = if cur_mag.is_zero() {
                U256::from(1u64)
            } else {
                cur_mag.saturating_shl(1)
            };
            if probe_up <= max_probe {
                let mut cand = best.clone();
                h.write(&mut cand, HoleVar::pack_mag_sign(probe_up, neg));
                let res_up = oracle.eval_econ_fast(&cand);
                if res_up.all_ok {
                    if res_up.net_delta_wei > best_net_res.net_delta_wei {
                        best_net = cand.clone();
                        best_net_res = res_up;
                        if best_net_res.net_delta_wei > min_profit_wei {
                            return (best_net, best_net_res);
                        }
                    }
                }
                if res_up.all_ok && res_up.gross_delta_wei > best_res.gross_delta_wei {
                    let mut lo = probe_up;
                    let mut hi = probe_up.saturating_shl(1);
                    best = cand;
                    best_res = res_up;
                    any_changed = true;
                    while hi <= max_probe && Instant::now() < deadline {
                        let mut t = best.clone();
                        h.write(&mut t, HoleVar::pack_mag_sign(hi, neg));
                        let r = oracle.eval_econ_fast(&t);
                        if r.all_ok {
                            if r.net_delta_wei > best_net_res.net_delta_wei {
                                best_net = t.clone();
                                best_net_res = r;
                                if best_net_res.net_delta_wei > min_profit_wei {
                                    return (best_net, best_net_res);
                                }
                            }
                        }
                        if r.all_ok && r.gross_delta_wei > best_res.gross_delta_wei {
                            lo = hi;
                            best = t;
                            best_res = r;
                            hi = hi.saturating_shl(1);
                        } else {
                            break;
                        }
                    }
                    // 6-step golden-section in `[lo / 2, hi.min(max_probe)]` for unimodal peak.
                    let mut a = (lo >> 1usize).max(U256::from(1u64));
                    let mut b = hi.min(max_probe);
                    for _ in 0..6 {
                        if b <= a + U256::from(1u64) || Instant::now() >= deadline {
                            break;
                        }
                        let span = b - a;
                        let m1 = a + (span * U256::from(382u64)) / U256::from(1000u64);
                        let m2 = a + (span * U256::from(618u64)) / U256::from(1000u64);
                        let mut d1 = I256::MIN;
                        let mut d2 = I256::MIN;
                        for (m, d_slot) in [(m1, &mut d1), (m2, &mut d2)] {
                            let mut t = best.clone();
                            h.write(&mut t, HoleVar::pack_mag_sign(m, neg));
                            let r = oracle.eval_econ_fast(&t);
                            if r.all_ok {
                                *d_slot = r.gross_delta_wei;
                                if r.net_delta_wei > best_net_res.net_delta_wei {
                                    best_net = t.clone();
                                    best_net_res = r;
                                    if best_net_res.net_delta_wei > min_profit_wei {
                                        return (best_net, best_net_res);
                                    }
                                }
                                if r.gross_delta_wei > best_res.gross_delta_wei {
                                    best = t;
                                    best_res = r;
                                }
                            }
                        }
                        if d1 >= d2 {
                            b = m2;
                        } else {
                            a = m1;
                        }
                    }
                }
            }
        }
        if !any_changed {
            break;
        }
    }

    (best_net, best_net_res)
}

/// Identifies up to 2 primary root scale holes (either the first top-level `OuterValue` hole,
/// or non-guard, non-bytes outer calldata holes on the first `Step::Splice`, e.g. single
/// `amountSpecified` or dual `(amount0Out, amount1Out)`).
fn root_scale_holes(plan: &CompiledSkeletonPlan, holes: &[HoleVar]) -> Vec<usize> {
    if let Some(v_idx) = holes
        .iter()
        .position(|h| matches!(h.loc, HoleLoc::OuterValue { .. }))
    {
        return vec![v_idx];
    }
    let Some(splice_step) = plan.tx_plans.iter().position(|tp| tp.is_splice) else {
        return Vec::new();
    };
    holes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            (!h.is_range_guard
                && !h.is_dynamic_bytes
                && matches!(h.loc, HoleLoc::OuterCalldata { step_idx, .. } if step_idx == splice_step))
            .then_some(i)
        })
        .take(2)
        .collect()
}

/// Unified budgeted entry point for `GoalSpec::Econ` continuous optimization.
///
/// Returns `Some(best_input)` iff a concrete feasible candidate achieves
/// `net_delta_wei > min_profit_wei` (which the caller then confirms via one final
/// full `exec_concolic_sequence` + `oracle_fn` verification).
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_econ_bilevel(
    base: Arc<BaseState>,
    plan: &CompiledSkeletonPlan,
    seed: &ConcolicInput,
    session: &ConcolicSession,
    attacker: Address,
    callback_addr: Address,
    coalition: &[Address],
    tokens: &[Address],
    goal: &GoalSpec,
    cfg: &CegisConfig,
    deadline: Instant,
) -> Option<ConcolicInput> {
    let min_profit_wei = goal
        .min_profit_u256()
        .and_then(|u| I256::try_from(u).ok())
        .unwrap_or(I256::ZERO);

    let mut holes = collect_hole_vars(plan, seed);
    if holes.is_empty() || Instant::now() >= deadline {
        return None;
    }

    analyze_holes_from_session(session, &mut holes);

    let oracle = FastEconOracle::new(
        base,
        plan,
        seed,
        attacker,
        callback_addr,
        coalition,
        tokens,
        cfg,
    );

    let mut relaxed_seed = seed.clone();
    relax_symbolic_range_guards(&oracle, &mut holes, &mut relaxed_seed, deadline);

    let mut swap_order_hints: BTreeMap<usize, bool> = BTreeMap::new();

    // Helper: evaluate a full projection + Stage 2 refinement from `start_cand` with explicit deadline.
    let mut try_point_with = |start_cand: &ConcolicInput,
                              fixed_root: Option<usize>,
                              tol_shift: usize,
                              sub_deadline: Instant|
     -> Option<(ConcolicInput, FastEconResult)> {
        let proj = project_post_order(
            &oracle,
            &holes,
            start_cand,
            fixed_root,
            tol_shift,
            &mut swap_order_hints,
            sub_deadline,
        )?;
        let (refined, res) =
            refine_feasible_econ(&oracle, &holes, proj, fixed_root, min_profit_wei, sub_deadline);
        if res.all_ok {
            Some((refined, res))
        } else {
            None
        }
    };

    // Fast path 0: if `relaxed_seed` is already feasible, refine it directly first!
    if oracle.eval_econ_fast(&relaxed_seed).all_ok {
        let (refined, res) = refine_feasible_econ(
            &oracle,
            &holes,
            relaxed_seed.clone(),
            None,
            min_profit_wei,
            deadline,
        );
        if res.all_ok && res.net_delta_wei > min_profit_wei {
            return Some(refined);
        }
    }

    let mut root_holes = root_scale_holes(plan, &holes);
    if root_holes.is_empty() {
        // Pure non-scale skeleton (e.g. direct single-point drain): one post-order projection + refine.
        let (refined, res) = try_point_with(&relaxed_seed, None, 18, deadline)?;
        return (res.net_delta_wei > min_profit_wei).then_some(refined);
    }

    // Prioritize any root scale hole that is already non-zero in `relaxed_seed`.
    if root_holes.len() == 2
        && holes[root_holes[0]].read(&relaxed_seed).is_zero()
        && !holes[root_holes[1]].read(&relaxed_seed).is_zero()
    {
        root_holes.swap(0, 1);
    }

    // Build `(root_idx, neg)` rays across all root scale holes and signed domains.
    let mut rays: Vec<(usize, bool)> = Vec::new();
    for &r_idx in &root_holes {
        let rh = &holes[r_idx];
        let (_, orig_neg) = rh.split_mag_sign(rh.read(&relaxed_seed));
        if rh.is_signed {
            if orig_neg {
                rays.push((r_idx, true));
                rays.push((r_idx, false));
            } else {
                rays.push((r_idx, false));
                rays.push((r_idx, true));
            }
        } else {
            rays.push((r_idx, false));
        }
    }

    // Reserve 35% of remaining time for final logarithmic golden-section refinement around the best bracket.
    let sweep_now = Instant::now();
    let sweep_total_dur = deadline.saturating_duration_since(sweep_now);
    let sweep_deadline = sweep_now + (sweep_total_dur * 13 / 20);

    // Pure scale-invariant low-discrepancy dyadic sweep (zero hardcoded protocol decimal tables):
    // Visits the exponent interval `[20, 112]` in van der Corput bisection order so 6-dec, 8-dec,
    // 18-dec, and 24-dec regimes are all sampled within the first few probes, while pruning
    // monotone gas-saturated upper scales immediately.
    let mut best_root_idx = root_holes[0];
    let mut best_scale = U256::ZERO;
    let mut best_neg = false;
    let mut best_delta = I256::MIN;
    let mut upper_bound = U256::from(MAX_MAG_PROBE);
    let mut ray_fails_map: BTreeMap<(usize, bool), Vec<U256>> = BTreeMap::new();

    for (ray_i, &(root_idx, neg)) in rays.iter().enumerate() {
        let now = Instant::now();
        if now >= sweep_deadline {
            break;
        }
        let rem_rays = (rays.len() - ray_i) as u32;
        let rem_dur = sweep_deadline.saturating_duration_since(now);
        let ray_deadline = if rem_rays > 1 {
            now + rem_dur / rem_rays
        } else {
            sweep_deadline
        };

        let root_h = &holes[root_idx];
        let is_eth_val = root_h.is_value_hole();
        let root_step_idx = root_h.outer_step_idx();
        let root_is_splice = plan.tx_plans[root_step_idx].is_splice;

        let mut scale_grid: Vec<U256> = Vec::with_capacity(18);
        if is_eth_val {
            // Low-discrepancy powers covering `2^46..2^66` ETH wei (`2^58 ≈ 0.29 ETH` first).
            for shift in [58usize, 50, 62, 54, 46, 66] {
                scale_grid.push(U256::from(1u128 << shift));
            }
            upper_bound = U256::from(1u128 << 67);
        } else {
            // Low-discrepancy dyadic sweep of `[20, 112]` (zero protocol decimal constants):
            // samples 18-dec (`2^60`), 6/8-dec (`2^30`), 21-dec (`2^70`), 15-dec (`2^50`),
            // 24-dec (`2^80`), and 12-dec (`2^40`) within the first 6 probes!
            for shift in [
                60usize, 30, 70, 50, 80, 40, 90, 25, 35, 45, 55, 65, 75, 85, 95, 20, 104, 112,
            ] {
                scale_grid.push(U256::from(1u128 << shift));
            }
        }

        let gate_gas_cap = cfg.gas_per_tx.min(3_000_000);
        let sat_gas_thresh = gate_gas_cap.saturating_sub(500_000);
        let mut sat_upper: Option<U256> = None;

        for sc in scale_grid {
            if let Some(su) = sat_upper {
                if sc >= su {
                    continue;
                }
            }
            let sc_t0 = Instant::now();
            if sc_t0 >= ray_deadline {
                break;
            }
            let scale_deadline = ray_deadline.min(sc_t0 + std::time::Duration::from_millis(500));
            let mut trial = relaxed_seed.clone();
            for &other in &root_holes {
                if other != root_idx {
                    holes[other].write(&mut trial, U256::ZERO);
                }
            }
            root_h.write(&mut trial, HoleVar::pack_mag_sign(sc, neg));
            // Fast 1-call bounded-gas callback-entry gate: prunes saturated/OOG upper scales
            // in <= 30ms instead of burning seconds inside multi-million-gas tick-walking loops.
            if root_is_splice {
                let p = oracle.probe_prefix_capped(&trial, root_step_idx, true, Some(gate_gas_cap));
                if (!p.entered_callback && !p.prefix_ok) || p.target_gas >= sat_gas_thresh {
                    ray_fails_map.entry((root_idx, neg)).or_default().push(sc);
                    if p.target_gas >= sat_gas_thresh {
                        sat_upper = Some(sat_upper.map_or(sc, |cur| cur.min(sc)));
                    }
                    continue;
                }
            }
            if let Some((refined, res)) =
                try_point_with(&trial, Some(root_idx), 20, scale_deadline)
            {
                if res.net_delta_wei > min_profit_wei {
                    return Some(refined);
                }
                if res.net_delta_wei > best_delta {
                    best_delta = res.net_delta_wei;
                    best_root_idx = root_idx;
                    best_scale = sc;
                    best_neg = neg;
                }
            } else {
                ray_fails_map.entry((root_idx, neg)).or_default().push(sc);
            }
        }
    }

    // Final logarithmic (scale-invariant) golden-section refinement around `(best_root_idx, best_scale, best_neg)`.
    // Searching in `ln(s)` distributes probes geometrically across multi-decade brackets `[a, b]`
    // (1 evaluation per step via golden-point reuse, plus monotone upper-infeasibility pruning).
    if !best_scale.is_zero() && Instant::now() < deadline {
        let best_h = &holes[best_root_idx];
        let a_u = (best_scale >> 4usize).max(U256::from(16u64));
        let fail_hi = ray_fails_map
            .get(&(best_root_idx, best_neg))
            .and_then(|v| v.iter().copied().filter(|&s| s > best_scale).min());
        let b_u = fail_hi
            .unwrap_or_else(|| best_scale.saturating_shl(10))
            .min(best_scale.saturating_shl(12))
            .min(upper_bound);

        if b_u > a_u.saturating_add(U256::from(1u64)) {
            let u256_to_ln = |u: U256| -> f64 {
                let v: u128 = u.try_into().unwrap_or(MAX_MAG_PROBE);
                (v.max(1) as f64).ln()
            };
            let ln_to_u256 = |l: f64| -> U256 {
                let v = l.exp().round().clamp(1.0, MAX_MAG_PROBE as f64) as u128;
                U256::from(v)
            };

            let mut a_ln = u256_to_ln(a_u);
            let mut b_ln = u256_to_ln(b_u);
            let mut cached_m1: Option<(f64, I256)> = None;
            let mut cached_m2: Option<(f64, I256)> = None;

            let mut eval_scale = |m_u: U256| -> Result<I256, ConcolicInput> {
                let mut trial = relaxed_seed.clone();
                for &other in &root_holes {
                    if other != best_root_idx {
                        holes[other].write(&mut trial, U256::ZERO);
                    }
                }
                best_h.write(&mut trial, HoleVar::pack_mag_sign(m_u, best_neg));
                let sub_dl = deadline.min(Instant::now() + std::time::Duration::from_millis(550));
                if let Some((refined, res)) =
                    try_point_with(&trial, Some(best_root_idx), 20, sub_dl)
                {
                    if res.net_delta_wei > min_profit_wei {
                        return Err(refined);
                    }
                    Ok(res.net_delta_wei)
                } else {
                    Ok(I256::MIN)
                }
            };

            const INV_PHI: f64 = 0.618_033_988_749_894_9;
            const INV_PHI2: f64 = 0.381_966_011_250_105_1;

            for _ in 0..10 {
                if (b_ln - a_ln) < 1e-3 || Instant::now() >= deadline {
                    break;
                }
                let span = b_ln - a_ln;
                let m1_ln = a_ln + span * INV_PHI2;
                let m2_ln = a_ln + span * INV_PHI;
                let m1_u = ln_to_u256(m1_ln);
                let m2_u = ln_to_u256(m2_ln);

                let d1 = if let Some((c_ln, c_d)) = cached_m1 {
                    if (c_ln - m1_ln).abs() < 1e-6 {
                        c_d
                    } else {
                        match eval_scale(m1_u) {
                            Err(win) => return Some(win),
                            Ok(d) => d,
                        }
                    }
                } else {
                    match eval_scale(m1_u) {
                        Err(win) => return Some(win),
                        Ok(d) => d,
                    }
                };
                if d1 > best_delta {
                    best_delta = d1;
                    best_scale = m1_u;
                }

                // Monotone infeasibility pruning: if `m1 > best_scale` is already infeasible,
                // every `s >= m1` (including `m2`) is infeasible too — shrink `b` straight to `m1`!
                if d1 == I256::MIN && m1_u > best_scale {
                    b_ln = m1_ln;
                    cached_m1 = None;
                    cached_m2 = None;
                    continue;
                }

                if Instant::now() >= deadline {
                    break;
                }

                let d2 = if let Some((c_ln, c_d)) = cached_m2 {
                    if (c_ln - m2_ln).abs() < 1e-6 {
                        c_d
                    } else {
                        match eval_scale(m2_u) {
                            Err(win) => return Some(win),
                            Ok(d) => d,
                        }
                    }
                } else {
                    match eval_scale(m2_u) {
                        Err(win) => return Some(win),
                        Ok(d) => d,
                    }
                };
                if d2 > best_delta {
                    best_delta = d2;
                    best_scale = m2_u;
                }

                if d1 >= d2 {
                    b_ln = m2_ln;
                    cached_m2 = Some((m1_ln, d1));
                    cached_m1 = None;
                } else {
                    a_ln = m1_ln;
                    cached_m1 = Some((m2_ln, d2));
                    cached_m2 = None;
                }
            }
        }
    }

    None
}
