//! Incremental `.lep` State Quotient (`\Sigma_{lep}(J)`) & Tier-0 `ReducedProduct` Algebra Engine.
//!
//! Strictly implements `docs/design.md` §§3.2, 4, and 5.1 directly over `loom-evm v0.21.0`:
//! - [`DivSignRegime`] (`Zero | Lt1 | Eq1 | Gt1`) & [`LepStateQuotient`] (`robdd_cofactor_hash`,
//!   `robdd_cofactor_bits`, `div_regimes`, `div_ratios`) with $O(|\Delta J|)$ incremental evaluation
//!   via [`LepHypergraph`]'s `SlotFamily` dirty-slot inverted indices;
//! - [`Tier0DomainSnapshot`] & [`saturate_tier0_domains`]: grounds a morphism's dominating guards
//!   on concrete state $J$, saturates `loom_evm::reason::product::ReducedProduct`
//!   (`TNum × Interval × DstClosure × ScopedZone`), discovers `DstClosure` register unifications,
//!   and emits compact `RoundingDir` kink seeds (`0, 1, den-1, den, den+1`).

use std::collections::{BTreeMap, HashMap};

use alloy_primitives::U256;
use loom_evm::ep::graph::Graph;
use loom_evm::reason::dst::SigOp;
use loom_evm::reason::interval::{
    big_to_word, equality_bound, order_bound, unsigned_big, word_max, Range,
};
use loom_evm::reason::product::ReducedProduct;
use loom_evm::term::eval::{Environment, EvalError, Value};
use loom_evm::term::model::{BinaryOp, CopySource, MemoryChain, StorageChain, Term, UnaryOp};
use loom_evm::term::tnum::{low_bit_mask_width, TNum};
use loom_evm::term::InputKind;
use loom_evm::word::Word;
use num_bigint::BigInt;
use num_traits::One;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::hypergraph::{
    classify_slot_family, deref_term, u256_to_word, word_to_u256, LepHypergraph, SlotFamilyId,
    SlotFamilyKind,
};
use crate::loader::AnalysisBundle;

/// Four-way discrete division magnitude regime (`docs/design.md` §3.2):
/// - `Zero`: `num == 0` (or `den == 0` in EVM)
/// - `Lt1`: `0 < |num| < |den|`
/// - `Eq1`: `|num| == |den| > 0`
/// - `Gt1`: `|num| > |den| > 0`
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub enum DivSignRegime {
    #[default]
    Zero,
    Lt1,
    Eq1,
    Gt1,
}

impl DivSignRegime {
    /// Classifies `(num, den)` under EVM unsigned (`Div`) or two's-complement signed (`SDiv`)
    /// semantics into `(DivSignRegime, ratio_f64)`.
    pub fn classify(num: U256, den: U256, is_signed: bool) -> (Self, f64) {
        if num.is_zero() || den.is_zero() {
            return (Self::Zero, 0.0);
        }
        if !is_signed {
            let regime = if num < den {
                Self::Lt1
            } else if num == den {
                Self::Eq1
            } else {
                Self::Gt1
            };
            let ratio = u256_to_f64(num) / u256_to_f64(den);
            (regime, sanitize_ratio(ratio))
        } else {
            let (n_neg, n_mag) = signed_magnitude(num);
            let (d_neg, d_mag) = signed_magnitude(den);
            if n_mag.is_zero() || d_mag.is_zero() {
                return (Self::Zero, 0.0);
            }
            let regime = if n_mag < d_mag {
                Self::Lt1
            } else if n_mag == d_mag {
                Self::Eq1
            } else {
                Self::Gt1
            };
            let sign = if n_neg ^ d_neg { -1.0 } else { 1.0 };
            let ratio = sign * (u256_to_f64(n_mag) / u256_to_f64(d_mag));
            (regime, sanitize_ratio(ratio))
        }
    }

    /// Compact numeric encoding (`0..=3`) for dynamic MPNN feature heads.
    #[inline]
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::Lt1 => 1,
            Self::Eq1 => 2,
            Self::Gt1 => 3,
        }
    }
}

/// Zero-copy trait abstracting concrete EVM world/checkpoint state `J` for incremental
/// `.lep` guard/division evaluation and Tier-0 `ReducedProduct` grounding.
pub trait ConcreteStateView {
    /// Persistent contract storage read `SLOAD(slot)` on `contract_id`.
    fn storage(&self, contract_id: u32, slot: U256) -> U256;

    /// EIP-1153 transient storage read `TLOAD(slot)` on `contract_id`.
    fn transient(&self, _contract_id: u32, _slot: U256) -> U256 {
        U256::ZERO
    }

    /// Native ETH balance of `contract_id` in wei.
    fn balance(&self, _contract_id: u32) -> U256 {
        U256::ZERO
    }

    /// Current `block.timestamp`.
    fn timestamp(&self) -> u64 {
        0
    }

    /// Current `block.number`.
    fn block_number(&self) -> u64 {
        0
    }

    /// Active caller address (`msg.sender`); `[0u8; 20]` leaves `Caller` symbolic in Tier-0.
    fn caller(&self) -> [u8; 20] {
        [0u8; 20]
    }

    /// Contract address for `contract_id` (defaults to `bundle.contracts[contract_id].address`).
    fn contract_address(&self, _contract_id: u32) -> Option<[u8; 20]> {
        None
    }
}

impl<T: ConcreteStateView + ?Sized> ConcreteStateView for &T {
    fn storage(&self, contract_id: u32, slot: U256) -> U256 {
        (*self).storage(contract_id, slot)
    }
    fn transient(&self, contract_id: u32, slot: U256) -> U256 {
        (*self).transient(contract_id, slot)
    }
    fn balance(&self, contract_id: u32) -> U256 {
        (*self).balance(contract_id)
    }
    fn timestamp(&self) -> u64 {
        (*self).timestamp()
    }
    fn block_number(&self) -> u64 {
        (*self).block_number()
    }
    fn caller(&self) -> [u8; 20] {
        (*self).caller()
    }
    fn contract_address(&self, contract_id: u32) -> Option<[u8; 20]> {
        (*self).contract_address(contract_id)
    }
}

impl ConcreteStateView for BTreeMap<(u32, U256), U256> {
    fn storage(&self, contract_id: u32, slot: U256) -> U256 {
        self.get(&(contract_id, slot)).copied().unwrap_or(U256::ZERO)
    }
}

impl ConcreteStateView for FxHashMap<(u32, U256), U256> {
    fn storage(&self, contract_id: u32, slot: U256) -> U256 {
        self.get(&(contract_id, slot)).copied().unwrap_or(U256::ZERO)
    }
}

impl ConcreteStateView for HashMap<(u32, U256), U256> {
    fn storage(&self, contract_id: u32, slot: U256) -> U256 {
        self.get(&(contract_id, slot)).copied().unwrap_or(U256::ZERO)
    }
}

/// Owned concrete EVM state snapshot convenient for tests and checkpoint serialization.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ConcreteStateSnapshot {
    pub storage: BTreeMap<(u32, U256), U256>,
    pub transient: BTreeMap<(u32, U256), U256>,
    pub balances: BTreeMap<u32, U256>,
    pub timestamp: u64,
    pub block_number: u64,
    pub caller: [u8; 20],
}

impl ConcreteStateSnapshot {
    pub fn set_storage(&mut self, contract_id: u32, slot: U256, value: U256) {
        self.storage.insert((contract_id, slot), value);
    }

    pub fn set_transient(&mut self, contract_id: u32, slot: U256, value: U256) {
        self.transient.insert((contract_id, slot), value);
    }

    pub fn set_balance(&mut self, contract_id: u32, wei: U256) {
        self.balances.insert(contract_id, wei);
    }
}

impl ConcreteStateView for ConcreteStateSnapshot {
    fn storage(&self, contract_id: u32, slot: U256) -> U256 {
        self.storage
            .get(&(contract_id, slot))
            .copied()
            .unwrap_or(U256::ZERO)
    }

    fn transient(&self, contract_id: u32, slot: U256) -> U256 {
        self.transient
            .get(&(contract_id, slot))
            .copied()
            .unwrap_or(U256::ZERO)
    }

    fn balance(&self, contract_id: u32) -> U256 {
        self.balances.get(&contract_id).copied().unwrap_or(U256::ZERO)
    }

    fn timestamp(&self) -> u64 {
        self.timestamp
    }

    fn block_number(&self) -> u64 {
        self.block_number
    }

    fn caller(&self) -> [u8; 20] {
        self.caller
    }
}

/// Delta report returned by incremental [`LepStateQuotient`] updates.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct DirtyEvalSummary {
    /// `SlotFamilyId`s affected by the concrete dirty slots.
    pub touched_slot_families: Vec<SlotFamilyId>,
    /// `FrontierGuardNode` indices whose ROBDD cofactor satisfaction bit flipped.
    pub flipped_guards: Vec<u32>,
    /// `DivTermSpec` indices whose `DivSignRegime` or `div_ratio` changed.
    pub changed_divs: Vec<u32>,
}

/// `.lep` semantic state quotient `\Sigma_{lep}(J) = (ROBDD_cofactor_mask(J), div_sign_regime(J))`
/// paired with exact per-division ratios `r_m(J)` for the 2-Slot Pareto-Extremal Archive.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LepStateQuotient {
    pub robdd_cofactor_hash: u64,
    pub robdd_cofactor_bits: Vec<u64>,
    pub div_regimes: Vec<DivSignRegime>,
    pub div_ratios: Vec<f64>,
}

impl LepStateQuotient {
    /// Evaluates every frontier guard and `DivTermSpec` from scratch against concrete state `state`.
    pub fn evaluate_full<S: ConcreteStateView>(
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
        state: &S,
    ) -> Self {
        let num_guards = hg.frontier_guards.len();
        let num_words = num_guards.div_ceil(64);
        let mut bits = vec![0u64; num_words];

        for g_idx in 0..num_guards {
            if eval_frontier_guard_feasible(hg, bundle, g_idx, state) {
                bits[g_idx / 64] |= 1u64 << (g_idx % 64);
            }
        }

        let num_divs = hg.div_terms.len();
        let mut div_regimes = Vec::with_capacity(num_divs);
        let mut div_ratios = Vec::with_capacity(num_divs);
        for d_idx in 0..num_divs {
            let (regime, ratio) = eval_div_term(hg, bundle, d_idx, state);
            div_regimes.push(regime);
            div_ratios.push(ratio);
        }

        let robdd_cofactor_hash = hash_u64_slice(&bits);
        Self {
            robdd_cofactor_hash,
            robdd_cofactor_bits: bits,
            div_regimes,
            div_ratios,
        }
    }

    /// CoW-friendly $O(|\Delta J|)$ incremental update: clones `self` and re-evaluates ONLY
    /// frontier guards and `DivTermSpec`s indexed by the dirty `(contract_id, slot, is_transient)`
    /// slots through `hg.slot_to_guards` and `hg.slot_to_divs`.
    pub fn update_incremental<S: ConcreteStateView>(
        &self,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
        state: &S,
        dirty_slots: &[(u32, U256, bool)],
    ) -> (Self, DirtyEvalSummary) {
        let mut next = self.clone();
        let summary = next.apply_dirty_slots(hg, bundle, state, dirty_slots);
        (next, summary)
    }

    /// In-place $O(|\Delta J|)$ incremental update for dirty storage/transient slots.
    pub fn apply_dirty_slots<S: ConcreteStateView>(
        &mut self,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
        state: &S,
        dirty_slots: &[(u32, U256, bool)],
    ) -> DirtyEvalSummary {
        self.apply_dirty_slots_and_balances(hg, bundle, state, dirty_slots, &[])
    }

    /// In-place $O(|\Delta J|)$ incremental update for dirty storage/transient slots AND dirty ETH balances.
    pub fn apply_dirty_slots_and_balances<S: ConcreteStateView>(
        &mut self,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
        state: &S,
        dirty_slots: &[(u32, U256, bool)],
        dirty_balance_contracts: &[u32],
    ) -> DirtyEvalSummary {
        let mut summary = DirtyEvalSummary::default();
        let mut dirty_families: FxHashSet<SlotFamilyId> = FxHashSet::default();
        let mut dirty_guards: FxHashSet<u32> = FxHashSet::default();
        let mut dirty_divs: FxHashSet<u32> = FxHashSet::default();

        for &(contract_id, slot, is_transient) in dirty_slots {
            for sf in hg.matching_slot_families(contract_id, slot, is_transient) {
                if dirty_families.insert(sf) {
                    summary.touched_slot_families.push(sf);
                    let idx = sf.0 as usize;
                    if let Some(gs) = hg.slot_to_guards.get(idx) {
                        dirty_guards.extend(gs.iter().copied());
                    }
                    if let Some(ds) = hg.slot_to_divs.get(idx) {
                        dirty_divs.extend(ds.iter().copied());
                    }
                }
            }
        }
        for &contract_id in dirty_balance_contracts {
            if let Some(sf) = hg.balance_slot_family(contract_id) {
                if dirty_families.insert(sf) {
                    summary.touched_slot_families.push(sf);
                    let idx = sf.0 as usize;
                    if let Some(gs) = hg.slot_to_guards.get(idx) {
                        dirty_guards.extend(gs.iter().copied());
                    }
                    if let Some(ds) = hg.slot_to_divs.get(idx) {
                        dirty_divs.extend(ds.iter().copied());
                    }
                }
            }
        }

        // Ensure buffers are sized properly (in case called on a default quotient).
        let needed_words = hg.frontier_guards.len().div_ceil(64);
        if self.robdd_cofactor_bits.len() < needed_words {
            self.robdd_cofactor_bits.resize(needed_words, 0);
        }
        if self.div_regimes.len() < hg.div_terms.len() {
            self.div_regimes
                .resize(hg.div_terms.len(), DivSignRegime::Zero);
        }
        if self.div_ratios.len() < hg.div_terms.len() {
            self.div_ratios.resize(hg.div_terms.len(), 0.0);
        }

        let mut sorted_guards: Vec<u32> = dirty_guards.into_iter().collect();
        sorted_guards.sort_unstable();
        for g_id in sorted_guards {
            let g_idx = g_id as usize;
            let old_sat = self.guard_satisfied(g_idx);
            let new_sat = eval_frontier_guard_feasible(hg, bundle, g_idx, state);
            if old_sat != new_sat {
                let word = &mut self.robdd_cofactor_bits[g_idx / 64];
                let mask = 1u64 << (g_idx % 64);
                if new_sat {
                    *word |= mask;
                } else {
                    *word &= !mask;
                }
                summary.flipped_guards.push(g_id);
            }
        }

        let mut sorted_divs: Vec<u32> = dirty_divs.into_iter().collect();
        sorted_divs.sort_unstable();
        for d_id in sorted_divs {
            let d_idx = d_id as usize;
            let (new_regime, new_ratio) = eval_div_term(hg, bundle, d_idx, state);
            let changed = self.div_regimes[d_idx] != new_regime
                || (self.div_ratios[d_idx] - new_ratio).abs() > 1e-12;
            if changed {
                self.div_regimes[d_idx] = new_regime;
                self.div_ratios[d_idx] = new_ratio;
                summary.changed_divs.push(d_id);
            }
        }

        if !summary.flipped_guards.is_empty() {
            self.robdd_cofactor_hash = hash_u64_slice(&self.robdd_cofactor_bits);
        }
        summary
    }

    /// Returns whether frontier guard `guard_idx` is satisfied/feasible under this state quotient.
    #[inline]
    pub fn guard_satisfied(&self, guard_idx: usize) -> bool {
        self.robdd_cofactor_bits
            .get(guard_idx / 64)
            .is_some_and(|&w| (w & (1u64 << (guard_idx % 64))) != 0)
    }

    /// Returns a boolean mask (length `num_guards`) where entry `i` is `true` iff guard `i` is
    /// currently unsatisfied (`false` in `robdd_cofactor_bits`), ready for
    /// [`LepHypergraph::shortest_causal_hop_distances_with_state`].
    pub fn unsatisfied_guard_mask(&self, num_guards: usize) -> Vec<bool> {
        (0..num_guards).map(|i| !self.guard_satisfied(i)).collect()
    }

    /// Canonical discrete equivalence key `(robdd_cofactor_hash, div_regimes)` for the
    /// 2-Slot Pareto-Extremal Archive (`docs/design.md` §3.2).
    pub fn quotient_key(&self) -> (u64, Vec<DivSignRegime>) {
        (self.robdd_cofactor_hash, self.div_regimes.clone())
    }

    /// Recomputes `robdd_cofactor_hash` from `robdd_cofactor_bits`.
    pub fn recompute_hash(&mut self) {
        self.robdd_cofactor_hash = hash_u64_slice(&self.robdd_cofactor_bits);
    }
}

// ---------------------------------------------------------------------------
// Tier-0 ReducedProduct Domain Saturation & Kink Seed Generation
// ---------------------------------------------------------------------------

/// Saturated `ReducedProduct` domain for one 32-byte calldata parameter word (`4 + 32 * param_idx`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ParamDomain {
    pub param_idx: usize,
    pub calldata_offset: u64,
    pub min: U256,
    pub max: U256,
    pub exact: Option<U256>,
    pub tnum_value: U256,
    pub tnum_mask: U256,
    pub is_signed: bool,
    pub equals_caller: bool,
    pub equals_this: bool,
    pub not_equal: Vec<U256>,
}

/// Output of Tier-0 algebraic saturation over a morphism's dominating guards grounded on state `J`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Tier0DomainSnapshot {
    pub morphism_id: u32,
    pub is_unsat: bool,
    pub param_bounds: Vec<ParamDomain>,
    pub kink_seeds: Vec<Vec<U256>>,
    /// Deterministic `DstClosure` unifications: `(param_idx, register_id)` matching an entry in
    /// `observed_registers` (or `SlotFamilyId.0` if equal to a grounded storage slot class).
    pub register_bindings: Vec<(usize, u32)>,
    pub call_value_bounds: (U256, U256),
}

/// Applies `loom_evm::reason::product::ReducedProduct` (`TNum × Interval × DstClosure × ScopedZone`)
/// over morphism `morphism_id`'s dominating guards grounded on concrete state `state` and
/// `observed_registers: &[(register_id, value)]`.
pub fn saturate_tier0_domains<S: ConcreteStateView>(
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    morphism_id: u32,
    state: &S,
    observed_registers: &[(u32, U256)],
) -> Tier0DomainSnapshot {
    let Some(morphism) = hg.morphisms.get(morphism_id as usize) else {
        return Tier0DomainSnapshot {
            morphism_id,
            is_unsat: true,
            param_bounds: Vec::new(),
            kink_seeds: Vec::new(),
            register_bindings: Vec::new(),
            call_value_bounds: (U256::ZERO, U256::ZERO),
        };
    };
    let contract_id = morphism.contract_id;
    let unit = &bundle.contracts[contract_id as usize];
    let graph = unit.program.graph();
    let contract_addr = state.contract_address(contract_id).unwrap_or(unit.address);

    let mut interner = GroundedInterner::new(graph, contract_id, contract_addr, state);
    let mut product = ReducedProduct::new();
    let mut neq_consts: BTreeMap<u32, Vec<Word>> = BTreeMap::new();
    let mut signed_params: FxHashSet<usize> = FxHashSet::default();

    // Seed built-in EVM environment facts.
    let caller_id = interner.intern(&Term::Caller);
    if state.caller() != [0u8; 20] {
        product.assert_const(caller_id, addr_to_word(state.caller()));
    } else {
        product.assert_tnum(caller_id, TNum::ADDRESS);
    }
    let this_id = interner.intern(&Term::Env {
        kind: InputKind::Address,
        index: None,
    });
    if contract_addr != [0u8; 20] {
        product.assert_const(this_id, addr_to_word(contract_addr));
    } else {
        product.assert_tnum(this_id, TNum::ADDRESS);
    }
    let ts_id = interner.intern(&Term::Env {
        kind: InputKind::Timestamp,
        index: None,
    });
    if state.timestamp() != 0 {
        product.assert_const(ts_id, Word::from_u64(state.timestamp()));
    }
    let bn_id = interner.intern(&Term::Env {
        kind: InputKind::Number,
        index: None,
    });
    if state.block_number() != 0 {
        product.assert_const(bn_id, Word::from_u64(state.block_number()));
    }

    let call_value_id = interner.intern(&Term::CallValue);
    product.ensure(call_value_id);

    // Register observed registers as constant nodes in `ReducedProduct` so `DstClosure`
    // automatically merges any calldata parameter constrained to equal an observed value!
    let mut register_term_ids: Vec<(u32, u32, U256)> = Vec::with_capacity(observed_registers.len());
    for &(reg_id, reg_val) in observed_registers {
        let tid = interner.alloc_synthetic_id();
        product.assert_const(tid, u256_to_word(reg_val));
        register_term_ids.push((reg_id, tid, reg_val));
    }

    // Assert every dominating frontier guard of this morphism into `ReducedProduct`.
    for &fg_id in &morphism.frontier_guards {
        let Some(fg) = hg.frontier_guards.get(fg_id as usize) else {
            continue;
        };
        let cond = &hg.guard_cond_terms[fg_id as usize];
        assert_grounded_guard(
            &mut interner,
            &mut product,
            &mut neq_consts,
            &mut signed_params,
            cond,
            fg.polarity,
            0,
        );
    }

    product.saturate();

    // Check explicit `x != c` contradictions after Nelson-Oppen fixpoint saturation.
    let mut is_unsat = product.is_unsat();
    if !is_unsat {
        for (&id, forbidden) in &neq_consts {
            if let Some(exact) = product.const_of(id) {
                if forbidden.contains(&exact) {
                    is_unsat = true;
                    break;
                }
            }
        }
    }

    // Extract call_value bounds.
    let cv_range = product.range_of(call_value_id);
    let cv_min = big_to_word(&cv_range.lo)
        .map(word_to_u256)
        .unwrap_or(U256::ZERO);
    let cv_max = big_to_word(&cv_range.hi)
        .map(word_to_u256)
        .unwrap_or(U256::MAX);

    let caller_rep = product.dst.find_const(caller_id);
    let this_rep = product.dst.find_const(this_id);

    // Determine parameter count (`abi_words` and any calldata word touched in guards).
    let max_guard_param = interner
        .calldata_word_ids
        .keys()
        .filter(|&&off| off >= 4)
        .map(|&off| ((off - 4) / 32) as usize + 1)
        .max()
        .unwrap_or(0);
    let num_params = morphism.abi_words.max(max_guard_param);

    let mut param_bounds = Vec::with_capacity(num_params);
    let mut register_bindings: Vec<(usize, u32)> = Vec::new();

    for param_idx in 0..num_params {
        let offset = 4u64 + (param_idx as u64) * 32;
        if let Some(&wid) = interner.calldata_word_ids.get(&offset) {
            let rep = product.dst.find_const(wid);
            let tnum = product.tnum_of(wid);
            let range = product.range_of(wid);
            let exact = product.const_of(wid).map(word_to_u256);
            let min = big_to_word(&range.lo)
                .map(word_to_u256)
                .unwrap_or(U256::ZERO);
            let max = big_to_word(&range.hi)
                .map(word_to_u256)
                .unwrap_or(U256::MAX);

            let mut not_equal = Vec::new();
            for &member in product.dst.class_members(rep) {
                if let Some(list) = neq_consts.get(&member) {
                    for w in list {
                        let u = word_to_u256(*w);
                        if !not_equal.contains(&u) {
                            not_equal.push(u);
                        }
                    }
                }
            }

            // Discover `DstClosure` register bindings: first check observed registers, then
            // fall back to grounded storage `SlotFamilyId`s in the same equivalence class.
            let mut matched_reg = false;
            for &(reg_id, reg_tid, _) in &register_term_ids {
                if product.dst.find_const(reg_tid) == rep {
                    register_bindings.push((param_idx, reg_id));
                    matched_reg = true;
                    break;
                }
            }
            if !matched_reg {
                for (&sto_tid, &sf_kind) in &interner.storage_term_slots {
                    if product.dst.find_const(sto_tid) == rep {
                        if let Some(sf_node) = hg
                            .slot_families
                            .iter()
                            .find(|sf| sf.contract_id == contract_id && sf.kind == sf_kind)
                        {
                            register_bindings.push((param_idx, sf_node.id.0));
                            break;
                        }
                    }
                }
            }

            param_bounds.push(ParamDomain {
                param_idx,
                calldata_offset: offset,
                min,
                max,
                exact,
                tnum_value: word_to_u256(tnum.value),
                tnum_mask: word_to_u256(tnum.mask),
                is_signed: signed_params.contains(&param_idx),
                equals_caller: rep == caller_rep,
                equals_this: rep == this_rep,
                not_equal,
            });
        } else {
            param_bounds.push(ParamDomain {
                param_idx,
                calldata_offset: offset,
                min: U256::ZERO,
                max: U256::MAX,
                exact: None,
                tnum_value: U256::ZERO,
                tnum_mask: U256::MAX,
                is_signed: signed_params.contains(&param_idx),
                equals_caller: false,
                equals_this: false,
                not_equal: Vec::new(),
            });
        }
    }

    let kink_seeds = if is_unsat {
        Vec::new()
    } else {
        synthesize_kink_seeds(hg, bundle, morphism_id, state, &param_bounds)
    };

    Tier0DomainSnapshot {
        morphism_id,
        is_unsat,
        param_bounds,
        kink_seeds,
        register_bindings,
        call_value_bounds: (cv_min, cv_max),
    }
}

/// Generates compact deterministic Tier-0 parameter seed vectors (`Vec<U256>` of length
/// `param_bounds.len()`) combining:
/// 1. `DstClosure` exact/lower/interior/upper domain witnesses;
/// 2. `RoundingDir` division truncation kink coordinates (`0, 1, den-1, den, den+1`, `2*den±1`)
///    evaluated from active `DivTermSpec` denominators on concrete state `J`.
fn synthesize_kink_seeds<S: ConcreteStateView>(
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    morphism_id: u32,
    state: &S,
    param_bounds: &[ParamDomain],
) -> Vec<Vec<U256>> {
    if param_bounds.is_empty() {
        return vec![Vec::new()];
    }
    let morphism = &hg.morphisms[morphism_id as usize];
    let contract_id = morphism.contract_id;
    let unit = &bundle.contracts[contract_id as usize];
    let graph = unit.program.graph();
    let contract_addr = state.contract_address(contract_id).unwrap_or(unit.address);

    // Collect concrete denominators from active `DivTermSpec`s on this contract.
    let mut div_kinks: Vec<U256> = Vec::new();
    let env = StateViewEnv::new(graph, state, contract_id, contract_addr, true);

    // Prioritize DivTermSpecs connected to this morphism's read/write slots, then any on the contract.
    let mut candidate_divs: Vec<u32> = Vec::new();
    for &sf in morphism.reads.iter().chain(morphism.writes.iter()) {
        if let Some(ds) = hg.slot_to_divs.get(sf.0 as usize) {
            for &did in ds {
                if !candidate_divs.contains(&did) {
                    candidate_divs.push(did);
                }
            }
        }
    }
    if candidate_divs.is_empty() {
        for div in &hg.div_terms {
            if div.contract_id == contract_id {
                candidate_divs.push(div.id);
                if candidate_divs.len() >= 8 {
                    break;
                }
            }
        }
    }

    for did in candidate_divs {
        let (_, den_t) = &hg.div_operand_terms[did as usize];
        if let Some(Value::Word(den_w)) = eval_term_dag_memo(den_t, &env) {
            let den = word_to_u256(den_w);
            if !den.is_zero() {
                // Core RoundingDir kink coordinates: {0, 1, den - 1, den, den + 1}
                let coords = [
                    U256::ZERO,
                    U256::from(1u64),
                    den.saturating_sub(U256::from(1u64)),
                    den,
                    den.saturating_add(U256::from(1u64)),
                ];
                for c in coords {
                    if !div_kinks.contains(&c) {
                        div_kinks.push(c);
                    }
                }
            }
        }
    }

    // Build base feasible witness vector (respecting exact/TNum/min/max/not_equal).
    let base_lo: Vec<U256> = param_bounds.iter().map(|p| pick_param_val(p, 0)).collect();
    let base_mid: Vec<U256> = param_bounds.iter().map(|p| pick_param_val(p, 1)).collect();
    let base_hi: Vec<U256> = param_bounds.iter().map(|p| pick_param_val(p, 2)).collect();

    let mut seeds: Vec<Vec<U256>> = Vec::new();
    for s in [base_lo.clone(), base_mid, base_hi] {
        if !seeds.contains(&s) {
            seeds.push(s);
        }
    }

    // Inject RoundingDir kink coordinates into each free (non-exact) parameter slot.
    const MAX_SEEDS: usize = 24;
    for kink in div_kinks {
        if seeds.len() >= MAX_SEEDS {
            break;
        }
        for (idx, p) in param_bounds.iter().enumerate() {
            if p.exact.is_some() {
                continue;
            }
            if let Some(proj) = project_candidate_into_domain(p, kink) {
                let mut vec = base_lo.clone();
                vec[idx] = proj;
                if !seeds.contains(&vec) {
                    seeds.push(vec);
                    if seeds.len() >= MAX_SEEDS {
                        break;
                    }
                }
            }
        }
    }

    seeds
}

fn pick_param_val(p: &ParamDomain, mode: u8) -> U256 {
    if let Some(exact) = p.exact {
        return exact;
    }
    let raw = match mode {
        0 => {
            if p.not_equal.contains(&p.min) && p.min < p.max {
                p.min + U256::from(1u64)
            } else {
                p.min
            }
        }
        1 => {
            if p.min < p.max {
                p.min + U256::from(1u64)
            } else {
                p.min
            }
        }
        _ => {
            let cap = U256::from(1_000_000u64);
            if p.max > cap && p.min < cap {
                cap
            } else if p.not_equal.contains(&p.max) && p.max > p.min {
                p.max - U256::from(1u64)
            } else {
                p.max
            }
        }
    };
    project_candidate_into_domain(p, raw).unwrap_or(p.min)
}

fn project_candidate_into_domain(p: &ParamDomain, candidate: U256) -> Option<U256> {
    if let Some(exact) = p.exact {
        return (candidate == exact).then_some(exact);
    }
    let clamped = candidate.clamp(p.min, p.max);
    let projected = (clamped & p.tnum_mask) | p.tnum_value;
    if projected < p.min || projected > p.max {
        return None;
    }
    if p.not_equal.contains(&projected) {
        if projected < p.max {
            let bumped = ((projected + U256::from(1u64)) & p.tnum_mask) | p.tnum_value;
            if bumped >= p.min && bumped <= p.max && !p.not_equal.contains(&bumped) {
                return Some(bumped);
            }
        }
        return None;
    }
    Some(projected)
}

// ---------------------------------------------------------------------------
// Guard & Division Evaluation against `ConcreteStateView`
// ---------------------------------------------------------------------------

fn eval_frontier_guard_feasible<S: ConcreteStateView>(
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    guard_idx: usize,
    state: &S,
) -> bool {
    let fg = &hg.frontier_guards[guard_idx];
    let unit = &bundle.contracts[fg.contract_id as usize];
    let graph = unit.program.graph();
    let cond = &hg.guard_cond_terms[guard_idx];
    let contract_addr = state
        .contract_address(fg.contract_id)
        .unwrap_or(unit.address);

    // Fast path: if guard has no free transaction input (`Calldata`/`CallValue`/`ReturnData`),
    // evaluate it concretely in O(|V_DAG|) with DAG-memoized `eval_term_dag_memo`.
    if !term_has_free_tx_inputs(graph, cond, state.caller() == [0u8; 20]) {
        let env = StateViewEnv::new(graph, state, fg.contract_id, contract_addr, false);
        if let Some(Value::Word(w)) = eval_term_dag_memo(cond, &env) {
            return (!w.is_zero()) == fg.polarity;
        }
    }

    // Symbolic path: ground concrete storage/transient/balance/env leaves into `ReducedProduct`
    // and check feasibility (`!is_unsat`).
    let mut interner = GroundedInterner::new(graph, fg.contract_id, contract_addr, state);
    let mut product = ReducedProduct::new();
    let mut neq_consts = BTreeMap::new();
    let mut signed_params = FxHashSet::default();
    if state.caller() != [0u8; 20] {
        let cid = interner.intern(&Term::Caller);
        product.assert_const(cid, addr_to_word(state.caller()));
    }
    assert_grounded_guard(
        &mut interner,
        &mut product,
        &mut neq_consts,
        &mut signed_params,
        cond,
        fg.polarity,
        0,
    );
    product.saturate();
    if product.is_unsat() {
        return false;
    }
    for (&id, forbidden) in &neq_consts {
        if let Some(exact) = product.const_of(id) {
            if forbidden.contains(&exact) {
                return false;
            }
        }
    }
    true
}

fn eval_div_term<S: ConcreteStateView>(
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    div_idx: usize,
    state: &S,
) -> (DivSignRegime, f64) {
    let spec = &hg.div_terms[div_idx];
    let unit = &bundle.contracts[spec.contract_id as usize];
    let graph = unit.program.graph();
    let contract_addr = state
        .contract_address(spec.contract_id)
        .unwrap_or(unit.address);
    let (num_t, den_t) = &hg.div_operand_terms[div_idx];

    // Use unit-probe calldata (`1` per word) so linear-in-x share formulas `x * supply / assets`
    // evaluate to the exact unit exchange rate `supply / assets` instead of degenerating to `0`.
    let env = StateViewEnv::new(graph, state, spec.contract_id, contract_addr, true);
    let num = match eval_term_dag_memo(num_t, &env) {
        Some(Value::Word(w)) => word_to_u256(w),
        _ => return (DivSignRegime::Zero, 0.0),
    };
    let den = match eval_term_dag_memo(den_t, &env) {
        Some(Value::Word(w)) => word_to_u256(w),
        _ => return (DivSignRegime::Zero, 0.0),
    };
    DivSignRegime::classify(num, den, spec.is_signed)
}

fn term_has_free_tx_inputs(graph: &Graph, root: &Term, caller_is_symbolic: bool) -> bool {
    let mut visited = FxHashSet::default();
    term_has_free_tx_inputs_rec(graph, root, caller_is_symbolic, &mut visited, 0)
}

fn term_has_free_tx_inputs_rec(
    graph: &Graph,
    term: &Term,
    caller_is_symbolic: bool,
    visited: &mut FxHashSet<u32>,
    depth: u32,
) -> bool {
    if depth > 40 {
        return true;
    }
    match term {
        Term::Ref { id } => {
            if !visited.insert(*id) {
                return false;
            }
            graph.terms.get(id).is_some_and(|inner| {
                term_has_free_tx_inputs_rec(graph, inner, caller_is_symbolic, visited, depth + 1)
            })
        }
        Term::CalldataWord { .. }
        | Term::Calldata { .. }
        | Term::CalldataAt { .. }
        | Term::CalldataSize
        | Term::CallValue
        | Term::ReturnData { .. }
        | Term::ReturnDataSize { .. }
        | Term::CallOk { .. }
        | Term::CreatedAddress { .. }
        | Term::Formal { .. }
        | Term::ApplyValue { .. }
        | Term::LoopVar { .. } => true,
        Term::Caller | Term::Origin => caller_is_symbolic,
        Term::Env { kind, .. } => matches!(
            kind,
            InputKind::CallData | InputKind::CallDataSize | InputKind::CallValue
        ) || (caller_is_symbolic && matches!(kind, InputKind::Caller | InputKind::Origin)),
        _ => loom_evm::term::views::children(term).into_iter().any(|c| {
            term_has_free_tx_inputs_rec(graph, c, caller_is_symbolic, visited, depth + 1)
        }),
    }
}

// ---------------------------------------------------------------------------
// Zero-Copy `loom_evm::term::eval::Environment` over `ConcreteStateView`
// ---------------------------------------------------------------------------

/// Pre-built 516-byte calldata buffer (`4` zero selector bytes + `16` big-endian `1` words)
/// for zero-allocation unit probing of `DivTermSpec` expressions.
const UNIT_PROBE_CALLDATA: [u8; 516] = {
    let mut buf = [0u8; 516];
    let mut i = 0;
    while i < 16 {
        buf[4 + i * 32 + 31] = 1;
        i += 1;
    }
    buf
};

struct StateViewEnv<'a, S: ConcreteStateView> {
    graph: &'a Graph,
    state: &'a S,
    contract_id: u32,
    contract_addr_word: Word,
    unit_probe: bool,
    loop_bindings: BTreeMap<u32, Word>,
}

impl<S: ConcreteStateView> Clone for StateViewEnv<'_, S> {
    fn clone(&self) -> Self {
        Self {
            graph: self.graph,
            state: self.state,
            contract_id: self.contract_id,
            contract_addr_word: self.contract_addr_word,
            unit_probe: self.unit_probe,
            loop_bindings: self.loop_bindings.clone(),
        }
    }
}

impl<'a, S: ConcreteStateView> StateViewEnv<'a, S> {
    fn new(
        graph: &'a Graph,
        state: &'a S,
        contract_id: u32,
        contract_addr: [u8; 20],
        unit_probe: bool,
    ) -> Self {
        Self {
            graph,
            state,
            contract_id,
            contract_addr_word: addr_to_word(contract_addr),
            unit_probe,
            loop_bindings: BTreeMap::new(),
        }
    }

    fn resolve_memory_chain(
        &self,
        chain: &MemoryChain,
        address: Word,
        length: Word,
        memo: &mut FxHashMap<u32, Option<Value>>,
        budget: &mut usize,
    ) -> Result<Vec<u8>, EvalError> {
        let len = length
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= 65536)
            .ok_or_else(|| EvalError::Unsupported("memory read length out of bounds".into()))?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let base = address
            .as_u64()
            .ok_or_else(|| EvalError::Unsupported("memory address > u64".into()))?;
        let mut out = vec![0u8; len];
        self.fill_mem(chain, base, &mut out, memo, budget, 0)?;
        Ok(out)
    }

    fn fill_mem(
        &self,
        chain: &MemoryChain,
        base: u64,
        out: &mut [u8],
        memo: &mut FxHashMap<u32, Option<Value>>,
        budget: &mut usize,
        depth: u32,
    ) -> Result<(), EvalError> {
        if depth > 32 || out.is_empty() || *budget == 0 {
            return Ok(());
        }
        *budget -= 1;
        match chain {
            MemoryChain::Ref { id } => {
                let target = self
                    .graph
                    .memory_chains
                    .get(id)
                    .ok_or_else(|| EvalError::MissingValue(format!("memory chain {id}")))?;
                self.fill_mem(target, base, out, memo, budget, depth + 1)
            }
            MemoryChain::Zero | MemoryChain::Boundary | MemoryChain::Apply { .. } => Ok(()),
            MemoryChain::Write {
                parent,
                address,
                length,
                value,
            } => {
                self.fill_mem(parent, base, out, memo, budget, depth + 1)?;
                let w_addr = eval_dag_word(address, self, memo, budget, depth + 1)
                    .and_then(Word::as_u64)
                    .ok_or_else(|| EvalError::Unsupported("mem write addr > u64".into()))?;
                let val_bytes = match eval_dag_rec(value, self, memo, budget, depth + 1)
                    .ok_or_else(|| EvalError::MissingValue("mem write value".into()))?
                {
                    Value::Word(w) => {
                        let start = 32usize.saturating_sub(*length as usize);
                        w.0[start..].to_vec()
                    }
                    Value::Bytes(b) => b,
                };
                overlay_bytes(base, out, w_addr, *length as u64, &val_bytes);
                Ok(())
            }
            MemoryChain::Copy {
                parent,
                destination,
                length,
                source,
            } => {
                self.fill_mem(parent, base, out, memo, budget, depth + 1)?;
                let dst = eval_dag_word(destination, self, memo, budget, depth + 1)
                    .and_then(Word::as_u64)
                    .ok_or_else(|| EvalError::Unsupported("mem copy dst > u64".into()))?;
                let clen = eval_dag_word(length, self, memo, budget, depth + 1)
                    .and_then(Word::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n <= 65536)
                    .ok_or_else(|| EvalError::Unsupported("mem copy len out of bounds".into()))?;
                let src_bytes = match source {
                    CopySource::Calldata { offset } => {
                        let off = eval_dag_word(offset, self, memo, budget, depth + 1)
                            .and_then(Word::as_u64)
                            .unwrap_or(u64::MAX);
                        slice_zero_padded(self.calldata(), off, clen)
                    }
                    CopySource::Code { code, offset } => {
                        let off = eval_dag_word(offset, self, memo, budget, depth + 1)
                            .and_then(Word::as_u64)
                            .unwrap_or(u64::MAX);
                        slice_zero_padded(code, off, clen)
                    }
                    CopySource::Bytes { value, offset } => {
                        let off = eval_dag_word(offset, self, memo, budget, depth + 1)
                            .and_then(Word::as_u64)
                            .unwrap_or(u64::MAX);
                        let raw = eval_dag_bytes(value, self, memo, budget, depth + 1)
                            .ok_or_else(|| EvalError::MissingValue("copy bytes".into()))?;
                        slice_zero_padded(&raw, off, clen)
                    }
                    CopySource::Memory { chain, address } => {
                        let addr = eval_dag_word(address, self, memo, budget, depth + 1)
                            .ok_or_else(|| EvalError::MissingValue("copy mem addr".into()))?;
                        self.resolve_memory_chain(
                            chain,
                            addr,
                            Word::from_u64(clen as u64),
                            memo,
                            budget,
                        )?
                    }
                    _ => return Err(EvalError::MissingValue("external copy source".into())),
                };
                overlay_bytes(base, out, dst, clen as u64, &src_bytes);
                Ok(())
            }
            MemoryChain::Merge {
                cond,
                taken,
                otherwise,
            } => {
                let c = eval_dag_word(cond, self, memo, budget, depth + 1)
                    .ok_or_else(|| EvalError::MissingValue("mem merge cond".into()))?;
                if c.is_zero() {
                    self.fill_mem(otherwise, base, out, memo, budget, depth + 1)
                } else {
                    self.fill_mem(taken, base, out, memo, budget, depth + 1)
                }
            }
            MemoryChain::Family { parent, .. } => {
                self.fill_mem(parent, base, out, memo, budget, depth + 1)
            }
        }
    }
}

impl<S: ConcreteStateView> Environment for StateViewEnv<'_, S> {
    fn calldata(&self) -> &[u8] {
        if self.unit_probe {
            &UNIT_PROBE_CALLDATA
        } else {
            &[]
        }
    }

    fn leaf(&self, term: &Term) -> Option<Result<Value, EvalError>> {
        let res = match term {
            Term::CallValue => {
                if self.unit_probe {
                    Ok(Value::Word(Word::from_u64(1)))
                } else {
                    Err(EvalError::MissingValue("symbolic callvalue".into()))
                }
            }
            Term::Caller | Term::Origin => {
                let c = self.state.caller();
                if c != [0u8; 20] {
                    Ok(Value::Word(addr_to_word(c)))
                } else if self.unit_probe {
                    Ok(Value::Word(Word::from_u64(1)))
                } else {
                    Err(EvalError::MissingValue("symbolic caller".into()))
                }
            }
            Term::Env { kind, .. } => match kind {
                InputKind::Address => Ok(Value::Word(self.contract_addr_word)),
                InputKind::Timestamp => Ok(Value::Word(Word::from_u64(self.state.timestamp()))),
                InputKind::Number => Ok(Value::Word(Word::from_u64(self.state.block_number()))),
                InputKind::ChainId => Ok(Value::Word(Word::from_u64(1))),
                InputKind::CallValue => {
                    if self.unit_probe {
                        Ok(Value::Word(Word::from_u64(1)))
                    } else {
                        Err(EvalError::MissingValue("symbolic callvalue".into()))
                    }
                }
                InputKind::Caller | InputKind::Origin => {
                    let c = self.state.caller();
                    if c != [0u8; 20] {
                        Ok(Value::Word(addr_to_word(c)))
                    } else if self.unit_probe {
                        Ok(Value::Word(Word::from_u64(1)))
                    } else {
                        Err(EvalError::MissingValue("symbolic caller".into()))
                    }
                }
                InputKind::CallDataSize => {
                    if self.unit_probe {
                        Ok(Value::Word(Word::from_u64(UNIT_PROBE_CALLDATA.len() as u64)))
                    } else {
                        Err(EvalError::MissingValue("symbolic calldatasize".into()))
                    }
                }
                _ => Ok(Value::Word(Word::ZERO)),
            },
            Term::Storage { .. } => Err(EvalError::MissingValue("storage handled in dag".into())),
            Term::Balance { .. } => Ok(Value::Word(u256_to_word(
                self.state.balance(self.contract_id),
            ))),
            Term::LoopVar { variable } => match self.loop_bindings.get(variable) {
                Some(&w) => Ok(Value::Word(w)),
                None => Err(EvalError::MissingValue(format!("unbound loop var {variable}"))),
            },
            Term::ReturnData { .. }
            | Term::ReturnDataSize { .. }
            | Term::CallOk { .. }
            | Term::CreatedAddress { .. }
            | Term::Formal { .. }
            | Term::ApplyValue { .. } => Err(EvalError::MissingValue("external/call leaf".into())),
            Term::Gas { .. } => Ok(Value::Word(Word::from_u64(30_000_000))),
            _ => return None,
        };
        Some(res)
    }

    fn application(&self, _function: &str, _args: &[Value]) -> Option<Result<Value, EvalError>> {
        None
    }

    fn bind(&self, variable: u32, value: Word) -> Self {
        let mut next = self.clone();
        next.loop_bindings.insert(variable, value);
        next
    }

    fn memory_read(
        &self,
        chain: &MemoryChain,
        address: Word,
        length: Word,
    ) -> Option<Result<Value, EvalError>> {
        let mut memo = FxHashMap::default();
        let mut budget = 1024usize;
        Some(
            self.resolve_memory_chain(chain, address, length, &mut memo, &mut budget)
                .map(Value::Bytes),
        )
    }

    fn storage_read(&self, chain: &StorageChain, slot: Word) -> Option<Result<Value, EvalError>> {
        let mut memo = FxHashMap::default();
        let mut budget = 1024usize;
        Some(
            eval_dag_storage_chain(chain, slot, false, self, &mut memo, &mut budget, 0)
                .map(Value::Word)
                .ok_or_else(|| EvalError::MissingValue("storage chain".into())),
        )
    }

    fn transient_read(&self, chain: &StorageChain, slot: Word) -> Option<Result<Value, EvalError>> {
        let mut memo = FxHashMap::default();
        let mut budget = 1024usize;
        Some(
            eval_dag_storage_chain(chain, slot, true, self, &mut memo, &mut budget, 0)
                .map(Value::Word)
                .ok_or_else(|| EvalError::MissingValue("transient chain".into())),
        )
    }

    fn shared_term(&self, id: u32) -> Option<&Term> {
        self.graph.terms.get(&id)
    }
}

/// DAG-memoized bounded concrete evaluator over `StateViewEnv` (strictly $O(|V_{\text{DAG}}|)$,
/// never unfolds hash-consed `Term::Ref` DAGs exponentially).
fn eval_term_dag_memo<S: ConcreteStateView>(
    root: &Term,
    env: &StateViewEnv<'_, S>,
) -> Option<Value> {
    let mut memo: FxHashMap<u32, Option<Value>> = FxHashMap::default();
    let mut budget = 2048usize;
    eval_dag_rec(root, env, &mut memo, &mut budget, 0)
}

fn eval_dag_word<S: ConcreteStateView>(
    term: &Term,
    env: &StateViewEnv<'_, S>,
    memo: &mut FxHashMap<u32, Option<Value>>,
    budget: &mut usize,
    depth: u32,
) -> Option<Word> {
    match eval_dag_rec(term, env, memo, budget, depth)? {
        Value::Word(w) => Some(w),
        Value::Bytes(_) => None,
    }
}

fn eval_dag_bytes<S: ConcreteStateView>(
    term: &Term,
    env: &StateViewEnv<'_, S>,
    memo: &mut FxHashMap<u32, Option<Value>>,
    budget: &mut usize,
    depth: u32,
) -> Option<Vec<u8>> {
    match eval_dag_rec(term, env, memo, budget, depth)? {
        Value::Bytes(b) => Some(b),
        Value::Word(_) => None,
    }
}

fn eval_dag_rec<S: ConcreteStateView>(
    term: &Term,
    env: &StateViewEnv<'_, S>,
    memo: &mut FxHashMap<u32, Option<Value>>,
    budget: &mut usize,
    depth: u32,
) -> Option<Value> {
    if depth > 48 || *budget == 0 {
        return None;
    }
    *budget -= 1;

    match term {
        Term::Ref { id } => {
            if let Some(cached) = memo.get(id) {
                return cached.clone();
            }
            memo.insert(*id, None);
            let inner = env.graph.terms.get(id)?;
            let res = eval_dag_rec(inner, env, memo, budget, depth + 1);
            memo.insert(*id, res.clone());
            res
        }
        Term::Const { value } => Some(Value::Word(*value)),
        Term::Bytes { value } => Some(Value::Bytes(value.clone())),
        Term::CalldataWord { offset } => {
            let slice = slice_zero_padded(env.calldata(), *offset, 32);
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&slice);
            Some(Value::Word(Word(arr)))
        }
        Term::CalldataAt { offset } => {
            let off = eval_dag_word(offset, env, memo, budget, depth + 1)?.as_u64()?;
            let slice = slice_zero_padded(env.calldata(), off, 32);
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&slice);
            Some(Value::Word(Word(arr)))
        }
        Term::Calldata { offset, length } => {
            let off = eval_dag_word(offset, env, memo, budget, depth + 1)?.as_u64()?;
            let len = eval_dag_word(length, env, memo, budget, depth + 1)?
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n <= 65536)?;
            Some(Value::Bytes(slice_zero_padded(env.calldata(), off, len)))
        }
        Term::CalldataSize => {
            if env.unit_probe {
                Some(Value::Word(Word::from_u64(UNIT_PROBE_CALLDATA.len() as u64)))
            } else {
                None
            }
        }
        Term::Unary { op, value } => {
            let v = eval_dag_word(value, env, memo, budget, depth + 1)?;
            Some(Value::Word(op.apply(v)))
        }
        Term::Binary { op, left, right } => {
            let l = eval_dag_word(left, env, memo, budget, depth + 1)?;
            let r = eval_dag_word(right, env, memo, budget, depth + 1)?;
            Some(Value::Word(op.apply(l, r)?))
        }
        Term::AddMod {
            left,
            right,
            modulus,
        } => {
            let l = eval_dag_word(left, env, memo, budget, depth + 1)?;
            let r = eval_dag_word(right, env, memo, budget, depth + 1)?;
            let m = eval_dag_word(modulus, env, memo, budget, depth + 1)?;
            Some(Value::Word(l.add_mod(r, m)))
        }
        Term::MulMod {
            left,
            right,
            modulus,
        } => {
            let l = eval_dag_word(left, env, memo, budget, depth + 1)?;
            let r = eval_dag_word(right, env, memo, budget, depth + 1)?;
            let m = eval_dag_word(modulus, env, memo, budget, depth + 1)?;
            Some(Value::Word(l.mul_mod(r, m)))
        }
        Term::Cast { bits, value } => {
            let v = eval_dag_word(value, env, memo, budget, depth + 1)?;
            Some(Value::Word(v & loom_evm::term::tnum::low_mask(*bits)))
        }
        Term::Ite {
            cond,
            then,
            otherwise,
        } => {
            let c = eval_dag_word(cond, env, memo, budget, depth + 1)?;
            if c.is_zero() {
                eval_dag_rec(otherwise, env, memo, budget, depth + 1)
            } else {
                eval_dag_rec(then, env, memo, budget, depth + 1)
            }
        }
        Term::Keccak { value } => {
            let bytes = eval_dag_bytes(value, env, memo, budget, depth + 1)?;
            let mut hasher = tiny_keccak::Keccak::v256();
            tiny_keccak::Hasher::update(&mut hasher, &bytes);
            let mut out = [0u8; 32];
            tiny_keccak::Hasher::finalize(hasher, &mut out);
            Some(Value::Word(Word(out)))
        }
        Term::Mapping { base, key } => {
            let b = eval_dag_word(base, env, memo, budget, depth + 1)?;
            let k = eval_dag_word(key, env, memo, budget, depth + 1)?;
            let mut buf = [0u8; 64];
            buf[..32].copy_from_slice(&k.0);
            buf[32..].copy_from_slice(&b.0);
            let mut hasher = tiny_keccak::Keccak::v256();
            tiny_keccak::Hasher::update(&mut hasher, &buf);
            let mut out = [0u8; 32];
            tiny_keccak::Hasher::finalize(hasher, &mut out);
            Some(Value::Word(Word(out)))
        }
        Term::Concat { parts } => {
            let mut out = Vec::new();
            for p in parts {
                match eval_dag_rec(p, env, memo, budget, depth + 1)? {
                    Value::Bytes(b) => out.extend_from_slice(&b),
                    Value::Word(w) => out.extend_from_slice(&w.0),
                }
                if out.len() > 65536 {
                    return None;
                }
            }
            Some(Value::Bytes(out))
        }
        Term::Slice {
            value,
            offset,
            length,
        } => {
            let bytes = eval_dag_bytes(value, env, memo, budget, depth + 1)?;
            let off = eval_dag_word(offset, env, memo, budget, depth + 1)?.as_u64()?;
            let len = eval_dag_word(length, env, memo, budget, depth + 1)?
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n <= 65536)?;
            Some(Value::Bytes(slice_zero_padded(&bytes, off, len)))
        }
        Term::BytesWord { value, offset } => {
            let bytes = eval_dag_bytes(value, env, memo, budget, depth + 1)?;
            let off = eval_dag_word(offset, env, memo, budget, depth + 1)?.as_u64()?;
            let slice = slice_zero_padded(&bytes, off, 32);
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&slice);
            Some(Value::Word(Word(arr)))
        }
        Term::Storage { slot, .. } => {
            let s = eval_dag_word(slot, env, memo, budget, depth + 1)?;
            Some(Value::Word(u256_to_word(
                env.state.storage(env.contract_id, word_to_u256(s)),
            )))
        }
        Term::StorageRead { chain, slot } => {
            let s = eval_dag_word(slot, env, memo, budget, depth + 1)?;
            eval_dag_storage_chain(chain, s, false, env, memo, budget, depth + 1).map(Value::Word)
        }
        Term::TransientRead { chain, slot } => {
            let s = eval_dag_word(slot, env, memo, budget, depth + 1)?;
            eval_dag_storage_chain(chain, s, true, env, memo, budget, depth + 1).map(Value::Word)
        }
        Term::Balance { .. } => Some(Value::Word(u256_to_word(
            env.state.balance(env.contract_id),
        ))),
        Term::MemoryRead {
            chain,
            address,
            length,
        } => {
            let addr = eval_dag_word(address, env, memo, budget, depth + 1)?;
            let len = eval_dag_word(length, env, memo, budget, depth + 1)?;
            env.resolve_memory_chain(chain, addr, len, memo, budget)
                .ok()
                .map(Value::Bytes)
        }
        _ => env.leaf(term).and_then(Result::ok),
    }
}

fn eval_dag_storage_chain<S: ConcreteStateView>(
    chain: &StorageChain,
    slot: Word,
    transient: bool,
    env: &StateViewEnv<'_, S>,
    memo: &mut FxHashMap<u32, Option<Value>>,
    budget: &mut usize,
    depth: u32,
) -> Option<Word> {
    if depth > 40 || *budget == 0 {
        return None;
    }
    *budget -= 1;
    match chain {
        StorageChain::Ref { id } => {
            let inner = env.graph.storage_chains.get(id)?;
            eval_dag_storage_chain(inner, slot, transient, env, memo, budget, depth + 1)
        }
        StorageChain::Zero
        | StorageChain::Version { .. }
        | StorageChain::Boundary
        | StorageChain::Apply { .. } => {
            let s = word_to_u256(slot);
            let val = if transient {
                env.state.transient(env.contract_id, s)
            } else {
                env.state.storage(env.contract_id, s)
            };
            Some(u256_to_word(val))
        }
        StorageChain::Write {
            parent,
            slot: w_slot,
            value,
        } => {
            let ws = eval_dag_word(w_slot, env, memo, budget, depth + 1)?;
            if ws == slot {
                eval_dag_word(value, env, memo, budget, depth + 1)
            } else {
                eval_dag_storage_chain(parent, slot, transient, env, memo, budget, depth + 1)
            }
        }
        StorageChain::Merge {
            cond,
            taken,
            otherwise,
        } => {
            let c = eval_dag_word(cond, env, memo, budget, depth + 1)?;
            if c.is_zero() {
                eval_dag_storage_chain(otherwise, slot, transient, env, memo, budget, depth + 1)
            } else {
                eval_dag_storage_chain(taken, slot, transient, env, memo, budget, depth + 1)
            }
        }
        StorageChain::Family { parent, .. } => {
            eval_dag_storage_chain(parent, slot, transient, env, memo, budget, depth + 1)
        }
    }
}

// ---------------------------------------------------------------------------
// Grounded `ReducedProduct` Term Interner & Guard Assertion
// ---------------------------------------------------------------------------

struct GroundedInterner<'a, S: ConcreteStateView> {
    graph: &'a Graph,
    contract_id: u32,
    contract_addr: [u8; 20],
    state: &'a S,
    next_id: u32,
    by_term: FxHashMap<Term, u32>,
    ref_to_id: FxHashMap<u32, u32>,
    processed_ids: FxHashSet<u32>,
    calldata_word_ids: BTreeMap<u64, u32>,
    storage_term_slots: BTreeMap<u32, SlotFamilyKind>,
}

impl<'a, S: ConcreteStateView> GroundedInterner<'a, S> {
    fn new(graph: &'a Graph, contract_id: u32, contract_addr: [u8; 20], state: &'a S) -> Self {
        Self {
            graph,
            contract_id,
            contract_addr,
            state,
            next_id: 1,
            by_term: FxHashMap::default(),
            ref_to_id: FxHashMap::default(),
            processed_ids: FxHashSet::default(),
            calldata_word_ids: BTreeMap::new(),
            storage_term_slots: BTreeMap::new(),
        }
    }

    fn alloc_synthetic_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn try_eval_grounded(&self, term: &Term) -> Option<Word> {
        if term_has_free_tx_inputs(self.graph, term, self.state.caller() == [0u8; 20]) {
            return None;
        }
        let env = StateViewEnv::new(
            self.graph,
            self.state,
            self.contract_id,
            self.contract_addr,
            false,
        );
        eval_term_dag_memo(term, &env).and_then(|v| v.word().ok())
    }

    fn intern(&mut self, term: &Term) -> u32 {
        if let Term::Ref { id: ref_id } = term {
            if let Some(&existing) = self.ref_to_id.get(ref_id) {
                return existing;
            }
        }
        let resolved = deref_term(self.graph, term).clone();
        let canonical = match &resolved {
            Term::CalldataAt { offset } => {
                if let Some(off) = self.try_eval_grounded(offset).and_then(Word::as_u64) {
                    Term::CalldataWord { offset: off }
                } else {
                    resolved
                }
            }
            _ => resolved,
        };
        if let Some(&id) = self.by_term.get(&canonical) {
            if let Term::Ref { id: ref_id } = term {
                self.ref_to_id.insert(*ref_id, id);
            }
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.by_term.insert(canonical.clone(), id);
        if let Term::Ref { id: ref_id } = term {
            self.ref_to_id.insert(*ref_id, id);
        }

        match &canonical {
            Term::CalldataWord { offset } => {
                self.calldata_word_ids.entry(*offset).or_insert(id);
            }
            Term::Storage { slot, .. } | Term::StorageRead { slot, .. } => {
                let sf = classify_slot_family(self.graph, slot, false);
                self.storage_term_slots.insert(id, sf);
            }
            Term::TransientRead { slot, .. } => {
                let sf = classify_slot_family(self.graph, slot, true);
                self.storage_term_slots.insert(id, sf);
            }
            Term::Balance { .. } => {
                self.storage_term_slots.insert(id, SlotFamilyKind::Balance);
            }
            _ => {}
        }
        id
    }

    fn intern_with_product(&mut self, product: &mut ReducedProduct, term: &Term, depth: u32) -> u32 {
        if let Term::Ref { id: ref_id } = term {
            if let Some(&existing) = self.ref_to_id.get(ref_id) {
                if self.processed_ids.contains(&existing) {
                    return existing;
                }
            }
        }
        let id = self.intern(term);
        if !self.processed_ids.insert(id) || depth > 24 {
            product.ensure(id);
            return id;
        }
        let resolved = deref_term(self.graph, term).clone();

        match &resolved {
            Term::Const { value } => {
                product.assert_const(id, *value);
            }
            Term::Storage { .. }
            | Term::StorageRead { .. }
            | Term::TransientRead { .. }
            | Term::Balance { .. } => {
                if let Some(concrete) = self.try_eval_grounded(&resolved) {
                    product.assert_const(id, concrete);
                } else {
                    product.ensure(id);
                }
            }
            Term::Caller | Term::Origin => {
                if self.state.caller() != [0u8; 20] {
                    product.assert_const(id, addr_to_word(self.state.caller()));
                } else {
                    product.assert_tnum(id, TNum::ADDRESS);
                }
            }
            Term::Env { kind, .. } => match kind {
                InputKind::Address | InputKind::Coinbase => {
                    if *kind == InputKind::Address && self.contract_addr != [0u8; 20] {
                        product.assert_const(id, addr_to_word(self.contract_addr));
                    } else {
                        product.assert_tnum(id, TNum::ADDRESS);
                    }
                }
                InputKind::Timestamp if self.state.timestamp() != 0 => {
                    product.assert_const(id, Word::from_u64(self.state.timestamp()));
                }
                InputKind::Number if self.state.block_number() != 0 => {
                    product.assert_const(id, Word::from_u64(self.state.block_number()));
                }
                _ => {
                    product.ensure(id);
                }
            },
            Term::Cast { bits, value } => {
                let inner = self.intern_with_product(product, value, depth + 1);
                if let Some(c) = product.const_of(inner) {
                    product.assert_const(id, c & loom_evm::term::tnum::low_mask(*bits));
                    return id;
                }
                let mask_tnum = TNum::low_bits(*bits);
                let inner_tnum = product.tnum_of(inner);
                if inner_tnum.fits_in_mask(mask_tnum.possible_ones()) {
                    product.assert_eq(id, inner);
                } else {
                    product.assert_tnum(id, inner_tnum.bit_and(mask_tnum));
                }
            }
            Term::Binary { op, left, right } => {
                let l_id = self.intern_with_product(product, left, depth + 1);
                let r_id = self.intern_with_product(product, right, depth + 1);
                if let (Some(lc), Some(rc)) = (product.const_of(l_id), product.const_of(r_id)) {
                    if let Some(folded) = op.apply(lc, rc) {
                        product.assert_const(id, folded);
                        return id;
                    }
                }
                product.register_compound(id, SigOp::Binary(*op), vec![l_id, r_id]);

                match op {
                    BinaryOp::And => {
                        let lt = product.tnum_of(l_id);
                        let rt = product.tnum_of(r_id);
                        product.assert_tnum(id, lt.bit_and(rt));
                        if let Some(c) = product.const_of(r_id) {
                            if let Some(bits) = low_bit_mask_width(c) {
                                let mask = TNum::low_bits(bits);
                                if lt.fits_in_mask(mask.possible_ones()) {
                                    product.assert_eq(id, l_id);
                                }
                            }
                        } else if let Some(c) = product.const_of(l_id) {
                            if let Some(bits) = low_bit_mask_width(c) {
                                let mask = TNum::low_bits(bits);
                                if rt.fits_in_mask(mask.possible_ones()) {
                                    product.assert_eq(id, r_id);
                                }
                            }
                        }
                    }
                    BinaryOp::Or => {
                        product
                            .assert_tnum(id, product.tnum_of(l_id).bit_or(product.tnum_of(r_id)));
                    }
                    BinaryOp::Xor => {
                        product
                            .assert_tnum(id, product.tnum_of(l_id).bit_xor(product.tnum_of(r_id)));
                    }
                    BinaryOp::Shr => {
                        if let Some(shift) = product.const_of(r_id).and_then(Word::as_u32) {
                            product.assert_tnum(id, product.tnum_of(l_id).shr_const(shift));
                        }
                    }
                    BinaryOp::Shl => {
                        if let Some(shift) = product.const_of(r_id).and_then(Word::as_u32) {
                            product.assert_tnum(id, product.tnum_of(l_id).shl_const(shift));
                        }
                    }
                    _ => {}
                }
            }
            Term::Unary { op, value } => {
                let v_id = self.intern_with_product(product, value, depth + 1);
                if let Some(c) = product.const_of(v_id) {
                    product.assert_const(id, op.apply(c));
                    return id;
                }
                product.register_compound(id, SigOp::Unary(*op), vec![v_id]);
                if matches!(op, UnaryOp::IsZero | UnaryOp::NonZero) {
                    product.assert_tnum(id, TNum::BOOL);
                }
            }
            Term::Ite {
                cond,
                then,
                otherwise,
            } => {
                let c_id = self.intern_with_product(product, cond, depth + 1);
                if let Some(c) = product.const_of(c_id) {
                    let chosen = if c.is_zero() { otherwise } else { then };
                    let b_id = self.intern_with_product(product, chosen, depth + 1);
                    product.assert_eq(id, b_id);
                } else {
                    product.ensure(id);
                }
            }
            Term::Keccak { value } => {
                let v_id = self.intern_with_product(product, value, depth + 1);
                product.register_compound(id, SigOp::Keccak, vec![v_id]);
            }
            _ => {
                product.ensure(id);
            }
        }
        id
    }
}

fn assert_grounded_guard<S: ConcreteStateView>(
    interner: &mut GroundedInterner<'_, S>,
    product: &mut ReducedProduct,
    neq_consts: &mut BTreeMap<u32, Vec<Word>>,
    signed_params: &mut FxHashSet<usize>,
    term: &Term,
    polarity: bool,
    depth: u32,
) {
    if depth > 24 {
        return;
    }
    let resolved = deref_term(interner.graph, term).clone();

    // Immediate concrete refutation/satisfaction on grounded state `J`.
    if let Some(concrete) = interner.try_eval_grounded(&resolved) {
        if (!concrete.is_zero()) != polarity {
            force_unsat(interner, product);
        }
        return;
    }

    match &resolved {
        Term::Const { value } => {
            if (!value.is_zero()) != polarity {
                force_unsat(interner, product);
            }
        }
        Term::Unary {
            op: UnaryOp::IsZero,
            value,
        } => {
            assert_grounded_guard(
                interner,
                product,
                neq_consts,
                signed_params,
                value,
                !polarity,
                depth + 1,
            );
        }
        Term::Unary {
            op: UnaryOp::NonZero,
            value,
        } => {
            assert_grounded_guard(
                interner,
                product,
                neq_consts,
                signed_params,
                value,
                polarity,
                depth + 1,
            );
        }
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } if polarity => {
            if is_boolean_term(interner.graph, left) && is_boolean_term(interner.graph, right) {
                assert_grounded_guard(
                    interner,
                    product,
                    neq_consts,
                    signed_params,
                    left,
                    true,
                    depth + 1,
                );
                assert_grounded_guard(
                    interner,
                    product,
                    neq_consts,
                    signed_params,
                    right,
                    true,
                    depth + 1,
                );
                return;
            }
            let combined = interner.intern_with_product(product, &resolved, depth + 1);
            product.assert_range(
                combined,
                Range {
                    lo: BigInt::one(),
                    hi: word_max(),
                },
            );
        }
        Term::Binary {
            op: BinaryOp::Or,
            left,
            right,
        } if !polarity => {
            assert_grounded_guard(
                interner,
                product,
                neq_consts,
                signed_params,
                left,
                false,
                depth + 1,
            );
            assert_grounded_guard(
                interner,
                product,
                neq_consts,
                signed_params,
                right,
                false,
                depth + 1,
            );
        }
        Term::Binary { op, left, right } => {
            let l_id = interner.intern_with_product(product, left, depth + 1);
            let r_id = interner.intern_with_product(product, right, depth + 1);
            let l_unwrapped = unwrap_mask(interner, product, left, r_id);
            let r_unwrapped = unwrap_mask(interner, product, right, l_id);

            match op {
                BinaryOp::Eq => {
                    if polarity {
                        product.assert_eq(l_id, r_id);
                        if let Some(u) = l_unwrapped {
                            product.assert_eq(u, r_id);
                        }
                        if let Some(u) = r_unwrapped {
                            product.assert_eq(l_id, u);
                        }
                    } else {
                        assert_not_eq(product, neq_consts, l_id, r_id);
                    }
                }
                BinaryOp::Ne => {
                    if polarity {
                        assert_not_eq(product, neq_consts, l_id, r_id);
                    } else {
                        product.assert_eq(l_id, r_id);
                        if let Some(u) = l_unwrapped {
                            product.assert_eq(u, r_id);
                        }
                        if let Some(u) = r_unwrapped {
                            product.assert_eq(l_id, u);
                        }
                    }
                }
                BinaryOp::Lt => assert_unsigned_order(product, l_id, r_id, "<", polarity),
                BinaryOp::Le => assert_unsigned_order(product, l_id, r_id, "<=", polarity),
                BinaryOp::Gt => assert_unsigned_order(product, l_id, r_id, ">", polarity),
                BinaryOp::Ge => assert_unsigned_order(product, l_id, r_id, ">=", polarity),
                BinaryOp::SLt | BinaryOp::SLe | BinaryOp::SGt | BinaryOp::SGe => {
                    mark_signed_params(interner.graph, left, signed_params);
                    mark_signed_params(interner.graph, right, signed_params);
                    // Propagate non-negative signed comparison (`0 s<= x` / `x s< c` with `c >= 0`).
                    if let Some(c) = product.const_of(r_id) {
                        if !c.is_negative() {
                            match (op, polarity) {
                                (BinaryOp::SGt, true) | (BinaryOp::SLe, false) if c.is_zero() => {
                                    // `x s> 0` => `1 <= x <= 2^255 - 1`
                                    product.assert_range(
                                        l_id,
                                        Range {
                                            lo: BigInt::one(),
                                            hi: (BigInt::one() << 255) - 1,
                                        },
                                    );
                                }
                                (BinaryOp::SGe, true) | (BinaryOp::SLt, false) if c.is_zero() => {
                                    // `x s>= 0` => `0 <= x <= 2^255 - 1`
                                    product.assert_range(
                                        l_id,
                                        Range {
                                            lo: BigInt::from(0),
                                            hi: (BigInt::one() << 255) - 1,
                                        },
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {
                    let id = interner.intern_with_product(product, &resolved, depth + 1);
                    if !polarity {
                        product.assert_const(id, Word::ZERO);
                    } else {
                        product.assert_range(
                            id,
                            Range {
                                lo: BigInt::one(),
                                hi: word_max(),
                            },
                        );
                    }
                }
            }
        }
        _ => {
            let id = interner.intern_with_product(product, &resolved, depth + 1);
            if !polarity {
                product.assert_const(id, Word::ZERO);
            } else {
                product.assert_range(
                    id,
                    Range {
                        lo: BigInt::one(),
                        hi: word_max(),
                    },
                );
            }
        }
    }
}

fn force_unsat<S: ConcreteStateView>(
    interner: &mut GroundedInterner<'_, S>,
    product: &mut ReducedProduct,
) {
    let dummy = interner.intern(&Term::word(0));
    product.assert_range(
        dummy,
        Range {
            lo: BigInt::one(),
            hi: BigInt::from(0),
        },
    );
}

fn unwrap_mask<S: ConcreteStateView>(
    interner: &mut GroundedInterner<'_, S>,
    product: &mut ReducedProduct,
    side: &Term,
    other_id: u32,
) -> Option<u32> {
    match deref_term(interner.graph, side).clone() {
        Term::Cast { bits, value } => {
            let mask = TNum::low_bits(bits);
            if product.tnum_of(other_id).fits_in_mask(mask.possible_ones()) {
                let inner_id = interner.intern(&value);
                product.assert_tnum(inner_id, mask);
                return Some(inner_id);
            }
            None
        }
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            let l_id = interner.intern(&left);
            let r_id = interner.intern(&right);
            if let Some(c) = product.const_of(r_id) {
                if let Some(bits) = low_bit_mask_width(c) {
                    let mask = TNum::low_bits(bits);
                    if product.tnum_of(other_id).fits_in_mask(mask.possible_ones()) {
                        product.assert_tnum(l_id, mask);
                        return Some(l_id);
                    }
                }
            } else if let Some(c) = product.const_of(l_id) {
                if let Some(bits) = low_bit_mask_width(c) {
                    let mask = TNum::low_bits(bits);
                    if product.tnum_of(other_id).fits_in_mask(mask.possible_ones()) {
                        product.assert_tnum(r_id, mask);
                        return Some(r_id);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn assert_not_eq(
    product: &mut ReducedProduct,
    neq_consts: &mut BTreeMap<u32, Vec<Word>>,
    l_id: u32,
    r_id: u32,
) {
    if product.dst.are_equal(l_id, r_id) {
        product.assert_range(
            l_id,
            Range {
                lo: BigInt::one(),
                hi: BigInt::from(0),
            },
        );
        return;
    }
    if let Some(c) = product.const_of(r_id) {
        if let Some(r) = equality_bound(unsigned_big(c), false) {
            product.assert_range(l_id, r);
        }
        neq_consts.entry(l_id).or_default().push(c);
    }
    if let Some(c) = product.const_of(l_id) {
        if let Some(r) = equality_bound(unsigned_big(c), false) {
            product.assert_range(r_id, r);
        }
        neq_consts.entry(r_id).or_default().push(c);
    }
}

fn assert_unsigned_order(
    product: &mut ReducedProduct,
    l_id: u32,
    r_id: u32,
    rel: &str,
    polarity: bool,
) {
    let eff = match (rel, polarity) {
        ("<", true) | (">=", false) => "<",
        ("<=", true) | (">", false) => "<=",
        (">", true) | ("<=", false) => ">",
        (">=", true) | ("<", false) => ">=",
        _ => return,
    };

    match eff {
        "<" => product.assert_lt(l_id, r_id),
        "<=" => product.assert_le(l_id, r_id),
        ">" => product.assert_lt(r_id, l_id),
        ">=" => product.assert_le(r_id, l_id),
        _ => {}
    }

    if let Some(c) = product.const_of(r_id) {
        let bound = match eff {
            "<" => order_bound(unsigned_big(c), "lt", true),
            "<=" => order_bound(unsigned_big(c), "gt", false),
            ">" => order_bound(unsigned_big(c), "gt", true),
            ">=" => order_bound(unsigned_big(c), "lt", false),
            _ => return,
        };
        product.assert_range(l_id, bound);
    }
    if let Some(c) = product.const_of(l_id) {
        let bound = match eff {
            "<" => order_bound(unsigned_big(c), "gt", true),
            "<=" => order_bound(unsigned_big(c), "lt", false),
            ">" => order_bound(unsigned_big(c), "lt", true),
            ">=" => order_bound(unsigned_big(c), "gt", false),
            _ => return,
        };
        product.assert_range(r_id, bound);
    }
}

fn is_boolean_term(graph: &Graph, term: &Term) -> bool {
    matches!(
        deref_term(graph, term),
        Term::Binary {
            op: BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::SLt
                | BinaryOp::SLe
                | BinaryOp::SGt
                | BinaryOp::SGe,
            ..
        } | Term::Unary {
            op: UnaryOp::IsZero | UnaryOp::NonZero,
            ..
        }
    )
}

fn mark_signed_params(graph: &Graph, term: &Term, signed_params: &mut FxHashSet<usize>) {
    match deref_term(graph, term) {
        Term::CalldataWord { offset } if *offset >= 4 => {
            signed_params.insert(((*offset - 4) / 32) as usize);
        }
        Term::Cast { value, .. } => mark_signed_params(graph, value, signed_params),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Numeric & Bitwise Helpers
// ---------------------------------------------------------------------------

#[inline]
fn addr_to_word(addr: [u8; 20]) -> Word {
    let mut out = [0u8; 32];
    out[12..32].copy_from_slice(&addr);
    Word(out)
}

fn u256_to_f64(v: U256) -> f64 {
    let limbs = v.as_limbs();
    let mut acc = 0.0f64;
    for &limb in limbs.iter().rev() {
        acc = acc * 18446744073709551616.0 + (limb as f64);
    }
    acc
}

fn signed_magnitude(v: U256) -> (bool, U256) {
    let is_neg = v.bit(255);
    if is_neg {
        (true, U256::ZERO.wrapping_sub(v))
    } else {
        (false, v)
    }
}

#[inline]
fn sanitize_ratio(r: f64) -> f64 {
    if r.is_finite() {
        r
    } else if r.is_sign_negative() {
        f64::MIN
    } else {
        f64::MAX
    }
}

fn hash_u64_slice(words: &[u64]) -> u64 {
    // Deterministic 64-bit FNV-1a over bitvector words + length.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h ^= words.len() as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    h
}

fn slice_zero_padded(src: &[u8], offset: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let Ok(off) = usize::try_from(offset) else {
        return out;
    };
    if off < src.len() {
        let avail = (src.len() - off).min(len);
        out[..avail].copy_from_slice(&src[off..off + avail]);
    }
    out
}

fn overlay_bytes(
    view_base: u64,
    view: &mut [u8],
    write_addr: u64,
    write_len: u64,
    write_bytes: &[u8],
) {
    if write_len == 0 || view.is_empty() {
        return;
    }
    let view_end = view_base.saturating_add(view.len() as u64);
    let write_end = write_addr.saturating_add(write_len);
    let start = view_base.max(write_addr);
    let end = view_end.min(write_end);
    if start >= end {
        return;
    }
    let dst_off = (start - view_base) as usize;
    let src_off = (start - write_addr) as usize;
    let count = (end - start) as usize;
    for i in 0..count {
        view[dst_off + i] = write_bytes.get(src_off + i).copied().unwrap_or(0);
    }
}
