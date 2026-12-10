//! Typed In-Memory Morphism Action Space `\mathcal{A}(s)` & Per-State Observation `RegisterPool`.
//!
//! Zero text IR, zero EBNF grammar, zero discrete `Bind` or `Optimize` actions:
//! - Discrete RL actions point directly to in-memory `.lep` arena indices (`Step`, `Splice`, `CommitTx`);
//! - Observed `Address`, `ReturnData`, and `Storage` words in `RegisterPool` unify deterministically
//!   into `CalldataWord` slots via `ReducedProduct::DstClosure` (`Tier0DomainSnapshot::register_bindings`);
//! - Environment advance parameters (`warp_delta`, `roll_delta` on `CommitTx`) activate strictly iff
//!   active frontier guards in `LepHypergraph` reference `Term::Env { Timestamp | Number }`.

use alloy_primitives::{Address, U256};
use loom_fuzz_bridge::{
    ConcreteStateView, LepHypergraph, LepStateQuotient, ParamDomain, SlotFamilyKind,
    Tier0DomainSnapshot,
};
use loom_fuzz_rl::{ActionTarget, UnsatMaskState};
use serde::{Deserialize, Serialize};

use crate::recorder::CallBoundaryRecorder;

/// Offset added to `RegisterPool` entry IDs when passed into `saturate_tier0_domains` so they
/// never collide with `SlotFamilyId.0` in `Tier0DomainSnapshot::register_bindings`.
pub const REGISTER_ID_BASE: u32 = 1_000_000;

/// Typed discrete action in `\mathcal{A}(s)` (`docs/design.md` §4).
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum Action {
    /// Invoke `hg.morphisms[morphism_id]` on the open intra-tx `JournaledState` checkpoint `J_{t,i}`.
    Step { morphism_id: u32 },
    /// Execute outer morphism pre-segment `\Phi^{pre}_c` up to reentrant-feasible `hg.call_sites[call_site_id]`,
    /// run callback sub-morphisms `cb_morphisms` (`\tau_{cb}`), and close `\Phi^{post}_c`.
    Splice {
        call_site_id: u32,
        cb_morphisms: Vec<u32>,
    },
    /// Seal the open intra-tx router frame into the next committed inter-tx world `W_{t+1}`
    /// (with bounded `warp_delta` / `roll_delta` enabled iff active ROBDD guards use `Term::Env`).
    CommitTx { warp_delta: u64, roll_delta: u64 },
}

impl Action {
    /// Projects this typed action into the pointer target scored by `RelMpnn::forward_dynamic`.
    pub fn to_rl_target(&self, hg: &LepHypergraph) -> ActionTarget {
        match *self {
            Self::Step { morphism_id } => ActionTarget::Node(hg.morphism_node_idx(morphism_id)),
            Self::Splice { call_site_id, .. } => {
                ActionTarget::Node(hg.call_site_node_idx(call_site_id))
            }
            Self::CommitTx { .. } => ActionTarget::CommitTx,
        }
    }

    /// Returns the primary morphism index associated with this action (or `None` for `CommitTx`).
    pub fn primary_morphism_id(&self, hg: &LepHypergraph) -> Option<u32> {
        match *self {
            Self::Step { morphism_id } => Some(morphism_id),
            Self::Splice { call_site_id, .. } => hg
                .call_sites
                .get(call_site_id as usize)
                .map(|cs| cs.morphism_id),
            Self::CommitTx { .. } => None,
        }
    }

    /// Returns `true` if executing this action (or any callback morphism inside `Splice`)
    /// statically touches a value or balance-affecting morphism.
    pub fn touches_value_or_balance(&self, hg: &LepHypergraph) -> bool {
        match self {
            Self::Step { morphism_id } => hg
                .morphisms
                .get(*morphism_id as usize)
                .is_some_and(|m| m.touches_value_or_balance),
            Self::Splice {
                call_site_id,
                cb_morphisms,
            } => {
                let outer_touches = hg
                    .call_sites
                    .get(*call_site_id as usize)
                    .and_then(|cs| hg.morphisms.get(cs.morphism_id as usize))
                    .is_some_and(|m| m.touches_value_or_balance);
                outer_touches
                    || cb_morphisms.iter().any(|&mid| {
                        hg.morphisms
                            .get(mid as usize)
                            .is_some_and(|m| m.touches_value_or_balance)
                    })
            }
            Self::CommitTx { .. } => false,
        }
    }

    /// Static `SlotFamilyId.0` write set `\operatorname{Writes}(a)` used by
    /// `UnsatMaskState` (Sound Cross-Contract UNSAT Sibling Masking Theorem).
    pub fn static_write_slots(&self, hg: &LepHypergraph) -> Vec<u32> {
        let mut out = Vec::new();
        match self {
            Self::Step { morphism_id } => {
                if let Some(m) = hg.morphisms.get(*morphism_id as usize) {
                    out.extend(m.writes.iter().map(|sf| sf.0));
                }
            }
            Self::Splice {
                call_site_id,
                cb_morphisms,
            } => {
                if let Some(cs) = hg.call_sites.get(*call_site_id as usize) {
                    if let Some(outer) = hg.morphisms.get(cs.morphism_id as usize) {
                        out.extend(outer.writes.iter().map(|sf| sf.0));
                    }
                    out.extend(cs.post_writes.iter().map(|sf| sf.0));
                }
                for &cb_m in cb_morphisms {
                    if let Some(m) = hg.morphisms.get(cb_m as usize) {
                        out.extend(m.writes.iter().map(|sf| sf.0));
                    }
                }
            }
            Self::CommitTx { .. } => {}
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Computes Day-0 shortest causal hop distance `d_{H_lep(s)}(a, g)` from per-morphism hop table.
    pub fn causal_hop_distance(&self, hg: &LepHypergraph, morphism_hops: &[u32]) -> u32 {
        match self {
            Self::Step { morphism_id } => morphism_hops
                .get(*morphism_id as usize)
                .copied()
                .unwrap_or(u32::MAX),
            Self::Splice {
                call_site_id,
                cb_morphisms,
            } => {
                let outer_d = hg
                    .call_sites
                    .get(*call_site_id as usize)
                    .and_then(|cs| morphism_hops.get(cs.morphism_id as usize).copied())
                    .unwrap_or(u32::MAX);
                let cb_min = cb_morphisms
                    .iter()
                    .filter_map(|&m| morphism_hops.get(m as usize).copied())
                    .min()
                    .unwrap_or(u32::MAX);
                outer_d.min(cb_min)
            }
            Self::CommitTx { .. } => 1,
        }
    }
}

/// Returns `(supports_warp, supports_roll)` iff at least one frontier guard or morphism in `hg`
/// explicitly references `.lep` `Term::Env { Timestamp }` or `Term::Env { Number }`
/// (`docs/design.md` §3.1).
pub fn active_env_support(
    hg: &LepHypergraph,
    quotient: Option<&LepStateQuotient>,
) -> (bool, bool) {
    let mut supports_warp = false;
    let mut supports_roll = false;

    for (idx, fg) in hg.frontier_guards.iter().enumerate() {
        let is_unsat_or_active = quotient
            .map(|q| !q.guard_satisfied(idx))
            .unwrap_or(true);
        if is_unsat_or_active {
            if fg.uses_env_timestamp {
                supports_warp = true;
            }
            if fg.uses_env_number {
                supports_roll = true;
            }
        }
    }

    if !supports_warp && hg.frontier_guards.is_empty() {
        supports_warp = hg.morphisms.iter().any(|m| m.uses_env_timestamp);
    }
    if !supports_roll && hg.frontier_guards.is_empty() {
        supports_roll = hg.morphisms.iter().any(|m| m.uses_env_number);
    }

    (supports_warp, supports_roll)
}

/// Enumerates the legal action space `\mathcal{A}(s)` and parallel sound UNSAT sibling `legal_mask`
/// at state `s`.
///
/// - Includes `Action::Step { morphism_id }` for all hypergraph morphisms;
/// - Includes `Action::Splice { call_site_id, cb_morphisms }` for call sites with
///   `reentrant_feasible || torn_return`;
/// - Includes `Action::CommitTx` iff `has_open_intra_tx_steps == true` (with non-zero
///   `warp_delta` / `roll_delta` strictly gated on `active_env_support`).
pub fn enumerate_actions(
    hg: &LepHypergraph,
    quotient: Option<&LepStateQuotient>,
    unsat_mask: &UnsatMaskState,
    has_open_intra_tx_steps: bool,
    max_splices_per_site: usize,
) -> (Vec<Action>, Vec<bool>) {
    let mut actions = Vec::with_capacity(hg.morphisms.len() + 8);

    // 1. Direct intra-transaction morphism steps.
    for m in &hg.morphisms {
        actions.push(Action::Step { morphism_id: m.id });
    }

    // 2. Algebraic callback splices at `reentrant_feasible` / `torn_return` call sites.
    if max_splices_per_site > 0 {
        for cs in &hg.call_sites {
            if !cs.reentrant_feasible && !cs.torn_return {
                continue;
            }
            // Prefer same-contract morphisms (reentrant state/view touch) and writers/value morphisms.
            let mut candidates: Vec<u32> = hg
                .morphisms
                .iter()
                .filter(|m| {
                    m.contract_id == cs.contract_id
                        || m.touches_value_or_balance
                        || !m.writes.is_empty()
                })
                .map(|m| m.id)
                .collect();
            // Put same-contract distinct morphisms first (classic reentrant & torn-return splices).
            candidates.sort_by_key(|&mid| {
                let m = &hg.morphisms[mid as usize];
                let same_c = u8::from(m.contract_id != cs.contract_id);
                let is_self = u8::from(mid == cs.morphism_id);
                (same_c, is_self, mid)
            });
            for &cb_m in candidates.iter().take(max_splices_per_site) {
                actions.push(Action::Splice {
                    call_site_id: cs.id,
                    cb_morphisms: vec![cb_m],
                });
            }
        }
    }

    // 3. CommitTx sealing the open intra-tx router sequence into `W_{t+1}`.
    if has_open_intra_tx_steps {
        actions.push(Action::CommitTx {
            warp_delta: 0,
            roll_delta: 0,
        });
        let (allow_warp, allow_roll) = active_env_support(hg, quotient);
        if allow_warp {
            actions.push(Action::CommitTx {
                warp_delta: 3_600,
                roll_delta: if allow_roll { 300 } else { 0 },
            });
            actions.push(Action::CommitTx {
                warp_delta: 86_400,
                roll_delta: if allow_roll { 7_200 } else { 0 },
            });
        } else if allow_roll {
            actions.push(Action::CommitTx {
                warp_delta: 0,
                roll_delta: 100,
            });
        }
    }

    // Apply Sound Cross-Contract UNSAT Sibling Masking Theorem (`UnsatMaskState`).
    let mut legal_mask = Vec::with_capacity(actions.len());
    for act in &actions {
        let masked = match act {
            Action::CommitTx { .. } => false,
            _ => {
                let writes = act.static_write_slots(hg);
                unsat_mask.is_action_masked(&writes)
            }
        };
        legal_mask.push(!masked);
    }

    // Ensure CommitTx remains available if all sibling steps are masked in an open router frame.
    (actions, legal_mask)
}

/// Category of an entry stored in the per-state [`RegisterPool`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum RegisterKind {
    Address,
    ReturnDataWord,
    StorageWord,
}

/// One typed observed word in [`RegisterPool`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegisterEntry {
    /// Stable register ID (`>= REGISTER_ID_BASE`).
    pub id: u32,
    pub kind: RegisterKind,
    pub source_contract: Option<Address>,
    pub value: U256,
}

/// Per-state pool of observed `Address`, `ReturnData`, and `Storage` words unified
/// deterministically into `CalldataWord` slots via `ReducedProduct::DstClosure`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegisterPool {
    entries: Vec<RegisterEntry>,
}

impl RegisterPool {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Seeds a base `RegisterPool` with bundle contract addresses, actor EOA, router, and callback addresses.
    pub fn with_topology_addresses(
        bundle_addresses: &[[u8; 20]],
        actor_eoa: Address,
        router_addr: Address,
        callback_addr: Address,
    ) -> Self {
        let mut pool = Self::new();
        for raw in bundle_addresses {
            let addr = Address::from(*raw);
            if !addr.is_zero() {
                pool.insert_address(addr);
            }
        }
        for addr in [actor_eoa, router_addr, callback_addr] {
            if !addr.is_zero() {
                pool.insert_address(addr);
            }
        }
        pool
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn entries(&self) -> &[RegisterEntry] {
        &self.entries
    }

    pub fn insert(&mut self, kind: RegisterKind, source_contract: Option<Address>, value: U256) -> u32 {
        if let Some(existing) = self
            .entries
            .iter()
            .find(|e| e.kind == kind && e.value == value)
        {
            return existing.id;
        }
        // Cap register pool size to keep Tier-0 `DstClosure` unification fast (`O(1)` microsecond budget).
        if self.entries.len() >= 96 {
            return self.entries.last().map(|e| e.id).unwrap_or(REGISTER_ID_BASE);
        }
        let id = REGISTER_ID_BASE + (self.entries.len() as u32);
        self.entries.push(RegisterEntry {
            id,
            kind,
            source_contract,
            value,
        });
        id
    }

    pub fn insert_address(&mut self, addr: Address) -> u32 {
        let mut bytes = [0u8; 32];
        bytes[12..32].copy_from_slice(addr.as_slice());
        self.insert(RegisterKind::Address, Some(addr), U256::from_be_bytes(bytes))
    }

    pub fn lookup(&self, reg_id: u32) -> Option<U256> {
        self.entries
            .iter()
            .find(|e| e.id == reg_id)
            .map(|e| e.value)
    }

    /// Harvests newly observed addresses, return words, and storage words from a concrete execution.
    pub fn ingest_recorder(&mut self, rec: &CallBoundaryRecorder) {
        for &addr in &rec.observed_addresses {
            self.insert_address(addr);
        }
        for &(callee, word) in &rec.observed_return_words {
            self.insert(RegisterKind::ReturnDataWord, Some(callee), word);
        }
        for &(contract, word) in &rec.observed_storage_words {
            self.insert(RegisterKind::StorageWord, Some(contract), word);
        }
    }

    /// Exports `(register_id, value)` pairs consumed by `saturate_tier0_domains`.
    pub fn as_tier0_pairs(&self) -> Vec<(u32, U256)> {
        self.entries.iter().map(|e| (e.id, e.value)).collect()
    }

    /// Deterministically unifies ABI `CalldataWord` slots of `morphism_id` using:
    /// 1. `ParamDomain::exact`, `equals_caller`, `equals_this`;
    /// 2. `Tier0DomainSnapshot::register_bindings` (`ReducedProduct::DstClosure` equalities to
    ///    observed registers or grounded storage `SlotFamilyId`s);
    /// 3. 160-bit address-masked slots (`TNum::ADDRESS`) unified with observed topology/callback addresses;
    /// 4. Clamping `seed_words` into `[min, max]` & `TNum` bitmask while avoiding `not_equal`.
    #[allow(clippy::too_many_arguments)]
    pub fn unify_calldata_words<S: ConcreteStateView>(
        &self,
        hg: &LepHypergraph,
        morphism_id: u32,
        tier0: &Tier0DomainSnapshot,
        state: &S,
        caller: Address,
        target: Address,
        preferred_recipient: Address,
        seed_words: &[U256],
    ) -> Vec<U256> {
        let abi_words = hg
            .morphisms
            .get(morphism_id as usize)
            .map(|m| m.abi_words)
            .unwrap_or(0)
            .max(tier0.param_bounds.len())
            .max(seed_words.len());

        let caller_word = address_to_word(caller);
        let target_word = address_to_word(target);
        let recip_word = address_to_word(preferred_recipient);

        let mut out = Vec::with_capacity(abi_words);
        for idx in 0..abi_words {
            let seed = seed_words.get(idx).copied().unwrap_or(U256::ZERO);
            let Some(dom) = tier0.param_bounds.get(idx) else {
                out.push(seed);
                continue;
            };

            if let Some(exact) = dom.exact {
                out.push(exact);
                continue;
            }
            if dom.equals_caller && !caller.is_zero() {
                out.push(caller_word);
                continue;
            }
            if dom.equals_this && !target.is_zero() {
                out.push(target_word);
                continue;
            }

            // Check `DstClosure` register unification `(param_idx, reg_or_slot_id)`.
            if let Some(&(_, bound_id)) = tier0.register_bindings.iter().find(|&&(p, _)| p == idx) {
                if let Some(reg_val) = self.lookup(bound_id) {
                    out.push(constrain_to_domain(reg_val, dom));
                    continue;
                }
                if let Some(sf_node) = hg.slot_families.get(bound_id as usize) {
                    let sto_val = match sf_node.kind {
                        SlotFamilyKind::Scalar(slot) => state.storage(sf_node.contract_id, slot),
                        SlotFamilyKind::Transient(slot) => {
                            state.transient(sf_node.contract_id, slot)
                        }
                        SlotFamilyKind::Balance => state.balance(sf_node.contract_id),
                        _ => seed,
                    };
                    out.push(constrain_to_domain(sto_val, dom));
                    continue;
                }
            }

            // If `TNum` constrains upper 96 bits to zero (160-bit address slot) and seed is 0,
            // bind deterministically to `preferred_recipient` or an observed `Address` register.
            if is_address_shaped_domain(dom) && seed.is_zero() {
                let candidate = if !preferred_recipient.is_zero()
                    && !dom.not_equal.contains(&recip_word)
                {
                    recip_word
                } else {
                    self.entries
                        .iter()
                        .find(|e| e.kind == RegisterKind::Address && !dom.not_equal.contains(&e.value))
                        .map(|e| e.value)
                        .unwrap_or(caller_word)
                };
                out.push(constrain_to_domain(candidate, dom));
                continue;
            }

            out.push(constrain_to_domain(seed, dom));
        }

        out
    }
}

/// Encodes `[4-byte selector (unless fallback)] || abi_words[0..k]` into raw EVM calldata bytes.
pub fn encode_morphism_calldata(hg: &LepHypergraph, morphism_id: u32, words: &[U256]) -> Vec<u8> {
    let Some(m) = hg.morphisms.get(morphism_id as usize) else {
        return Vec::new();
    };
    let is_fb = hg.is_fallback_morphism(morphism_id);
    let prefix_len = if is_fb { 0 } else { 4 };
    let mut cd = Vec::with_capacity(prefix_len + words.len() * 32);
    if !is_fb {
        cd.extend_from_slice(&m.selector);
    }
    for w in words {
        cd.extend_from_slice(&w.to_be_bytes::<32>());
    }
    cd
}

pub fn address_to_word(addr: Address) -> U256 {
    let mut buf = [0u8; 32];
    buf[12..32].copy_from_slice(addr.as_slice());
    U256::from_be_bytes(buf)
}

fn is_address_shaped_domain(dom: &ParamDomain) -> bool {
    let addr_max = (U256::from(1u64) << 160usize) - U256::from(1u64);
    let known_zero_upper = (dom.tnum_mask | dom.tnum_value) <= addr_max && dom.tnum_mask != U256::ZERO;
    known_zero_upper || (dom.max <= addr_max && dom.max > U256::from(0xffffu64))
}

/// Projects `val` into `[dom.min, dom.max]`, applies `TNum` known bits `(val & dom.tnum_mask) | dom.tnum_value`,
/// and nudges off any forbidden `dom.not_equal` point within `[dom.min, dom.max]`.
pub fn constrain_to_domain(mut val: U256, dom: &ParamDomain) -> U256 {
    if let Some(exact) = dom.exact {
        return exact;
    }
    if !dom.is_signed && dom.min <= dom.max {
        if val < dom.min {
            val = dom.min;
        } else if val > dom.max {
            val = dom.max;
        }
    }
    // Apply TNum known bits: bits where `tnum_mask == 0` are fixed to `tnum_value`.
    val = (val & dom.tnum_mask) | (dom.tnum_value & !dom.tnum_mask);
    if !dom.is_signed && dom.min <= dom.max {
        if val < dom.min {
            val = dom.min;
        } else if val > dom.max {
            val = dom.max;
        }
    }
    let mut guard = 0usize;
    while dom.not_equal.contains(&val) && guard < 8 {
        if val < dom.max {
            val = val.saturating_add(U256::from(1u64));
        } else if val > dom.min {
            val = val.saturating_sub(U256::from(1u64));
        } else {
            break;
        }
        guard += 1;
    }
    val
}
