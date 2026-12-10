//! 3-Level Copy-on-Write `revm 42` State Tree `\mathcal{T}` & 2-Slot Pareto-Extremal Archive.
//!
//! Strictly implements `docs/design.md` §3:
//! - **Level 1 (`CommittedWorld`)**: sealed inter-transaction world `W_t` (`CowOverlay` + `block_timestamp`,
//!   `block_number`; `Warp`/`Roll` legal iff active ROBDD frontier guards reference `Term::Env`).
//! - **Level 2 (`IntraTxCheckpoint`)**: intra-transaction router checkpoint `J_{t,i}` preserving
//!   committed `CowOverlay` + uncommitted storage/account delta + **EIP-1153 `TSTORE` transient storage**
//!   + open atomic router step sequence.
//! - **Level 3 (`CallbackSplice`)**: suspended mid-call continuation `(J_p, \Phi^{post}_c)` at
//!   `reentrant_feasible` / `torn_return` call sites expanding `\Phi^{post}_c \circ \tau_{cb} \circ \Phi^{pre}_c`.
//! - **`ParetoCorpusArchive`**: indexed by `\Sigma_{lep}(J)`, retaining at most **2 extremal states**
//!   `(\arg\min r_m, \arg\max r_m)` per active `DivTermSpec` ratio `r_m` (`O(M_div)` memory).

use alloy_primitives::{Address, Bytes, TxKind, U256};
use loom_fuzz_bridge::{
    AnalysisBundle, ConcreteStateView, DirtyEvalSummary, DivSignRegime, LepHypergraph,
    LepStateQuotient, ParamDomain, SlotFamilyId,
};
use loom_fuzz_rl::{UnsatMaskState, D_DYN_IN};
use revm::context::{BlockEnv, CfgEnv, Context, TxEnv};
use revm::context_interface::result::ExecutionResult;
use revm::database_interface::DatabaseCommit;
use revm::primitives::hardfork::SpecId;
use revm::{ExecuteEvm, MainBuilder, MainContext};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::action::{active_env_support, Action, RegisterPool};
use crate::vm::{
    materialize_callback_contract_staged, materialize_router_contract_for_caller, BaseState,
    CowOverlay, Deployment, MaterializedInnerCall, WorldDb,
};

/// Arena identifier for a committed world `W_t` (Level 1).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct WorldId(pub u32);

/// Arena identifier for any node in [`StateTree`] (Level 1, Level 2, or Level 3).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct StateNodeId(pub u32);

/// Errors returned when validating state-tree level transitions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateTreeError {
    InvalidNode(StateNodeId),
    EmptyCommitTx,
    IllegalEnvAdvance { warp_delta: u64, roll_delta: u64 },
    NotReentrantFeasible { call_site_id: u32 },
    CommitReverted(String),
}

impl std::fmt::Display for StateTreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidNode(id) => write!(f, "invalid state tree node id {}", id.0),
            Self::EmptyCommitTx => write!(f, "cannot CommitTx without open intra-tx router steps"),
            Self::IllegalEnvAdvance {
                warp_delta,
                roll_delta,
            } => write!(
                f,
                "illegal Warp({warp_delta})/Roll({roll_delta}): active ROBDD does not support Term::Env"
            ),
            Self::NotReentrantFeasible { call_site_id } => {
                write!(f, "call site {call_site_id} is not reentrant_feasible")
            }
            Self::CommitReverted(reason) => {
                write!(f, "atomic router CommitTx reverted in revm: {reason}")
            }
        }
    }
}

impl std::error::Error for StateTreeError {}

/// One parameterized concrete router step recorded inside an open `IntraTxCheckpoint` (or `CallbackSplice`),
/// retaining parameter domains so `bilevel_opt` can jointly re-evaluate continuous prefix holes `x_{1..k}`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RouterStepRecord {
    pub action: Action,
    pub target: Address,
    pub value: U256,
    pub calldata: Vec<u8>,
    pub morphism_id: u32,
    pub param_words: Vec<U256>,
    pub param_domains: Vec<ParamDomain>,
    pub call_value_bounds: (U256, U256),
    /// Optional staged inner callback calls materialized for `Action::Splice`.
    pub callback_stages: Vec<Vec<MaterializedInnerCall>>,
}

/// One sealed transaction along a committed path `W_0 -> W_T`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CommittedTxRecord {
    pub from_world: WorldId,
    pub to_world: WorldId,
    pub caller: Address,
    pub router_target: Address,
    pub value: U256,
    pub calldata: Vec<u8>,
    pub router_steps: Vec<RouterStepRecord>,
    pub callback_runtime: Option<Vec<u8>>,
    pub router_runtime: Option<Vec<u8>>,
    pub block_timestamp: u64,
    pub block_number: u64,
    pub warp_delta: u64,
    pub roll_delta: u64,
    pub gas_used: u64,
}

/// Level 1: Inter-Transaction Committed World `W_t`.
#[derive(Clone)]
pub struct CommittedWorld {
    pub world_id: WorldId,
    pub parent_world: Option<WorldId>,
    pub overlay: Arc<CowOverlay>,
    pub block_timestamp: u64,
    pub block_number: u64,
    pub cumulative_gas_used: u64,
    pub last_tx: Option<CommittedTxRecord>,
}

/// Level 2: Intra-Transaction `revm::JournaledState` Checkpoint `J_{t,i}`
/// preserving EIP-1153 `TSTORE` transient storage and open atomic router context.
#[derive(Clone)]
pub struct IntraTxCheckpoint {
    pub committed_world: WorldId,
    pub committed_overlay: Arc<CowOverlay>,
    pub in_tx_overlay: CowOverlay,
    /// EIP-1153 `TSTORE`/`TLOAD` transient storage map kept alive across `Step`s until `CommitTx`.
    pub transient_storage: BTreeMap<(Address, U256), U256>,
    pub open_router_steps: Vec<RouterStepRecord>,
    pub block_timestamp: u64,
    pub block_number: u64,
    pub in_tx_gas_used: u64,
}

/// Suspended outer continuation `\Phi^{post}_c` at a Level-3 `CallbackSplice`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PhiPostContinuation {
    pub outer_morphism_id: u32,
    pub call_site_id: u32,
    pub post_writes: Vec<SlotFamilyId>,
    pub torn_return: bool,
}

/// Level 3: Algebraic Callback Splice `(J_p, \Phi^{post}_c)` at a `reentrant_feasible` cut-point.
#[derive(Clone)]
pub struct CallbackSplice {
    pub committed_world: WorldId,
    pub parent_checkpoint: StateNodeId,
    pub committed_overlay: Arc<CowOverlay>,
    /// Semi-committed state `J_p` after `\Phi^{pre}_c` and any executed `\tau_{cb}` sub-steps.
    pub splice_overlay: CowOverlay,
    pub transient_storage: BTreeMap<(Address, U256), U256>,
    pub phi_post: PhiPostContinuation,
    pub cb_steps: Vec<RouterStepRecord>,
    pub block_timestamp: u64,
    pub block_number: u64,
}

/// Physical EVM execution level of a [`StateNode`].
#[derive(Clone)]
pub enum StateLevel {
    /// Level 1: Sealed inter-transaction world `W_t`.
    Committed(CommittedWorld),
    /// Level 2: Open intra-transaction checkpoint `J_{t,i}` (retaining `TSTORE` & flash-loan frame).
    IntraTx(IntraTxCheckpoint),
    /// Level 3: Suspended mid-call callback splice `(J_p, \Phi^{post}_c)`.
    Splice(CallbackSplice),
}

impl StateLevel {
    #[inline]
    pub fn level_number(&self) -> u8 {
        match self {
            Self::Committed(_) => 1,
            Self::IntraTx(_) => 2,
            Self::Splice(_) => 3,
        }
    }

    #[inline]
    pub fn block_timestamp(&self) -> u64 {
        match self {
            Self::Committed(w) => w.block_timestamp,
            Self::IntraTx(j) => j.block_timestamp,
            Self::Splice(s) => s.block_timestamp,
        }
    }

    #[inline]
    pub fn block_number(&self) -> u64 {
        match self {
            Self::Committed(w) => w.block_number,
            Self::IntraTx(j) => j.block_number,
            Self::Splice(s) => s.block_number,
        }
    }

    #[inline]
    pub fn committed_world_id(&self) -> WorldId {
        match self {
            Self::Committed(w) => w.world_id,
            Self::IntraTx(j) => j.committed_world,
            Self::Splice(s) => s.committed_world,
        }
    }

    #[inline]
    pub fn has_open_intra_tx_steps(&self) -> bool {
        match self {
            Self::IntraTx(j) => !j.open_router_steps.is_empty(),
            _ => false,
        }
    }

    /// Materializes a CoW `CowOverlay` representing the live persistent state at this node.
    pub fn effective_overlay(&self) -> CowOverlay {
        match self {
            Self::Committed(w) => (*w.overlay).clone(),
            Self::IntraTx(j) => j.in_tx_overlay.clone(),
            Self::Splice(s) => s.splice_overlay.clone(),
        }
    }

    /// Live EIP-1153 transient storage map (`empty` at Level-1 `CommittedWorld` boundaries!).
    pub fn transient_map(&self) -> BTreeMap<(Address, U256), U256> {
        match self {
            Self::Committed(_) => BTreeMap::new(),
            Self::IntraTx(j) => j.transient_storage.clone(),
            Self::Splice(s) => s.transient_storage.clone(),
        }
    }
}

/// One node in the persistent 3-level CoW EVM state tree `\mathcal{T}`.
#[derive(Clone)]
pub struct StateNode {
    pub id: StateNodeId,
    pub parent: Option<StateNodeId>,
    pub action_from_parent: Option<Action>,
    pub depth: u32,
    pub level: StateLevel,
    pub quotient: LepStateQuotient,
    pub registers: RegisterPool,
    pub unsat_mask: UnsatMaskState,
    pub dirty_slot_families: Vec<SlotFamilyId>,
    pub flipped_guards: Vec<u32>,
}

/// Zero-copy [`ConcreteStateView`] adapter over any node in [`StateTree`].
pub struct StateNodeView<'a> {
    pub base: &'a BaseState,
    pub contract_addrs: &'a [Address],
    pub caller: Address,
    pub level: &'a StateLevel,
}

impl ConcreteStateView for StateNodeView<'_> {
    fn storage(&self, contract_id: u32, slot: U256) -> U256 {
        let Some(&addr) = self.contract_addrs.get(contract_id as usize) else {
            return U256::ZERO;
        };
        let overlay = match self.level {
            StateLevel::Committed(w) => w.overlay.as_ref(),
            StateLevel::IntraTx(j) => &j.in_tx_overlay,
            StateLevel::Splice(s) => &s.splice_overlay,
        };
        if let Some(&v) = overlay.storage.get(&(addr, slot)) {
            return v;
        }
        if overlay.cleared_storage.contains(&addr) {
            return U256::ZERO;
        }
        self.base.read_initial_storage(addr, slot)
    }

    fn transient(&self, contract_id: u32, slot: U256) -> U256 {
        let Some(&addr) = self.contract_addrs.get(contract_id as usize) else {
            return U256::ZERO;
        };
        match self.level {
            StateLevel::Committed(_) => U256::ZERO,
            StateLevel::IntraTx(j) => j
                .transient_storage
                .get(&(addr, slot))
                .copied()
                .unwrap_or(U256::ZERO),
            StateLevel::Splice(s) => s
                .transient_storage
                .get(&(addr, slot))
                .copied()
                .unwrap_or(U256::ZERO),
        }
    }

    fn balance(&self, contract_id: u32) -> U256 {
        let Some(&addr) = self.contract_addrs.get(contract_id as usize) else {
            return U256::ZERO;
        };
        let overlay = match self.level {
            StateLevel::Committed(w) => w.overlay.as_ref(),
            StateLevel::IntraTx(j) => &j.in_tx_overlay,
            StateLevel::Splice(s) => &s.splice_overlay,
        };
        if let Some(acc) = overlay.accounts.get(&addr) {
            return acc.as_ref().map(|a| a.balance).unwrap_or(U256::ZERO);
        }
        self.base.read_initial_balance(addr)
    }

    fn timestamp(&self) -> u64 {
        self.level.block_timestamp()
    }

    fn block_number(&self) -> u64 {
        self.level.block_number()
    }

    fn caller(&self) -> [u8; 20] {
        self.caller.into_array()
    }

    fn contract_address(&self, contract_id: u32) -> Option<[u8; 20]> {
        self.contract_addrs
            .get(contract_id as usize)
            .map(|a| a.into_array())
    }
}

// ============================================================================
// 2-Slot Pareto-Extremal Archive (`docs/design.md` §3.2)
// ============================================================================

/// Canonical semantic equivalence key `\Sigma_{lep}(J)`.
pub type QuotientKey = (u64, Vec<DivSignRegime>);

/// Dual extremal state slots `(\arg\min r_m, \arg\max r_m)` for one `DivTermSpec` `m`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ParetoSlotPair {
    pub min_slot: Option<(StateNodeId, f64)>,
    pub max_slot: Option<(StateNodeId, f64)>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct QuotientBucket {
    /// Used when `num_div_terms == 0`: single canonical state per quotient class.
    singleton: Option<StateNodeId>,
    /// `len == num_div_terms`: at most 2 extremal states `(argmin r_m, argmax r_m)` per `DivTermSpec`.
    div_extremes: Vec<ParetoSlotPair>,
}

/// Result of attempting to insert a state into [`ParetoCorpusArchive`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArchiveInsertOutcome {
    /// Brand-new `\Sigma_{lep}` quotient equivalence class discovered.
    NewQuotientClass,
    /// Existing quotient class, strictly refreshed `>= 1` extremal `r_m` Pareto slot.
    RefreshedParetoExtreme { slots_updated: usize },
    /// Dominated interior ratio within an already-populated `\Sigma_{lep}` class (dropped).
    Dominated,
}

impl ArchiveInsertOutcome {
    #[inline]
    pub fn is_admitted(self) -> bool {
        !matches!(self, Self::Dominated)
    }
}

/// 2-Slot Pareto-Extremal Corpus Archive indexed by `\Sigma_{lep}(J)` (`O(M_div)` bounded capacity per quotient).
#[derive(Clone, Debug)]
pub struct ParetoCorpusArchive {
    num_div_terms: usize,
    buckets: HashMap<QuotientKey, QuotientBucket>,
    total_admitted: usize,
    total_dominated: usize,
}

impl ParetoCorpusArchive {
    pub fn new(num_div_terms: usize) -> Self {
        Self {
            num_div_terms,
            buckets: HashMap::new(),
            total_admitted: 0,
            total_dominated: 0,
        }
    }

    #[inline]
    pub fn quotient_class_count(&self) -> usize {
        self.buckets.len()
    }

    #[inline]
    pub fn total_admitted(&self) -> usize {
        self.total_admitted
    }

    #[inline]
    pub fn total_dominated(&self) -> usize {
        self.total_dominated
    }

    /// Inserts `(node_id, quotient)` according to the 2-Slot Pareto-Extremal Archive Law (`design.md` §3.2).
    pub fn insert(
        &mut self,
        node_id: StateNodeId,
        quotient: &LepStateQuotient,
    ) -> ArchiveInsertOutcome {
        let key = quotient.quotient_key();
        let is_new = !self.buckets.contains_key(&key);
        let m_div = self.num_div_terms.max(quotient.div_ratios.len());

        let bucket = self.buckets.entry(key).or_insert_with(|| QuotientBucket {
            singleton: None,
            div_extremes: vec![ParetoSlotPair::default(); m_div],
        });
        if bucket.div_extremes.len() < m_div {
            bucket.div_extremes.resize(m_div, ParetoSlotPair::default());
        }

        if m_div == 0 {
            if bucket.singleton.is_none() {
                bucket.singleton = Some(node_id);
                self.total_admitted += 1;
                return ArchiveInsertOutcome::NewQuotientClass;
            }
            self.total_dominated += 1;
            return ArchiveInsertOutcome::Dominated;
        }

        let mut updated = 0usize;
        for m in 0..m_div {
            let r = quotient.div_ratios.get(m).copied().unwrap_or(0.0);
            let r = if r.is_finite() { r } else { 0.0 };
            let pair = &mut bucket.div_extremes[m];

            match pair.min_slot {
                None => {
                    pair.min_slot = Some((node_id, r));
                    updated += 1;
                }
                Some((_, cur_min)) if r + 1e-12 < cur_min => {
                    pair.min_slot = Some((node_id, r));
                    updated += 1;
                }
                _ => {}
            }

            match pair.max_slot {
                None => {
                    pair.max_slot = Some((node_id, r));
                    updated += 1;
                }
                Some((_, cur_max)) if r > cur_max + 1e-12 => {
                    pair.max_slot = Some((node_id, r));
                    updated += 1;
                }
                _ => {}
            }
        }

        if is_new {
            self.total_admitted += 1;
            ArchiveInsertOutcome::NewQuotientClass
        } else if updated > 0 {
            self.total_admitted += 1;
            ArchiveInsertOutcome::RefreshedParetoExtreme {
                slots_updated: updated,
            }
        } else {
            self.total_dominated += 1;
            ArchiveInsertOutcome::Dominated
        }
    }

    /// Returns all unique active `StateNodeId`s retained inside quotient bucket `key`.
    /// Strictly bounded by `max(1, 2 * M_div)`!
    pub fn retained_nodes_in_class(&self, quotient: &LepStateQuotient) -> Vec<StateNodeId> {
        let Some(bucket) = self.buckets.get(&quotient.quotient_key()) else {
            return Vec::new();
        };
        let mut set = BTreeSet::new();
        if let Some(s) = bucket.singleton {
            set.insert(s);
        }
        for pair in &bucket.div_extremes {
            if let Some((id, _)) = pair.min_slot {
                set.insert(id);
            }
            if let Some((id, _)) = pair.max_slot {
                set.insert(id);
            }
        }
        set.into_iter().collect()
    }

    /// Returns all unique retained `StateNodeId`s across the entire archive.
    pub fn all_retained_nodes(&self) -> Vec<StateNodeId> {
        let mut set = BTreeSet::new();
        for bucket in self.buckets.values() {
            if let Some(s) = bucket.singleton {
                set.insert(s);
            }
            for pair in &bucket.div_extremes {
                if let Some((id, _)) = pair.min_slot {
                    set.insert(id);
                }
                if let Some((id, _)) = pair.max_slot {
                    set.insert(id);
                }
            }
        }
        set.into_iter().collect()
    }
}

// ============================================================================
// Persistent 3-Level CoW `revm 42` State Tree `\mathcal{T}`
// ============================================================================

/// Actor & environment configuration for [`StateTree`].
#[derive(Clone, Debug)]
pub struct StateTreeConfig {
    pub actor_eoa: Address,
    pub router_addr: Address,
    pub callback_addr: Address,
    pub initial_timestamp: u64,
    pub initial_block_number: u64,
    pub gas_limit: u64,
    pub gas_price_wei: u128,
}

impl Default for StateTreeConfig {
    fn default() -> Self {
        Self {
            actor_eoa: Address::from([0xA1; 20]),
            router_addr: Address::from([0xA2; 20]),
            callback_addr: Address::from([0xA3; 20]),
            initial_timestamp: 1_700_000_000,
            initial_block_number: 19_000_000,
            gas_limit: 12_000_000,
            gas_price_wei: 0,
        }
    }
}

/// Persistent 3-Level Copy-on-Write `revm 42` State Tree `\mathcal{T}`.
pub struct StateTree {
    pub base: Arc<BaseState>,
    pub config: StateTreeConfig,
    pub contract_addrs: Vec<Address>,
    addr_to_contract_id: HashMap<Address, u32>,
    nodes: Vec<StateNode>,
    worlds: Vec<WorldId>,
    pub archive: ParetoCorpusArchive,
    root_quotient: LepStateQuotient,
}

impl StateTree {
    /// Initializes a new 3-level CoW state tree rooted at `W_0`.
    pub fn new(
        base: Arc<BaseState>,
        bundle: &AnalysisBundle,
        hg: &LepHypergraph,
        config: StateTreeConfig,
    ) -> Self {
        let contract_addrs: Vec<Address> = bundle
            .contracts
            .iter()
            .map(|c| Address::from(c.address))
            .collect();
        let mut addr_to_contract_id = HashMap::with_capacity(contract_addrs.len());
        for (i, &addr) in contract_addrs.iter().enumerate() {
            addr_to_contract_id.insert(addr, i as u32);
        }

        let root_overlay = Arc::new(CowOverlay::default());
        let root_level = StateLevel::Committed(CommittedWorld {
            world_id: WorldId(0),
            parent_world: None,
            overlay: root_overlay,
            block_timestamp: config.initial_timestamp,
            block_number: config.initial_block_number,
            cumulative_gas_used: 0,
            last_tx: None,
        });

        let root_view = StateNodeView {
            base: &base,
            contract_addrs: &contract_addrs,
            caller: config.router_addr,
            level: &root_level,
        };
        let root_quotient = LepStateQuotient::evaluate_full(hg, bundle, &root_view);
        let raw_addrs: Vec<[u8; 20]> = bundle.contracts.iter().map(|c| c.address).collect();
        let registers = RegisterPool::with_topology_addresses(
            &raw_addrs,
            config.actor_eoa,
            config.router_addr,
            config.callback_addr,
        );

        let mut archive = ParetoCorpusArchive::new(hg.div_terms.len());
        let root_id = StateNodeId(0);
        archive.insert(root_id, &root_quotient);

        let root_node = StateNode {
            id: root_id,
            parent: None,
            action_from_parent: None,
            depth: 0,
            level: root_level,
            quotient: root_quotient.clone(),
            registers,
            unsat_mask: UnsatMaskState::new(),
            dirty_slot_families: Vec::new(),
            flipped_guards: Vec::new(),
        };

        Self {
            base,
            config,
            contract_addrs,
            addr_to_contract_id,
            nodes: vec![root_node],
            worlds: vec![WorldId(0)],
            archive,
            root_quotient,
        }
    }

    #[inline]
    pub fn root_id(&self) -> StateNodeId {
        StateNodeId(0)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn node(&self, id: StateNodeId) -> &StateNode {
        &self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn node_mut(&mut self, id: StateNodeId) -> &mut StateNode {
        &mut self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn get_node(&self, id: StateNodeId) -> Option<&StateNode> {
        self.nodes.get(id.0 as usize)
    }

    #[inline]
    pub fn contract_id_of(&self, addr: Address) -> Option<u32> {
        self.addr_to_contract_id.get(&addr).copied()
    }

    /// Zero-copy [`ConcreteStateView`] over node `id`.
    pub fn state_view(&self, id: StateNodeId) -> StateNodeView<'_> {
        let node = self.node(id);
        StateNodeView {
            base: &self.base,
            contract_addrs: &self.contract_addrs,
            caller: self.config.router_addr,
            level: &node.level,
        }
    }

    /// Creates a CoW `WorldDb` initialized to the exact persistent overlay of `id`.
    pub fn world_db_at(&self, id: StateNodeId) -> WorldDb {
        let overlay = self.node(id).level.effective_overlay();
        WorldDb::from_overlay(self.base.clone(), overlay)
    }

    ///Coalition addresses (`[actor_eoa, router_addr, callback_addr]`) valued by `\varphi_{econ}`.
    pub fn coalition(&self) -> [Address; 3] {
        [
            self.config.actor_eoa,
            self.config.router_addr,
            self.config.callback_addr,
        ]
    }

    /// Maps concrete `(Address, slot, is_transient)` writes onto `(contract_id, slot, is_transient)`
    /// tuples for $O(|\Delta J|)$ `LepStateQuotient::update_incremental`.
    pub fn map_dirty_slots(
        &self,
        persistent: &[(Address, U256)],
        transient: &[(Address, U256, U256)],
    ) -> Vec<(u32, U256, bool)> {
        let mut out = Vec::with_capacity(persistent.len() + transient.len());
        for &(addr, slot) in persistent {
            if let Some(cid) = self.contract_id_of(addr) {
                out.push((cid, slot, false));
            }
        }
        for &(addr, slot, _) in transient {
            if let Some(cid) = self.contract_id_of(addr) {
                out.push((cid, slot, true));
            }
        }
        out
    }

    /// Appends a Level-2 `IntraTxCheckpoint` child `J_{t,i+1}` preserving `TSTORE` transient storage
    /// and extending the open atomic router step sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn push_intra_tx_child(
        &mut self,
        parent_id: StateNodeId,
        action: Action,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
        next_overlay: CowOverlay,
        next_transient: BTreeMap<(Address, U256), U256>,
        step_record: RouterStepRecord,
        dirty_persistent: &[(Address, U256)],
        dirty_transient: &[(Address, U256, U256)],
        step_gas_used: u64,
        mut child_registers: RegisterPool,
    ) -> (StateNodeId, ArchiveInsertOutcome, DirtyEvalSummary) {
        let (
            committed_world,
            committed_overlay,
            mut open_steps,
            block_ts,
            block_num,
            prev_gas,
            parent_depth,
            parent_quotient,
            parent_mask,
        ) = {
            let p = self.node(parent_id);
            let (cw, co, steps, gas) = match &p.level {
                StateLevel::Committed(w) => (w.world_id, w.overlay.clone(), Vec::new(), 0),
                StateLevel::IntraTx(j) => (
                    j.committed_world,
                    j.committed_overlay.clone(),
                    j.open_router_steps.clone(),
                    j.in_tx_gas_used,
                ),
                StateLevel::Splice(s) => (
                    s.committed_world,
                    s.committed_overlay.clone(),
                    s.cb_steps.clone(),
                    0,
                ),
            };
            (
                cw,
                co,
                steps,
                p.level.block_timestamp(),
                p.level.block_number(),
                gas,
                p.depth,
                p.quotient.clone(),
                p.unsat_mask.clone(),
            )
        };

        open_steps.push(step_record);
        let child_level = StateLevel::IntraTx(IntraTxCheckpoint {
            committed_world,
            committed_overlay,
            in_tx_overlay: next_overlay,
            transient_storage: next_transient,
            open_router_steps: open_steps,
            block_timestamp: block_ts,
            block_number: block_num,
            in_tx_gas_used: prev_gas.saturating_add(step_gas_used),
        });

        let dirty_mapped = self.map_dirty_slots(dirty_persistent, dirty_transient);
        let temp_view = StateNodeView {
            base: &self.base,
            contract_addrs: &self.contract_addrs,
            caller: self.config.router_addr,
            level: &child_level,
        };
        let (quotient, summary) =
            parent_quotient.update_incremental(hg, bundle, &temp_view, &dirty_mapped);

        let written_slot_ids: Vec<u32> = summary
            .touched_slot_families
            .iter()
            .map(|sf| sf.0)
            .collect();
        let next_mask = parent_mask.after_transition(&written_slot_ids);

        // Ensure router/callback addresses remain in registers.
        child_registers.insert_address(self.config.router_addr);

        let child_id = StateNodeId(self.nodes.len() as u32);
        let archive_outcome = self.archive.insert(child_id, &quotient);

        self.nodes.push(StateNode {
            id: child_id,
            parent: Some(parent_id),
            action_from_parent: Some(action),
            depth: parent_depth + 1,
            level: child_level,
            quotient,
            registers: child_registers,
            unsat_mask: next_mask,
            dirty_slot_families: summary.touched_slot_families.clone(),
            flipped_guards: summary.flipped_guards.clone(),
        });

        (child_id, archive_outcome, summary)
    }

    /// Creates an explicit Level-3 `CallbackSplice(J_p, \Phi^{post}_c)` node at a
    /// `reentrant_feasible` (or `torn_return`) call site (`docs/design.md` §3.1 Level 3).
    pub fn push_callback_splice_node(
        &mut self,
        parent_id: StateNodeId,
        call_site_id: u32,
        cb_morphisms: Vec<u32>,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
        mid_overlay: CowOverlay,
        mid_transient: BTreeMap<(Address, U256), U256>,
    ) -> Result<StateNodeId, StateTreeError> {
        let Some(cs) = hg.call_sites.get(call_site_id as usize) else {
            return Err(StateTreeError::NotReentrantFeasible { call_site_id });
        };
        if !cs.reentrant_feasible && !cs.torn_return {
            return Err(StateTreeError::NotReentrantFeasible { call_site_id });
        }

        let p = self.node(parent_id).clone();
        let committed_overlay = match &p.level {
            StateLevel::Committed(w) => w.overlay.clone(),
            StateLevel::IntraTx(j) => j.committed_overlay.clone(),
            StateLevel::Splice(s) => s.committed_overlay.clone(),
        };

        let phi_post = PhiPostContinuation {
            outer_morphism_id: cs.morphism_id,
            call_site_id,
            post_writes: cs.post_writes.clone(),
            torn_return: cs.torn_return,
        };
        let level = StateLevel::Splice(CallbackSplice {
            committed_world: p.level.committed_world_id(),
            parent_checkpoint: parent_id,
            committed_overlay,
            splice_overlay: mid_overlay,
            transient_storage: mid_transient,
            phi_post,
            cb_steps: Vec::new(),
            block_timestamp: p.level.block_timestamp(),
            block_number: p.level.block_number(),
        });

        let view = StateNodeView {
            base: &self.base,
            contract_addrs: &self.contract_addrs,
            caller: self.config.callback_addr,
            level: &level,
        };
        let quotient = LepStateQuotient::evaluate_full(hg, bundle, &view);
        let child_id = StateNodeId(self.nodes.len() as u32);
        self.archive.insert(child_id, &quotient);

        self.nodes.push(StateNode {
            id: child_id,
            parent: Some(parent_id),
            action_from_parent: Some(Action::Splice {
                call_site_id,
                cb_morphisms,
            }),
            depth: p.depth + 1,
            level,
            quotient,
            registers: p.registers,
            unsat_mask: p.unsat_mask,
            dirty_slot_families: Vec::new(),
            flipped_guards: Vec::new(),
        });

        Ok(child_id)
    }

    /// Seals an open Level-2 `IntraTxCheckpoint` `J_{t,i}` into Level-1 `CommittedWorld` `W_{t+1}`
    /// (`Action::CommitTx { warp_delta, roll_delta }`):
    /// 1. Validates `warp_delta` / `roll_delta` against `active_env_support(hg, Some(&quotient))`;
    /// 2. Re-verifies the entire open router call sequence atomically as ONE single `revm`
    ///    transaction on `W_t` (`actor_eoa -> router_addr`), ensuring atomic flash-loan repayment,
    ///    exact single-tx EIP-1153 `TSTORE` lifetime, and clearing `transient_storage` in `W_{t+1}`!
    pub fn commit_tx(
        &mut self,
        checkpoint_id: StateNodeId,
        warp_delta: u64,
        roll_delta: u64,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
    ) -> Result<(StateNodeId, WorldId), StateTreeError> {
        let node = self
            .get_node(checkpoint_id)
            .ok_or(StateTreeError::InvalidNode(checkpoint_id))?
            .clone();

        let StateLevel::IntraTx(ref j) = node.level else {
            return Err(StateTreeError::EmptyCommitTx);
        };
        if j.open_router_steps.is_empty() {
            return Err(StateTreeError::EmptyCommitTx);
        }

        if warp_delta > 0 || roll_delta > 0 {
            let (allow_warp, allow_roll) = active_env_support(hg, Some(&node.quotient));
            if (warp_delta > 0 && !allow_warp) || (roll_delta > 0 && !allow_roll) {
                return Err(StateTreeError::IllegalEnvAdvance {
                    warp_delta,
                    roll_delta,
                });
            }
        }

        // Assemble atomic single-transaction router + staged callback runtime on `W_t`.
        let mut inner_calls = Vec::with_capacity(j.open_router_steps.len());
        let mut all_cb_stages: Vec<Vec<MaterializedInnerCall>> = Vec::new();
        let mut total_value = U256::ZERO;

        for step in &j.open_router_steps {
            total_value = total_value.saturating_add(step.value);
            inner_calls.push(MaterializedInnerCall {
                target: step.target,
                value: step.value,
                calldata: step.calldata.clone(),
            });
            for stage in &step.callback_stages {
                if !stage.is_empty() {
                    all_cb_stages.push(stage.clone());
                }
            }
        }

        let mut db = WorldDb::from_overlay(self.base.clone(), (*j.committed_overlay).clone());

        let callback_runtime = if !all_cb_stages.is_empty() {
            let cb_code = materialize_callback_contract_staged(&all_cb_stages, &[], &[U256::ZERO]);
            db.install_deployment(&Deployment {
                address: self.config.callback_addr,
                runtime: cb_code.clone(),
                balance: U256::ZERO,
            });
            // Reset staged invocation counter `0xdead` for clean atomic tx start.
            db.overlay
                .storage
                .insert((self.config.callback_addr, U256::from(0xdeadu64)), U256::ZERO);
            Some(cb_code)
        } else {
            None
        };

        let r_code =
            materialize_router_contract_for_caller(self.config.actor_eoa, &inner_calls);
        db.install_deployment(&Deployment {
            address: self.config.router_addr,
            runtime: r_code.clone(),
            balance: U256::ZERO,
        });
        let (tx_target, tx_calldata, router_runtime) =
            (self.config.router_addr, Vec::new(), Some(r_code));

        let gas_fee_budget =
            U256::from(self.config.gas_limit).saturating_mul(U256::from(self.config.gas_price_wei));
        db.ensure_caller_balance(
            self.config.actor_eoa,
            total_value.saturating_add(gas_fee_budget),
        );

        let exec_res = {
            let ctx = Context::mainnet()
                .with_db(&mut db)
                .modify_cfg_chained(|c: &mut CfgEnv| {
                    c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                    c.disable_nonce_check = true;
                })
                .modify_block_chained(|b: &mut BlockEnv| {
                    b.timestamp = U256::from(j.block_timestamp);
                    b.number = U256::from(j.block_number);
                });
            let mut evm = ctx.build_mainnet();
            let tx = TxEnv::builder()
                .caller(self.config.actor_eoa)
                .kind(TxKind::Call(tx_target))
                .value(total_value)
                .data(Bytes::from(tx_calldata.clone()))
                .gas_limit(self.config.gas_limit)
                .gas_price(self.config.gas_price_wei)
                .build()
                .map_err(|e| StateTreeError::CommitReverted(format!("{e:?}")))?;
            evm.transact(tx)
                .map_err(|e| StateTreeError::CommitReverted(format!("{e:?}")))?
        };

        let gas_used = exec_res.result.tx_gas_used();
        match exec_res.result {
            ExecutionResult::Success { .. } => {
                db.commit(exec_res.state);
            }
        ExecutionResult::Revert { output, .. } => {
                return Err(StateTreeError::CommitReverted(format!(
                    "revert ({} bytes)",
                    output.len()
                )));
            }
            ExecutionResult::Halt { reason, .. } => {
                return Err(StateTreeError::CommitReverted(format!("halt: {reason:?}")));
            }
        }

        let next_world_id = WorldId(self.worlds.len() as u32);
        self.worlds.push(next_world_id);

        let next_ts = j.block_timestamp.saturating_add(warp_delta);
        let next_blk = j.block_number.saturating_add(roll_delta);

        let prev_cum_gas = self
            .nodes
            .iter()
            .find_map(|n| match &n.level {
                StateLevel::Committed(w) if w.world_id == j.committed_world => {
                    Some(w.cumulative_gas_used)
                }
                _ => None,
            })
            .unwrap_or(0);

        let tx_rec = CommittedTxRecord {
            from_world: j.committed_world,
            to_world: next_world_id,
            caller: self.config.actor_eoa,
            router_target: tx_target,
            value: total_value,
            calldata: tx_calldata,
            router_steps: j.open_router_steps.clone(),
            callback_runtime,
            router_runtime,
            block_timestamp: j.block_timestamp,
            block_number: j.block_number,
            warp_delta,
            roll_delta,
            gas_used,
        };

        // Note: Level-1 `CommittedWorld` has EMPTY transient storage (EIP-1153 tx boundary)!
        let committed_level = StateLevel::Committed(CommittedWorld {
            world_id: next_world_id,
            parent_world: Some(j.committed_world),
            overlay: Arc::new(db.overlay),
            block_timestamp: next_ts,
            block_number: next_blk,
            cumulative_gas_used: prev_cum_gas.saturating_add(gas_used),
            last_tx: Some(tx_rec),
        });

        let view = StateNodeView {
            base: &self.base,
            contract_addrs: &self.contract_addrs,
            caller: self.config.router_addr,
            level: &committed_level,
        };
        let quotient = LepStateQuotient::evaluate_full(hg, bundle, &view);

        let child_id = StateNodeId(self.nodes.len() as u32);
        self.archive.insert(child_id, &quotient);

        self.nodes.push(StateNode {
            id: child_id,
            parent: Some(checkpoint_id),
            action_from_parent: Some(Action::CommitTx {
                warp_delta,
                roll_delta,
            }),
            depth: node.depth + 1,
            level: committed_level,
            quotient,
            registers: node.registers,
            // Transient-dependent UNSAT masks clear across tx boundary; re-seed clean mask state.
            unsat_mask: UnsatMaskState::new(),
            dirty_slot_families: Vec::new(),
            flipped_guards: Vec::new(),
        });

        Ok((child_id, next_world_id))
    }

    /// Mechanical winning-path trace extraction `(W_0 -> W_T)` walking parent pointers from
    /// terminal committed node `terminal_id` back to `W_0`.
    pub fn extract_committed_path(&self, terminal_id: StateNodeId) -> Vec<CommittedTxRecord> {
        let mut txs = Vec::new();
        let mut cur = Some(terminal_id);
        while let Some(nid) = cur {
            let node = self.node(nid);
            if let StateLevel::Committed(ref w) = node.level {
                if let Some(ref tx) = w.last_tx {
                    txs.push(tx.clone());
                }
            }
            cur = node.parent;
        }
        txs.reverse();
        txs
    }

    /// Extracts the action sequence `(root -> ... -> node_id)` along parent pointers.
    pub fn extract_action_prefix(&self, node_id: StateNodeId) -> Vec<Action> {
        let mut acts = Vec::new();
        let mut cur = Some(node_id);
        while let Some(nid) = cur {
            let node = self.node(nid);
            if let Some(ref act) = node.action_from_parent {
                acts.push(act.clone());
            }
            cur = node.parent;
        }
        acts.reverse();
        acts
    }

    /// Computes sparse 12-dim dynamic node deltas `(node_idx, [f32; D_DYN_IN])` relative to `W_0`
    /// for `RelMpnn::forward_dynamic` (`docs/design.md` §6.1).
    pub fn build_dynamic_deltas(
        &self,
        node_id: StateNodeId,
        hg: &LepHypergraph,
    ) -> Vec<(u32, [f32; D_DYN_IN])> {
        let node = self.node(node_id);
        let mut delta_map: BTreeMap<u32, [f32; D_DYN_IN]> = BTreeMap::new();

        let is_intra_tx = matches!(node.level, StateLevel::IntraTx(_));
        let suspended_cs = match &node.level {
            StateLevel::Splice(s) => Some(s.phi_post.call_site_id),
            _ => None,
        };

        // 1. Dirty SlotFamily deltas on the incoming transition.
        for &sf in &node.dirty_slot_families {
            let nidx = hg.slot_node_idx(sf);
            let entry = delta_map.entry(nidx).or_insert([0.0; D_DYN_IN]);
            entry[0] = 1.0; // recently written
            entry[1] = if hg
                .slot_families
                .get(sf.0 as usize)
                .is_some_and(|s| s.kind.is_transient())
            {
                1.0
            } else {
                0.0
            };
            entry[2] = f32::from(u8::from(is_intra_tx));
        }

        // 2. DivSignRegime & ratio deltas relative to `W_0` projected onto their read SlotFamilies.
        for (m, div_spec) in hg.div_terms.iter().enumerate() {
            let cur_reg = node
                .quotient
                .div_regimes
                .get(m)
                .copied()
                .unwrap_or(DivSignRegime::Zero);
            let root_reg = self
                .root_quotient
                .div_regimes
                .get(m)
                .copied()
                .unwrap_or(DivSignRegime::Zero);
            let cur_r = node.quotient.div_ratios.get(m).copied().unwrap_or(0.0);
            let root_r = self.root_quotient.div_ratios.get(m).copied().unwrap_or(0.0);
            if cur_reg != root_reg || (cur_r - root_r).abs() > 1e-9 {
                let reg_norm = (cur_reg.as_u8() as f32) / 3.0;
                let log_delta = ((1.0 + cur_r.abs()).ln() - (1.0 + root_r.abs()).ln())
                    .clamp(-5.0, 5.0) as f32
                    / 5.0;
                for &sf in &div_spec.read_slots {
                    let nidx = hg.slot_node_idx(sf);
                    let entry = delta_map.entry(nidx).or_insert([0.0; D_DYN_IN]);
                    entry[3] = reg_norm;
                    entry[4] = log_delta;
                }
            }
        }

        // 3. ROBDD cofactor satisfaction changes on FrontierGuard nodes.
        for g_idx in 0..hg.frontier_guards.len() {
            let cur_sat = node.quotient.guard_satisfied(g_idx);
            let root_sat = self.root_quotient.guard_satisfied(g_idx);
            if cur_sat != root_sat {
                let nidx = hg.guard_node_idx(g_idx as u32);
                let entry = delta_map.entry(nidx).or_insert([0.0; D_DYN_IN]);
                entry[5] = f32::from(u8::from(cur_sat));
                entry[6] = if cur_sat { 1.0 } else { -1.0 };
            }
        }

        // 4. Suspended Level-3 `\Phi^{post}_c` callback continuation marker.
        if let Some(cs_id) = suspended_cs {
            let nidx = hg.call_site_node_idx(cs_id);
            let entry = delta_map.entry(nidx).or_insert([0.0; D_DYN_IN]);
            entry[7] = 1.0;
        }

        // 5. Active closed `UnsatCoreCone` markers (`UnsatMaskState`).
        for cone in node.unsat_mask.active_cones() {
            for &slot_id in &cone.read_slots {
                if (slot_id as usize) < hg.slot_families.len() {
                    let nidx = hg.slot_node_idx(SlotFamilyId(slot_id));
                    let entry = delta_map.entry(nidx).or_insert([0.0; D_DYN_IN]);
                    entry[8] = 1.0;
                }
            }
        }

        delta_map.into_iter().collect()
    }
}
