//! Quotiented `.lep` Effect Hypergraph (`\mathcal{H}_{lep}`) over `loom-evm v0.21.0`.
//!
//! Directly projects a multi-contract [`AnalysisBundle`] into a compact 4-arena typed hypergraph
//! (50–300 nodes per protocol bundle, zero text IR, zero case-by-case vulnerability rules):
//! 1. [`RegionMorphism`]: callable/spliceable `(contract_id, region_id, chain_id)` morphisms;
//! 2. [`SlotFamilyNode`] / [`SlotFamilyId`]: canonical persistent/transient/balance storage families;
//! 3. [`CallSiteNode`]: external call & callback splice sites with `args_x_tainted`,
//!    `reentrant_feasible`, `torn_return`, and post-call writes;
//! 4. [`FrontierGuardNode`]: dominating ROBDD frontier guards with read cones and unsharded-return flags;
//! plus [`DivTermSpec`] for storage-reading `Div`/`SDiv` terms classified by `loom_evm::reason::rounding`.
//!
//! Also provides:
//! - $O(|\Delta J|)$ inverted dirty-slot indices (`slot_to_guards`, `slot_to_divs`, `slot_to_writers`, `slot_to_readers`);
//! - Compile-once static node/edge feature extraction (`static_node_features`) for `loom-fuzz-rl`'s $E_{\text{static}}$;
//! - Day-0 parameter-free unweighted reverse multi-source BFS (`shortest_causal_hop_distances`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;

use alloy_primitives::U256;
use loom_evm::ep::graph::{ChainId, ChainKind, EdgeKind, Graph, GuardId, Node, NodeId, NodeOp, RegionId};
use loom_evm::ep::model::{EffectKind, HaltKind};
use loom_evm::reason::rounding::{classify_term, RoundingDir};
use loom_evm::term::model::{BinaryOp, CopySource, MemoryChain, StorageChain, Term};
use loom_evm::term::InputKind;
use loom_evm::word::Word;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::icfg::parse_selector_key;
use crate::loader::AnalysisBundle;
use crate::raw_dep::RegionIndex;

/// Node type tag for `RegionMorphism` in [`LepHypergraph::static_node_features`].
pub const NODE_TYPE_MORPHISM: u8 = 0;
/// Node type tag for `SlotFamily` in [`LepHypergraph::static_node_features`].
pub const NODE_TYPE_SLOT_FAMILY: u8 = 1;
/// Node type tag for `CallSite` in [`LepHypergraph::static_node_features`].
pub const NODE_TYPE_CALL_SITE: u8 = 2;
/// Node type tag for `FrontierGuard` in [`LepHypergraph::static_node_features`].
pub const NODE_TYPE_FRONTIER_GUARD: u8 = 3;

/// Edge relation tag: read dependency (`SlotFamily -> Morphism` / `SlotFamily -> FrontierGuard`).
pub const EDGE_REL_READ: u8 = 0;
/// Edge relation tag: write effect (`Morphism -> SlotFamily`).
pub const EDGE_REL_WRITE: u8 = 1;
/// Edge relation tag: external call topology (`Morphism -> CallSite` / `CallSite -> target Morphism`).
pub const EDGE_REL_CALL: u8 = 2;
/// Edge relation tag: guard dominance (`FrontierGuard -> Morphism`).
pub const EDGE_REL_GUARD: u8 = 3;
/// Edge relation tag: post-call delayed write (`CallSite -> SlotFamily`).
pub const EDGE_REL_POST_WRITE: u8 = 4;
/// Edge relation tag: reentrancy / torn-return / rounding conflict edge.
pub const EDGE_REL_CONFLICT: u8 = 5;

/// Fixed static feature vector dimension per hypergraph node.
pub const HYPERGRAPH_FEATURE_DIM: usize = 16;

/// Wildcard field offset inside [`SlotFamilyKind::Hashed`] for dynamically indexed elements.
pub const DYNAMIC_FIELD_OFF: u32 = u32::MAX;

/// Sentinel returned by [`LepHypergraph::shortest_causal_hop_distances`] for unreachable morphisms.
pub const UNREACHABLE_HOP: u32 = u32::MAX;

/// Maximum distinct normal-exit morphisms retained per contract entry to keep the hypergraph compact.
const MAX_MORPHISMS_PER_ENTRY: usize = 8;

/// Strongly typed arena index into [`LepHypergraph::slot_families`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SlotFamilyId(pub u32);

/// Canonical storage / transient / balance family projection extracted from `ep::graph::Graph`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum SlotFamilyKind {
    /// Concrete persistent scalar storage slot `k`.
    Scalar(U256),
    /// Fixed-size array / struct base `base + idx`.
    FixedArray { base: U256 },
    /// Hashed mapping or dynamic array rooted at `root`, `depth` keccak hops deep,
    /// with constant struct offset `field_off` (or [`DYNAMIC_FIELD_OFF`] for dynamic offsets).
    Hashed {
        root: U256,
        depth: u8,
        field_off: u32,
    },
    /// EIP-1153 transient storage slot (`TSTORE`/`TLOAD`).
    Transient(U256),
    /// Native ETH balance (`BALANCE` / `SELFBALANCE` / ETH transfer).
    Balance,
    /// Unclassifiable dynamic storage slot expression.
    Dynamic,
}

impl SlotFamilyKind {
    /// Returns true if two slot families on the same contract may alias at runtime.
    pub fn may_alias(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Scalar(a), Self::Scalar(b)) => a == b,
            (Self::Transient(a), Self::Transient(b)) => a == b,
            (Self::Balance, Self::Balance) => true,
            (Self::Dynamic, Self::Dynamic) => true,
            (Self::Dynamic, Self::Scalar(_) | Self::FixedArray { .. } | Self::Hashed { .. })
            | (Self::Scalar(_) | Self::FixedArray { .. } | Self::Hashed { .. }, Self::Dynamic) => {
                true
            }
            (Self::FixedArray { base: a }, Self::FixedArray { base: b }) => a == b,
            (Self::FixedArray { base }, Self::Scalar(k))
            | (Self::Scalar(k), Self::FixedArray { base }) => {
                k >= base && (k - base) < U256::from(256u64)
            }
            (
                Self::Hashed {
                    root: r1,
                    depth: d1,
                    field_off: o1,
                },
                Self::Hashed {
                    root: r2,
                    depth: d2,
                    field_off: o2,
                },
            ) => {
                r1 == r2
                    && d1 == d2
                    && (o1 == o2 || o1 == DYNAMIC_FIELD_OFF || o2 == DYNAMIC_FIELD_OFF)
            }
            _ => false,
        }
    }

    /// Returns whether this family represents transient storage.
    pub fn is_transient(&self) -> bool {
        matches!(self, Self::Transient(_))
    }
}

/// One typed `SlotFamily` node inside [`LepHypergraph::slot_families`].
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct SlotFamilyNode {
    pub id: SlotFamilyId,
    pub contract_id: u32,
    pub kind: SlotFamilyKind,
}

/// One callable or spliceable `(contract_id, region_id, chain_id)` morphism in the hypergraph.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegionMorphism {
    pub id: u32,
    pub contract_id: u32,
    pub region_id: u32,
    pub chain_id: u32,
    pub selector: [u8; 4],
    pub reads: Vec<SlotFamilyId>,
    pub writes: Vec<SlotFamilyId>,
    pub call_sites: Vec<u32>,
    pub frontier_guards: Vec<u32>,
    pub touches_value_or_balance: bool,
    pub uses_env_timestamp: bool,
    pub uses_env_number: bool,
    pub abi_words: usize,
}

/// One external call / callback splice site node in the hypergraph.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CallSiteNode {
    pub id: u32,
    pub contract_id: u32,
    pub morphism_id: u32,
    pub call_instance: u32,
    pub kind: EffectKind,
    pub target_contract: Option<u32>,
    pub is_sharded_target: bool,
    pub args_x_tainted: bool,
    pub reentrant_feasible: bool,
    pub torn_return: bool,
    pub post_writes: Vec<SlotFamilyId>,
}

/// One dominating ROBDD frontier guard node in the hypergraph.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FrontierGuardNode {
    pub id: u32,
    pub contract_id: u32,
    pub morphism_id: u32,
    pub guard_id: u32,
    pub polarity: bool,
    pub read_slots: Vec<SlotFamilyId>,
    pub uses_env_timestamp: bool,
    pub uses_env_number: bool,
    pub touches_unsharded_return: bool,
    pub cond_term_id: u32,
}

mod serde_rounding_dir {
    use loom_evm::reason::rounding::RoundingDir;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(dir: &RoundingDir, s: S) -> Result<S::Ok, S::Error> {
        let label = match dir {
            RoundingDir::Exact => "exact",
            RoundingDir::Floor => "floor",
            RoundingDir::Ceil => "ceil",
            RoundingDir::Nearest => "nearest",
            RoundingDir::Unknown => "unknown",
        };
        s.serialize_str(label)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<RoundingDir, D::Error> {
        let s = String::deserialize(d)?;
        match s.as_str() {
            "exact" => Ok(RoundingDir::Exact),
            "floor" => Ok(RoundingDir::Floor),
            "ceil" => Ok(RoundingDir::Ceil),
            "nearest" => Ok(RoundingDir::Nearest),
            "unknown" => Ok(RoundingDir::Unknown),
            other => Err(serde::de::Error::custom(format!(
                "unknown RoundingDir variant: {other}"
            ))),
        }
    }
}

/// One storage-reading `Div`/`SDiv` `.lep` term classified via `loom_evm::reason::rounding`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DivTermSpec {
    pub id: u32,
    pub contract_id: u32,
    pub num_term: u32,
    pub den_term: u32,
    pub is_signed: bool,
    #[serde(with = "serde_rounding_dir")]
    pub rounding_dir: RoundingDir,
    pub read_slots: Vec<SlotFamilyId>,
}

/// Causal target specification for Day-0 parameter-free reverse BFS.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum CausalGoal {
    /// Economic objective: value/balance-affecting morphisms & their active frontier guards' read cones.
    Econ,
    /// Structural HER objective: unlock a specific frontier guard index (`frontier_guards[guard_idx]`).
    Guard(u32),
    /// Explicit set of target storage families (e.g. a minimal UNSAT core read cone).
    Slots(Vec<SlotFamilyId>),
}

/// Quotiented `.lep` Effect Hypergraph (`\mathcal{H}_{lep}`) with $O(|\Delta J|)$ inverted indices.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LepHypergraph {
    pub morphisms: Vec<RegionMorphism>,
    pub slot_families: Vec<SlotFamilyNode>,
    pub call_sites: Vec<CallSiteNode>,
    pub frontier_guards: Vec<FrontierGuardNode>,
    pub div_terms: Vec<DivTermSpec>,

    /// Inverted index: `SlotFamilyId.0 -> Vec<frontier_guard_idx>`.
    pub slot_to_guards: Vec<Vec<u32>>,
    /// Inverted index: `SlotFamilyId.0 -> Vec<div_term_idx>`.
    pub slot_to_divs: Vec<Vec<u32>>,
    /// Inverted index: `SlotFamilyId.0 -> Vec<morphism_idx>` (writers, closed under same-contract may-alias).
    pub slot_to_writers: Vec<Vec<u32>>,
    /// Inverted index: `SlotFamilyId.0 -> Vec<morphism_idx>` (readers, closed under same-contract may-alias).
    pub slot_to_readers: Vec<Vec<u32>>,

    /// Number of contracts in the source `AnalysisBundle`.
    pub contract_count: u32,
    /// Resolved condition `Term` parallel to `frontier_guards` (supports both hash-consed & inline terms).
    pub guard_cond_terms: Vec<Term>,
    /// `(num, den)` operand `Term`s parallel to `div_terms`.
    pub div_operand_terms: Vec<(Term, Term)>,

    /// Fast lookup: `(contract_id, concrete_scalar_slot) -> SlotFamilyId`.
    scalar_slot_index: BTreeMap<(u32, U256), SlotFamilyId>,
    /// Fast lookup: `(contract_id, concrete_transient_slot) -> SlotFamilyId`.
    transient_slot_index: BTreeMap<(u32, U256), SlotFamilyId>,
    /// Per-contract `FixedArray` slot families `(base, SlotFamilyId)`.
    contract_fixed_arrays: Vec<Vec<(U256, SlotFamilyId)>>,
    /// Per-contract `Hashed` and `Dynamic` slot families.
    contract_hashed_or_dyn: Vec<Vec<SlotFamilyId>>,
    /// Per-contract `Balance` slot family (if any).
    contract_balance_slot: Vec<Option<SlotFamilyId>>,
    /// Reverse inter-contract call map: `target_contract -> Vec<caller_morphism_id>`.
    contract_callers: Vec<Vec<u32>>,
    /// Whether `morphisms[i]` corresponds to a fallback/receive entry (no 4-byte selector).
    morphism_is_fallback: Vec<bool>,
}

impl LepHypergraph {
    /// Compiles a quotiented [`LepHypergraph`] directly from an [`AnalysisBundle`].
    pub fn from_bundle(bundle: &AnalysisBundle) -> Self {
        let mut builder = HypergraphBuilder::new(bundle);
        builder.build()
    }

    /// Total number of nodes across all 4 typed arenas.
    #[inline]
    pub fn total_nodes(&self) -> usize {
        self.morphisms.len()
            + self.slot_families.len()
            + self.call_sites.len()
            + self.frontier_guards.len()
    }

    /// Unified node index in `[0, total_nodes)` for `RegionMorphism(id)`.
    #[inline]
    pub fn morphism_node_idx(&self, morphism_id: u32) -> u32 {
        morphism_id
    }

    /// Unified node index in `[0, total_nodes)` for `SlotFamily(id)`.
    #[inline]
    pub fn slot_node_idx(&self, slot_id: SlotFamilyId) -> u32 {
        self.morphisms.len() as u32 + slot_id.0
    }

    /// Unified node index in `[0, total_nodes)` for `CallSite(id)`.
    #[inline]
    pub fn call_site_node_idx(&self, call_site_id: u32) -> u32 {
        (self.morphisms.len() + self.slot_families.len()) as u32 + call_site_id
    }

    /// Unified node index in `[0, total_nodes)` for `FrontierGuard(id)`.
    #[inline]
    pub fn guard_node_idx(&self, guard_idx: u32) -> u32 {
        (self.morphisms.len() + self.slot_families.len() + self.call_sites.len()) as u32 + guard_idx
    }

    /// Returns whether `morphism_id` is a fallback/receive entry without a 4-byte selector.
    #[inline]
    pub fn is_fallback_morphism(&self, morphism_id: u32) -> bool {
        self.morphism_is_fallback
            .get(morphism_id as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Maps a concrete dirty storage/transient slot write `(contract_id, slot, is_transient)` to
    /// all potentially affected [`SlotFamilyId`]s in $O(1)$ amortized time.
    pub fn matching_slot_families(
        &self,
        contract_id: u32,
        slot: U256,
        is_transient: bool,
    ) -> Vec<SlotFamilyId> {
        let mut out = Vec::new();
        if is_transient {
            if let Some(&sf) = self.transient_slot_index.get(&(contract_id, slot)) {
                out.push(sf);
            }
            return out;
        }

        let mut matched_exact = false;
        if let Some(&sf) = self.scalar_slot_index.get(&(contract_id, slot)) {
            out.push(sf);
            matched_exact = true;
        }
        if let Some(fixed) = self.contract_fixed_arrays.get(contract_id as usize) {
            for &(base, sf) in fixed {
                if slot >= base && (slot - base) < U256::from(256u64) && !out.contains(&sf) {
                    out.push(sf);
                    matched_exact = true;
                }
            }
        }
        if let Some(hashed_or_dyn) = self.contract_hashed_or_dyn.get(contract_id as usize) {
            let looks_hashed = slot >= U256::from(1u64 << 32);
            for &sf in hashed_or_dyn {
                let kind = self.slot_families[sf.0 as usize].kind;
                let include = match kind {
                    SlotFamilyKind::Dynamic => true,
                    SlotFamilyKind::Hashed { .. } => looks_hashed || !matched_exact,
                    _ => false,
                };
                if include && !out.contains(&sf) {
                    out.push(sf);
                }
            }
        }
        out
    }

    /// Returns the `Balance` [`SlotFamilyId`] for `contract_id`, if present.
    #[inline]
    pub fn balance_slot_family(&self, contract_id: u32) -> Option<SlotFamilyId> {
        self.contract_balance_slot
            .get(contract_id as usize)
            .copied()
            .flatten()
    }

    /// Compile-once static node types, 16-dim static feature vectors, and typed directed edges
    /// `(src_node_idx, dst_node_idx, edge_rel_type)` for `loom-fuzz-rl`'s $E_{\text{static}}$ encoder.
    ///
    /// Node index layout matches `morphism_node_idx`, `slot_node_idx`, `call_site_node_idx`, `guard_node_idx`.
    pub fn static_node_features(&self) -> (Vec<u8>, Vec<[f32; 16]>, Vec<(u32, u32, u8)>) {
        let total = self.total_nodes();
        let mut node_types = Vec::with_capacity(total);
        let mut features = Vec::with_capacity(total);
        let mut edges: Vec<(u32, u32, u8)> = Vec::new();
        let inv_contracts = 1.0 / (self.contract_count.max(1) as f32);

        // Precompute per-slot rounding flags (has Floor / has Ceil).
        let mut slot_has_floor = vec![false; self.slot_families.len()];
        let mut slot_has_ceil = vec![false; self.slot_families.len()];
        for div in &self.div_terms {
            for &sf in &div.read_slots {
                let idx = sf.0 as usize;
                if idx < self.slot_families.len() {
                    match div.rounding_dir {
                        RoundingDir::Floor => slot_has_floor[idx] = true,
                        RoundingDir::Ceil => slot_has_ceil[idx] = true,
                        _ => {}
                    }
                }
            }
        }

        // 1. RegionMorphism nodes (type 0)
        for m in &self.morphisms {
            node_types.push(NODE_TYPE_MORPHISM);
            let mut f = [0.0f32; 16];
            f[0] = 1.0;
            f[4] = m.contract_id as f32 * inv_contracts;
            f[5] = ((m.reads.len() as f32).ln_1p() / 4.0).min(1.0);
            f[6] = ((m.writes.len() as f32).ln_1p() / 4.0).min(1.0);
            f[7] = ((m.call_sites.len() as f32).ln_1p() / 4.0).min(1.0);
            f[8] = ((m.frontier_guards.len() as f32).ln_1p() / 4.0).min(1.0);
            f[9] = f32::from(u8::from(m.touches_value_or_balance));
            f[10] = f32::from(u8::from(m.uses_env_timestamp));
            f[11] = f32::from(u8::from(m.uses_env_number));
            f[12] = (m.abi_words.min(16) as f32) / 16.0;
            let has_reentrant = m
                .call_sites
                .iter()
                .any(|&cid| self.call_sites[cid as usize].reentrant_feasible);
            let has_torn = m
                .call_sites
                .iter()
                .any(|&cid| self.call_sites[cid as usize].torn_return);
            f[13] = f32::from(u8::from(has_reentrant));
            f[14] = f32::from(u8::from(has_torn));
            let total_touched = m.reads.len() + m.writes.len();
            if total_touched > 0 {
                let div_touched = m
                    .reads
                    .iter()
                    .chain(m.writes.iter())
                    .filter(|sf| !self.slot_to_divs[sf.0 as usize].is_empty())
                    .count();
                f[15] = (div_touched as f32) / (total_touched as f32);
            }
            features.push(f);
        }

        // 2. SlotFamily nodes (type 1)
        for sf in &self.slot_families {
            node_types.push(NODE_TYPE_SLOT_FAMILY);
            let mut f = [0.0f32; 16];
            f[1] = 1.0;
            f[4] = sf.contract_id as f32 * inv_contracts;
            match sf.kind {
                SlotFamilyKind::Scalar(_) => f[5] = 1.0,
                SlotFamilyKind::FixedArray { .. } => f[6] = 1.0,
                SlotFamilyKind::Hashed { depth, .. } => {
                    f[7] = 1.0;
                    f[11] = (f32::from(depth) / 4.0).min(1.0);
                }
                SlotFamilyKind::Transient(_) => f[8] = 1.0,
                SlotFamilyKind::Balance => f[9] = 1.0,
                SlotFamilyKind::Dynamic => f[10] = 1.0,
            }
            let idx = sf.id.0 as usize;
            f[12] = ((self.slot_to_writers[idx].len() as f32).ln_1p() / 4.0).min(1.0);
            f[13] = ((self.slot_to_readers[idx].len() as f32).ln_1p() / 4.0).min(1.0);
            f[14] = ((self.slot_to_guards[idx].len() as f32).ln_1p() / 4.0).min(1.0);
            f[15] = ((self.slot_to_divs[idx].len() as f32).ln_1p() / 4.0).min(1.0);
            features.push(f);
        }

        // 3. CallSite nodes (type 2)
        for cs in &self.call_sites {
            node_types.push(NODE_TYPE_CALL_SITE);
            let mut f = [0.0f32; 16];
            f[2] = 1.0;
            f[4] = cs.contract_id as f32 * inv_contracts;
            match cs.kind {
                EffectKind::Call => f[5] = 1.0,
                EffectKind::Staticcall => f[6] = 1.0,
                EffectKind::Delegatecall => f[7] = 1.0,
                EffectKind::Callcode => f[8] = 1.0,
                _ => {}
            }
            f[9] = f32::from(u8::from(cs.is_sharded_target));
            f[10] = f32::from(u8::from(cs.args_x_tainted));
            f[11] = f32::from(u8::from(cs.reentrant_feasible));
            f[12] = f32::from(u8::from(cs.torn_return));
            f[13] = ((cs.post_writes.len() as f32).ln_1p() / 4.0).min(1.0);
            f[14] = f32::from(u8::from(cs.target_contract.is_some()));
            features.push(f);
        }

        // 4. FrontierGuard nodes (type 3)
        for fg in &self.frontier_guards {
            node_types.push(NODE_TYPE_FRONTIER_GUARD);
            let mut f = [0.0f32; 16];
            f[3] = 1.0;
            f[4] = fg.contract_id as f32 * inv_contracts;
            f[5] = f32::from(u8::from(fg.polarity));
            f[6] = ((fg.read_slots.len() as f32).ln_1p() / 4.0).min(1.0);
            f[7] = f32::from(u8::from(fg.uses_env_timestamp));
            f[8] = f32::from(u8::from(fg.uses_env_number));
            f[9] = f32::from(u8::from(fg.touches_unsharded_return));
            if !fg.read_slots.is_empty() {
                let n = fg.read_slots.len() as f32;
                let floor_cnt = fg
                    .read_slots
                    .iter()
                    .filter(|sf| slot_has_floor[sf.0 as usize])
                    .count();
                let ceil_cnt = fg
                    .read_slots
                    .iter()
                    .filter(|sf| slot_has_ceil[sf.0 as usize])
                    .count();
                f[10] = (floor_cnt as f32) / n;
                f[11] = (ceil_cnt as f32) / n;
                let has_writer = fg
                    .read_slots
                    .iter()
                    .any(|sf| !self.slot_to_writers[sf.0 as usize].is_empty());
                f[12] = f32::from(u8::from(has_writer));
            }
            features.push(f);
        }

        // Build deduplicated typed directed edges across the 6 relations.
        let mut edge_set: FxHashSet<(u32, u32, u8)> = FxHashSet::default();
        let mut push_edge = |src: u32, dst: u32, rel: u8| {
            if src != dst && edge_set.insert((src, dst, rel)) {
                edges.push((src, dst, rel));
            }
        };

        // Precompute morphisms per contract for inter-contract call edges.
        let mut contract_morphisms: Vec<Vec<u32>> = vec![Vec::new(); self.contract_count as usize];
        for m in &self.morphisms {
            if let Some(bucket) = contract_morphisms.get_mut(m.contract_id as usize) {
                bucket.push(m.id);
            }
        }

        // Morphism <-> SlotFamily (Read / Write)
        for m in &self.morphisms {
            let m_idx = self.morphism_node_idx(m.id);
            for &sf in &m.reads {
                push_edge(self.slot_node_idx(sf), m_idx, EDGE_REL_READ);
            }
            for &sf in &m.writes {
                push_edge(m_idx, self.slot_node_idx(sf), EDGE_REL_WRITE);
            }
            for &cid in &m.call_sites {
                push_edge(m_idx, self.call_site_node_idx(cid), EDGE_REL_CALL);
            }
            for &gid in &m.frontier_guards {
                push_edge(self.guard_node_idx(gid), m_idx, EDGE_REL_GUARD);
            }
        }

        // FrontierGuard <-> SlotFamily (Read) + rounding conflict
        for fg in &self.frontier_guards {
            let g_idx = self.guard_node_idx(fg.id);
            for &sf in &fg.read_slots {
                let s_idx = self.slot_node_idx(sf);
                push_edge(s_idx, g_idx, EDGE_REL_READ);
                if slot_has_floor[sf.0 as usize] || slot_has_ceil[sf.0 as usize] {
                    push_edge(s_idx, g_idx, EDGE_REL_CONFLICT);
                }
            }
        }

        // CallSite -> target contract morphisms (Call), CallSite -> post_writes (PostWrite),
        // and CallSite <-> same-contract morphisms (Conflict for reentrancy / torn-return).
        for cs in &self.call_sites {
            let c_idx = self.call_site_node_idx(cs.id);
            if let Some(target_c) = cs.target_contract {
                if let Some(targets) = contract_morphisms.get(target_c as usize) {
                    for &tm in targets {
                        push_edge(c_idx, self.morphism_node_idx(tm), EDGE_REL_CALL);
                    }
                }
            }
            for &pw in &cs.post_writes {
                push_edge(c_idx, self.slot_node_idx(pw), EDGE_REL_POST_WRITE);
                // Conflict edge to any same-contract reader of a post-written slot (torn-state window).
                for &reader_m in &self.slot_to_readers[pw.0 as usize] {
                    if self.morphisms[reader_m as usize].contract_id == cs.contract_id {
                        push_edge(c_idx, self.morphism_node_idx(reader_m), EDGE_REL_CONFLICT);
                    }
                }
            }
            if cs.reentrant_feasible || cs.torn_return {
                if let Some(same_c) = contract_morphisms.get(cs.contract_id as usize) {
                    for &om in same_c {
                        if om != cs.morphism_id {
                            push_edge(c_idx, self.morphism_node_idx(om), EDGE_REL_CONFLICT);
                        }
                    }
                }
            }
        }

        edges.sort_unstable();
        (node_types, features, edges)
    }

    /// Exact Day-0 parameter-free unweighted shortest causal hop distance
    /// $d_{\mathcal{H}_{\text{lep}}(s)}(a, g) \in \mathbb{N}$ via reverse multi-source BFS.
    ///
    /// Returns a `Vec<u32>` indexed by `morphism_id` (`UNREACHABLE_HOP` if unreachable).
    pub fn shortest_causal_hop_distances(&self, target_slots_or_econ: &CausalGoal) -> Vec<u32> {
        self.shortest_causal_hop_distances_with_state(target_slots_or_econ, None)
    }

    /// Live state-conditioned variant of [`Self::shortest_causal_hop_distances`], where
    /// `unsatisfied_guards` (if `Some`) restricts frontier guard read cones to currently
    /// unsatisfied guards under state $s$.
    pub fn shortest_causal_hop_distances_with_state(
        &self,
        target_slots_or_econ: &CausalGoal,
        unsatisfied_guards: Option<&[bool]>,
    ) -> Vec<u32> {
        let num_m = self.morphisms.len();
        let mut dist = vec![UNREACHABLE_HOP; num_m];
        let mut queue: VecDeque<u32> = VecDeque::new();
        let mut expanded_slots = vec![false; self.slot_families.len()];

        let enqueue_writers_of_slot = |sf: SlotFamilyId,
                                       next_dist: u32,
                                       dist: &mut [u32],
                                       queue: &mut VecDeque<u32>,
                                       expanded_slots: &mut [bool]| {
            let idx = sf.0 as usize;
            if idx >= self.slot_to_writers.len() || expanded_slots[idx] {
                return;
            }
            expanded_slots[idx] = true;
            for &writer_m in &self.slot_to_writers[idx] {
                let wi = writer_m as usize;
                if next_dist < dist[wi] {
                    dist[wi] = next_dist;
                    queue.push_back(writer_m);
                }
            }
        };

        match target_slots_or_econ {
            CausalGoal::Econ => {
                // Seed distance 0 at every value/balance-affecting morphism.
                for m in &self.morphisms {
                    if m.touches_value_or_balance {
                        dist[m.id as usize] = 0;
                        queue.push_back(m.id);
                    }
                }
                // Also immediately seed active unsatisfied frontier guards' read cones of
                // economic morphisms (distance 1 for direct writers of those guards' read slots).
                for m in &self.morphisms {
                    if !m.touches_value_or_balance {
                        continue;
                    }
                    for &gid in &m.frontier_guards {
                        let is_active = unsatisfied_guards
                            .and_then(|mask| mask.get(gid as usize).copied())
                            .unwrap_or(true);
                        if !is_active {
                            continue;
                        }
                        if let Some(fg) = self.frontier_guards.get(gid as usize) {
                            for &sf in &fg.read_slots {
                                enqueue_writers_of_slot(
                                    sf,
                                    1,
                                    &mut dist,
                                    &mut queue,
                                    &mut expanded_slots,
                                );
                            }
                        }
                    }
                }
            }
            CausalGoal::Guard(guard_idx) => {
                if let Some(fg) = self.frontier_guards.get(*guard_idx as usize) {
                    if fg.read_slots.is_empty() {
                        // Pure calldata/env guard: its own morphism can satisfy it directly.
                        let mid = fg.morphism_id as usize;
                        if mid < num_m {
                            dist[mid] = 0;
                            queue.push_back(fg.morphism_id);
                        }
                    } else {
                        // Seed writers of the guard's read cone at hop distance 1.
                        for &sf in &fg.read_slots {
                            enqueue_writers_of_slot(
                                sf,
                                1,
                                &mut dist,
                                &mut queue,
                                &mut expanded_slots,
                            );
                        }
                    }
                }
            }
            CausalGoal::Slots(slots) => {
                for &sf in slots {
                    enqueue_writers_of_slot(sf, 1, &mut dist, &mut queue, &mut expanded_slots);
                }
            }
        }

        // Reverse multi-source BFS: from morphism `cur` at distance `d`, traverse backwards to:
        // 1. All morphisms writing any slot in `cur`'s read cone (including active guards);
        // 2. All morphisms on other contracts that hold a `CallSite` targeting `cur.contract_id`.
        while let Some(cur_id) = queue.pop_front() {
            let cur_d = dist[cur_id as usize];
            let next_d = cur_d.saturating_add(1);
            let cur = &self.morphisms[cur_id as usize];

            // 1a. Morphism direct read slots
            for &sf in &cur.reads {
                enqueue_writers_of_slot(sf, next_d, &mut dist, &mut queue, &mut expanded_slots);
            }
            // 1b. Active frontier guard read cones
            for &gid in &cur.frontier_guards {
                let is_active = unsatisfied_guards
                    .and_then(|mask| mask.get(gid as usize).copied())
                    .unwrap_or(true);
                if !is_active {
                    continue;
                }
                if let Some(fg) = self.frontier_guards.get(gid as usize) {
                    for &sf in &fg.read_slots {
                        enqueue_writers_of_slot(
                            sf,
                            next_d,
                            &mut dist,
                            &mut queue,
                            &mut expanded_slots,
                        );
                    }
                }
            }
            // 2. Inter-contract callers targeting `cur.contract_id`
            if let Some(callers) = self.contract_callers.get(cur.contract_id as usize) {
                for &caller_m in callers {
                    let ci = caller_m as usize;
                    if next_d < dist[ci] {
                        dist[ci] = next_d;
                        queue.push_back(caller_m);
                    }
                }
            }
        }

        dist
    }
}

// ---------------------------------------------------------------------------
// Internal Hypergraph Builder over `AnalysisBundle`
// ---------------------------------------------------------------------------

struct HypergraphBuilder<'a> {
    bundle: &'a AnalysisBundle,
    addr_to_contract: BTreeMap<[u8; 20], u32>,
    linked_targets: BTreeMap<u32, Vec<u32>>,
    slot_intern: FxHashMap<(u32, SlotFamilyKind), SlotFamilyId>,
    slot_families: Vec<SlotFamilyNode>,
    morphisms: Vec<RegionMorphism>,
    morphism_is_fallback: Vec<bool>,
    call_sites: Vec<CallSiteNode>,
    frontier_guards: Vec<FrontierGuardNode>,
    guard_cond_terms: Vec<Term>,
    div_terms: Vec<DivTermSpec>,
    div_operand_terms: Vec<(Term, Term)>,
}

/// Extracted pre-call constant/TNum lock writes at one call site (for `reentrant_feasible`).
#[derive(Clone, Debug, Default)]
struct PreCallLocks {
    /// `(is_transient, concrete_slot) -> written_word`
    writes: FxHashMap<(bool, U256), Word>,
    /// True if the call sends non-zero ETH.
    sends_eth: bool,
}

/// Summary of one normal exit's guards & return dependencies on a contract (for reentrancy/torn-return).
struct ContractExitSummary {
    returns_data: bool,
    reads_balance_in_return: bool,
    return_read_slots: Vec<SlotFamilyId>,
    dominating_guards: Vec<(GuardId, bool, Term)>,
}

impl<'a> HypergraphBuilder<'a> {
    fn new(bundle: &'a AnalysisBundle) -> Self {
        let mut addr_to_contract = BTreeMap::new();
        for unit in &bundle.contracts {
            if unit.address != [0u8; 20] {
                addr_to_contract.entry(unit.address).or_insert(unit.index);
            }
        }
        let mut linked_targets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &(from, to) in &bundle.links {
            let list = linked_targets.entry(from).or_default();
            if !list.contains(&to) {
                list.push(to);
            }
        }
        Self {
            bundle,
            addr_to_contract,
            linked_targets,
            slot_intern: FxHashMap::default(),
            slot_families: Vec::new(),
            morphisms: Vec::new(),
            morphism_is_fallback: Vec::new(),
            call_sites: Vec::new(),
            frontier_guards: Vec::new(),
            guard_cond_terms: Vec::new(),
            div_terms: Vec::new(),
            div_operand_terms: Vec::new(),
        }
    }

    fn intern_slot(&mut self, contract_id: u32, kind: SlotFamilyKind) -> SlotFamilyId {
        if let Some(&id) = self.slot_intern.get(&(contract_id, kind)) {
            return id;
        }
        let id = SlotFamilyId(self.slot_families.len() as u32);
        self.slot_families.push(SlotFamilyNode {
            id,
            contract_id,
            kind,
        });
        self.slot_intern.insert((contract_id, kind), id);
        id
    }

    fn build(&mut self) -> LepHypergraph {
        let num_contracts = self.bundle.contracts.len();
        for c_idx in 0..num_contracts {
            self.extract_contract(c_idx as u32);
        }

        let num_slots = self.slot_families.len();
        let mut slot_to_guards: Vec<Vec<u32>> = vec![Vec::new(); num_slots];
        let mut slot_to_divs: Vec<Vec<u32>> = vec![Vec::new(); num_slots];
        let mut slot_to_writers: Vec<Vec<u32>> = vec![Vec::new(); num_slots];
        let mut slot_to_readers: Vec<Vec<u32>> = vec![Vec::new(); num_slots];

        // Precompute same-contract may-alias clusters for inverted indices.
        let mut contract_slots: Vec<Vec<SlotFamilyId>> = vec![Vec::new(); num_contracts];
        for sf in &self.slot_families {
            if let Some(bucket) = contract_slots.get_mut(sf.contract_id as usize) {
                bucket.push(sf.id);
            }
        }
        let mut alias_closure: Vec<Vec<SlotFamilyId>> = vec![Vec::new(); num_slots];
        for sf in &self.slot_families {
            let mut aliases = Vec::new();
            if let Some(peers) = contract_slots.get(sf.contract_id as usize) {
                for &peer_id in peers {
                    if sf.kind.may_alias(&self.slot_families[peer_id.0 as usize].kind) {
                        aliases.push(peer_id);
                    }
                }
            }
            alias_closure[sf.id.0 as usize] = aliases;
        }

        // Populate `slot_to_writers` & `slot_to_readers` (closed under same-contract may-alias).
        for m in &self.morphisms {
            for &sf in &m.writes {
                for &aliased in &alias_closure[sf.0 as usize] {
                    push_unique(&mut slot_to_writers[aliased.0 as usize], m.id);
                }
            }
            for &sf in &m.reads {
                for &aliased in &alias_closure[sf.0 as usize] {
                    push_unique(&mut slot_to_readers[aliased.0 as usize], m.id);
                }
            }
        }

        // Populate `slot_to_guards` (closed under same-contract may-alias).
        for fg in &self.frontier_guards {
            for &sf in &fg.read_slots {
                for &aliased in &alias_closure[sf.0 as usize] {
                    push_unique(&mut slot_to_guards[aliased.0 as usize], fg.id);
                }
            }
        }

        // Populate `slot_to_divs` (closed under same-contract may-alias).
        for div in &self.div_terms {
            for &sf in &div.read_slots {
                for &aliased in &alias_closure[sf.0 as usize] {
                    push_unique(&mut slot_to_divs[aliased.0 as usize], div.id);
                }
            }
        }

        // Build concrete dirty-slot lookup tables.
        let mut scalar_slot_index = BTreeMap::new();
        let mut transient_slot_index = BTreeMap::new();
        let mut contract_fixed_arrays = vec![Vec::new(); num_contracts];
        let mut contract_hashed_or_dyn = vec![Vec::new(); num_contracts];
        let mut contract_balance_slot = vec![None; num_contracts];

        for sf in &self.slot_families {
            let ci = sf.contract_id as usize;
            match sf.kind {
                SlotFamilyKind::Scalar(slot) => {
                    scalar_slot_index.insert((sf.contract_id, slot), sf.id);
                }
                SlotFamilyKind::Transient(slot) => {
                    transient_slot_index.insert((sf.contract_id, slot), sf.id);
                }
                SlotFamilyKind::FixedArray { base } => {
                    if let Some(bucket) = contract_fixed_arrays.get_mut(ci) {
                        bucket.push((base, sf.id));
                    }
                }
                SlotFamilyKind::Hashed { .. } | SlotFamilyKind::Dynamic => {
                    if let Some(bucket) = contract_hashed_or_dyn.get_mut(ci) {
                        bucket.push(sf.id);
                    }
                }
                SlotFamilyKind::Balance => {
                    if let Some(slot_ref) = contract_balance_slot.get_mut(ci) {
                        *slot_ref = Some(sf.id);
                    }
                }
            }
        }

        // Build reverse inter-contract call map.
        let mut contract_callers = vec![Vec::new(); num_contracts];
        for cs in &self.call_sites {
            if let Some(target_c) = cs.target_contract {
                if let Some(bucket) = contract_callers.get_mut(target_c as usize) {
                    push_unique(bucket, cs.morphism_id);
                }
            }
        }

        LepHypergraph {
            morphisms: std::mem::take(&mut self.morphisms),
            slot_families: std::mem::take(&mut self.slot_families),
            call_sites: std::mem::take(&mut self.call_sites),
            frontier_guards: std::mem::take(&mut self.frontier_guards),
            div_terms: std::mem::take(&mut self.div_terms),
            slot_to_guards,
            slot_to_divs,
            slot_to_writers,
            slot_to_readers,
            contract_count: num_contracts as u32,
            guard_cond_terms: std::mem::take(&mut self.guard_cond_terms),
            div_operand_terms: std::mem::take(&mut self.div_operand_terms),
            scalar_slot_index,
            transient_slot_index,
            contract_fixed_arrays,
            contract_hashed_or_dyn,
            contract_balance_slot,
            contract_callers,
            morphism_is_fallback: std::mem::take(&mut self.morphism_is_fallback),
        }
    }

    fn extract_contract(&mut self, contract_id: u32) {
        let graph = self.bundle.contracts[contract_id as usize].program.graph();
        let ridx = RegionIndex::build(graph);
        let dag = LocalDagIndex::build(graph);
        let mut dom = LocalGuardDomIndex::new(graph);

        let mut helper_cache: FxHashMap<u32, HelperRawEffects> = FxHashMap::default();
        let mut contract_exits: Vec<ContractExitSummary> = Vec::new();
        // Track pending call-site metadata `(call_site_id, pre_locks, pre_written_slots)` for
        // contract-wide `reentrant_feasible` & `torn_return` algebraic classification.
        let mut pending_calls: Vec<(u32, PreCallLocks, Vec<SlotFamilyId>)> = Vec::new();

        // Collect deterministic ordered entries.
        let entry_pairs: Vec<(String, RegionId)> = graph
            .entries
            .iter()
            .map(|(k, &r)| (k.clone(), r))
            .collect();

        for (entry_key, entry_region) in entry_pairs {
            let parsed_sel = parse_selector_key(&entry_key);
            let selector = parsed_sel.unwrap_or([0u8; 4]);
            let is_fallback = parsed_sel.is_none();
            let entry_nodes = ridx.entry_nodes(&entry_key);
            if entry_nodes.is_empty() {
                continue;
            }

            let entry_node_map: FxHashMap<NodeId, &Node> =
                entry_nodes.iter().map(|&n| (n.id, n)).collect();

            // Partition halts into normal (`Stop`/`Return`) vs abnormal.
            let mut normal_halts: Vec<&Node> = Vec::new();
            let mut abnormal_halts: Vec<&Node> = Vec::new();
            for &n in &entry_nodes {
                if let NodeOp::Halt { outcome, .. } = n.op {
                    if matches!(outcome, HaltKind::Stop | HaltKind::Return) {
                        normal_halts.push(n);
                    } else {
                        abnormal_halts.push(n);
                    }
                }
            }
            normal_halts.sort_by_key(|n| (n.site.pc, n.id.0));
            abnormal_halts.sort_by_key(|n| (n.site.pc, n.id.0));

            let selected_halts: Vec<&Node> = if !normal_halts.is_empty() {
                normal_halts
                    .into_iter()
                    .take(MAX_MORPHISMS_PER_ENTRY)
                    .collect()
            } else if !abnormal_halts.is_empty() {
                abnormal_halts.into_iter().take(1).collect()
            } else {
                Vec::new()
            };

            // If an entry has no Halt nodes at all, still emit 1 summary morphism over all entry nodes.
            if selected_halts.is_empty() {
                self.emit_morphism_from_nodes(
                    contract_id,
                    graph,
                    &ridx,
                    &dag,
                    &mut dom,
                    &mut helper_cache,
                    entry_region,
                    0,
                    selector,
                    is_fallback,
                    None,
                    &entry_nodes,
                    &mut contract_exits,
                    &mut pending_calls,
                );
                continue;
            }

            // Deduplicate identical `(chain_id, halt_id)` pairs cleanly.
            let mut seen_chains: FxHashSet<u32> = FxHashSet::default();
            for halt in selected_halts {
                let raw_chain_id = halt
                    .guard_frontiers
                    .first()
                    .map_or(halt.id.0, |cid| cid.0);
                let chain_id = if seen_chains.insert(raw_chain_id) {
                    raw_chain_id
                } else {
                    halt.id.0
                };
                let ancestors = dag.strict_ancestors(halt.id);
                let mut branch_nodes: Vec<&Node> = ancestors
                    .iter()
                    .filter_map(|id| entry_node_map.get(id).copied())
                    .collect();
                branch_nodes.push(halt);
                branch_nodes.sort_by_key(|n| (n.site.pc, n.id.0));

                self.emit_morphism_from_nodes(
                    contract_id,
                    graph,
                    &ridx,
                    &dag,
                    &mut dom,
                    &mut helper_cache,
                    entry_region,
                    chain_id,
                    selector,
                    is_fallback,
                    Some(halt),
                    &branch_nodes,
                    &mut contract_exits,
                    &mut pending_calls,
                );
            }
        }

        // Resolve `reentrant_feasible` and `torn_return` for every call site in this contract.
        for (cs_id, pre_locks, pre_written_slots) in pending_calls {
            let cs = &self.call_sites[cs_id as usize];
            let is_state_changing = matches!(cs.kind, EffectKind::Call | EffectKind::Delegatecall);
            if !is_state_changing {
                continue;
            }
            let post_writes = cs.post_writes.clone();
            let reentrant = compute_reentrant_feasible(graph, &pre_locks, &contract_exits);
            let torn = compute_torn_return(
                &post_writes,
                &pre_written_slots,
                pre_locks.sends_eth,
                &contract_exits,
                &self.slot_families,
            );
            let cs_mut = &mut self.call_sites[cs_id as usize];
            cs_mut.reentrant_feasible = reentrant;
            cs_mut.torn_return = torn;
        }

        // Extract storage-reading `Div`/`SDiv` terms classified by `loom_evm::reason::rounding`.
        self.extract_contract_div_terms(contract_id, graph);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_morphism_from_nodes(
        &mut self,
        contract_id: u32,
        graph: &Graph,
        ridx: &RegionIndex<'_>,
        dag: &LocalDagIndex,
        dom: &mut LocalGuardDomIndex,
        helper_cache: &mut FxHashMap<u32, HelperRawEffects>,
        entry_region: RegionId,
        chain_id: u32,
        selector: [u8; 4],
        is_fallback: bool,
        halt: Option<&Node>,
        branch_nodes: &[&Node],
        contract_exits: &mut Vec<ContractExitSummary>,
        pending_calls: &mut Vec<(u32, PreCallLocks, Vec<SlotFamilyId>)>,
    ) {
        let morphism_id = self.morphisms.len() as u32;

        let mut reads_set: BTreeSet<SlotFamilyId> = BTreeSet::new();
        let mut writes_set: BTreeSet<SlotFamilyId> = BTreeSet::new();
        let mut touches_value_or_balance = false;
        let mut uses_env_timestamp = false;
        let mut uses_env_number = false;
        let mut max_calldata_word_idx: Option<usize> = None;

        // Track `(anchor_node_id, slot_family_id, is_transient, concrete_slot_opt, written_const_opt)`
        let mut raw_writes: Vec<(NodeId, SlotFamilyId, bool, Option<U256>, Option<Word>)> =
            Vec::new();
        // Track `(anchor_node_id, kind, call_instance, target_opt, args_x_tainted, sends_eth)`
        let mut raw_calls: Vec<(NodeId, EffectKind, u32, Option<u32>, bool, bool)> = Vec::new();
        // Track call_instance -> is_sharded_target within this morphism for `touches_unsharded_return`.
        let mut sharded_call_instances: FxHashSet<u32> = FxHashSet::default();

        let term_scan = |term: &Term,
                             builder: &mut Self,
                             reads: &mut BTreeSet<SlotFamilyId>,
                             tvb: &mut bool,
                             ts: &mut bool,
                             bn: &mut bool,
                             max_cw: &mut Option<usize>| {
            let mut props = TermProps::default();
            scan_term_props(graph, term, &mut props);
            for kind in props.read_slots {
                if matches!(kind, SlotFamilyKind::Balance) {
                    *tvb = true;
                }
                reads.insert(builder.intern_slot(contract_id, kind));
            }
            if props.uses_call_value || props.uses_balance {
                *tvb = true;
            }
            if props.uses_timestamp {
                *ts = true;
            }
            if props.uses_number {
                *bn = true;
            }
            if let Some(cw) = props.max_calldata_word_idx {
                *max_cw = Some(max_cw.map_or(cw, |prev| prev.max(cw)));
            }
        };

        for &n in branch_nodes {
            match &n.op {
                NodeOp::Read { slot, .. } => {
                    let kind = classify_slot_family(graph, slot, false);
                    let sf = self.intern_slot(contract_id, kind);
                    reads_set.insert(sf);
                    term_scan(
                        slot,
                        self,
                        &mut reads_set,
                        &mut touches_value_or_balance,
                        &mut uses_env_timestamp,
                        &mut uses_env_number,
                        &mut max_calldata_word_idx,
                    );
                }
                NodeOp::Effect {
                    kind,
                    args,
                    call_instance,
                    ..
                } => {
                    match *kind {
                        EffectKind::Sstore | EffectKind::Tstore => {
                            let is_transient = *kind == EffectKind::Tstore;
                            if let Some(slot_t) = args.get("slot") {
                                let sf_kind = classify_slot_family(graph, slot_t, is_transient);
                                let sf_id = self.intern_slot(contract_id, sf_kind);
                                writes_set.insert(sf_id);
                                let concrete_slot = eval_const_word(graph, slot_t, 0).map(word_to_u256);
                                let val_t = args.get("new").or_else(|| args.get("value"));
                                let written_const =
                                    val_t.and_then(|v| eval_const_word(graph, v, 0));
                                raw_writes.push((
                                    n.id,
                                    sf_id,
                                    is_transient,
                                    concrete_slot,
                                    written_const,
                                ));
                                term_scan(
                                    slot_t,
                                    self,
                                    &mut reads_set,
                                    &mut touches_value_or_balance,
                                    &mut uses_env_timestamp,
                                    &mut uses_env_number,
                                    &mut max_calldata_word_idx,
                                );
                            }
                            if let Some(val_t) = args.get("new").or_else(|| args.get("value")) {
                                term_scan(
                                    val_t,
                                    self,
                                    &mut reads_set,
                                    &mut touches_value_or_balance,
                                    &mut uses_env_timestamp,
                                    &mut uses_env_number,
                                    &mut max_calldata_word_idx,
                                );
                            }
                        }
                        EffectKind::Call
                        | EffectKind::Staticcall
                        | EffectKind::Delegatecall
                        | EffectKind::Callcode => {
                            let target_c = self.resolve_call_target(contract_id, graph, *kind, args);
                            let ci = call_instance
                                .or_else(|| {
                                    args.get("call").and_then(|t| {
                                        eval_const_word(graph, t, 0).and_then(Word::as_u32)
                                    })
                                })
                                .unwrap_or(n.id.0);
                            if target_c.is_some() {
                                sharded_call_instances.insert(ci);
                            }
                            let sends_eth = *kind == EffectKind::Call
                                && args.get("value").is_some_and(|v| {
                                    !eval_const_word(graph, v, 0).is_some_and(Word::is_zero)
                                });
                            // State-changing external calls (ETH send, token call, delegatecall) touch value/balance.
                            if sends_eth
                                || matches!(
                                    *kind,
                                    EffectKind::Call | EffectKind::Delegatecall | EffectKind::Callcode
                                )
                            {
                                touches_value_or_balance = true;
                            }
                            let tainted = call_args_x_tainted(graph, args);
                            raw_calls.push((n.id, *kind, ci, target_c, tainted, sends_eth));
                            for arg in args.values() {
                                term_scan(
                                    arg,
                                    self,
                                    &mut reads_set,
                                    &mut touches_value_or_balance,
                                    &mut uses_env_timestamp,
                                    &mut uses_env_number,
                                    &mut max_calldata_word_idx,
                                );
                            }
                        }
                        EffectKind::Selfdestruct => {
                            touches_value_or_balance = true;
                            let bal_sf = self.intern_slot(contract_id, SlotFamilyKind::Balance);
                            writes_set.insert(bal_sf);
                        }
                        EffectKind::Create | EffectKind::Create2 => {
                            if args.get("value").is_some_and(|v| {
                                !eval_const_word(graph, v, 0).is_some_and(Word::is_zero)
                            }) {
                                touches_value_or_balance = true;
                            }
                            for arg in args.values() {
                                term_scan(
                                    arg,
                                    self,
                                    &mut reads_set,
                                    &mut touches_value_or_balance,
                                    &mut uses_env_timestamp,
                                    &mut uses_env_number,
                                    &mut max_calldata_word_idx,
                                );
                            }
                        }
                        _ => {
                            for arg in args.values() {
                                term_scan(
                                    arg,
                                    self,
                                    &mut reads_set,
                                    &mut touches_value_or_balance,
                                    &mut uses_env_timestamp,
                                    &mut uses_env_number,
                                    &mut max_calldata_word_idx,
                                );
                            }
                        }
                    }
                }
                NodeOp::Apply { application } => {
                    if let Some(app) = graph.applications.get(application) {
                        for b_term in app.bindings.values() {
                            term_scan(
                                b_term,
                                self,
                                &mut reads_set,
                                &mut touches_value_or_balance,
                                &mut uses_env_timestamp,
                                &mut uses_env_number,
                                &mut max_calldata_word_idx,
                            );
                        }
                        let heff = helper_cache
                            .entry(app.callee)
                            .or_insert_with(|| collect_helper_raw_effects(graph, ridx, app.callee))
                            .clone();
                        for (sf_kind, is_tr, concrete_slot, written_const) in heff.writes {
                            let sf_id = self.intern_slot(contract_id, sf_kind);
                            writes_set.insert(sf_id);
                            raw_writes.push((n.id, sf_id, is_tr, concrete_slot, written_const));
                        }
                        for sf_kind in heff.reads {
                            if matches!(sf_kind, SlotFamilyKind::Balance) {
                                touches_value_or_balance = true;
                            }
                            let sf_id = self.intern_slot(contract_id, sf_kind);
                            reads_set.insert(sf_id);
                        }
                        for hc in heff.calls {
                            let target_c = hc
                                .const_target_addr
                                .and_then(|a| self.addr_to_contract.get(&a).copied())
                                .or_else(|| {
                                    if hc.kind == EffectKind::Delegatecall {
                                        self.linked_targets
                                            .get(&contract_id)
                                            .and_then(|v| v.first().copied())
                                    } else {
                                        None
                                    }
                                });
                            if target_c.is_some() {
                                sharded_call_instances.insert(hc.call_instance);
                            }
                            if hc.sends_eth
                                || matches!(
                                    hc.kind,
                                    EffectKind::Call
                                        | EffectKind::Delegatecall
                                        | EffectKind::Callcode
                                )
                            {
                                touches_value_or_balance = true;
                            }
                            raw_calls.push((
                                n.id,
                                hc.kind,
                                hc.call_instance,
                                target_c,
                                hc.args_x_tainted,
                                hc.sends_eth,
                            ));
                        }
                        touches_value_or_balance |= heff.touches_value_or_balance;
                        uses_env_timestamp |= heff.uses_env_timestamp;
                        uses_env_number |= heff.uses_env_number;
                        if let Some(cw) = heff.max_calldata_word_idx {
                            max_calldata_word_idx =
                                Some(max_calldata_word_idx.map_or(cw, |p| p.max(cw)));
                        }
                    }
                }
                NodeOp::Halt { data, .. } => {
                    term_scan(
                        data,
                        self,
                        &mut reads_set,
                        &mut touches_value_or_balance,
                        &mut uses_env_timestamp,
                        &mut uses_env_number,
                        &mut max_calldata_word_idx,
                    );
                }
                _ => {}
            }
        }

        // Collect dominating guards for the halt node (or decision guards inside the entry if no halt).
        let dom_pairs: Vec<(GuardId, bool)> = if let Some(h) = halt {
            dom.dominating_guards(graph, h.id)
        } else {
            let mut gpairs = Vec::new();
            for &n in branch_nodes {
                match n.op {
                    NodeOp::Decision { guard } => gpairs.push((guard, true)),
                    NodeOp::Assume { guard, polarity } => gpairs.push((guard, polarity)),
                    _ => {}
                }
            }
            gpairs.sort_unstable();
            gpairs.dedup();
            gpairs
        };

        let mut frontier_guard_ids: Vec<u32> = Vec::with_capacity(dom_pairs.len());
        let mut exit_guard_summaries: Vec<(GuardId, bool, Term)> = Vec::with_capacity(dom_pairs.len());

        for (gid, polarity) in dom_pairs {
            let Some(gnode) = graph.guards.get(&gid) else {
                continue;
            };
            let cond_term_id = match gnode.cond {
                Term::Ref { id } => id,
                _ => u32::MAX,
            };
            let mut gprops = TermProps::default();
            scan_term_props(graph, &gnode.cond, &mut gprops);

            let mut g_read_slots: Vec<SlotFamilyId> = Vec::new();
            for kind in gprops.read_slots {
                if matches!(kind, SlotFamilyKind::Balance) {
                    touches_value_or_balance = true;
                }
                let sf = self.intern_slot(contract_id, kind);
                reads_set.insert(sf);
                push_unique(&mut g_read_slots, sf);
            }
            uses_env_timestamp |= gprops.uses_timestamp;
            uses_env_number |= gprops.uses_number;
            if gprops.uses_call_value || gprops.uses_balance {
                touches_value_or_balance = true;
            }
            if let Some(cw) = gprops.max_calldata_word_idx {
                max_calldata_word_idx = Some(max_calldata_word_idx.map_or(cw, |p| p.max(cw)));
            }

            let touches_unsharded_return = gprops
                .return_call_instances
                .iter()
                .any(|ci| !sharded_call_instances.contains(ci));

            let fg_id = self.frontier_guards.len() as u32;
            self.frontier_guards.push(FrontierGuardNode {
                id: fg_id,
                contract_id,
                morphism_id,
                guard_id: gid.0,
                polarity,
                read_slots: g_read_slots,
                uses_env_timestamp: gprops.uses_timestamp,
                uses_env_number: gprops.uses_number,
                touches_unsharded_return,
                cond_term_id,
            });
            self.guard_cond_terms.push(gnode.cond.clone());
            frontier_guard_ids.push(fg_id);
            exit_guard_summaries.push((gid, polarity, gnode.cond.clone()));
        }

        // Emit `CallSiteNode`s with exact non-commutative pre/post writes.
        let mut call_site_ids: Vec<u32> = Vec::with_capacity(raw_calls.len());
        for (anchor_id, kind, call_instance, target_contract, args_x_tainted, sends_eth) in raw_calls
        {
            let call_ancestors = dag.strict_ancestors(anchor_id);
            let call_descendants = dag.strict_descendants(anchor_id);
            let call_guards: FxHashSet<(GuardId, bool)> =
                dom.dominating_guards(graph, anchor_id).into_iter().collect();

            let mut pre_locks = PreCallLocks {
                writes: FxHashMap::default(),
                sends_eth,
            };
            let mut pre_written_slots: Vec<SlotFamilyId> = Vec::new();
            let mut post_writes: Vec<SlotFamilyId> = Vec::new();

            for &(w_anchor, w_sf, is_tr, concrete_slot, written_const) in &raw_writes {
                if call_ancestors.contains(&w_anchor) {
                    push_unique(&mut pre_written_slots, w_sf);
                    if let (Some(slot_u256), Some(val_word)) = (concrete_slot, written_const) {
                        let w_guards = dom.dominating_guards(graph, w_anchor);
                        let must_exec = w_guards.iter().all(|gp| call_guards.contains(gp));
                        if must_exec {
                            pre_locks.writes.insert((is_tr, slot_u256), val_word);
                        }
                    }
                } else if call_descendants.contains(&w_anchor) {
                    push_unique(&mut post_writes, w_sf);
                }
            }

            let cs_id = self.call_sites.len() as u32;
            self.call_sites.push(CallSiteNode {
                id: cs_id,
                contract_id,
                morphism_id,
                call_instance,
                kind,
                target_contract,
                is_sharded_target: target_contract.is_some(),
                args_x_tainted,
                reentrant_feasible: false,
                torn_return: false,
                post_writes,
            });
            call_site_ids.push(cs_id);
            pending_calls.push((cs_id, pre_locks, pre_written_slots));
        }

        // Record normal exit summary for same-contract `reentrant_feasible` & `torn_return` checks.
        let (is_normal_exit, returns_data, return_read_slots, reads_balance_in_return) =
            match halt.map(|h| &h.op) {
                Some(NodeOp::Halt {
                    outcome: HaltKind::Return,
                    data,
                }) => {
                    let mut rprops = TermProps::default();
                    scan_term_props(graph, data, &mut rprops);
                    let mut rslots = Vec::new();
                    for k in rprops.read_slots {
                        let sf = self.intern_slot(contract_id, k);
                        push_unique(&mut rslots, sf);
                    }
                    (true, true, rslots, rprops.uses_balance)
                }
                Some(NodeOp::Halt {
                    outcome: HaltKind::Stop,
                    ..
                })
                | None => (true, false, Vec::new(), false),
                _ => (false, false, Vec::new(), false),
            };

        if is_normal_exit {
            contract_exits.push(ContractExitSummary {
                returns_data,
                reads_balance_in_return,
                return_read_slots,
                dominating_guards: exit_guard_summaries,
            });
        }

        let abi_words = max_calldata_word_idx.map_or(0, |idx| idx + 1);
        self.morphisms.push(RegionMorphism {
            id: morphism_id,
            contract_id,
            region_id: entry_region.0,
            chain_id,
            selector,
            reads: reads_set.into_iter().collect(),
            writes: writes_set.into_iter().collect(),
            call_sites: call_site_ids,
            frontier_guards: frontier_guard_ids,
            touches_value_or_balance,
            uses_env_timestamp,
            uses_env_number,
            abi_words,
        });
        self.morphism_is_fallback.push(is_fallback);
    }

    fn resolve_call_target(
        &self,
        contract_id: u32,
        graph: &Graph,
        kind: EffectKind,
        args: &BTreeMap<String, Term>,
    ) -> Option<u32> {
        if let Some(target_t) = args.get("target") {
            if let Some(addr) = extract_const_address(graph, target_t, 0) {
                if let Some(&idx) = self.addr_to_contract.get(&addr) {
                    return Some(idx);
                }
            }
        }
        if kind == EffectKind::Delegatecall {
            if let Some(targets) = self.linked_targets.get(&contract_id) {
                if let Some(&first) = targets.first() {
                    return Some(first);
                }
            }
        }
        None
    }

    fn extract_contract_div_terms<'g>(&mut self, contract_id: u32, graph: &'g Graph) {
        let deref = |t: &'g Term| -> &'g Term { deref_term(graph, t) };
        let const_eval = |t: &'g Term| eval_const_word(graph, t, 0);

        // Pass 1: detect outer `Ceil` wrappers (`Add(Div(..), ..)` or `Ite(..., Div(..)+1, Div(..))`)
        // so inner `Div` terms wrapped by OpenZeppelin/Solady ceilDiv are tagged `RoundingDir::Ceil`.
        let mut ceil_wrapped_div_ids: FxHashSet<u32> = FxHashSet::default();
        for term in graph.terms.values() {
            if matches!(
                term,
                Term::Binary {
                    op: BinaryOp::Add,
                    ..
                } | Term::Ite { .. }
            ) {
                let dir = classify_term(term, deref, const_eval);
                if dir == RoundingDir::Ceil {
                    collect_direct_div_ref_ids(graph, term, &mut ceil_wrapped_div_ids, 0);
                }
            }
        }

        // Pass 2: collect all storage-reading `Div`/`SDiv` terms with `RoundingDir ∈ {Floor, Ceil}`.
        let mut seen_div_pairs: FxHashSet<(u32, u32, bool)> = FxHashSet::default();

        // Check all interned terms in deterministic `BTreeMap` order.
        for (&tid, term) in &graph.terms {
            if let Term::Binary {
                op: op @ (BinaryOp::Div | BinaryOp::SDiv),
                left,
                right,
            } = term
            {
                let dir = if ceil_wrapped_div_ids.contains(&tid) {
                    RoundingDir::Ceil
                } else {
                    classify_term(term, deref, const_eval)
                };
                if !matches!(dir, RoundingDir::Floor | RoundingDir::Ceil) {
                    continue;
                }
                let is_signed = *op == BinaryOp::SDiv;
                let num_id = match left.as_ref() {
                    Term::Ref { id } => *id,
                    _ => tid,
                };
                let den_id = match right.as_ref() {
                    Term::Ref { id } => *id,
                    _ => tid,
                };
                if !seen_div_pairs.insert((num_id, den_id, is_signed)) {
                    continue;
                }

                let mut props = TermProps::default();
                scan_term_props(graph, left, &mut props);
                scan_term_props(graph, right, &mut props);
                if props.read_slots.is_empty() {
                    continue;
                }
                let mut read_slots = Vec::new();
                for kind in props.read_slots {
                    let sf = self.intern_slot(contract_id, kind);
                    push_unique(&mut read_slots, sf);
                }

                let div_id = self.div_terms.len() as u32;
                self.div_terms.push(DivTermSpec {
                    id: div_id,
                    contract_id,
                    num_term: num_id,
                    den_term: den_id,
                    is_signed,
                    rounding_dir: dir,
                    read_slots,
                });
                self.div_operand_terms
                    .push((left.as_ref().clone(), right.as_ref().clone()));
            }
        }

        // Also scan inline non-interned terms directly in guards/nodes (covers synthetic graphs).
        let mut inline_divs: Vec<(Term, Term, bool, RoundingDir)> = Vec::new();
        for gnode in graph.guards.values() {
            collect_inline_div_terms(graph, &gnode.cond, &mut inline_divs, 0);
        }
        for node in graph.nodes.values() {
            match &node.op {
                NodeOp::Effect { args, .. } => {
                    for arg in args.values() {
                        collect_inline_div_terms(graph, arg, &mut inline_divs, 0);
                    }
                }
                NodeOp::Halt { data, .. } => {
                    collect_inline_div_terms(graph, data, &mut inline_divs, 0);
                }
                _ => {}
            }
        }
        for (num_t, den_t, is_signed, dir) in inline_divs {
            if !matches!(dir, RoundingDir::Floor | RoundingDir::Ceil) {
                continue;
            }
            // Skip if already present by operand equality.
            if self
                .div_operand_terms
                .iter()
                .zip(self.div_terms.iter())
                .any(|((n, d), spec)| {
                    spec.contract_id == contract_id
                        && spec.is_signed == is_signed
                        && n == &num_t
                        && d == &den_t
                })
            {
                continue;
            }
            let mut props = TermProps::default();
            scan_term_props(graph, &num_t, &mut props);
            scan_term_props(graph, &den_t, &mut props);
            if props.read_slots.is_empty() {
                continue;
            }
            let mut read_slots = Vec::new();
            for kind in props.read_slots {
                let sf = self.intern_slot(contract_id, kind);
                push_unique(&mut read_slots, sf);
            }
            let num_id = match &num_t {
                Term::Ref { id } => *id,
                _ => u32::MAX,
            };
            let den_id = match &den_t {
                Term::Ref { id } => *id,
                _ => u32::MAX,
            };
            let div_id = self.div_terms.len() as u32;
            self.div_terms.push(DivTermSpec {
                id: div_id,
                contract_id,
                num_term: num_id,
                den_term: den_id,
                is_signed,
                rounding_dir: dir,
                read_slots,
            });
            self.div_operand_terms.push((num_t, den_t));
        }
    }
}

// ---------------------------------------------------------------------------
// Algebraic Reentrancy & Torn-Return Classification (mirroring `lq::world`)
// ---------------------------------------------------------------------------

fn compute_reentrant_feasible(
    graph: &Graph,
    pre_locks: &PreCallLocks,
    contract_exits: &[ContractExitSummary],
) -> bool {
    if contract_exits.is_empty() {
        return false;
    }
    if pre_locks.writes.is_empty() {
        return true;
    }
    let mut memo: FxHashMap<u32, Option<Word>> = FxHashMap::default();
    // Reentrant is feasible iff at least one normal exit is NOT refuted by the pre-call lock writes.
    for exit in contract_exits {
        let refuted = exit
            .dominating_guards
            .iter()
            .any(|(_, polarity, cond)| {
                guard_refuted_by_pre_locks(graph, cond, *polarity, pre_locks, &mut memo)
            });
        if !refuted {
            return true;
        }
    }
    false
}

fn guard_refuted_by_pre_locks(
    graph: &Graph,
    cond: &Term,
    polarity: bool,
    pre_locks: &PreCallLocks,
    memo: &mut FxHashMap<u32, Option<Word>>,
) -> bool {
    let mut budget = 512usize;
    if let Some(val) = eval_with_pre_locks(graph, cond, pre_locks, 0, memo, &mut budget) {
        let truth = !val.is_zero();
        return truth != polarity;
    }
    false
}

fn eval_with_pre_locks(
    graph: &Graph,
    term: &Term,
    pre_locks: &PreCallLocks,
    depth: u32,
    memo: &mut FxHashMap<u32, Option<Word>>,
    budget: &mut usize,
) -> Option<Word> {
    if depth > 24 || *budget == 0 {
        return None;
    }
    *budget -= 1;
    if let Term::Ref { id } = term {
        if let Some(&cached) = memo.get(id) {
            return cached;
        }
        memo.insert(*id, None);
        let res = graph
            .terms
            .get(id)
            .and_then(|inner| eval_with_pre_locks(graph, inner, pre_locks, depth + 1, memo, budget));
        memo.insert(*id, res);
        return res;
    }
    match term {
        Term::Const { value } => Some(*value),
        Term::Storage { slot, version } if *version == 0 => {
            let s = eval_with_pre_locks(graph, slot, pre_locks, depth + 1, memo, budget)?;
            pre_locks.writes.get(&(false, word_to_u256(s))).copied()
        }
        Term::StorageRead { chain, slot } => {
            if is_initial_storage_chain(graph, chain, 0) {
                let s = eval_with_pre_locks(graph, slot, pre_locks, depth + 1, memo, budget)?;
                pre_locks.writes.get(&(false, word_to_u256(s))).copied()
            } else {
                None
            }
        }
        Term::TransientRead { chain, slot } => {
            if is_initial_storage_chain(graph, chain, 0) {
                let s = eval_with_pre_locks(graph, slot, pre_locks, depth + 1, memo, budget)?;
                pre_locks.writes.get(&(true, word_to_u256(s))).copied()
            } else {
                None
            }
        }
        Term::Unary { op, value } => {
            let v = eval_with_pre_locks(graph, value, pre_locks, depth + 1, memo, budget)?;
            Some(op.apply(v))
        }
        Term::Cast { bits, value } => {
            let v = eval_with_pre_locks(graph, value, pre_locks, depth + 1, memo, budget)?;
            let mask = loom_evm::term::tnum::low_mask(*bits);
            Some(v & mask)
        }
        Term::Binary { op, left, right } => {
            let l = eval_with_pre_locks(graph, left, pre_locks, depth + 1, memo, budget)?;
            let r = eval_with_pre_locks(graph, right, pre_locks, depth + 1, memo, budget)?;
            op.apply(l, r)
        }
        Term::Ite {
            cond,
            then,
            otherwise,
        } => {
            let c = eval_with_pre_locks(graph, cond, pre_locks, depth + 1, memo, budget)?;
            if c.is_zero() {
                eval_with_pre_locks(graph, otherwise, pre_locks, depth + 1, memo, budget)
            } else {
                eval_with_pre_locks(graph, then, pre_locks, depth + 1, memo, budget)
            }
        }
        _ => None,
    }
}

fn is_initial_storage_chain(graph: &Graph, chain: &StorageChain, depth: u32) -> bool {
    if depth > 16 {
        return false;
    }
    match chain {
        StorageChain::Ref { id } => graph
            .storage_chains
            .get(id)
            .is_some_and(|c| is_initial_storage_chain(graph, c, depth + 1)),
        StorageChain::Zero | StorageChain::Boundary => true,
        StorageChain::Version { version } => *version == 0,
        _ => false,
    }
}

fn compute_torn_return(
    post_writes: &[SlotFamilyId],
    pre_written_slots: &[SlotFamilyId],
    sends_eth: bool,
    contract_exits: &[ContractExitSummary],
    slot_families: &[SlotFamilyNode],
) -> bool {
    for exit in contract_exits {
        if !exit.returns_data {
            continue;
        }
        // Torn condition 1: delayed write strictly after call aliases a slot returned by a view/exit.
        for &pw in post_writes {
            let pw_kind = slot_families[pw.0 as usize].kind;
            if exit
                .return_read_slots
                .iter()
                .any(|&rs| pw_kind.may_alias(&slot_families[rs.0 as usize].kind))
            {
                return true;
            }
        }
        // Torn condition 2: ETH transfer while a return mixes `address(this).balance` with a mutated slot.
        if sends_eth && exit.reads_balance_in_return {
            let mutated = pre_written_slots
                .iter()
                .chain(post_writes.iter())
                .any(|&ws| {
                    let w_kind = slot_families[ws.0 as usize].kind;
                    exit.return_read_slots
                        .iter()
                        .any(|&rs| w_kind.may_alias(&slot_families[rs.0 as usize].kind))
                });
            if mutated {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Helper Summaries & Term Scanners
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct HelperRawEffects {
    writes: Vec<(SlotFamilyKind, bool, Option<U256>, Option<Word>)>,
    reads: Vec<SlotFamilyKind>,
    calls: Vec<HelperRawCall>,
    touches_value_or_balance: bool,
    uses_env_timestamp: bool,
    uses_env_number: bool,
    max_calldata_word_idx: Option<usize>,
}

#[derive(Clone, Debug)]
struct HelperRawCall {
    kind: EffectKind,
    call_instance: u32,
    const_target_addr: Option<[u8; 20]>,
    args_x_tainted: bool,
    sends_eth: bool,
}

fn collect_helper_raw_effects(
    graph: &Graph,
    ridx: &RegionIndex<'_>,
    callee: u32,
) -> HelperRawEffects {
    let mut eff = HelperRawEffects::default();
    let mut hnodes = ridx.transitive_helper_nodes(callee, 16);
    hnodes.sort_by_key(|n| (n.site.pc, n.id.0));
    for hn in hnodes {
        match &hn.op {
            NodeOp::Read { slot, .. } => {
                eff.reads.push(classify_slot_family(graph, slot, false));
                let mut props = TermProps::default();
                scan_term_props(graph, slot, &mut props);
                merge_helper_props(&mut eff, props);
            }
            NodeOp::Effect {
                kind,
                args,
                call_instance,
                ..
            } => match *kind {
                EffectKind::Sstore | EffectKind::Tstore => {
                    let is_tr = *kind == EffectKind::Tstore;
                    if let Some(slot_t) = args.get("slot") {
                        let sf = classify_slot_family(graph, slot_t, is_tr);
                        let concrete_slot = eval_const_word(graph, slot_t, 0).map(word_to_u256);
                        let written_const = args
                            .get("new")
                            .or_else(|| args.get("value"))
                            .and_then(|v| eval_const_word(graph, v, 0));
                        eff.writes.push((sf, is_tr, concrete_slot, written_const));
                    }
                    for arg in args.values() {
                        let mut props = TermProps::default();
                        scan_term_props(graph, arg, &mut props);
                        merge_helper_props(&mut eff, props);
                    }
                }
                EffectKind::Call
                | EffectKind::Staticcall
                | EffectKind::Delegatecall
                | EffectKind::Callcode => {
                    let const_target_addr = args
                        .get("target")
                        .and_then(|t| extract_const_address(graph, t, 0));
                    let ci = call_instance
                        .or_else(|| {
                            args.get("call")
                                .and_then(|t| eval_const_word(graph, t, 0).and_then(Word::as_u32))
                        })
                        .unwrap_or(hn.id.0);
                    let sends_eth = *kind == EffectKind::Call
                        && args.get("value").is_some_and(|v| {
                            !eval_const_word(graph, v, 0).is_some_and(Word::is_zero)
                        });
                    eff.calls.push(HelperRawCall {
                        kind: *kind,
                        call_instance: ci,
                        const_target_addr,
                        args_x_tainted: call_args_x_tainted(graph, args),
                        sends_eth,
                    });
                    for arg in args.values() {
                        let mut props = TermProps::default();
                        scan_term_props(graph, arg, &mut props);
                        merge_helper_props(&mut eff, props);
                    }
                }
                EffectKind::Selfdestruct => {
                    eff.touches_value_or_balance = true;
                }
                _ => {
                    for arg in args.values() {
                        let mut props = TermProps::default();
                        scan_term_props(graph, arg, &mut props);
                        merge_helper_props(&mut eff, props);
                    }
                }
            },
            _ => {}
        }
    }
    eff
}

fn merge_helper_props(eff: &mut HelperRawEffects, props: TermProps) {
    eff.reads.extend(props.read_slots);
    eff.touches_value_or_balance |= props.uses_call_value || props.uses_balance;
    eff.uses_env_timestamp |= props.uses_timestamp;
    eff.uses_env_number |= props.uses_number;
    if let Some(cw) = props.max_calldata_word_idx {
        eff.max_calldata_word_idx = Some(eff.max_calldata_word_idx.map_or(cw, |p| p.max(cw)));
    }
}

#[derive(Default)]
struct TermProps {
    read_slots: Vec<SlotFamilyKind>,
    uses_timestamp: bool,
    uses_number: bool,
    uses_call_value: bool,
    uses_balance: bool,
    max_calldata_word_idx: Option<usize>,
    return_call_instances: Vec<u32>,
}

fn scan_term_props(graph: &Graph, root: &Term, props: &mut TermProps) {
    let mut visited_terms: FxHashSet<u32> = FxHashSet::default();
    let mut visited_sto: FxHashSet<u32> = FxHashSet::default();
    let mut visited_mem: FxHashSet<u32> = FxHashSet::default();
    scan_term_props_rec(
        graph,
        root,
        props,
        &mut visited_terms,
        &mut visited_sto,
        &mut visited_mem,
        0,
    );
}

fn scan_term_props_rec(
    graph: &Graph,
    term: &Term,
    props: &mut TermProps,
    visited_terms: &mut FxHashSet<u32>,
    visited_sto: &mut FxHashSet<u32>,
    visited_mem: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 48 {
        return;
    }
    match term {
        Term::Ref { id } => {
            if !visited_terms.insert(*id) {
                return;
            }
            if let Some(inner) = graph.terms.get(id) {
                scan_term_props_rec(
                    graph,
                    inner,
                    props,
                    visited_terms,
                    visited_sto,
                    visited_mem,
                    depth + 1,
                );
            }
        }
        Term::CalldataWord { offset } => {
            if *offset >= 4 {
                let idx = ((*offset - 4) / 32) as usize;
                props.max_calldata_word_idx =
                    Some(props.max_calldata_word_idx.map_or(idx, |p| p.max(idx)));
            }
        }
        Term::CalldataAt { offset } => {
            if let Some(off) = eval_const_word(graph, offset, 0).and_then(Word::as_u64) {
                if off >= 4 {
                    let idx = ((off - 4) / 32) as usize;
                    props.max_calldata_word_idx =
                        Some(props.max_calldata_word_idx.map_or(idx, |p| p.max(idx)));
                }
            }
            scan_term_props_rec(
                graph,
                offset,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        Term::CallValue => {
            props.uses_call_value = true;
        }
        Term::Env { kind, index } => {
            match kind {
                InputKind::Timestamp => props.uses_timestamp = true,
                InputKind::Number => props.uses_number = true,
                InputKind::CallValue => props.uses_call_value = true,
                _ => {}
            }
            if let Some(idx_t) = index {
                scan_term_props_rec(
                    graph,
                    idx_t,
                    props,
                    visited_terms,
                    visited_sto,
                    visited_mem,
                    depth + 1,
                );
            }
        }
        Term::Storage { slot, .. } => {
            let kind = classify_slot_family(graph, slot, false);
            if !props.read_slots.contains(&kind) {
                props.read_slots.push(kind);
            }
            scan_term_props_rec(
                graph,
                slot,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        Term::StorageRead { chain, slot } => {
            let kind = classify_slot_family(graph, slot, false);
            if !props.read_slots.contains(&kind) {
                props.read_slots.push(kind);
            }
            scan_term_props_rec(
                graph,
                slot,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_storage_chain_props(
                graph,
                chain,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        Term::TransientRead { chain, slot } => {
            let kind = classify_slot_family(graph, slot, true);
            if !props.read_slots.contains(&kind) {
                props.read_slots.push(kind);
            }
            scan_term_props_rec(
                graph,
                slot,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_storage_chain_props(
                graph,
                chain,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        Term::Balance { address, .. } => {
            props.uses_balance = true;
            if !props.read_slots.contains(&SlotFamilyKind::Balance) {
                props.read_slots.push(SlotFamilyKind::Balance);
            }
            scan_term_props_rec(
                graph,
                address,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        Term::ReturnData {
            call,
            offset,
            length,
        } => {
            push_unique(&mut props.return_call_instances, *call);
            scan_term_props_rec(
                graph,
                offset,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                length,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        Term::ReturnDataSize { call } | Term::CallOk { call } => {
            push_unique(&mut props.return_call_instances, *call);
        }
        Term::MemoryRead {
            chain,
            address,
            length,
        } => {
            scan_term_props_rec(
                graph,
                address,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                length,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_memory_chain_props(
                graph,
                chain,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        _ => {
            for child in loom_evm::term::views::children(term) {
                scan_term_props_rec(
                    graph,
                    child,
                    props,
                    visited_terms,
                    visited_sto,
                    visited_mem,
                    depth + 1,
                );
            }
        }
    }
}

fn scan_storage_chain_props(
    graph: &Graph,
    chain: &StorageChain,
    props: &mut TermProps,
    visited_terms: &mut FxHashSet<u32>,
    visited_sto: &mut FxHashSet<u32>,
    visited_mem: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 32 {
        return;
    }
    match chain {
        StorageChain::Ref { id } => {
            if !visited_sto.insert(*id) {
                return;
            }
            if let Some(inner) = graph.storage_chains.get(id) {
                scan_storage_chain_props(
                    graph,
                    inner,
                    props,
                    visited_terms,
                    visited_sto,
                    visited_mem,
                    depth + 1,
                );
            }
        }
        StorageChain::Write {
            parent,
            slot,
            value,
        } => {
            scan_storage_chain_props(
                graph,
                parent,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                slot,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                value,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        StorageChain::Merge {
            cond,
            taken,
            otherwise,
        } => {
            scan_term_props_rec(
                graph,
                cond,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_storage_chain_props(
                graph,
                taken,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_storage_chain_props(
                graph,
                otherwise,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        StorageChain::Family { parent, count, .. } => {
            scan_storage_chain_props(
                graph,
                parent,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                count,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        _ => {}
    }
}

fn scan_memory_chain_props(
    graph: &Graph,
    chain: &MemoryChain,
    props: &mut TermProps,
    visited_terms: &mut FxHashSet<u32>,
    visited_sto: &mut FxHashSet<u32>,
    visited_mem: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 24 {
        return;
    }
    match chain {
        MemoryChain::Ref { id } => {
            if !visited_mem.insert(*id) {
                return;
            }
            if let Some(inner) = graph.memory_chains.get(id) {
                scan_memory_chain_props(
                    graph,
                    inner,
                    props,
                    visited_terms,
                    visited_sto,
                    visited_mem,
                    depth + 1,
                );
            }
        }
        MemoryChain::Write {
            parent,
            address,
            value,
            ..
        } => {
            scan_memory_chain_props(
                graph,
                parent,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                address,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                value,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        MemoryChain::Copy {
            parent,
            destination,
            length,
            source,
        } => {
            scan_memory_chain_props(
                graph,
                parent,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                destination,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                length,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            match source {
                CopySource::ReturnData { call, offset } => {
                    push_unique(&mut props.return_call_instances, *call);
                    scan_term_props_rec(
                        graph,
                        offset,
                        props,
                        visited_terms,
                        visited_sto,
                        visited_mem,
                        depth + 1,
                    );
                }
                CopySource::Bytes { value, offset } => {
                    scan_term_props_rec(
                        graph,
                        value,
                        props,
                        visited_terms,
                        visited_sto,
                        visited_mem,
                        depth + 1,
                    );
                    scan_term_props_rec(
                        graph,
                        offset,
                        props,
                        visited_terms,
                        visited_sto,
                        visited_mem,
                        depth + 1,
                    );
                }
                CopySource::Memory { chain, address } => {
                    scan_memory_chain_props(
                        graph,
                        chain,
                        props,
                        visited_terms,
                        visited_sto,
                        visited_mem,
                        depth + 1,
                    );
                    scan_term_props_rec(
                        graph,
                        address,
                        props,
                        visited_terms,
                        visited_sto,
                        visited_mem,
                        depth + 1,
                    );
                }
                _ => {}
            }
        }
        MemoryChain::Merge {
            cond,
            taken,
            otherwise,
        } => {
            scan_term_props_rec(
                graph,
                cond,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_memory_chain_props(
                graph,
                taken,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_memory_chain_props(
                graph,
                otherwise,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        MemoryChain::Family { parent, count, .. } => {
            scan_memory_chain_props(
                graph,
                parent,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
            scan_term_props_rec(
                graph,
                count,
                props,
                visited_terms,
                visited_sto,
                visited_mem,
                depth + 1,
            );
        }
        _ => {}
    }
}

/// Checks if a call effect's `args` (`input`, `target`, `value`) depend on any free transaction
/// input `x` (`CalldataWord`, `Calldata`, `CalldataAt`, `CalldataSize`, `CallValue`, `Caller`, `Origin`).
fn call_args_x_tainted(graph: &Graph, args: &BTreeMap<String, Term>) -> bool {
    let mut visited_terms = FxHashSet::default();
    let mut visited_mem = FxHashSet::default();
    let mut visited_sto = FxHashSet::default();
    for (k, t) in args {
        if k == "call" || k == "gas" {
            continue;
        }
        if term_has_x_taint(graph, t, &mut visited_terms, &mut visited_mem, &mut visited_sto, 0) {
            return true;
        }
    }
    false
}

fn term_has_x_taint(
    graph: &Graph,
    term: &Term,
    visited_terms: &mut FxHashSet<u32>,
    visited_mem: &mut FxHashSet<u32>,
    visited_sto: &mut FxHashSet<u32>,
    depth: u32,
) -> bool {
    if depth > 40 {
        return false;
    }
    match term {
        Term::Ref { id } => {
            if !visited_terms.insert(*id) {
                return false;
            }
            graph.terms.get(id).is_some_and(|inner| {
                term_has_x_taint(graph, inner, visited_terms, visited_mem, visited_sto, depth + 1)
            })
        }
        Term::CalldataWord { .. }
        | Term::Calldata { .. }
        | Term::CalldataAt { .. }
        | Term::CalldataSize
        | Term::CallValue
        | Term::Caller
        | Term::Origin => true,
        Term::Env {
            kind:
                InputKind::CallData
                | InputKind::CallDataSize
                | InputKind::CallValue
                | InputKind::Caller
                | InputKind::Origin,
            ..
        } => true,
        Term::MemoryRead {
            chain,
            address,
            length,
        } => {
            term_has_x_taint(graph, address, visited_terms, visited_mem, visited_sto, depth + 1)
                || term_has_x_taint(graph, length, visited_terms, visited_mem, visited_sto, depth + 1)
                || mem_chain_has_x_taint(graph, chain, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        Term::StorageRead { chain, slot } | Term::TransientRead { chain, slot } => {
            term_has_x_taint(graph, slot, visited_terms, visited_mem, visited_sto, depth + 1)
                || sto_chain_has_x_taint(graph, chain, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        _ => loom_evm::term::views::children(term).into_iter().any(|c| {
            term_has_x_taint(graph, c, visited_terms, visited_mem, visited_sto, depth + 1)
        }),
    }
}

fn mem_chain_has_x_taint(
    graph: &Graph,
    chain: &MemoryChain,
    visited_terms: &mut FxHashSet<u32>,
    visited_mem: &mut FxHashSet<u32>,
    visited_sto: &mut FxHashSet<u32>,
    depth: u32,
) -> bool {
    if depth > 24 {
        return false;
    }
    match chain {
        MemoryChain::Ref { id } => {
            if !visited_mem.insert(*id) {
                return false;
            }
            graph.memory_chains.get(id).is_some_and(|c| {
                mem_chain_has_x_taint(graph, c, visited_terms, visited_mem, visited_sto, depth + 1)
            })
        }
        MemoryChain::Write {
            parent,
            address,
            value,
            ..
        } => {
            term_has_x_taint(graph, value, visited_terms, visited_mem, visited_sto, depth + 1)
                || term_has_x_taint(graph, address, visited_terms, visited_mem, visited_sto, depth + 1)
                || mem_chain_has_x_taint(graph, parent, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        MemoryChain::Copy {
            parent,
            destination,
            length,
            source,
        } => {
            let src_tainted = match source {
                CopySource::Calldata { .. } => true,
                CopySource::Bytes { value, offset } => {
                    term_has_x_taint(graph, value, visited_terms, visited_mem, visited_sto, depth + 1)
                        || term_has_x_taint(graph, offset, visited_terms, visited_mem, visited_sto, depth + 1)
                }
                CopySource::Memory { chain, address } => {
                    term_has_x_taint(graph, address, visited_terms, visited_mem, visited_sto, depth + 1)
                        || mem_chain_has_x_taint(graph, chain, visited_terms, visited_mem, visited_sto, depth + 1)
                }
                _ => false,
            };
            src_tainted
                || term_has_x_taint(graph, destination, visited_terms, visited_mem, visited_sto, depth + 1)
                || term_has_x_taint(graph, length, visited_terms, visited_mem, visited_sto, depth + 1)
                || mem_chain_has_x_taint(graph, parent, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        MemoryChain::Merge {
            cond,
            taken,
            otherwise,
        } => {
            term_has_x_taint(graph, cond, visited_terms, visited_mem, visited_sto, depth + 1)
                || mem_chain_has_x_taint(graph, taken, visited_terms, visited_mem, visited_sto, depth + 1)
                || mem_chain_has_x_taint(graph, otherwise, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        MemoryChain::Family { parent, count, .. } => {
            term_has_x_taint(graph, count, visited_terms, visited_mem, visited_sto, depth + 1)
                || mem_chain_has_x_taint(graph, parent, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        _ => false,
    }
}

fn sto_chain_has_x_taint(
    graph: &Graph,
    chain: &StorageChain,
    visited_terms: &mut FxHashSet<u32>,
    visited_mem: &mut FxHashSet<u32>,
    visited_sto: &mut FxHashSet<u32>,
    depth: u32,
) -> bool {
    if depth > 24 {
        return false;
    }
    match chain {
        StorageChain::Ref { id } => {
            if !visited_sto.insert(*id) {
                return false;
            }
            graph.storage_chains.get(id).is_some_and(|c| {
                sto_chain_has_x_taint(graph, c, visited_terms, visited_mem, visited_sto, depth + 1)
            })
        }
        StorageChain::Write {
            parent,
            slot,
            value,
        } => {
            term_has_x_taint(graph, slot, visited_terms, visited_mem, visited_sto, depth + 1)
                || term_has_x_taint(graph, value, visited_terms, visited_mem, visited_sto, depth + 1)
                || sto_chain_has_x_taint(graph, parent, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        StorageChain::Merge {
            cond,
            taken,
            otherwise,
        } => {
            term_has_x_taint(graph, cond, visited_terms, visited_mem, visited_sto, depth + 1)
                || sto_chain_has_x_taint(graph, taken, visited_terms, visited_mem, visited_sto, depth + 1)
                || sto_chain_has_x_taint(graph, otherwise, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        StorageChain::Family { parent, count, .. } => {
            term_has_x_taint(graph, count, visited_terms, visited_mem, visited_sto, depth + 1)
                || sto_chain_has_x_taint(graph, parent, visited_terms, visited_mem, visited_sto, depth + 1)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Canonical SlotFamily Projection & Term Utilities
// ---------------------------------------------------------------------------

/// Classifies a symbolic slot `Term` into a canonical [`SlotFamilyKind`].
pub fn classify_slot_family(graph: &Graph, term: &Term, is_transient: bool) -> SlotFamilyKind {
    if is_transient {
        return match eval_const_word(graph, term, 0) {
            Some(w) => SlotFamilyKind::Transient(word_to_u256(w)),
            None => match classify_persistent_slot_rec(graph, term, 0) {
                Some(SlotFamilyKind::Scalar(u))
                | Some(SlotFamilyKind::FixedArray { base: u })
                | Some(SlotFamilyKind::Hashed { root: u, .. }) => SlotFamilyKind::Transient(u),
                _ => SlotFamilyKind::Dynamic,
            },
        };
    }
    classify_persistent_slot_rec(graph, term, 0).unwrap_or(SlotFamilyKind::Dynamic)
}

fn classify_persistent_slot_rec(graph: &Graph, term: &Term, depth: u32) -> Option<SlotFamilyKind> {
    if depth > 32 {
        return None;
    }
    match deref_term(graph, term) {
        Term::Const { value } => Some(SlotFamilyKind::Scalar(word_to_u256(*value))),
        Term::Bytes { value } if value.len() == 32 => {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(value);
            Some(SlotFamilyKind::Scalar(U256::from_be_bytes(arr)))
        }
        Term::Mapping { base, .. } => {
            let base_fam = classify_persistent_slot_rec(graph, base, depth + 1)?;
            Some(nest_hashed(base_fam))
        }
        Term::Keccak { value } => classify_keccak_slot(graph, value, depth + 1),
        Term::Binary {
            op: BinaryOp::Add,
            left,
            right,
        } => {
            let lc = eval_const_word(graph, left, 0).map(word_to_u256);
            let rc = eval_const_word(graph, right, 0).map(word_to_u256);
            match (lc, rc) {
                (Some(a), Some(b)) => Some(SlotFamilyKind::Scalar(a.wrapping_add(b))),
                (Some(c), None) | (None, Some(c)) => {
                    let other = if lc.is_some() { right } else { left };
                    if let Some(fam) = classify_persistent_slot_rec(graph, other, depth + 1) {
                        return Some(add_const_offset(fam, c));
                    }
                    if c < U256::from(1u64 << 32) {
                        return Some(SlotFamilyKind::FixedArray { base: c });
                    }
                    None
                }
                (None, None) => {
                    let fam = classify_persistent_slot_rec(graph, left, depth + 1)
                        .or_else(|| classify_persistent_slot_rec(graph, right, depth + 1))?;
                    match fam {
                        SlotFamilyKind::Hashed { root, depth: d, .. } => {
                            Some(SlotFamilyKind::Hashed {
                                root,
                                depth: d,
                                field_off: DYNAMIC_FIELD_OFF,
                            })
                        }
                        other => Some(other),
                    }
                }
            }
        }
        _ => None,
    }
}

fn classify_keccak_slot(graph: &Graph, payload: &Term, depth: u32) -> Option<SlotFamilyKind> {
    if depth > 32 {
        return None;
    }
    match deref_term(graph, payload) {
        Term::Concat { parts } if parts.len() >= 2 => {
            // Solidity mapping: keccak256(key || base_slot) -> last word is base slot.
            if let Some(last) = parts.last() {
                if let Some(base) = classify_persistent_slot_rec(graph, last, depth + 1) {
                    return Some(nest_hashed(base));
                }
            }
            // Vyper mapping: keccak256(base_slot || key) -> first word is base slot.
            if let Some(first) = parts.first() {
                if let Some(base) = classify_persistent_slot_rec(graph, first, depth + 1) {
                    return Some(nest_hashed(base));
                }
            }
            None
        }
        other => classify_persistent_slot_rec(graph, other, depth + 1).map(nest_hashed),
    }
}

fn nest_hashed(base: SlotFamilyKind) -> SlotFamilyKind {
    match base {
        SlotFamilyKind::Scalar(root) | SlotFamilyKind::FixedArray { base: root } => {
            SlotFamilyKind::Hashed {
                root,
                depth: 1,
                field_off: 0,
            }
        }
        SlotFamilyKind::Hashed { root, depth, .. } => SlotFamilyKind::Hashed {
            root,
            depth: depth.saturating_add(1),
            field_off: 0,
        },
        other => other,
    }
}

fn add_const_offset(fam: SlotFamilyKind, c: U256) -> SlotFamilyKind {
    match fam {
        SlotFamilyKind::Scalar(b) => SlotFamilyKind::Scalar(b.wrapping_add(c)),
        SlotFamilyKind::FixedArray { base } => SlotFamilyKind::FixedArray {
            base: base.wrapping_add(c),
        },
        SlotFamilyKind::Hashed {
            root,
            depth,
            field_off,
        } => {
            let next_off = if field_off == DYNAMIC_FIELD_OFF {
                DYNAMIC_FIELD_OFF
            } else if c <= U256::from(u32::MAX - 1) {
                let off_u32: u32 = c.try_into().unwrap_or(DYNAMIC_FIELD_OFF);
                field_off
                    .checked_add(off_u32)
                    .filter(|&v| v < DYNAMIC_FIELD_OFF)
                    .unwrap_or(DYNAMIC_FIELD_OFF)
            } else {
                DYNAMIC_FIELD_OFF
            };
            SlotFamilyKind::Hashed {
                root,
                depth,
                field_off: next_off,
            }
        }
        other => other,
    }
}

fn collect_direct_div_ref_ids(
    graph: &Graph,
    term: &Term,
    out: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 4 {
        return;
    }
    match term {
        Term::Ref { id } => {
            if let Some(inner) = graph.terms.get(id) {
                if matches!(
                    inner,
                    Term::Binary {
                        op: BinaryOp::Div | BinaryOp::SDiv,
                        ..
                    }
                ) {
                    out.insert(*id);
                } else {
                    collect_direct_div_ref_ids(graph, inner, out, depth + 1);
                }
            }
        }
        Term::Binary { left, right, .. } => {
            collect_direct_div_ref_ids(graph, left, out, depth + 1);
            collect_direct_div_ref_ids(graph, right, out, depth + 1);
        }
        Term::Ite {
            then, otherwise, ..
        } => {
            collect_direct_div_ref_ids(graph, then, out, depth + 1);
            collect_direct_div_ref_ids(graph, otherwise, out, depth + 1);
        }
        _ => {}
    }
}

fn collect_inline_div_terms<'g>(
    graph: &'g Graph,
    term: &'g Term,
    out: &mut Vec<(Term, Term, bool, RoundingDir)>,
    depth: u32,
) {
    if depth > 32 {
        return;
    }
    // Don't recurse into `Term::Ref` — interned terms were already scanned in Pass 2.
    if matches!(term, Term::Ref { .. }) {
        return;
    }
    let deref = |t: &'g Term| -> &'g Term { deref_term(graph, t) };
    let const_eval = |t: &'g Term| eval_const_word(graph, t, 0);

    match term {
        Term::Binary {
            op: op @ (BinaryOp::Div | BinaryOp::SDiv),
            left,
            right,
        } => {
            let dir = classify_term(term, deref, const_eval);
            out.push((
                left.as_ref().clone(),
                right.as_ref().clone(),
                *op == BinaryOp::SDiv,
                dir,
            ));
            collect_inline_div_terms(graph, left, out, depth + 1);
            collect_inline_div_terms(graph, right, out, depth + 1);
        }
        Term::Binary {
            op: BinaryOp::Add,
            left,
            right,
        } => {
            if classify_term(term, deref, const_eval) == RoundingDir::Ceil {
                for side in [left.as_ref(), right.as_ref()] {
                    if let Term::Binary {
                        op: op @ (BinaryOp::Div | BinaryOp::SDiv),
                        left: dl,
                        right: dr,
                    } = deref(side)
                    {
                        out.push((
                            dl.as_ref().clone(),
                            dr.as_ref().clone(),
                            *op == BinaryOp::SDiv,
                            RoundingDir::Ceil,
                        ));
                        return;
                    }
                }
            }
            collect_inline_div_terms(graph, left, out, depth + 1);
            collect_inline_div_terms(graph, right, out, depth + 1);
        }
        Term::Ite {
            cond,
            then,
            otherwise,
        } => {
            if classify_term(term, deref, const_eval) == RoundingDir::Ceil {
                for branch in [then.as_ref(), otherwise.as_ref()] {
                    if let Term::Binary {
                        op: op @ (BinaryOp::Div | BinaryOp::SDiv),
                        left: dl,
                        right: dr,
                    } = deref(branch)
                    {
                        out.push((
                            dl.as_ref().clone(),
                            dr.as_ref().clone(),
                            *op == BinaryOp::SDiv,
                            RoundingDir::Ceil,
                        ));
                        return;
                    }
                }
            }
            collect_inline_div_terms(graph, cond, out, depth + 1);
            collect_inline_div_terms(graph, then, out, depth + 1);
            collect_inline_div_terms(graph, otherwise, out, depth + 1);
        }
        _ => {
            for child in loom_evm::term::views::children(term) {
                collect_inline_div_terms(graph, child, out, depth + 1);
            }
        }
    }
}

pub(crate) fn deref_term<'a>(graph: &'a Graph, mut term: &'a Term) -> &'a Term {
    let mut hops = 0;
    while let Term::Ref { id } = term {
        hops += 1;
        if hops > 32 {
            break;
        }
        match graph.terms.get(id) {
            Some(next) => term = next,
            None => break,
        }
    }
    term
}

pub(crate) fn eval_const_word(graph: &Graph, term: &Term, depth: u32) -> Option<Word> {
    let mut budget = 128usize;
    let mut memo = FxHashMap::default();
    eval_const_word_bounded(graph, term, depth, &mut memo, &mut budget)
}

fn eval_const_word_bounded(
    graph: &Graph,
    term: &Term,
    depth: u32,
    memo: &mut FxHashMap<u32, Option<Word>>,
    budget: &mut usize,
) -> Option<Word> {
    if depth > 16 || *budget == 0 {
        return None;
    }
    *budget -= 1;
    if let Term::Ref { id } = term {
        if let Some(&cached) = memo.get(id) {
            return cached;
        }
        memo.insert(*id, None);
        let res = graph
            .terms
            .get(id)
            .and_then(|inner| eval_const_word_bounded(graph, inner, depth + 1, memo, budget));
        memo.insert(*id, res);
        return res;
    }
    match term {
        Term::Const { value } => Some(*value),
        Term::Unary { op, value } => {
            Some(op.apply(eval_const_word_bounded(graph, value, depth + 1, memo, budget)?))
        }
        Term::Cast { bits, value } => {
            let v = eval_const_word_bounded(graph, value, depth + 1, memo, budget)?;
            Some(v & loom_evm::term::tnum::low_mask(*bits))
        }
        Term::Binary { op, left, right } => {
            let l = eval_const_word_bounded(graph, left, depth + 1, memo, budget)?;
            let r = eval_const_word_bounded(graph, right, depth + 1, memo, budget)?;
            op.apply(l, r)
        }
        _ => None,
    }
}

fn extract_const_address(graph: &Graph, term: &Term, depth: u32) -> Option<[u8; 20]> {
    if depth > 16 {
        return None;
    }
    let w = eval_const_word(graph, term, depth)?;
    let mut addr = [0u8; 20];
    addr.copy_from_slice(&w.0[12..32]);
    if addr == [0u8; 20] || addr == [0xff; 20] {
        return None;
    }
    Some(addr)
}

#[inline]
pub(crate) fn word_to_u256(w: Word) -> U256 {
    U256::from_be_bytes(w.0)
}

#[inline]
pub(crate) fn u256_to_word(v: U256) -> Word {
    Word(v.to_be_bytes::<32>())
}

#[inline]
fn push_unique<T: PartialEq>(vec: &mut Vec<T>, item: T) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

// ---------------------------------------------------------------------------
// Fast Local Graph Indices (DAG + Guard Dominators)
// ---------------------------------------------------------------------------

struct LocalDagIndex {
    fwd: FxHashMap<NodeId, Vec<NodeId>>,
    rev: FxHashMap<NodeId, Vec<NodeId>>,
}

impl LocalDagIndex {
    fn build(graph: &Graph) -> Self {
        let mut fwd: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();
        let mut rev: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();
        for edge in &graph.edges {
            if matches!(edge.kind, EdgeKind::LoopBack { .. }) {
                continue;
            }
            fwd.entry(edge.from).or_default().push(edge.to);
            rev.entry(edge.to).or_default().push(edge.from);
        }
        Self { fwd, rev }
    }

    fn strict_ancestors(&self, target: NodeId) -> FxHashSet<NodeId> {
        let mut seen = FxHashSet::default();
        let mut work = VecDeque::new();
        if let Some(preds) = self.rev.get(&target) {
            for &p in preds {
                if p != target && seen.insert(p) {
                    work.push_back(p);
                }
            }
        }
        while let Some(cur) = work.pop_front() {
            if let Some(preds) = self.rev.get(&cur) {
                for &p in preds {
                    if p != target && seen.insert(p) {
                        work.push_back(p);
                    }
                }
            }
        }
        seen
    }

    fn strict_descendants(&self, source: NodeId) -> FxHashSet<NodeId> {
        let mut seen = FxHashSet::default();
        let mut work = VecDeque::new();
        if let Some(succs) = self.fwd.get(&source) {
            for &s in succs {
                if s != source && seen.insert(s) {
                    work.push_back(s);
                }
            }
        }
        while let Some(cur) = work.pop_front() {
            if let Some(succs) = self.fwd.get(&cur) {
                for &s in succs {
                    if s != source && seen.insert(s) {
                        work.push_back(s);
                    }
                }
            }
        }
        seen
    }
}

struct LocalGuardDomIndex {
    num_words: usize,
    chain_memo: FxHashMap<ChainId, Rc<Vec<u64>>>,
}

impl LocalGuardDomIndex {
    fn new(graph: &Graph) -> Self {
        let max_guard = graph.guards.keys().max().map_or(0, |id| id.0 as usize + 1);
        let num_words = (max_guard * 2).div_ceil(64);
        Self {
            num_words,
            chain_memo: FxHashMap::default(),
        }
    }

    fn frontier_dom(&mut self, graph: &Graph, frontier: ChainId) -> Rc<Vec<u64>> {
        let mut work = vec![frontier];
        while let Some(root) = work.pop() {
            if self.chain_memo.contains_key(&root) {
                continue;
            }
            let mut prefix: Vec<(GuardId, bool)> = Vec::new();
            let mut current = Some(root);
            let base: Option<Rc<Vec<u64>>> = loop {
                let Some(cid) = current else {
                    break Some(Rc::new(vec![0u64; self.num_words]));
                };
                if let Some(done) = self.chain_memo.get(&cid) {
                    break Some(done.clone());
                }
                let Some(chain) = graph.chains.get(&cid) else {
                    break Some(Rc::new(vec![0u64; self.num_words]));
                };
                match &chain.kind {
                    ChainKind::Guard {
                        parent,
                        guard,
                        polarity,
                    } => {
                        prefix.push((*guard, *polarity));
                        current = *parent;
                    }
                    ChainKind::Join { parents } => {
                        let missing: Vec<ChainId> = parents
                            .iter()
                            .copied()
                            .filter(|p| !self.chain_memo.contains_key(p))
                            .collect();
                        if !missing.is_empty() {
                            work.push(root);
                            work.extend(missing);
                            break None;
                        }
                        if let [single] = parents.as_slice() {
                            break Some(self.chain_memo[single].clone());
                        }
                        let mut iter = parents.iter();
                        let Some(first) = iter.next() else {
                            break Some(Rc::new(vec![0u64; self.num_words]));
                        };
                        let mut acc = self.chain_memo[first].as_ref().clone();
                        for p in iter {
                            let other = self.chain_memo[p].as_ref();
                            for (a, &b) in acc.iter_mut().zip(other.iter()) {
                                *a &= b;
                            }
                        }
                        break Some(Rc::new(acc));
                    }
                }
            };
            if let Some(mut bits) = base {
                if !prefix.is_empty() {
                    let slice = Rc::make_mut(&mut bits);
                    for (gid, pol) in prefix {
                        let idx = (gid.0 as usize) * 2 + usize::from(pol);
                        let w = idx / 64;
                        if w < slice.len() {
                            slice[w] |= 1u64 << (idx % 64);
                        }
                    }
                }
                self.chain_memo.insert(root, bits);
            }
        }
        self.chain_memo
            .get(&frontier)
            .cloned()
            .unwrap_or_else(|| Rc::new(vec![0u64; self.num_words]))
    }

    fn dominating_guards(&mut self, graph: &Graph, node: NodeId) -> Vec<(GuardId, bool)> {
        let Some(n) = graph.nodes.get(&node) else {
            return Vec::new();
        };
        if n.guard_frontiers.is_empty() || self.num_words == 0 {
            return Vec::new();
        }
        let mut iter = n.guard_frontiers.iter().copied();
        let first = iter.next().expect("non-empty frontiers");
        let first_bits = self.frontier_dom(graph, first);
        let mut acc: Option<Vec<u64>> = None;
        for f in iter {
            let fbits = self.frontier_dom(graph, f);
            let cur = acc.get_or_insert_with(|| first_bits.as_ref().clone());
            for (a, &b) in cur.iter_mut().zip(fbits.iter()) {
                *a &= b;
            }
        }
        let bits: &[u64] = acc.as_deref().unwrap_or(first_bits.as_slice());
        let mut out = Vec::new();
        for (w, &word) in bits.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                let idx = w * 64 + bit;
                out.push((GuardId((idx / 2) as u32), idx % 2 == 1));
                rem &= rem - 1;
            }
        }
        out
    }
}
