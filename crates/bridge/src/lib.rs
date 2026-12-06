//! `loom-fuzz-bridge` — in-process static-to-dynamic facade over `loom-evm` v0.20.0.
//!
//! Exposes clean program-analysis layers to `engine`, `oracle`, `pocgen`, and `cli`:
//! 1. [`loader`]: Load `.lep` shards, raw runtime bytecode (bytes/hex), and multi-contract
//!    `DeploymentManifest` bundles into an [`AnalysisBundle`].
//! 2. [`icfg`]: Exact context-sensitive ICFG (`ExactIcfg`) with internal function boundaries,
//!    stack-disambiguated edges, call-site continuation tables, and natural loops.
//! 3. [`detect`]: In-process LoomQL vulnerability detection across all 23 `packs/detect/*.lq`
//!    packs (or selected families / custom packs), with pre-resolution [`HitFilter`] pruning.
//! 4. [`callgraph`]: Formal inter-contract call-graph reachability closure (`DELEGATECALL`/`CALL`/`STATICCALL`).
//! 5. [`raw_dep`]: Storage-slot Read-After-Write dependency graph ([`RawDepGraph`]) keyed by
//!    compiler-faithful [`SlotRoot`] (`Scalar` / `FixedArray` / `Mapping`) for backward slicing.
//! 6. [`abi_decompile`] & [`seed_facts`]: Pure static bytecode ABI grammar decompiler (zero `SigDb`
//!    dependence), `ReducedProduct` static feasibility pruning & deterministic initial seed compilation
//!    ([`TargetSeedPlan`]), and per-contract [`ContractDictionary`].
//! 7. [`eval`]: Exact concrete [`Term`] evaluation ([`ConcreteEnv`] -> `loom_evm::term::eval::eval`).

pub use loom_evm;

pub mod abi_decompile;
pub mod callgraph;
pub mod detect;
pub mod error;
pub mod eval;
pub mod icfg;
pub mod loader;
pub mod raw_dep;
pub mod seed_facts;

pub use abi_decompile::{decompile_contract_abis, decompile_entry_abi, BaseExpr};
pub use callgraph::{
    build_intercontract_callgraph, reachable_entries, CallEdgeKind, CallGraphClosure,
    CallGraphEdge,
};
pub use detect::{
    default_packs_dir, detect_bundle, detect_bundle_filtered, parse_node_pc, run_custom_query,
    DetectOptions, DetectionReport, GuardConstraint, Hit, HitFilter, TargetSite, VulnFamily,
};
pub use error::BridgeError;
pub use eval::{
    address_from_word, eval_bytes, eval_guard, eval_term, eval_word, word_from_address,
    ConcreteCallResponse, ConcreteEnv,
};
pub use icfg::{
    format_selector, parse_selector_key, CfgEdgeKind, ExactIcfg, FunctionIcfg, IcfgVertex,
    InternalCallEdge, LoopSummary,
};
pub use loader::{
    build_exact_cfg, AnalysisBundle, ContractInput, ContractSource, ContractUnit,
};
pub use raw_dep::{extract_hit_guard_slots, FuncSlotAccess, RawDepGraph, RawEdge, SlotRoot};
pub use seed_facts::{
    analyze_guards_with_reduced_product, analyze_hit_feasibility, extract_contract_dictionary,
    parse_abi_signature, recover_contract_abis, recover_contract_abis_filtered, AbiParam, AbiType,
    ContractDictionary, FunctionAbi, TargetSeedPlan, WordConstraint,
};

use std::collections::{BTreeMap, BTreeSet};

/// End-to-end static analysis package consumed directly by the fuzzing engine & oracle.
#[derive(Clone, Debug)]
pub struct FuzzAnalysis {
    pub bundle: AnalysisBundle,
    pub detection: DetectionReport,
    pub raw_deps: RawDepGraph,
    /// Per-contract recovered ABI catalogs (`contract_idx -> selector -> FunctionAbi`).
    pub abis: Vec<BTreeMap<Option<[u8; 4]>, FunctionAbi>>,
    /// Per-contract static constant / address / selector / slot dictionaries.
    pub dictionaries: Vec<ContractDictionary>,
    /// Per-hit `ReducedProduct` feasibility & deterministic seed plans (aligned with `detection.hits`).
    pub seed_plans: Vec<TargetSeedPlan>,
}

impl FuzzAnalysis {
    /// Runs the full unfiltered static bridge pipeline over an [`AnalysisBundle`].
    ///
    /// Prefer [`FuzzAnalysis::analyze_filtered`] when targeting specific selectors or
    /// large contracts so guard resolution, `ReducedProduct`, and ABI recovery run lazily
    /// only on unique reachable hits.
    pub fn analyze(bundle: AnalysisBundle, opts: &DetectOptions) -> Result<Self, BridgeError> {
        Self::analyze_filtered(bundle, opts, &HitFilter::unfiltered())
    }

    /// Runs lazy, pre-filtered static analysis over an [`AnalysisBundle`]:
    /// 1. LoomQL detection with pre-resolution [`HitFilter`] (selector + optional inter-contract
    ///    `CallGraphClosure` + deduplication + uncallable-helper pruning).
    /// 2. Fast `ep::Graph` `RawDepGraph` extraction (avoiding O(N^2) LoomQL re-queries on large shards
    ///    when filtered).
    /// 3. Lazy ABI grammar decompilation + `ReducedProduct` feasibility/seed synthesis ONLY for
    ///    surviving hits (and their RAW producer selectors).
    pub fn analyze_filtered(
        bundle: AnalysisBundle,
        opts: &DetectOptions,
        filter: &HitFilter,
    ) -> Result<Self, BridgeError> {
        let detection = detect_bundle_filtered(&bundle, opts, filter)?;

        let is_filtered = filter.selectors.is_some()
            || filter.families.is_some()
            || filter.deduplicate
            || filter.skip_uncallable_helpers;

        // When filtered on potentially large contracts (e.g. Conic/Curve/WiseLending), use fast
        // graph-only `RawDepGraph::extract_fast` (milliseconds instead of tens of seconds).
        let raw_deps = if is_filtered {
            RawDepGraph::extract_fast(&bundle)
        } else {
            RawDepGraph::extract(&bundle)?
        };

        // Determine per-contract selectors needed for ABI recovery when filtered:
        // surviving hit selectors + their RAW prerequisite writer selectors.
        let mut needed_selectors: Vec<Option<BTreeSet<Option<[u8; 4]>>>> =
            vec![None; bundle.contracts.len()];
        if filter.selectors.is_some() {
            let mut per_contract: Vec<BTreeSet<Option<[u8; 4]>>> =
                vec![BTreeSet::new(); bundle.contracts.len()];
            for hit in &detection.hits {
                if let Some(set) = per_contract.get_mut(hit.contract as usize) {
                    set.insert(hit.selector);
                    let unit = &bundle.contracts[hit.contract as usize];
                    let gslots = extract_hit_guard_slots(&unit.program, hit);
                    for writer_sel in raw_deps.backward_slice(hit.contract, hit.selector, &gslots, 2)
                    {
                        set.insert(writer_sel);
                    }
                }
            }
            for (idx, set) in per_contract.into_iter().enumerate() {
                needed_selectors[idx] = Some(set);
            }
        }

        let mut abis = Vec::with_capacity(bundle.contracts.len());
        let mut dictionaries = Vec::with_capacity(bundle.contracts.len());
        for (idx, unit) in bundle.contracts.iter().enumerate() {
            abis.push(recover_contract_abis_filtered(
                &unit.program,
                needed_selectors[idx].as_ref(),
            ));
            dictionaries.push(extract_contract_dictionary(&unit.program));
        }

        let mut seed_plans = Vec::with_capacity(detection.hits.len());
        for hit in &detection.hits {
            let unit = &bundle.contracts[hit.contract as usize];
            let abi = abis[hit.contract as usize].get(&hit.selector);
            seed_plans.push(analyze_hit_feasibility(&unit.program, hit, abi));
        }

        Ok(Self {
            bundle,
            detection,
            raw_deps,
            abis,
            dictionaries,
            seed_plans,
        })
    }

    /// Returns `(hit, seed_plan)` pairs excluding hits proved statically `UNSAT` by `ReducedProduct`.
    pub fn feasible_hits(&self) -> Vec<(&Hit, &TargetSeedPlan)> {
        self.detection
            .hits
            .iter()
            .zip(self.seed_plans.iter())
            .filter(|(_, plan)| plan.feasible)
            .collect()
    }
}
