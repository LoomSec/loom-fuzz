//! `loom-fuzz-bridge` — in-process static-to-dynamic facade over `loom-evm` v0.21.0
//! (Forward Region-MemorySSA `.lep`).
//!
//! Exposes clean program-analysis layers to `fuzzer`, `rl`, `oracle`, `pocgen`, and `cli`:
//! 1. [`loader`]: Load `.lep` shards, raw runtime bytecode (bytes/hex), and multi-contract
//!    `DeploymentManifest` bundles into an [`AnalysisBundle`].
//! 2. [`hypergraph`]: Quotiented `.lep` Effect Hypergraph (`LepHypergraph`) with compile-once
//!    static features, region morphisms, slot families, call sites, and frontier guards.
//! 3. [`lep_algebra`]: `O(|ΔJ|)` dirty-write propagation, `ReducedProduct` parameter-domain
//!    saturation, `LepStateQuotient`, and `DivSignRegime` evaluation.
//! 4. [`operator`]: Closed symbolic transition operators (`\Phi_e(W, x)`) with exact
//!    non-commutative `(pre, post)` callback splits (`\Phi_e = \Phi_e^{post} \circ \Phi_e^{pre}`).
//! 5. [`topology`]: Automatic on-chain protocol topology closure (EIP-1967/1167/2535, OZ legacy,
//!    storage slots, `PUSH20`, logs, codehash-cached `.lep` compilation).
//! 6. [`icfg`]: Exact context-sensitive ICFG (`ExactIcfg`) with internal function boundaries,
//!    stack-disambiguated edges, call-site continuation tables, and natural loops.
//! 7. [`callgraph`]: Formal inter-contract call-graph reachability closure (`DELEGATECALL`/`CALL`/`STATICCALL`).
//! 8. [`raw_dep`]: Storage-slot Read-After-Write dependency graph ([`RawDepGraph`]) keyed by
//!    compiler-faithful [`SlotRoot`] (`Scalar` / `FixedArray` / `Mapping`).
//! 9. [`abi_decompile`] & [`seed_facts`]: Pure static bytecode ABI grammar decompiler (zero `SigDb`
//!    dependence), `ReducedProduct` static feasibility analysis, and per-contract dictionaries.
//! 10. [`eval`]: Exact concrete [`Term`] evaluation ([`ConcreteEnv`] -> `loom_evm::term::eval::eval`).

pub use loom_evm;

pub mod abi_decompile;
pub mod callgraph;
pub mod error;
pub mod eval;
pub mod hypergraph;
pub mod icfg;
pub mod lep_algebra;
pub mod loader;
pub mod operator;
pub mod raw_dep;
pub mod seed_facts;
pub mod topology;

pub use abi_decompile::{decompile_contract_abis, decompile_entry_abi, BaseExpr};
pub use callgraph::{
    build_intercontract_callgraph, reachable_entries, CallEdgeKind, CallGraphClosure,
    CallGraphEdge,
};
pub use error::BridgeError;
pub use eval::{
    address_from_word, eval_bytes, eval_guard, eval_term, eval_word, word_from_address,
    ConcreteCallResponse, ConcreteEnv,
};
pub use hypergraph::{
    classify_slot_family, CallSiteNode, CausalGoal, DivTermSpec, FrontierGuardNode, LepHypergraph,
    RegionMorphism, SlotFamilyId, SlotFamilyKind, SlotFamilyNode, DYNAMIC_FIELD_OFF,
    EDGE_REL_CALL, EDGE_REL_CONFLICT, EDGE_REL_GUARD, EDGE_REL_POST_WRITE, EDGE_REL_READ,
    EDGE_REL_WRITE, HYPERGRAPH_FEATURE_DIM, NODE_TYPE_CALL_SITE, NODE_TYPE_FRONTIER_GUARD,
    NODE_TYPE_MORPHISM, NODE_TYPE_SLOT_FAMILY, UNREACHABLE_HOP,
};
pub use icfg::{
    format_selector, parse_selector_key, CfgEdgeKind, ExactIcfg, FunctionIcfg, IcfgVertex,
    InternalCallEdge, LoopSummary,
};
pub use lep_algebra::{
    saturate_tier0_domains, ConcreteStateSnapshot, ConcreteStateView, DirtyEvalSummary,
    DivSignRegime, LepStateQuotient, ParamDomain, Tier0DomainSnapshot,
};
pub use loader::{
    build_exact_cfg, default_lep_cache_dir, load_exact_icfg_cached, AnalysisBundle, ContractInput,
    ContractSource, ContractUnit, LEP_CACHE_DIR_ENV,
};
pub use operator::{
    extract_contract_operators, extract_contract_operators_with_options, extract_entry_operators,
    BranchOperator, EntryOperators, ExternalCallSite, GuardConstraint, OperatorExtractOptions,
    SymbolicRead, SymbolicWrite,
};
pub use raw_dep::{extract_guard_slots, FuncSlotAccess, RawDepGraph, RawEdge, SlotRoot};
pub use seed_facts::{
    analyze_guards_with_reduced_product, extract_contract_dictionary, parse_abi_signature,
    recover_contract_abis, recover_contract_abis_filtered, AbiParam, AbiType, ContractDictionary,
    FunctionAbi, TargetSeedPlan, WordConstraint,
};
pub use topology::{
    decode_abi_address_array, decode_abi_single_address, discover_topology, parse_eip1167_target,
    ClosedTopology, DiscoveredContract, DiscoverySource, StateFetcher, TopologyConfig,
    EIP1967_BEACON_SLOT, EIP1967_IMPL_SLOT, OZ_LEGACY_IMPL_SLOT, SEL_FACET_ADDRESSES,
    SEL_IMPLEMENTATION,
};
