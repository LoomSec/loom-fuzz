//! `loom-fuzz-engine`: High-performance, program-analysis-guided EVM fuzzing engine.
//!
//! Powered by `loom-evm` static analysis and `revm` 42:
//! - [`vm`]: pre-analyzed `BytecodeCache`, zero-alloc revertable `WorkerDb`,
//!   CoW `StateSnapshot`s, and 2-level + disk-cached `ForkDb` with batch pre-warming.
//! - [`inspect`]: 2-cycle `pc_flags` `FastInspector` with `[FrameCtx; 64]` disambiguation,
//!   continuous 256-bit `BranchDist`, `KECCAK256` preimage recording, on-demand
//!   `TaintInspector`, and `DiagnosticInspector`.
//! - [`guide`]: context-sensitive ICFG harmonic distance (`loom_evm::cfg::Program`) &
//!   storage-slot Read-After-Write (`RawDepGraph`) backward slicer.
//! - [`solve`]: Stage A pure-Rust concolic algebraic / Hensel mod-$2^{256}$ / `ReducedProduct`
//!   inverter + Stage B Angora-style coordinate descent / discrete secant solver.
//! - [`mutate`]: exact Solidity ABI-typed encoder/mutator, `msg.value` mutator,
//!   taint-scoped mutations, and dynamic ring-buffer pools.
//! - [`sched`]: CoW snapshot corpus, UCB1/RAW/AFLFast bandit power schedule,
//!   and lock-free multi-core worker pool with live oracle verification.

pub mod bridge_adapter;
pub mod guide;
pub mod inspect;
pub mod mutate;
pub mod rng;
pub mod sched;
pub mod solve;
pub mod types;
pub mod vm;

pub use bridge_adapter::{from_bridge_hit, from_loom_evm, EngineInput};
pub use guide::{build_fast_guidance_from_bytecode, build_fast_guidance_from_cfg, RawDepGraph, RawSlice};
pub use inspect::{branch_distance, CmpOp, DiagnosticInspector, FastGuidance, FastInspector, TaintInspector};
pub use mutate::{encode_call, parse_signature, AbiValue, DynamicPools};
pub use sched::{
    exec_diagnostic_sequence, run_campaign, run_multi_target_campaign, CampaignSession,
    MultiTargetConfig, SliceStats, UcbBandit,
};
pub use solve::{solve_terms_smt, SmtBackend, SmtConstraint, SmtSolver, DEFAULT_SMT_TIMEOUT};
pub use types::{
    AbiSchema, AbiType, CallEvent, CallKind, Deployment, DiagnosticTrace, EngineConfig, FuzzReport,
    GuardTermHint, LogEvent, OracleDecision, OutcomeKind, ReturnValueConstraint, SlotRoot,
    StorageReadEvent, StorageWriteEvent, TargetSpec, TxSequence, TxStep, FALLBACK_SELECTOR,
};
pub use vm::{
    callback_driver_runtime, concolic_stub_runtime, forwarder_runtime, is_passive_stub_bytecode,
    responder_runtime, responder_runtime_sender, BaseState, BytecodeCache, ForkConfig, ForkDb,
    MinedContext, SnapshotId, StateDiff, StateSnapshot, StubFallbackMode, WorkerDb,
};
