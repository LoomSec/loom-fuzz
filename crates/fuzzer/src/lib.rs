//! `loom-fuzz-fuzzer`: Indigenous Single-Process `.lep` Stateful RL Fuzzing Core (`v0.4`).
//!
//! Strictly implements `docs/design.md` §§3–7:
//! - [`vm`]: Clean CoW `WorldDb`, offline/online `ForkDb`, staged callback & atomic router
//!   bytecode synthesis, and liquidation-anchored terminal economic valuation;
//! - [`recorder`]: Lightweight boundary-only `CallBoundaryRecorder` (`call`, `call_end`, `sload`,
//!   zero per-opcode `step` hooks, zero shadow symbolic stack);
//! - [`action`]: Typed in-memory morphism `Action` space (`Step`, `Splice`, `CommitTx`) &
//!   `DstClosure`-unified `RegisterPool` (zero text IR / zero EBNF);
//! - [`state_tree`]: 3-Level CoW `revm 42` State Tree (`CommittedWorld`, `IntraTxCheckpoint`
//!   preserving EIP-1153 `TSTORE`, `CallbackSplice`) & 2-Slot `ParetoCorpusArchive`;
//! - [`cascade`]: 2-Tier Symbolic-Concrete Execution Cascade (`<20 µs` Tier-0 algebraic fast path +
//!   Tier-1 Concrete-Spine Lazy `\theta_{call}` `QF_BV` & Unsharded Input-Taint Split Law);
//! - [`bilevel_opt`]: Bilevel Joint Prefix Continuous Optimization Reflex (~64 raw `revm` evals);
//! - [`engine`]: Unified Single-Process Closed-Loop Fuzzer (`fuzz_bundle`) & Online Depth-`>= 2`
//!   Causal-Cone HER Trainer (`train_step_on_bundle`, `warmstart_pillar1_on_bundle`).

pub mod action;
pub mod bilevel_opt;
pub mod cascade;
pub mod engine;
pub mod recorder;
pub mod state_tree;
pub mod vm;

pub use action::{
    active_env_support, address_to_word, constrain_to_domain, encode_morphism_calldata,
    enumerate_actions, Action, RegisterEntry, RegisterKind, RegisterPool, REGISTER_ID_BASE,
};
pub use bilevel_opt::{
    optimize_prefix_continuous, prefix_touches_value_or_balance, BilevelOptConfig,
    BilevelOptResult, PrefixHoleKind,
};
pub use cascade::{
    classify_unsharded_call_grounding, CascadeExecutor, CascadeOutcome, CascadeStats, CascadeTier,
    UnshardedReturnEncoding,
};
pub use engine::{
    collect_rl_rollout_grads, collect_warmstart_grads, compute_depth1_unsat_cones, fuzz_bundle,
    parse_pillar1_witness_json, train_step_on_bundle, warmstart_pillar1_on_bundle,
    FuzzBundleResult, FuzzerConfig, Pillar1WarmstartReport, Pillar1WitnessStep, TrainStepReport,
    WinningPath,
};
pub use recorder::{
    CallBoundaryRecorder, CallSpineEdge, DirtyStorageTouch, MidCallCheckpoint, SpineCallKind,
};
pub use state_tree::{
    ArchiveInsertOutcome, CallbackSplice, CommittedTxRecord, CommittedWorld, IntraTxCheckpoint,
    ParetoCorpusArchive, ParetoSlotPair, PhiPostContinuation, QuotientKey, RouterStepRecord,
    StateLevel, StateNode, StateNodeId, StateNodeView, StateTree, StateTreeConfig, StateTreeError,
    WorldId,
};
pub use vm::{
    eval_terminal_econ_delta, materialize_callback_contract,
    materialize_callback_contract_multiword, materialize_callback_contract_staged,
    materialize_router_contract, snapshot_initial_equity, BaseState, BytecodeCache, CowOverlay,
    Deployment, ForkConfig, ForkDb, InitialEquitySnapshot, LocalForkCache, MaterializedInnerCall,
    PinnedBlock, TerminalEconReport, TokenLiquidationQuote, WorldDb, WorldDbError,
    CANONICAL_BLUECHIP_TOKENS, MAINNET_UNIV2_FACTORY, MAINNET_WETH,
};
