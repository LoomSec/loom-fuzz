//! `loom-fuzz-cegis`: Core 1 of `loom-fuzz v0.3` Neural CEGIS over Zero-Memory `.lep`.
//!
//! Pure, zero-heuristic mathematical kernel:
//! - [`calculus`]: Formal $\lambda_{\text{EVM}}$ skeleton AST, EBNF parser/renderer, and ABI validator.
//! - [`concolic`]: Exact byte-level concolic symbolic execution directly inside `revm 42`,
//!   guided by `.lep`'s bidirectional `ExactIcfg` with `QF_ABV` path-negation (`z3`/`yices-smt2`).
//! - [`smt`]: Incremental SMT-LIB2 solver engine (`z3`/`yices-smt2`) with `:produce-unsat-cores`.
//! - [`vm`]: Clean `revm 42` verifier, cached `ForkDb` (`StateFetcher`), SMT callback bytecode
//!   materializer, and liquidation-anchored terminal economic delta $\Delta V_{\text{net}}$.
//! - [`cegis_loop`]: GPU-native `POST /propose` CEGIS loop & batch `eval-cegis` verifier for GRPO RLVR.

pub mod calculus;
pub mod cegis_loop;
pub mod concolic;
pub mod smt;
pub mod types;
pub mod vm;

pub use calculus::{
    format_selector_hex, parse_lambda_evm, parse_selector_hex, render_lambda_evm,
    validate_skeleton, Expr, GoalSpec, LetSource, Role, SkeletonProgram, Step,
};
pub use cegis_loop::{
    eval_skeleton, eval_skeleton_batch, run_cegis, CegisConfig, CegisRunReport, EvalVerdict,
    GpuProposerClient, ProposeRequest, ProposeResponse, SkeletonEvalResult, DEFAULT_ATTACKER_ADDR,
    DEFAULT_CALLBACK_ADDR,
};
pub use concolic::{
    eval_evm_binop, keccak_mapping_slot, map_pc_to_canonical_guard, seed_icfg_cache,
    solve_path_query, solve_skeleton_concolic, CallbackInvocation, ConcolicInspector,
    ConcolicModel, ConcolicSession, ExtraConstraint, GroundingContext, IcfgDistances, MappingQuery,
    PathBranch, PathSolveOutcome, RootStepSymSpec, SymArena, SymBinOp, SymCallObs, SymExpr, SymId,
    SymSstoreObs, SymTernOp, SymUnOp, MAX_CONCOLIC_FLIPS,
};
pub use smt::{
    ExternalCallBinding, RawSmtResult, SmtBackend, SmtFormulaBuilder, SmtModel, SmtOutcome,
    SmtSolver, SymStepEnv, UnsatCore, UnsatGuard, WorldStateOracle, DEFAULT_SMT_TIMEOUT,
};
pub use types::{
    CallEvent, CallKind, ContractUnrollView, Deployment, DiagnosticTrace, LogEvent, OutcomeKind,
    StorageReadEvent, StorageWriteEvent, TxSequence, TxStep, FALLBACK_SELECTOR,
};
pub use vm::{
    abi_layout_for_fn, abi_layout_for_fn_with_dyn_len, encode_abi_words,
    encode_abi_words_with_dyn_len, eval_terminal_econ_delta, exec_concrete_sequence,
    materialize_callback_contract, materialize_callback_contract_multiword, materialize_skeleton,
    materialize_skeleton_with_dyn_len, snapshot_initial_equity, AbiCalldataLayout, BaseState,
    BytecodeCache, CegisDb, DiagnosticInspector, ForkConfig, ForkDb, InitialEquitySnapshot,
    MaterializedInnerCall, MaterializedWitness, PinnedBlock, TerminalEconReport,
    TokenLiquidationQuote,
};
