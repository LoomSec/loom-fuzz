//! `loom-fuzz-oracle` — multi-family concrete witness verifier, three-valued fail-closed
//! verdict engine, and deterministic PoC/report artifacts over `loom-fuzz-bridge`.
//!
//! # Soundness Guarantees
//! - Uses `loom_fuzz_bridge::eval` (`loom_evm::term::eval::eval`) directly — zero duplicated
//!   IR evaluators and 100% EVM parity (`CALLDATALOAD` right-padding, `msg.sender`, `msg.value`,
//!   `keccak256`, `storage`, `memory`, `returndata`, signed arithmetic).
//! - **Revert-aware**: reverted trigger steps are never confirmed.
//! - **Exact frame & exact PC**: matches `call.code_addr == trace.victim_code_addr` and
//!   `call.pc == hit.target.pc`, handling proxy `DELEGATECALL` -> impl/facet/route cleanly.
//! - **Kind-aware**: `CallKind::StaticCall` is never convicted for state-changing families.
//! - **Non-degenerate**: rejects `address(0)`, precompiles (`0x01..=0x0a`), and all-zero words.
//! - **Live search gating**: exposes [`quick_check`] / [`quick_check_with`] so the fuzzing
//!   engine verifies real witness satisfaction before stopping.

pub mod econ;
pub mod family;
pub mod poc;
pub mod report;
pub mod trace;
pub mod verdict;

pub use loom_fuzz_bridge::{GuardConstraint, Hit, TargetSite, VulnFamily};

pub use econ::{judge_econ, EconValuation, TokenLiquidation};
pub use family::{
    build_concrete_env, check_family, verify_dominating_guards, Evidence, FamilyCheck,
    JudgeContext,
};
pub use poc::{
    build_econ_poc, build_poc, witness_digest, OracleError, Poc, PocBuildOptions, PocCall,
    PocDeployment, PocEvidence, PocFork, PocHitMeta, PocStep, GOAL_KIND_ECON, GOAL_KIND_LOOM_HIT,
    POC_FORMAT,
};
pub use report::{
    build_report, compute_coverage, coverage_from_counts, Budgets, Coverage, FuzzReport, HitEntry,
    ThroughputStats, VerdictCounts, REPORT_FORMAT,
};
pub use trace::{
    addr_hex, bytes_hex, hex_addr, hex_bytes, hex_word, is_degenerate_address, is_zero_word,
    word_hex, CallEvent, CallKind, LogEvent, StepTrace, StorageWrite, TxStep, WitnessTrace,
};
pub use verdict::{judge, judge_with, quick_check, quick_check_with, HitReport, Verdict};
