//! `loom-fuzz-oracle` — fail-closed universal economic conservation oracle (`\varphi_{econ}`)
//! and deterministic `loom-fuzz-poc@4` artifact schema.
//!
//! # Sole Conviction Criterion
//! Non-reverting concrete `revm` execution from `W_0` to committed `W_T` achieving
//! liquidation-anchored coalition net value gain:
//!
//!   `\Delta\mathcal{V}_{net}(W_0 \to W_T) - C_{gas} > min_profit_wei`
//!
//! (`0%` `sat_spurious` by construction, immune to fake-token inflation and unclosed flash loans).

pub mod econ;
pub mod poc;
pub mod report;
pub mod trace;
pub mod verdict;

pub use econ::{judge_econ, EconValuation, TokenLiquidation};
pub use poc::{
    build_econ_poc, witness_digest, OracleError, Poc, PocBuildOptions, PocCall, PocDeployment,
    PocEvidence, PocFork, PocStep, POC_FORMAT,
};
pub use report::{FuzzReport, ThroughputStats, REPORT_FORMAT};
pub use trace::{
    addr_hex, bytes_hex, hex_addr, hex_bytes, hex_word, is_degenerate_address, is_zero_word,
    word_hex, CallEvent, CallKind, LogEvent, StepTrace, StorageWrite, TxStep, WitnessTrace,
};
pub use verdict::{Evidence, Verdict};
