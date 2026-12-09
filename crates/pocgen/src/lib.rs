//! Foundry PoC synthesizer (`loom-fuzz-pocgen`) over `loom-fuzz-oracle` (`loom-fuzz-poc@3`)
//! and `loom-fuzz-bridge`.
//!
//! Supports both economic conservation goals (`goal_kind == "econ"`) and all 23 `loom-evm`
//! vulnerability families (`goal_kind == "loom_hit"`):
//! - **L2 Single-Tx (`synth`)**: ERC-20 `transfer`/`transferFrom` or dynamic-tail `MockERC20`
//!   impact tests (`test/PoC.t.sol`), generalized single-tx witness verification, and local
//!   economic profit verification (`vm.warp`/`vm.roll` + `vm.etch` for SMT-materialized callbacks).
//! - **L3 Multi-Step (`l3`)**: DeFiHackLabs-style `src/Attacker.sol` sequence driver +
//!   `test/PoC.t.sol` with per-step `vm.warp`/`vm.roll`, `vm.etch` callback deployments, and
//!   economic/state-mutation verification.
//! - **Fork ProfitTest (`profit`)**: Fork-direct `test/Profit.t.sol` probing ERC-20, ERC-721,
//!   and coalition native ETH balance deltas across trace assets and liquidated tokens.
//! - **Foundry Runner (`project`)**: `forge_test` with automatic loopback `NO_PROXY` isolation
//!   and authenticated `anvil --fork-header` proxy support.

mod l3;
mod profit;
mod project;
mod sol;
mod synth;

pub use project::forge_test;
pub use synth::{
    default_attacker, default_balance, generate_exploit, generate_exploit_with, select_action,
    synthesize_project, ExploitParams, HarmfulAction, PocgenError, ROUTER_ADDRESS,
};
