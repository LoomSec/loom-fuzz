//! Foundry PoC synthesizer (`loom-fuzz-pocgen`) over `loom-fuzz-oracle` (`loom-fuzz-poc@2`)
//! and `loom-fuzz-bridge`.
//!
//! Supports all 23 `loom-evm` vulnerability families across three verification modes:
//! - **L2 Single-Tx (`synth`)**: ERC-20 `transfer`/`transferFrom` or dynamic-tail `MockERC20`
//!   impact tests (`test/PoC.t.sol`), plus generalized single-tx witness verification for every
//!   vulnerability family (`AccessControl`, `ArbitraryDelegatecall`, `Reentrancy`, `OwnFundsPayment`,
//!   `DoubleStateUpdate`, `LockExpiry`, `SignatureValidation`, etc.).
//! - **L3 Multi-Step (`l3`)**: DeFiHackLabs-style `src/Attacker.sol` sequence driver +
//!   `test/PoC.t.sol` verifying multi-transaction witnesses.
//! - **Fork ProfitTest (`profit`)**: Fork-direct `test/Profit.t.sol` probing ERC-20, ERC-721,
//!   and native ETH balance deltas across trace assets.
//! - **Foundry Runner (`project`)**: `forge_test` with automatic loopback `NO_PROXY` isolation.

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
