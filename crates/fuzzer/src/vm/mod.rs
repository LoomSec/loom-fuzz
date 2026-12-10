//! Clean `revm 42` VM substrate: CoW `WorldDb`, offline/online `ForkDb`, staged callback &
//! router runtime bytecode synthesis, and liquidation-anchored economic valuation.

pub mod bytecode;
pub mod db;
pub mod econ;
pub mod fork;

pub use bytecode::{
    materialize_callback_contract, materialize_callback_contract_multiword,
    materialize_callback_contract_staged, materialize_router_contract,
    materialize_router_contract_for_caller, BytecodeCache, MaterializedInnerCall,
};
pub use db::{BaseState, CowOverlay, Deployment, WorldDb, WorldDbError};
pub use econ::{
    eval_terminal_econ_delta, snapshot_initial_equity, InitialEquitySnapshot, TerminalEconReport,
    TokenLiquidationQuote, CANONICAL_BLUECHIP_TOKENS, MAINNET_UNIV2_FACTORY, MAINNET_WETH,
};
pub use fork::{parse_u256_hex_word, ForkConfig, ForkDb, LocalForkCache, PinnedBlock};
