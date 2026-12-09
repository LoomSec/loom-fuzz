//! Clean concrete `revm 42` execution, `ForkDb`, SMT materialization, and terminal econ valuation.

pub mod bytecode;
pub mod db;
pub mod diagnostic;
pub mod econ;
pub mod fork;
pub mod materialize;

pub use bytecode::{
    materialize_callback_contract, materialize_callback_contract_multiword,
    materialize_callback_contract_staged, BytecodeCache, MaterializedInnerCall,
};
pub use db::{BaseState, CegisDb, CegisDbError};
pub use diagnostic::DiagnosticInspector;
pub use econ::{
    eval_terminal_econ_delta, snapshot_initial_equity, InitialEquitySnapshot, TerminalEconReport,
    TokenLiquidationQuote, MAINNET_UNIV2_FACTORY, MAINNET_WETH,
};
pub use fork::{ForkConfig, ForkDb, LocalForkCache, PinnedBlock};
pub use materialize::{
    abi_layout_for_fn, abi_layout_for_fn_with_dyn_len, encode_abi_words,
    encode_abi_words_with_dyn_len, exec_concrete_sequence, materialize_skeleton,
    materialize_skeleton_with_dyn_len, AbiCalldataLayout, MaterializedWitness,
};
