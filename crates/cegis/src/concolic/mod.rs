//! Exact Byte-Level Concolic Symbolic Execution directly inside `revm 42`.
//!
//! Guided by `.lep`'s exact bidirectional ICFG (`ExactIcfg`), replacing static
//! `.lep -> SMT` unrolling with 100% `revm`-faithful generational branch negation:
//! - [`sym`]: Compact hash-consed symbolic EVM value arena (`SymArena`, `SymId`) with O(1) constant folding.
//! - [`inspector`]: 1-to-1 shadow symbolic `revm 42` inspector (`ConcolicInspector`) with true
//!   interprocedural `CALL`/`STATICCALL`/`DELEGATECALL` symbol propagation, cross-contract symbolic
//!   storage, symbolic mapping preimages, and controlled callback return symbols.
//! - [`solver`]: Exact `QF_ABV` path-negation solver over `(Array (_ BitVec 256) (_ BitVec 8))`
//!   with grounded on-chain mapping `ite` chains and canonical `loom-graph@1` `UnsatCore` mapping.
//! - [`search`]: `.lep`-ICFG-guided generational concolic search (`solve_skeleton_concolic`).

pub mod econ_opt;
pub mod inspector;
pub mod search;
pub mod solver;
pub mod sym;

pub use inspector::{
    CallbackInvocation, ConcolicInspector, ConcolicSession, InnerCallSymSpec, MappingQuery,
    PathBranch, RootStepSymSpec, SymCallObs, SymSstoreObs,
};
pub use search::{seed_icfg_cache, solve_skeleton_concolic, IcfgDistances, MAX_CONCOLIC_FLIPS};
pub use solver::{
    keccak_mapping_slot, map_pc_to_canonical_guard, solve_path_query, ConcolicModel,
    ExtraConstraint, GroundingContext, PathSolveOutcome,
};
pub use sym::{eval_evm_binop, SymArena, SymBinOp, SymExpr, SymId, SymTernOp, SymUnOp};
