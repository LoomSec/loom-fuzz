//! Three-stage constraint solver suite:
//! - Stage A (`algebraic`): concolic algebraic / Hensel mod-$2^{256}$ / bitmask / `ReducedProduct` solver.
//! - Stage B (`gradient`): Angora-style coordinate descent / discrete secant + `KECCAK256` key injection.
//! - Stage C (`smt`): incremental `QF_BV` exact SMT solver (`yices-smt2` / `z3`) for coupled constraints.

pub mod algebraic;
pub mod gradient;
pub mod mapping;
pub mod smt;

pub use algebraic::{
    check_bounds_feasible, eval_concolic, inv_mod_2_256, solve_guard_term, solve_mul_mod_2_256,
    Assignment, ConcolicEnv,
};
pub use gradient::{solve_gradient, BranchEval};
pub use mapping::{invert_mapping_domain, solidity_mapping_slot};
pub use smt::{
    parse_get_value_response, solve_terms_smt, SmtBackend, SmtConstraint, SmtSolver,
    DEFAULT_SMT_TIMEOUT,
};
