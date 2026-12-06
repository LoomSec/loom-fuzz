//! Three-tier `revm` Inspector suite:
//! - `FastInspector`: 2-cycle `pc_flags` hot-loop guidance + `KECCAK256` + `BranchDist`.
//! - `TaintInspector`: on-demand dynamic byte/word taint tracker for stalled guards.
//! - `DiagnosticInspector`: on-demand full witness trace recorder on target arrival/replay.

pub mod branch;
pub mod diagnostic;
pub mod fast;
pub mod frame;
pub mod taint;

pub use branch::{branch_distance, hamming256, log256_smooth, BranchMiss, CmpOp};
pub use diagnostic::DiagnosticInspector;
pub use fast::{
    FastGuidance, FastInspector, KeccakPreimage, FLAG_CALLSITE, FLAG_CMP, FLAG_FRONTIER_JUMPI,
    FLAG_JUMPDEST, FLAG_KECCAK, FLAG_SLOAD, FLAG_SSTORE, FLAG_TARGET, HINT_NONE,
    HINT_WANT_FALLTHROUGH, HINT_WANT_TAKEN,
};
pub use frame::{selector_from_bytes, FrameCtx, FrameStack};
pub use taint::{TaintInspector, TaintSet, TaintedBranch};
