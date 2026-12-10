//! Mechanical Foundry PoC synthesizer (`loom-fuzz-pocgen`) over `loom-fuzz-poc@4`.
//!
//! Directly serializes any winning committed transaction & callback trace `(W_0 -> W_T)`
//! verified under `\varphi_{econ}` into a self-contained Foundry project (`src/Attacker.sol`,
//! `test/PoC.t.sol`, `foundry.toml`, `run.sh`, `README.md`) with zero family-specific templates
//! and zero external `forge-std` dependencies.

mod project;
mod sol;
mod synth;

pub use project::forge_test;
pub use synth::{
    generate_poc, generate_poc_with, synthesize_project, PocgenError, PocgenParams,
};
