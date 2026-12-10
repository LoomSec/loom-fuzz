//! Session-level v0.4 fuzzing telemetry report (`loom-fuzz-report@4`).

use serde::{Deserialize, Serialize};

/// Schema identifier for v0.4 session-level report artifacts.
pub const REPORT_FORMAT: &str = "loom-fuzz-report@4";

/// Throughput & search efficiency telemetry for a v0.4 stateful RL fuzzing session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThroughputStats {
    pub episodes_run: usize,
    pub gumbel_puct_expansions: u64,
    pub state_tree_nodes: usize,
    pub pareto_quotient_classes: usize,
    pub pareto_retained_states: usize,
    pub elapsed_ms: u64,
}

/// Top-level `fuzz_report.json` artifact for `loom-fuzz v0.4`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuzzReport {
    pub format: String,
    pub seed: u64,
    pub hypergraph_nodes: usize,
    pub hypergraph_morphisms: usize,
    pub confirmed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub econ_delta_wei: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poc_file: Option<String>,
    pub throughput: ThroughputStats,
}
