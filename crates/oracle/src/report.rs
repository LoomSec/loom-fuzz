//! Session-level fuzz report (`fuzz_report.json`) schema & aggregation helpers.

use std::collections::BTreeSet;

use loom_fuzz_bridge::detect::VulnFamily;
use serde::{Deserialize, Serialize};

use crate::trace::bytes_hex;
use crate::verdict::HitReport;

/// Schema identifier for session-level report artifacts.
pub const REPORT_FORMAT: &str = "loom-fuzz-report@2";

/// Execution budget configuration recorded in `fuzz_report.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budgets {
    pub max_runs: u64,
    pub time_budget_secs: u64,
    pub gas_per_tx: u64,
    pub max_steps: u32,
    pub jobs: usize,
}

/// Code coverage summary over the victim bytecode.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Coverage {
    pub visited_pcs: usize,
    pub total_pcs: usize,
    pub percent: f64,
}

/// Throughput & search efficiency telemetry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThroughputStats {
    pub total_runs: u64,
    pub elapsed_ms: u64,
    pub execs_per_sec: f64,
    pub corpus_size: usize,
    pub static_pruned_hits: usize,
}

/// Per-hit verdict summary row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitEntry {
    pub contract: u32,
    pub family: VulnFamily,
    pub predicate: String,
    pub func_display: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    pub target_node: String,
    pub target_pc: u32,
    pub verdict: String,
    pub reason: String,
    pub runs_to_confirm: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poc_file: Option<String>,
}

impl HitEntry {
    pub fn from_report(report: &HitReport, runs_to_confirm: u64, poc_file: Option<String>) -> Self {
        Self {
            contract: report.hit.contract,
            family: report.hit.family.clone(),
            predicate: report.hit.predicate.clone(),
            func_display: report.hit.func_display.clone(),
            selector: report.hit.selector.map(|s| bytes_hex(&s)),
            target_node: report.hit.target.raw_node.clone(),
            target_pc: report.hit.target.pc,
            verdict: report.verdict.status_str().to_string(),
            reason: report.verdict.reason().to_string(),
            runs_to_confirm,
            poc_file,
        }
    }
}

/// Aggregated verdict counts across all hits in a session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerdictCounts {
    pub confirmed: usize,
    pub unreachable: usize,
    pub inconclusive: usize,
}

/// Top-level `fuzz_report.json` artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuzzReport {
    pub format: String,
    pub seed: u64,
    pub budgets: Budgets,
    pub counts: VerdictCounts,
    pub hits: Vec<HitEntry>,
    pub coverage: Coverage,
    pub throughput: ThroughputStats,
}

/// Constructs [`Coverage`] directly from visited/total PC counts.
pub fn coverage_from_counts(visited_pcs: usize, total_pcs: usize) -> Coverage {
    let percent = if total_pcs == 0 {
        0.0
    } else {
        ((visited_pcs as f64 / total_pcs as f64) * 100.0).min(100.0)
    };
    Coverage {
        visited_pcs,
        total_pcs,
        percent,
    }
}

/// Computes [`Coverage`] from the union of visited target-frame PCs across reports.
pub fn compute_coverage<'a>(
    reports: impl IntoIterator<Item = &'a HitReport>,
    total_pcs: usize,
) -> Coverage {
    let mut visited = BTreeSet::new();
    for r in reports {
        if let Some(trace) = &r.trace {
            for step in &trace.steps {
                visited.extend(step.hit_pcs_in_target_frame.iter().copied());
            }
        }
    }
    coverage_from_counts(visited.len(), total_pcs)
}

/// Assembles a [`FuzzReport`] from per-hit entries and telemetry.
pub fn build_report(
    seed: u64,
    budgets: Budgets,
    hits: Vec<HitEntry>,
    coverage: Coverage,
    mut throughput: ThroughputStats,
) -> FuzzReport {
    let mut counts = VerdictCounts::default();
    for h in &hits {
        match h.verdict.as_str() {
            "confirmed" => counts.confirmed += 1,
            "unreachable" => counts.unreachable += 1,
            _ => counts.inconclusive += 1,
        }
    }
    if throughput.execs_per_sec == 0.0 && throughput.elapsed_ms > 0 && throughput.total_runs > 0 {
        throughput.execs_per_sec =
            (throughput.total_runs as f64) / (throughput.elapsed_ms as f64 / 1000.0);
    }
    FuzzReport {
        format: REPORT_FORMAT.to_string(),
        seed,
        budgets,
        counts,
        hits,
        coverage,
        throughput,
    }
}
