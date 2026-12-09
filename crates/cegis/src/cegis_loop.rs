//! The ONE GPU-Native Neural CEGIS Loop & Batch Verifier (`eval-cegis`).
//!
//! Strictly GPU-native (NO CPU fallback proposer):
//! 1. `GpuProposerClient` calls `POST <model_url>/propose` matching `docs/neural-cegis.md` §7.4.
//! 2. `eval_skeleton` / `eval_skeleton_batch` execute Core 1 via **Exact Byte-Level Concolic
//!    Symbolic Execution directly inside `revm 42`** (`.lep`-ICFG-guided generational branch
//!    negation + `QF_ABV` Z3/Yices), returning binary reward `1.0` iff `SatConfirmed` else `0.0`
//!    + exact canonical `UnsatCore`.
//! 3. `run_cegis` loops up to `max_rounds`, feeding exact `UnsatCore`s back to the GPU policy
//!    until a concrete `revm`-verified witness is confirmed.

use alloy_primitives::Address;
use loom_fuzz_bridge::graph_export::ExportedGraph;
use loom_fuzz_bridge::FunctionAbi;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::calculus::{GoalSpec, SkeletonProgram};
use crate::concolic::solve_skeleton_concolic;
use crate::smt::{SmtModel, SmtSolver, UnsatCore, DEFAULT_SMT_TIMEOUT};
use crate::types::{ContractUnrollView, DiagnosticTrace};
use crate::vm::db::BaseState;
use crate::vm::econ::TerminalEconReport;
use crate::vm::materialize::MaterializedWitness;

/// Default attacker EOA address.
pub const DEFAULT_ATTACKER_ADDR: Address = Address::new([0x33u8; 20]);
/// Default deterministic address for SMT-materialized callback/splice contracts.
pub const DEFAULT_CALLBACK_ADDR: Address = Address::new([
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xca, 0x11,
]);

/// Configuration for Core 1 verification & the GPU Neural CEGIS loop.
#[derive(Clone, Debug)]
pub struct CegisConfig {
    /// Required GPU model server URL (`http://127.0.0.1:8765`, exposing `POST /propose`).
    pub model_url: String,
    /// Number of $\lambda_{\text{EVM}}$ skeletons requested per CEGIS round ($G \in [1, 16]$).
    pub batch_g: usize,
    /// Maximum CEGIS refinement rounds before declaring inconclusive.
    pub max_rounds: usize,
    /// GPU sampling temperature.
    pub temperature: f32,
    /// Strict per-skeleton `QF_ABV` SMT budget.
    pub smt_timeout: Duration,
    /// Concrete `revm` per-tx gas limit.
    pub gas_per_tx: u64,
    /// Concrete `revm` per-tx step cap.
    pub step_cap: u64,
    /// Attacker EOA address.
    pub attacker: Address,
    /// Address where SMT-materialized callback/splice contract bytecode is deployed.
    pub callback_addr: Address,
    /// Initial block timestamp (pinned from fork or explicitly set).
    pub block_timestamp: u64,
    /// Initial block number (pinned from fork or explicitly set).
    pub block_number: u64,
    /// Gas price in wei used to debit transaction gas cost in $\Delta V_{\text{net}}$.
    pub gas_price_wei: u128,
}

impl Default for CegisConfig {
    fn default() -> Self {
        Self {
            model_url: "http://127.0.0.1:8765".to_string(),
            batch_g: 8,
            max_rounds: 6,
            temperature: 0.7,
            smt_timeout: DEFAULT_SMT_TIMEOUT,
            gas_per_tx: 10_000_000,
            step_cap: 1_000_000,
            attacker: DEFAULT_ATTACKER_ADDR,
            callback_addr: DEFAULT_CALLBACK_ADDR,
            block_timestamp: 1_700_000_000,
            block_number: 18_000_000,
            gas_price_wei: 20_000_000_000, // 20 gwei
        }
    }
}

/// Request payload sent to GPU `POST <model_url>/propose` (matches `docs/neural-cegis.md` §7.4).
#[derive(Clone, Debug, Serialize)]
pub struct ProposeRequest<'a> {
    pub graph: &'a ExportedGraph,
    pub goal: &'a GoalSpec,
    pub unsat_history: &'a [UnsatCore],
    pub batch_g: usize,
    pub temperature: f32,
}

/// Response payload returned by GPU `POST <model_url>/propose`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProposeResponse {
    pub skeletons: Vec<SkeletonProgram>,
    #[serde(default)]
    pub logprobs: Vec<f64>,
    #[serde(default)]
    pub latency_ms: f64,
}

/// HTTP client talking strictly to the GPU Neural Skeleton Policy (`python/loom_synth/server.py`).
pub struct GpuProposerClient {
    endpoint: String,
    http: reqwest::blocking::Client,
}

impl GpuProposerClient {
    pub fn new(model_url: &str) -> Result<Self, String> {
        let base = model_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return Err("v0.3 Neural CEGIS requires --model-url pointing to a GPU loom-synth server (no CPU fallback)".to_string());
        }
        let endpoint = if base.ends_with("/propose") {
            base.to_string()
        } else {
            format!("{base}/propose")
        };
        let parsed: reqwest::Url = endpoint
            .parse()
            .map_err(|e| format!("invalid GPU proposer URL `{endpoint}`: {e}"))?;
        let mut builder = reqwest::blocking::Client::builder().timeout(Duration::from_secs(60));
        if matches!(
            parsed.host_str(),
            Some("localhost") | Some("127.0.0.1") | Some("::1") | Some("[::1]")
        ) {
            builder = builder.no_proxy();
        }
        let http = builder
            .build()
            .map_err(|e| format!("failed to build GPU HTTP client: {e}"))?;
        Ok(Self { endpoint, http })
    }

    pub fn propose(
        &self,
        graph: &ExportedGraph,
        goal: &GoalSpec,
        unsat_history: &[UnsatCore],
        batch_g: usize,
        temperature: f32,
    ) -> Result<ProposeResponse, String> {
        let req = ProposeRequest {
            graph,
            goal,
            unsat_history,
            batch_g,
            temperature,
        };
        let resp = self
            .http
            .post(&self.endpoint)
            .json(&req)
            .send()
            .map_err(|e| format!("GPU /propose request to `{}` failed: {e}", self.endpoint))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().unwrap_or_default();
            return Err(format!("GPU /propose returned HTTP {status}: {body}"));
        }
        resp.json::<ProposeResponse>()
            .map_err(|e| format!("failed to parse GPU /propose JSON response: {e}"))
    }
}

/// Exact verdict returned by Core 1 `eval_skeleton` (matches `docs/neural-cegis.md` §7.4).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalVerdict {
    SatConfirmed,
    SatSpurious,
    Unsat,
    Invalid,
}

/// Complete output of evaluating one $\lambda_{\text{EVM}}$ skeleton through Concolic `revm + QF_ABV`.
#[derive(Clone, Debug)]
pub struct SkeletonEvalResult {
    pub id: String,
    pub verdict: EvalVerdict,
    /// Pure binary verifiable RLVR reward: `1.0` iff `SatConfirmed`, strictly `0.0` otherwise.
    pub reward: f64,
    pub unsat_core: Option<UnsatCore>,
    pub model: Option<SmtModel>,
    pub witness: Option<MaterializedWitness>,
    pub trace: Option<DiagnosticTrace>,
    pub econ: Option<TerminalEconReport>,
    pub smt_ms: f64,
    pub revm_ms: f64,
    pub detail: String,
}

/// Outcome of a full GPU Neural CEGIS synthesis run.
#[derive(Clone, Debug)]
pub struct CegisRunReport {
    pub confirmed: bool,
    pub rounds_executed: usize,
    pub skeletons_evaluated: usize,
    pub winning_skeleton: Option<SkeletonProgram>,
    pub winning_eval: Option<SkeletonEvalResult>,
    pub unsat_history: Vec<UnsatCore>,
    pub elapsed: Duration,
}

/// Evaluates one $\lambda_{\text{EVM}}$ skeleton through Core 1's `.lep`-ICFG-guided
/// exact byte-level concolic symbolic execution engine directly inside `revm 42`.
#[allow(clippy::too_many_arguments)]
pub fn eval_skeleton<O>(
    id: &str,
    prog: &SkeletonProgram,
    contracts: &[ContractUnrollView<'_>],
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    base: Arc<BaseState>,
    tracked_tokens: &[Address],
    cfg: &CegisConfig,
    solver: &mut SmtSolver,
    oracle_fn: &O,
) -> SkeletonEvalResult
where
    O: Fn(&MaterializedWitness, &DiagnosticTrace, Option<&TerminalEconReport>) -> bool,
{
    solve_skeleton_concolic(
        id,
        prog,
        contracts,
        abis,
        base,
        tracked_tokens,
        cfg,
        solver,
        oracle_fn,
    )
}

/// Batch exact verifier used by BOTH `run_cegis` and `loom-fuzz eval-cegis` (GRPO RLVR).
#[allow(clippy::too_many_arguments)]
pub fn eval_skeleton_batch<O>(
    batch: &[(String, SkeletonProgram)],
    contracts: &[ContractUnrollView<'_>],
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    base: Arc<BaseState>,
    tracked_tokens: &[Address],
    cfg: &CegisConfig,
    oracle_fn: &O,
) -> Result<Vec<SkeletonEvalResult>, String>
where
    O: Fn(&MaterializedWitness, &DiagnosticTrace, Option<&TerminalEconReport>) -> bool,
{
    let mut solver = SmtSolver::new(cfg.smt_timeout)
        .ok_or_else(|| "no SMT solver binary (`z3` or `yices-smt2`) found on PATH".to_string())?;
    let mut results = Vec::with_capacity(batch.len());
    for (id, prog) in batch {
        results.push(eval_skeleton(
            id,
            prog,
            contracts,
            abis,
            base.clone(),
            tracked_tokens,
            cfg,
            &mut solver,
            oracle_fn,
        ));
    }
    Ok(results)
}

/// Runs the unified GPU-Native Neural CEGIS synthesis loop:
/// `GPU /propose -> Core 1 (Concolic revm + QF_ABV SMT) -> Canonical UnsatCore feedback`.
#[allow(clippy::too_many_arguments)]
pub fn run_cegis<O>(
    graph: &ExportedGraph,
    goal: &GoalSpec,
    contracts: &[ContractUnrollView<'_>],
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    base: Arc<BaseState>,
    tracked_tokens: &[Address],
    cfg: &CegisConfig,
    oracle_fn: O,
) -> Result<CegisRunReport, String>
where
    O: Fn(&MaterializedWitness, &DiagnosticTrace, Option<&TerminalEconReport>) -> bool,
{
    let started = Instant::now();
    let proposer = GpuProposerClient::new(&cfg.model_url)?;
    let mut solver = SmtSolver::new(cfg.smt_timeout)
        .ok_or_else(|| "no SMT solver binary (`z3` or `yices-smt2`) found on PATH".to_string())?;

    let mut unsat_history: Vec<UnsatCore> = Vec::new();
    let mut total_evals = 0usize;

    for round in 0..cfg.max_rounds.max(1) {
        let resp = proposer.propose(
            graph,
            goal,
            &unsat_history,
            cfg.batch_g.max(1),
            cfg.temperature,
        )?;
        for (gi, mut skel) in resp.skeletons.into_iter().enumerate() {
            skel.goal = goal.clone();
            let sid = format!("r{round}_g{gi}");
            total_evals += 1;
            let eval = eval_skeleton(
                &sid,
                &skel,
                contracts,
                abis,
                base.clone(),
                tracked_tokens,
                cfg,
                &mut solver,
                &oracle_fn,
            );
            if eval.verdict == EvalVerdict::SatConfirmed {
                return Ok(CegisRunReport {
                    confirmed: true,
                    rounds_executed: round + 1,
                    skeletons_evaluated: total_evals,
                    winning_skeleton: Some(skel),
                    winning_eval: Some(eval),
                    unsat_history,
                    elapsed: started.elapsed(),
                });
            }
            if let Some(core) = eval.unsat_core {
                if !core.guards.is_empty() {
                    unsat_history.push(core);
                }
            }
        }
    }

    Ok(CegisRunReport {
        confirmed: false,
        rounds_executed: cfg.max_rounds.max(1),
        skeletons_evaluated: total_evals,
        winning_skeleton: None,
        winning_eval: None,
        unsat_history,
        elapsed: started.elapsed(),
    })
}
