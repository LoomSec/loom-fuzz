//! Interleaved Multi-Target UCB1 Bandit Scheduler (`sched/multi.rs`).
//!
//! Eliminates sequential target starvation on multi-hit contracts (Bucket 2):
//! schedules all $K$ unique targets of a contract in interleaved bounded time slices
//! (`250ms`–`500ms`) using UCB1 weighted by Lyapunov potential progress ($\Delta F_i$),
//! preserving each target's CoW snapshot corpus, dynamic pools, and learned concolic
//! stub rules across slices, and invoking `on_confirmed(target_idx, &report)`
//! immediately on the first confirmed witness.

use std::time::{Duration, Instant};

use crate::bridge_adapter::EngineInput;
use crate::sched::runner::CampaignSession;
use crate::types::{DiagnosticTrace, EngineConfig, FuzzReport, OracleDecision, TxSequence};

/// Configuration for an interleaved multi-target fuzzing campaign.
#[derive(Clone, Debug)]
pub struct MultiTargetConfig {
    /// Base per-target engine settings (fork, deployments, prestate, jobs, gas/step caps, etc.).
    pub base_config: EngineConfig,
    /// Shared wall-clock time budget across all targets in the campaign.
    pub total_time_budget: Duration,
    /// Per-slice execution quantum (typically `250ms`–`500ms`).
    pub slice_duration: Duration,
    /// Maximum executions allowed per individual target across all its slices.
    pub max_runs_per_target: u64,
    /// UCB1 exploration constant ($c$ in $\bar{r}_i + c\sqrt{\ln(N+1)/n_i}$).
    pub ucb_c: f64,
    /// Skip targets marked statically infeasible (`!input.feasible`) without spending budget.
    pub skip_infeasible: bool,
}

impl Default for MultiTargetConfig {
    fn default() -> Self {
        Self {
            base_config: EngineConfig::default(),
            total_time_budget: Duration::from_secs(30),
            slice_duration: Duration::from_millis(300),
            max_runs_per_target: 25_000,
            ucb_c: 1.2,
            skip_infeasible: true,
        }
    }
}

struct TargetSlot {
    input: Option<EngineInput>,
    session: Option<CampaignSession>,
    report: Option<FuzzReport>,
    pulls: u64,
    total_reward: f64,
    done: bool,
}

fn empty_report(total_blocks: usize) -> FuzzReport {
    FuzzReport {
        confirmed: false,
        reached: false,
        runs_completed: 0,
        runs_to_confirm: None,
        elapsed: Duration::ZERO,
        execs_per_sec: 0.0,
        best_fitness: f32::INFINITY,
        best_sequence: None,
        best_trace: None,
        snapshots_created: 0,
        solver_invocations: 0,
        solver_hits: 0,
        visited_pcs: Vec::new(),
        total_blocks,
        synthesized_deployments: Vec::new(),
    }
}

/// Runs an interleaved multi-target fuzzing campaign using UCB1 weighted by Lyapunov
/// potential progress ($\Delta F_i$).
///
/// - Every active target receives a warm-up slice before UCB1 focuses compute on targets
///   making measurable progress, preventing an impossible stall on Target #1 from starving
///   an exploitable Target #2.
/// - Immediately invokes `on_confirmed(target_idx, &report)` as soon as a target confirms
///   so callers can stream PoC witnesses to disk without waiting for the full budget.
/// - Returns one [`FuzzReport`] per input target in original index order.
pub fn run_multi_target_campaign<F, C>(
    targets: Vec<EngineInput>,
    cfg: MultiTargetConfig,
    oracle_fn: F,
    mut on_confirmed: C,
) -> Vec<FuzzReport>
where
    F: Fn(usize, &TxSequence, &DiagnosticTrace) -> OracleDecision + Send + Sync,
    C: FnMut(usize, &FuzzReport),
{
    if targets.is_empty() {
        return Vec::new();
    }

    let total_deadline = Instant::now() + cfg.total_time_budget;
    let slice_dur = cfg.slice_duration.max(Duration::from_millis(20));

    let mut slots: Vec<TargetSlot> = targets
        .into_iter()
        .map(|input| {
            let skip = cfg.skip_infeasible && !input.feasible;
            let total_blocks = input.guidance.num_blocks;
            if skip {
                TargetSlot {
                    input: None,
                    session: None,
                    report: Some(empty_report(total_blocks)),
                    pulls: 0,
                    total_reward: 0.0,
                    done: true,
                }
            } else {
                TargetSlot {
                    input: Some(input),
                    session: None,
                    report: None,
                    pulls: 0,
                    total_reward: 0.0,
                    done: false,
                }
            }
        })
        .collect();

    let mut total_pulls = 0u64;

    loop {
        let now = Instant::now();
        if now >= total_deadline {
            break;
        }

        // Select next active target: round-robin warm-up first, then UCB1 on Lyapunov progress.
        let chosen = if let Some(idx) = slots.iter().position(|s| !s.done && s.pulls == 0) {
            idx
        } else {
            let log_n = ((total_pulls as f64) + 1.0).ln().max(1e-9);
            let mut best_idx = None;
            let mut best_score = f64::NEG_INFINITY;
            for (idx, s) in slots.iter().enumerate() {
                if s.done {
                    continue;
                }
                let mean = s.total_reward / (s.pulls.max(1) as f64);
                let explore = cfg.ucb_c * (log_n / (s.pulls.max(1) as f64)).sqrt();
                let score = mean + explore;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
            match best_idx {
                Some(i) => i,
                None => break,
            }
        };

        // Lazily initialize `CampaignSession` on first slice for `chosen`.
        if slots[chosen].session.is_none() {
            if let Some(inp) = slots[chosen].input.take() {
                let mut tcfg = cfg.base_config.clone();
                tcfg.max_runs = cfg.max_runs_per_target;
                tcfg.time_budget = cfg.total_time_budget;
                tcfg.seed = cfg
                    .base_config
                    .seed
                    .wrapping_add((chosen as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
                slots[chosen].session = Some(CampaignSession::new(
                    &tcfg,
                    inp.target,
                    Some(inp.guidance),
                    &inp.raw_graph,
                    &inp.guard_slots,
                    inp.initial_seeds,
                ));
            } else {
                slots[chosen].done = true;
                continue;
            }
        }

        let slice_deadline = (Instant::now() + slice_dur).min(total_deadline);
        let stats = {
            let session = slots[chosen].session.as_mut().expect("initialized session");
            session.run_slice(slice_deadline, &|seq, diag| oracle_fn(chosen, seq, diag))
        };

        // Compute normalized Lyapunov potential progress reward ΔF_i.
        let mut reward = 0.0f64;
        if stats.confirmed {
            reward += 5.0;
        } else if stats.best_fitness_after < stats.best_fitness_before {
            if stats.best_fitness_before >= 1000.0 && stats.best_fitness_after < 1000.0 {
                // Phase transition: crossed from unreached into post-target exit guidance!
                reward += 2.0;
            } else if stats.best_fitness_before.is_finite() {
                let delta = (stats.best_fitness_before - stats.best_fitness_after) as f64;
                reward += (delta / (1.0 + stats.best_fitness_after.max(0.0) as f64)).clamp(0.05, 1.5);
            } else {
                reward += 0.75;
            }
        }
        if stats.blocks_after > stats.blocks_before {
            reward += 0.35;
        }

        slots[chosen].pulls = slots[chosen].pulls.saturating_add(1);
        slots[chosen].total_reward += reward;
        total_pulls = total_pulls.saturating_add(1);

        if stats.confirmed {
            let rep = slots[chosen]
                .session
                .take()
                .expect("active session")
                .finish();
            on_confirmed(chosen, &rep);
            slots[chosen].report = Some(rep);
            slots[chosen].done = true;
        } else if stats.exhausted {
            let rep = slots[chosen]
                .session
                .take()
                .expect("active session")
                .finish();
            slots[chosen].report = Some(rep);
            slots[chosen].done = true;
        }
    }

    // Finalize all remaining sessions / unstarted slots.
    slots
        .into_iter()
        .map(|mut s| {
            if let Some(rep) = s.report.take() {
                rep
            } else if let Some(session) = s.session.take() {
                session.finish()
            } else {
                let blocks = s.input.as_ref().map_or(1, |i| i.guidance.num_blocks);
                empty_report(blocks)
            }
        })
        .collect()
}
