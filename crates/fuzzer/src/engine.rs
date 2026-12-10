//! Unified Single-Process Closed-Loop Stateful RL Fuzzing & Online HER Training Engine.
//!
//! Strictly implements `docs/design.md` §§6–7:
//! - Wires `LepHypergraph` + 3-level CoW `StateTree` + 2-tier `CascadeExecutor` +
//!   `BilevelOpt` + `loom-fuzz-rl` (`GumbelPuct` + `RelMpnn` + `HerReplayBuffer` + `AdamWOptimizer`);
//! - Enforces universal liquidation-anchored economic conservation conviction `\varphi_{econ}`:
//!   `\Delta \mathcal{V}_{net}(W_0 \to W_T) - C_{gas} > 0` cross-checked fail-closed via
//!   `loom_fuzz_oracle::judge_econ` (`0%` `sat_spurious`);
//! - Provides mechanical winning-path trace extraction `(W_0 \to W_T)` (`WinningPath`);
//! - Supports both `fuzz_bundle(...)` (Day-0 zero-weight prior or trained `.loom_mpnn`)
//!   and `train_step_on_bundle(...)` + `warmstart_pillar1_on_bundle(...)`.

use alloy_primitives::{Address, U256};
use loom_fuzz_bridge::{
    saturate_tier0_domains, AnalysisBundle, CausalGoal, LepHypergraph,
};
use loom_fuzz_oracle::{
    judge_econ, CallEvent, CallKind, EconValuation, StepTrace, TxStep, Verdict, WitnessTrace,
};
use loom_fuzz_rl::{
    compute_log_prior, hop_distances_to_neg_prior, ActionTarget, AdamWOptimizer, DeterministicRng,
    EpisodeStep, EpisodeTrajectory, GoalSpec, GumbelPuct, GumbelPuctConfig, HerReplayBuffer,
    IngestStats, RelMpnn, StaticEmbedding, DEFAULT_UNREACHABLE_PENALTY,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::action::{enumerate_actions, Action};
use crate::bilevel_opt::{
    optimize_prefix_continuous, prefix_touches_value_or_balance, BilevelOptConfig,
};
use crate::cascade::{CascadeExecutor, CascadeOutcome, CascadeStats};
use crate::state_tree::{
    CommittedTxRecord, StateLevel, StateNodeId, StateTree, StateTreeConfig, WorldId,
};
use crate::vm::{
    eval_terminal_econ_delta, snapshot_initial_equity, BaseState, InitialEquitySnapshot,
    TerminalEconReport, CANONICAL_BLUECHIP_TOKENS,
};

/// Configuration for [`fuzz_bundle`] and [`train_step_on_bundle`].
#[derive(Clone, Debug)]
pub struct FuzzerConfig {
    pub max_episodes: usize,
    pub max_horizon: usize,
    pub gumbel_puct: GumbelPuctConfig,
    pub bilevel_opt: BilevelOptConfig,
    pub state_tree: StateTreeConfig,
    pub min_profit_wei: U256,
    pub tracked_tokens: Vec<Address>,
    pub max_splices_per_site: usize,
    pub enable_tier1: bool,
    pub rng_seed: u64,
}

impl Default for FuzzerConfig {
    fn default() -> Self {
        Self {
            max_episodes: 16,
            max_horizon: 6,
            gumbel_puct: GumbelPuctConfig {
                sim_budget: 16,
                max_considered_actions: 16,
                c_visit: 50.0,
                c_scale: 1.0,
                gumbel_scale: 1.0,
            },
            bilevel_opt: BilevelOptConfig::default(),
            state_tree: StateTreeConfig::default(),
            min_profit_wei: U256::ZERO,
            tracked_tokens: CANONICAL_BLUECHIP_TOKENS.to_vec(),
            max_splices_per_site: 3,
            enable_tier1: true,
            rng_seed: 0x5EED_0400,
        }
    }
}

/// Mechanically extracted, concretely verified winning state-tree path `(W_0 -> W_T)`
/// satisfying `\varphi_{econ}`.
#[derive(Clone, Debug)]
pub struct WinningPath {
    pub terminal_node: StateNodeId,
    pub terminal_world: WorldId,
    pub actions: Vec<Action>,
    pub committed_txs: Vec<CommittedTxRecord>,
    pub econ_report: TerminalEconReport,
    pub oracle_valuation: EconValuation,
    pub witness_trace: WitnessTrace,
}

/// Complete execution & telemetry summary returned by [`fuzz_bundle`].
#[derive(Clone, Debug)]
pub struct FuzzBundleResult {
    pub winning_path: Option<WinningPath>,
    pub hypergraph_nodes: usize,
    pub hypergraph_morphisms: usize,
    pub hypergraph_build_us: u64,
    pub static_encode_us: u64,
    pub avg_mpnn_forward_us: f64,
    pub episodes_run: usize,
    pub gumbel_puct_expansions: u64,
    pub state_tree_nodes: usize,
    pub pareto_quotient_classes: usize,
    pub pareto_retained_states: usize,
    pub pareto_dominated_dropped: usize,
    pub cascade_stats: CascadeStats,
}

/// Telemetry returned by [`train_step_on_bundle`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrainStepReport {
    pub episodes_collected: usize,
    pub econ_wins: usize,
    pub ingest_stats: IngestStats,
    pub samples_trained: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub last_grad_norm: f32,
    pub state_tree_nodes: usize,
}

/// Telemetry returned by [`warmstart_pillar1_on_bundle`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Pillar1WarmstartReport {
    pub matched_steps: usize,
    pub epochs_run: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
}

/// Representation-agnostic witness step parsed from `pillar1_trajectories.jsonl` for BC warm-start.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Pillar1WitnessStep {
    pub contract_id: u32,
    pub selector: Option<[u8; 4]>,
    pub is_splice: bool,
    pub call_site: Option<u32>,
    pub cb_calls: Vec<(u32, Option<[u8; 4]>)>,
}

/// Parses `witness_steps` JSON array from a `loom-dataset-v0.4` Pillar-1 trajectory row.
pub fn parse_pillar1_witness_json(witness_steps: &serde_json::Value) -> Vec<Pillar1WitnessStep> {
    let Some(arr) = witness_steps.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("call");
        let contract_id = item
            .get("contract")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let selector = item
            .get("selector")
            .and_then(|v| v.as_str())
            .and_then(parse_4byte_selector);

        if kind == "splice" {
            let call_site = item
                .get("call_site")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            let mut cb_calls = Vec::new();
            if let Some(body) = item.get("body").and_then(|b| b.as_array()) {
                for sub in body {
                    let sub_c = sub.get("contract").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    let sub_sel = sub
                        .get("selector")
                        .and_then(|v| v.as_str())
                        .and_then(parse_4byte_selector);
                    cb_calls.push((sub_c, sub_sel));
                }
            }
            out.push(Pillar1WitnessStep {
                contract_id,
                selector,
                is_splice: true,
                call_site,
                cb_calls,
            });
        } else {
            out.push(Pillar1WitnessStep {
                contract_id,
                selector,
                is_splice: false,
                call_site: None,
                cb_calls: Vec::new(),
            });
        }
    }
    out
}

fn parse_4byte_selector(s: &str) -> Option<[u8; 4]> {
    let clean = s
        .trim()
        .strip_prefix("0x")
        .or_else(|| s.trim().strip_prefix("0X"))
        .unwrap_or(s.trim());
    if clean.len() != 8 {
        return None;
    }
    let u = u32::from_str_radix(clean, 16).ok()?;
    Some(u.to_be_bytes())
}

/// Runs closed-loop stateful RL fuzzing over `(bundle, base_state)`:
/// - Pass `mpnn = None` for **Day-0 parameter-free structural prior** (`\ell_{\theta_0} \equiv 0`,
///   `\log P(a \mid s, g) = -d_{\mathcal{H}_{lep}(s)}(a, g)`).
/// - Pass `mpnn = Some(&loaded_mpnn)` for trained ~1.59M pointer-value MPNN guidance.
pub fn fuzz_bundle(
    bundle: &AnalysisBundle,
    base_state: Arc<BaseState>,
    mpnn: Option<&RelMpnn>,
    config: &FuzzerConfig,
) -> FuzzBundleResult {
    let t_hg = Instant::now();
    let hg = LepHypergraph::from_bundle(bundle);
    let hypergraph_build_us = t_hg.elapsed().as_micros() as u64;

    let day0_owned;
    let model: &RelMpnn = match mpnn {
        Some(m) => m,
        None => {
            day0_owned = RelMpnn::new(config.rng_seed);
            &day0_owned
        }
    };

    let t_enc = Instant::now();
    let (node_types, node_feats, edges) = hg.static_node_features();
    let static_emb = model.encode_static(&node_types, &node_feats, &edges);
    let static_encode_us = t_enc.elapsed().as_micros() as u64;

    let mut tree = StateTree::new(base_state, bundle, &hg, config.state_tree.clone());
    let tracked_tokens = collect_tracked_tokens(&tree, &config.tracked_tokens);
    let initial_equity = {
        let mut root_db = tree.world_db_at(tree.root_id());
        let coalition = tree.coalition();
        snapshot_initial_equity(
            &mut root_db,
            &coalition,
            &tracked_tokens,
            config.state_tree.initial_timestamp,
            config.state_tree.initial_block_number,
        )
    };

    let mut cascade = CascadeExecutor::new();
    cascade.enable_tier1 = config.enable_tier1;
    let planner = GumbelPuct::new(config.gumbel_puct);
    let mut rng = DeterministicRng::from_seed(config.rng_seed);

    let mut total_mpnn_us = 0u128;
    let mut total_mpnn_calls = 0u64;
    let mut total_expansions = 0u64;
    let mut winning_path: Option<WinningPath> = None;
    let mut episodes_run = 0usize;

    for ep in 0..config.max_episodes {
        episodes_run += 1;
        let start_state = select_episode_root(&tree, ep, &mut rng);
        let outcome = run_single_episode(
            bundle,
            &hg,
            model,
            &static_emb,
            &mut tree,
            &mut cascade,
            &planner,
            &initial_equity,
            &tracked_tokens,
            config,
            start_state,
            0,
            &mut rng,
            &mut total_mpnn_us,
            &mut total_mpnn_calls,
            &mut total_expansions,
        );
        if let Some(win) = outcome.winning_path {
            winning_path = Some(win);
            break;
        }
    }

    let avg_mpnn_forward_us = if total_mpnn_calls > 0 {
        (total_mpnn_us as f64) / (total_mpnn_calls as f64)
    } else {
        0.0
    };

    let pareto_retained_states = tree.archive.all_retained_nodes().len();
    FuzzBundleResult {
        winning_path,
        hypergraph_nodes: hg.total_nodes(),
        hypergraph_morphisms: hg.morphisms.len(),
        hypergraph_build_us,
        static_encode_us,
        avg_mpnn_forward_us,
        episodes_run,
        gumbel_puct_expansions: total_expansions,
        state_tree_nodes: tree.len(),
        pareto_quotient_classes: tree.archive.quotient_class_count(),
        pareto_retained_states,
        pareto_dominated_dropped: tree.archive.total_dominated(),
        cascade_stats: cascade.stats,
    }
}

/// Runs online closed-loop Gumbel-PUCT episode collection on `(bundle, base_state)`,
/// ingests trajectories through Depth-`>= 2` Cross-Morphism Causal-Cone HER filtering,
/// and performs `update_steps` decoupled AdamW gradient updates on `mpnn`.
#[allow(clippy::too_many_arguments)]
pub fn train_step_on_bundle(
    bundle: &AnalysisBundle,
    base_state: Arc<BaseState>,
    bundle_id: u64,
    mpnn: &mut RelMpnn,
    optimizer: &mut AdamWOptimizer,
    replay_buffer: &mut HerReplayBuffer,
    config: &FuzzerConfig,
    batch_size: usize,
    update_steps: usize,
) -> TrainStepReport {
    let hg = LepHypergraph::from_bundle(bundle);
    let (node_types, node_feats, edges) = hg.static_node_features();
    let static_emb = mpnn.encode_static(&node_types, &node_feats, &edges);

    let mut tree = StateTree::new(base_state, bundle, &hg, config.state_tree.clone());
    let tracked_tokens = collect_tracked_tokens(&tree, &config.tracked_tokens);
    let initial_equity = {
        let mut root_db = tree.world_db_at(tree.root_id());
        let coalition = tree.coalition();
        snapshot_initial_equity(
            &mut root_db,
            &coalition,
            &tracked_tokens,
            config.state_tree.initial_timestamp,
            config.state_tree.initial_block_number,
        )
    };

    // Precompute depth-1 provably UNSAT frontier guard cones at `W_0` for Depth>=2 HER filtering.
    let depth1_unsat_cones = compute_depth1_unsat_cones(&hg, bundle, &tree);

    let mut cascade = CascadeExecutor::new();
    cascade.enable_tier1 = config.enable_tier1;
    let planner = GumbelPuct::new(config.gumbel_puct);
    let mut rng = DeterministicRng::from_seed(
        config.rng_seed ^ bundle_id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );

    let mut total_mpnn_us = 0u128;
    let mut total_mpnn_calls = 0u64;
    let mut total_expansions = 0u64;
    let mut agg_ingest = IngestStats::default();
    let mut econ_wins = 0usize;
    let mut episodes_collected = 0usize;

    for ep in 0..config.max_episodes.max(1) {
        episodes_collected += 1;
        let start_state = select_episode_root(&tree, ep, &mut rng);
        let ep_out = run_single_episode(
            bundle,
            &hg,
            mpnn,
            &static_emb,
            &mut tree,
            &mut cascade,
            &planner,
            &initial_equity,
            &tracked_tokens,
            config,
            start_state,
            bundle_id,
            &mut rng,
            &mut total_mpnn_us,
            &mut total_mpnn_calls,
            &mut total_expansions,
        );
        if ep_out.trajectory.econ_win {
            econ_wins += 1;
        }

        // Provide per-guard causal hop distances when relabeling Depth>=2 HER samples!
        let step_actions_per_t = ep_out.raw_actions_per_step.clone();
        let hop_fn = |step_idx: usize, guard_node_id: u32| -> Vec<u32> {
            let guard_base = (hg.morphisms.len() + hg.slot_families.len() + hg.call_sites.len()) as u32;
            let fg_idx = guard_node_id.saturating_sub(guard_base);
            let m_hops = hg.shortest_causal_hop_distances(&CausalGoal::Guard(fg_idx));
            step_actions_per_t
                .get(step_idx)
                .map(|acts| {
                    acts.iter()
                        .map(|a| a.causal_hop_distance(&hg, &m_hops))
                        .collect()
                })
                .unwrap_or_default()
        };

        let st = replay_buffer.ingest_episode_with_goal_hops(
            &ep_out.trajectory,
            &depth1_unsat_cones,
            Some(&hop_fn),
        );
        accumulate_ingest(&mut agg_ingest, st);
    }

    // Perform `update_steps` AdamW updates over samples belonging to `bundle_id`
    // (propagating exact analytical gradients through BOTH `E_static` AND the dynamic head!).
    let matching_indices: Vec<usize> = replay_buffer
        .samples()
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s.bundle_id == bundle_id).then_some(i))
        .collect();

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut last_grad_norm = 0.0f32;
    let mut samples_trained = 0usize;

    if !matching_indices.is_empty() && update_steps > 0 && batch_size > 0 {
        let mut grads = vec![0.0f32; mpnn.param_count()];
        let eff_batch = batch_size.min(matching_indices.len()).max(1);

        for step_idx in 0..update_steps {
            let (emb, sc) = mpnn.encode_static_with_cache(&node_types, &node_feats, &edges);
            grads.fill(0.0);
            let grad_scale = 1.0 / (eff_batch as f32);
            let mut batch_loss = 0.0f32;

            for b in 0..eff_batch {
                let pick = if matching_indices.len() <= eff_batch {
                    matching_indices[b % matching_indices.len()]
                } else {
                    matching_indices[rng.gen_range_usize(matching_indices.len())]
                };
                let sample = &replay_buffer.samples()[pick];
                let neg_prior = (!sample.prior_hop_distances.is_empty()).then(|| {
                    hop_distances_to_neg_prior(
                        &sample.prior_hop_distances,
                        DEFAULT_UNREACHABLE_PENALTY,
                    )
                });
                let lb = mpnn.loss_and_backward(
                    &emb,
                    Some(&sc),
                    &sample.state_delta,
                    sample.goal,
                    &sample.legal_actions,
                    neg_prior.as_deref(),
                    &sample.pi_gumbel,
                    sample.target_z,
                    grad_scale,
                    &mut grads,
                );
                batch_loss += lb.total * grad_scale;
                samples_trained += 1;
            }

            if step_idx == 0 {
                initial_loss = batch_loss;
            }
            final_loss = batch_loss;
            last_grad_norm = optimizer.step(mpnn, &mut grads);
        }
    }

    TrainStepReport {
        episodes_collected,
        econ_wins,
        ingest_stats: agg_ingest,
        samples_trained,
        initial_loss,
        final_loss,
        last_grad_norm,
        state_tree_nodes: tree.len(),
    }
}

/// Lock-free worker variant of [`train_step_on_bundle`] for bounded data-parallel training:
/// runs `config.max_episodes` closed-loop Gumbel-PUCT + Depth-`>= 2` causal-cone HER rollouts
/// against an immutable `&RelMpnn`, accumulates exact analytical mini-batch gradients into a
/// single `Vec<f32>`, and drops the local `StateTree` & `HerReplayBuffer` before returning so
/// peak RSS stays strictly bounded across thousands of offline corpus bundles.
pub fn collect_rl_rollout_grads(
    bundle: &AnalysisBundle,
    base_state: Arc<BaseState>,
    bundle_id: u64,
    mpnn: &RelMpnn,
    config: &FuzzerConfig,
    batch_size: usize,
) -> (Option<Vec<f32>>, TrainStepReport) {
    let hg = LepHypergraph::from_bundle(bundle);
    let (node_types, node_feats, edges) = hg.static_node_features();
    let static_emb = mpnn.encode_static(&node_types, &node_feats, &edges);

    let mut tree = StateTree::new(base_state, bundle, &hg, config.state_tree.clone());
    let tracked_tokens = collect_tracked_tokens(&tree, &config.tracked_tokens);
    let initial_equity = {
        let mut root_db = tree.world_db_at(tree.root_id());
        let coalition = tree.coalition();
        snapshot_initial_equity(
            &mut root_db,
            &coalition,
            &tracked_tokens,
            config.state_tree.initial_timestamp,
            config.state_tree.initial_block_number,
        )
    };

    let depth1_unsat_cones = compute_depth1_unsat_cones(&hg, bundle, &tree);

    let mut cascade = CascadeExecutor::new();
    cascade.enable_tier1 = config.enable_tier1;
    let planner = GumbelPuct::new(config.gumbel_puct);
    let mut rng = DeterministicRng::from_seed(
        config.rng_seed ^ bundle_id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let mut local_replay = HerReplayBuffer::new(loom_fuzz_rl::HerConfig::default());

    let mut total_mpnn_us = 0u128;
    let mut total_mpnn_calls = 0u64;
    let mut total_expansions = 0u64;
    let mut agg_ingest = IngestStats::default();
    let mut econ_wins = 0usize;
    let mut episodes_collected = 0usize;

    for ep in 0..config.max_episodes.max(1) {
        episodes_collected += 1;
        let start_state = select_episode_root(&tree, ep, &mut rng);
        let ep_out = run_single_episode(
            bundle,
            &hg,
            mpnn,
            &static_emb,
            &mut tree,
            &mut cascade,
            &planner,
            &initial_equity,
            &tracked_tokens,
            config,
            start_state,
            bundle_id,
            &mut rng,
            &mut total_mpnn_us,
            &mut total_mpnn_calls,
            &mut total_expansions,
        );
        if ep_out.trajectory.econ_win {
            econ_wins += 1;
        }

        let step_actions_per_t = ep_out.raw_actions_per_step.clone();
        let hop_fn = |step_idx: usize, guard_node_id: u32| -> Vec<u32> {
            let guard_base =
                (hg.morphisms.len() + hg.slot_families.len() + hg.call_sites.len()) as u32;
            let fg_idx = guard_node_id.saturating_sub(guard_base);
            let m_hops = hg.shortest_causal_hop_distances(&CausalGoal::Guard(fg_idx));
            step_actions_per_t
                .get(step_idx)
                .map(|acts| {
                    acts.iter()
                        .map(|a| a.causal_hop_distance(&hg, &m_hops))
                        .collect()
                })
                .unwrap_or_default()
        };

        let st = local_replay.ingest_episode_with_goal_hops(
            &ep_out.trajectory,
            &depth1_unsat_cones,
            Some(&hop_fn),
        );
        accumulate_ingest(&mut agg_ingest, st);
    }

    let samples = local_replay.samples();
    let mut loss = 0.0f32;
    let mut samples_trained = 0usize;
    let out_grads = if !samples.is_empty() && batch_size > 0 {
        let eff_batch = batch_size.min(samples.len()).max(1);
        let (emb, sc) = mpnn.encode_static_with_cache(&node_types, &node_feats, &edges);
        let mut grads = vec![0.0f32; mpnn.param_count()];
        let grad_scale = 1.0 / (eff_batch as f32);

        for b in 0..eff_batch {
            let pick = if samples.len() <= eff_batch {
                b % samples.len()
            } else {
                rng.gen_range_usize(samples.len())
            };
            let sample = &samples[pick];
            let neg_prior = (!sample.prior_hop_distances.is_empty()).then(|| {
                hop_distances_to_neg_prior(
                    &sample.prior_hop_distances,
                    DEFAULT_UNREACHABLE_PENALTY,
                )
            });
            let lb = mpnn.loss_and_backward(
                &emb,
                Some(&sc),
                &sample.state_delta,
                sample.goal,
                &sample.legal_actions,
                neg_prior.as_deref(),
                &sample.pi_gumbel,
                sample.target_z,
                grad_scale,
                &mut grads,
            );
            loss += lb.total * grad_scale;
            samples_trained += 1;
        }
        Some(grads)
    } else {
        None
    };

    let rep = TrainStepReport {
        episodes_collected,
        econ_wins,
        ingest_stats: agg_ingest,
        samples_trained,
        initial_loss: loss,
        final_loss: loss,
        last_grad_norm: 0.0,
        state_tree_nodes: tree.len(),
    };
    (out_grads, rep)
}

/// Lock-free worker variant of [`warmstart_pillar1_on_bundle`]: evaluates 1 Pillar-1 trajectory
/// against an immutable `&RelMpnn` and returns `(grads, avg_loss, matched_steps)`.
pub fn collect_warmstart_grads(
    bundle: &AnalysisBundle,
    witness_steps: &[Pillar1WitnessStep],
    mpnn: &RelMpnn,
) -> Option<(Vec<f32>, f32, usize)> {
    let hg = LepHypergraph::from_bundle(bundle);
    if hg.morphisms.is_empty() || witness_steps.is_empty() {
        return None;
    }

    let (node_types, node_feats, edges) = hg.static_node_features();
    let m_hops = hg.shortest_causal_hop_distances(&CausalGoal::Econ);

    let mut expert_actions: Vec<Action> = Vec::new();
    for ws in witness_steps {
        if ws.is_splice {
            if let Some(cs) = hg.call_sites.iter().find(|cs| {
                cs.contract_id == ws.contract_id
                    && (ws.call_site.is_none() || Some(cs.call_instance) == ws.call_site)
            }) {
                let mut cb_mids = Vec::new();
                for &(cb_c, cb_sel) in &ws.cb_calls {
                    if let Some(m) = find_matching_morphism(&hg, cb_c, cb_sel) {
                        cb_mids.push(m);
                    }
                }
                expert_actions.push(Action::Splice {
                    call_site_id: cs.id,
                    cb_morphisms: cb_mids,
                });
                continue;
            }
        }
        if let Some(mid) = find_matching_morphism(&hg, ws.contract_id, ws.selector) {
            expert_actions.push(Action::Step { morphism_id: mid });
        }
    }

    if expert_actions.is_empty() {
        return None;
    }
    let matched_steps = expert_actions.len();
    expert_actions.push(Action::CommitTx {
        warp_delta: 0,
        roll_delta: 0,
    });

    let unsat_empty = loom_fuzz_rl::UnsatMaskState::new();
    let (emb, sc) = mpnn.encode_static_with_cache(&node_types, &node_feats, &edges);
    let mut grads = vec![0.0f32; mpnn.param_count()];
    let grad_scale = 1.0 / (expert_actions.len() as f32);
    let mut total_loss = 0.0f32;

    for (t, exp_act) in expert_actions.iter().enumerate() {
        let (mut cand_acts, _) = enumerate_actions(&hg, None, &unsat_empty, t > 0, 3);
        let idx = if let Some(pos) = cand_acts.iter().position(|a| a == exp_act) {
            pos
        } else {
            cand_acts.push(exp_act.clone());
            cand_acts.len() - 1
        };
        let rl_targets: Vec<ActionTarget> =
            cand_acts.iter().map(|a| a.to_rl_target(&hg)).collect();
        let hops: Vec<u32> = cand_acts
            .iter()
            .map(|a| a.causal_hop_distance(&hg, &m_hops))
            .collect();
        let neg_prior = hop_distances_to_neg_prior(&hops, DEFAULT_UNREACHABLE_PENALTY);
        let mut one_hot = vec![0.0f32; cand_acts.len()];
        one_hot[idx] = 1.0;

        let lb = mpnn.loss_and_backward(
            &emb,
            Some(&sc),
            &[],
            GoalSpec::Econ,
            &rl_targets,
            Some(&neg_prior),
            &one_hot,
            1.0,
            grad_scale,
            &mut grads,
        );
        total_loss += lb.total * grad_scale;
    }

    Some((grads, total_loss, matched_steps))
}

/// Pillar-1 Trajectory Behavior-Cloning Warm-Start (`docs/design.md` §6.4 & `training-and-data-plan.md`):
/// Maps verified historical complex trajectory `witness_steps` directly onto typed `LepHypergraph`
/// actions and trains `mpnn` via exact `BCE(V_theta, 1) + D_KL(delta_{a*} || pi_theta)` (zero magic weights).
pub fn warmstart_pillar1_on_bundle(
    bundle: &AnalysisBundle,
    witness_steps: &[Pillar1WitnessStep],
    mpnn: &mut RelMpnn,
    optimizer: &mut AdamWOptimizer,
    epochs: usize,
) -> Pillar1WarmstartReport {
    let hg = LepHypergraph::from_bundle(bundle);
    if hg.morphisms.is_empty() || witness_steps.is_empty() || epochs == 0 {
        return Pillar1WarmstartReport::default();
    }

    let (node_types, node_feats, edges) = hg.static_node_features();
    let m_hops = hg.shortest_causal_hop_distances(&CausalGoal::Econ);

    // Map each Pillar-1 witness step to a concrete typed `Action` in `hg`, ending with `CommitTx`.
    let mut expert_actions: Vec<Action> = Vec::new();
    for ws in witness_steps {
        if ws.is_splice {
            if let Some(cs) = hg.call_sites.iter().find(|cs| {
                cs.contract_id == ws.contract_id
                    && (ws.call_site.is_none() || Some(cs.call_instance) == ws.call_site)
            }) {
                let mut cb_mids = Vec::new();
                for &(cb_c, cb_sel) in &ws.cb_calls {
                    if let Some(m) = find_matching_morphism(&hg, cb_c, cb_sel) {
                        cb_mids.push(m);
                    }
                }
                expert_actions.push(Action::Splice {
                    call_site_id: cs.id,
                    cb_morphisms: cb_mids,
                });
                continue;
            }
        }
        if let Some(mid) = find_matching_morphism(&hg, ws.contract_id, ws.selector) {
            expert_actions.push(Action::Step { morphism_id: mid });
        }
    }

    if expert_actions.is_empty() {
        return Pillar1WarmstartReport::default();
    }
    expert_actions.push(Action::CommitTx {
        warp_delta: 0,
        roll_delta: 0,
    });

    // Build per-step candidate list + one-hot target policy + Day-0 hop prior.
    let unsat_empty = loom_fuzz_rl::UnsatMaskState::new();
    let mut bc_tuples: Vec<(Vec<ActionTarget>, Vec<f32>, Vec<f32>)> = Vec::new();
    for (t, exp_act) in expert_actions.iter().enumerate() {
        let (mut cand_acts, _) = enumerate_actions(&hg, None, &unsat_empty, t > 0, 3);
        let idx = if let Some(pos) = cand_acts.iter().position(|a| a == exp_act) {
            pos
        } else {
            cand_acts.push(exp_act.clone());
            cand_acts.len() - 1
        };
        let rl_targets: Vec<ActionTarget> =
            cand_acts.iter().map(|a| a.to_rl_target(&hg)).collect();
        let hops: Vec<u32> = cand_acts
            .iter()
            .map(|a| a.causal_hop_distance(&hg, &m_hops))
            .collect();
        let neg_prior = hop_distances_to_neg_prior(&hops, DEFAULT_UNREACHABLE_PENALTY);
        let mut one_hot = vec![0.0f32; cand_acts.len()];
        one_hot[idx] = 1.0;
        bc_tuples.push((rl_targets, neg_prior, one_hot));
    }

    let mut grads = vec![0.0f32; mpnn.param_count()];
    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let grad_scale = 1.0 / (bc_tuples.len() as f32);

    for ep in 0..epochs {
        let (emb, sc) = mpnn.encode_static_with_cache(&node_types, &node_feats, &edges);
        grads.fill(0.0);
        let mut ep_loss = 0.0f32;
        for (targets, neg_prior, one_hot) in &bc_tuples {
            let lb = mpnn.loss_and_backward(
                &emb,
                Some(&sc),
                &[],
                GoalSpec::Econ,
                targets,
                Some(neg_prior),
                one_hot,
                1.0,
                grad_scale,
                &mut grads,
            );
            ep_loss += lb.total * grad_scale;
        }
        if ep == 0 {
            initial_loss = ep_loss;
        }
        final_loss = ep_loss;
        optimizer.step(mpnn, &mut grads);
    }

    Pillar1WarmstartReport {
        matched_steps: expert_actions.len().saturating_sub(1),
        epochs_run: epochs,
        initial_loss,
        final_loss,
    }
}

fn find_matching_morphism(
    hg: &LepHypergraph,
    contract_id: u32,
    selector: Option<[u8; 4]>,
) -> Option<u32> {
    if let Some(sel) = selector {
        if let Some(m) = hg
            .morphisms
            .iter()
            .find(|m| m.contract_id == contract_id && m.selector == sel)
        {
            return Some(m.id);
        }
    }
    hg.morphisms
        .iter()
        .find(|m| m.contract_id == contract_id)
        .map(|m| m.id)
}

/// Computes `depth1_unsat_cones` at `W_0` mapping `hg.guard_node_idx(fg_id)` to its minimal
/// UNSAT `SlotFamilyId` read cone for guards provably UNSAT in 1 step from `W_0` (`design.md` §6.4).
pub fn compute_depth1_unsat_cones(
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    tree: &StateTree,
) -> HashMap<u32, Vec<u32>> {
    let mut cones: HashMap<u32, Vec<u32>> = HashMap::new();
    let root_id = tree.root_id();
    let root_node = tree.node(root_id);
    let view = tree.state_view(root_id);
    let reg_pairs = root_node.registers.as_tier0_pairs();

    for (fg_idx, fg) in hg.frontier_guards.iter().enumerate() {
        if fg.read_slots.is_empty() {
            continue;
        }
        // Only guards unsatisfied at `W_0` whose morphism is algebraically UNSAT at depth 1 qualify.
        if root_node.quotient.guard_satisfied(fg_idx) {
            continue;
        }
        let t0 = saturate_tier0_domains(hg, bundle, fg.morphism_id, &view, &reg_pairs);
        if t0.is_unsat {
            let mut slots: Vec<u32> = fg.read_slots.iter().map(|s| s.0).collect();
            slots.sort_unstable();
            slots.dedup();
            cones.insert(hg.guard_node_idx(fg.id), slots);
        }
    }
    cones
}

struct EpisodeRunOutcome {
    trajectory: EpisodeTrajectory,
    raw_actions_per_step: Vec<Vec<Action>>,
    winning_path: Option<WinningPath>,
}

struct CachedCandEval {
    value: f32,
    opt_node_id: Option<StateNodeId>,
    confirmed_win: Option<WinningPath>,
}

#[allow(clippy::too_many_arguments)]
fn run_single_episode(
    bundle: &AnalysisBundle,
    hg: &LepHypergraph,
    mpnn: &RelMpnn,
    static_emb: &StaticEmbedding,
    tree: &mut StateTree,
    cascade: &mut CascadeExecutor,
    planner: &GumbelPuct,
    initial_equity: &InitialEquitySnapshot,
    tracked_tokens: &[Address],
    config: &FuzzerConfig,
    start_state: StateNodeId,
    bundle_id: u64,
    rng: &mut DeterministicRng,
    total_mpnn_us: &mut u128,
    total_mpnn_calls: &mut u64,
    total_expansions: &mut u64,
) -> EpisodeRunOutcome {
    let mut cur_state = start_state;
    let mut ep_steps: Vec<EpisodeStep> = Vec::with_capacity(config.max_horizon);
    let mut raw_actions_per_step: Vec<Vec<Action>> = Vec::with_capacity(config.max_horizon);
    let mut refuted_dead_subtree = false;
    let mut winning_path: Option<WinningPath> = None;

    for _h in 0..config.max_horizon {
        let (actions, legal_mask) = {
            let node = tree.node(cur_state);
            enumerate_actions(
                hg,
                Some(&node.quotient),
                &node.unsat_mask,
                node.level.has_open_intra_tx_steps(),
                config.max_splices_per_site,
            )
        };

        if actions.is_empty() || !legal_mask.iter().any(|&b| b) {
            refuted_dead_subtree = true;
            break;
        }

        let unsatisfied_mask = tree
            .node(cur_state)
            .quotient
            .unsatisfied_guard_mask(hg.frontier_guards.len());
        let m_hops = hg.shortest_causal_hop_distances_with_state(
            &CausalGoal::Econ,
            Some(&unsatisfied_mask),
        );
        let action_hops: Vec<u32> = actions
            .iter()
            .map(|a| a.causal_hop_distance(hg, &m_hops))
            .collect();
        let rl_targets: Vec<ActionTarget> = actions.iter().map(|a| a.to_rl_target(hg)).collect();
        let state_delta = tree.build_dynamic_deltas(cur_state, hg);

        let t_fwd = Instant::now();
        let dyn_out = mpnn.forward_dynamic(static_emb, &state_delta, GoalSpec::Econ, &rl_targets);
        *total_mpnn_us += t_fwd.elapsed().as_micros();
        *total_mpnn_calls += 1;

        let log_prior = compute_log_prior(
            &action_hops,
            &dyn_out.action_logits,
            DEFAULT_UNREACHABLE_PENALTY,
        );

        // Memoize 1-step CoW transitions per candidate action during Gumbel-Top-k Sequential Halving.
        let mut cand_cache: Vec<Option<CachedCandEval>> =
            (0..actions.len()).map(|_| None).collect();

        let search_res = planner.search_root(
            &log_prior,
            &legal_mask,
            dyn_out.value,
            rng,
            |cand_idx| {
                if let Some(ref cached) = cand_cache[cand_idx] {
                    return cached.value;
                }
                *total_expansions += 1;
                let act = &actions[cand_idx];
                let out = cascade.execute_action(tree, cur_state, act, hg, bundle);

                let eval = match out {
                    CascadeOutcome::Unsat(_) => CachedCandEval {
                        value: 0.0,
                        opt_node_id: None,
                        confirmed_win: None,
                    },
                    CascadeOutcome::Reverted { .. } => CachedCandEval {
                        value: 0.0,
                        opt_node_id: None,
                        confirmed_win: None,
                    },
                    CascadeOutcome::Committed { child_id, world_id } => {
                        let win = check_committed_world_conviction(
                            tree,
                            child_id,
                            world_id,
                            initial_equity,
                            tracked_tokens,
                            config.min_profit_wei,
                        );
                        let val = if win.is_some() {
                            1.0
                        } else {
                            let child_delta = tree.build_dynamic_deltas(child_id, hg);
                            let t_c = Instant::now();
                            let co = mpnn.forward_dynamic(
                                static_emb,
                                &child_delta,
                                GoalSpec::Econ,
                                &[],
                            );
                            *total_mpnn_us += t_c.elapsed().as_micros();
                            *total_mpnn_calls += 1;
                            co.value
                        };
                        CachedCandEval {
                            value: val,
                            opt_node_id: Some(child_id),
                            confirmed_win: win,
                        }
                    }
                    CascadeOutcome::Transitioned { child_id, .. } => {
                        // Trigger Bilevel Joint Prefix Continuous Optimization Reflex if value/balance touched.
                        let touches_val = {
                            let n = tree.node(child_id);
                            match &n.level {
                                StateLevel::IntraTx(j) => {
                                    prefix_touches_value_or_balance(&j.open_router_steps, hg)
                                }
                                _ => false,
                            }
                        };

                        let mut active_child = child_id;
                        let mut found_win = None;

                        if touches_val {
                            let opt = optimize_prefix_continuous(
                                tree,
                                child_id,
                                hg,
                                bundle,
                                initial_equity,
                                tracked_tokens,
                                config.bilevel_opt,
                            );
                            active_child = opt.best_node_id;

                            // If optimization or direct execution yields positive delta, attempt immediate atomic seal (`CommitTx`)!
                            let maybe_positive = opt
                                .best_net_delta_wei
                                .is_some_and(|d| d.is_positive())
                                || !opt.triggered;
                            if maybe_positive {
                                if let Ok((sealed_id, world_id)) =
                                    tree.commit_tx(active_child, 0, 0, hg, bundle)
                                {
                                    found_win = check_committed_world_conviction(
                                        tree,
                                        sealed_id,
                                        world_id,
                                        initial_equity,
                                        tracked_tokens,
                                        config.min_profit_wei,
                                    );
                                }
                            }
                        }

                        let val = if found_win.is_some() {
                            1.0
                        } else {
                            let child_delta = tree.build_dynamic_deltas(active_child, hg);
                            let t_c = Instant::now();
                            let co = mpnn.forward_dynamic(
                                static_emb,
                                &child_delta,
                                GoalSpec::Econ,
                                &[],
                            );
                            *total_mpnn_us += t_c.elapsed().as_micros();
                            *total_mpnn_calls += 1;
                            co.value
                        };

                        CachedCandEval {
                            value: val,
                            opt_node_id: Some(active_child),
                            confirmed_win: found_win,
                        }
                    }
                };

                let v = eval.value;
                cand_cache[cand_idx] = Some(eval);
                v
            },
        );

        // Immediately check if ANY simulated candidate during Sequential Halving achieved a confirmed `\varphi_{econ}` win!
        if let Some((win_idx, win_eval)) = cand_cache
            .iter_mut()
            .enumerate()
            .find_map(|(i, slot)| {
                slot.as_mut()
                    .and_then(|ev| ev.confirmed_win.take().map(|w| (i, (w, ev.opt_node_id))))
            })
        {
            let (win, opt_child) = win_eval;
            let (writes_slots, flipped_guards) = extract_step_her_tags(tree, opt_child, hg);
            let mut win_pi = vec![0.0f32; actions.len()];
            win_pi[win_idx] = 1.0;
            ep_steps.push(EpisodeStep {
                state_delta,
                goal: GoalSpec::Econ,
                legal_actions: rl_targets,
                prior_hop_distances: action_hops,
                pi_gumbel: win_pi,
                action_taken: win_idx,
                writes_slots,
                flipped_guards,
            });
            raw_actions_per_step.push(actions);
            winning_path = Some(win);
            break;
        }

        let Some(best_idx) = search_res.best_action else {
            refuted_dead_subtree = true;
            break;
        };

        // Ensure chosen `best_idx` was concretely executed on `StateTree`.
        if cand_cache[best_idx].is_none() {
            *total_expansions += 1;
            let out = cascade.execute_action(tree, cur_state, &actions[best_idx], hg, bundle);
            let opt_id = match out {
                CascadeOutcome::Transitioned { child_id, .. }
                | CascadeOutcome::Committed { child_id, .. } => Some(child_id),
                _ => None,
            };
            cand_cache[best_idx] = Some(CachedCandEval {
                value: search_res.v_mix,
                opt_node_id: opt_id,
                confirmed_win: None,
            });
        }

        let chosen = cand_cache[best_idx].take().expect("evaluated");
        let (writes_slots, flipped_guards) = extract_step_her_tags(tree, chosen.opt_node_id, hg);

        ep_steps.push(EpisodeStep {
            state_delta,
            goal: GoalSpec::Econ,
            legal_actions: rl_targets,
            prior_hop_distances: action_hops,
            pi_gumbel: search_res.pi_gumbel,
            action_taken: best_idx,
            writes_slots,
            flipped_guards,
        });
        raw_actions_per_step.push(actions);

        if let Some(win) = chosen.confirmed_win {
            winning_path = Some(win);
            break;
        }

        match chosen.opt_node_id {
            Some(next_id) => {
                cur_state = next_id;
            }
            None => {
                // Chosen action was UNSAT or reverted; terminate rollout cleanly.
                break;
            }
        }
    }

    // If rollout finished on an open `IntraTxCheckpoint` without an explicit `CommitTx`, try sealing it!
    if winning_path.is_none() && tree.node(cur_state).level.has_open_intra_tx_steps() {
        let touches_val = match &tree.node(cur_state).level {
            StateLevel::IntraTx(j) => prefix_touches_value_or_balance(&j.open_router_steps, hg),
            _ => false,
        };
        if touches_val {
            let opt = optimize_prefix_continuous(
                tree,
                cur_state,
                hg,
                bundle,
                initial_equity,
                tracked_tokens,
                config.bilevel_opt,
            );
            cur_state = opt.best_node_id;
        }
        if let Ok((sealed_id, world_id)) = tree.commit_tx(cur_state, 0, 0, hg, bundle) {
            winning_path = check_committed_world_conviction(
                tree,
                sealed_id,
                world_id,
                initial_equity,
                tracked_tokens,
                config.min_profit_wei,
            );
        }
    }

    let econ_win = winning_path.is_some();
    EpisodeRunOutcome {
        trajectory: EpisodeTrajectory {
            bundle_id,
            steps: ep_steps,
            econ_win,
            refuted_dead_subtree,
        },
        raw_actions_per_step,
        winning_path,
    }
}

fn select_episode_root(
    tree: &StateTree,
    episode_idx: usize,
    rng: &mut DeterministicRng,
) -> StateNodeId {
    if episode_idx == 0 || episode_idx % 2 == 0 {
        return tree.root_id();
    }
    let retained = tree.archive.all_retained_nodes();
    if retained.is_empty() {
        tree.root_id()
    } else {
        retained[rng.gen_range_usize(retained.len())]
    }
}

fn collect_tracked_tokens(tree: &StateTree, configured: &[Address]) -> Vec<Address> {
    let mut out = configured.to_vec();
    for &c_addr in &tree.contract_addrs {
        if !c_addr.is_zero() && !out.contains(&c_addr) {
            out.push(c_addr);
        }
    }
    out
}

/// Extracts `(writes_slots, flipped_guard_node_ids)` for Depth-`>= 2` Causal-Cone HER.
///
/// Note: `flipped_guards` are mapped to unified hypergraph node indices `hg.guard_node_idx(fg_id)`
/// so `HerReplayBuffer`'s `GoalSpec::Node(guard_id)` points directly to the `FrontierGuard` node in `StaticEmbedding`!
fn extract_step_her_tags(
    tree: &StateTree,
    child_opt: Option<StateNodeId>,
    hg: &LepHypergraph,
) -> (Vec<u32>, Vec<u32>) {
    let Some(cid) = child_opt else {
        return (Vec::new(), Vec::new());
    };
    let child = tree.node(cid);
    let writes: Vec<u32> = child.dirty_slot_families.iter().map(|s| s.0).collect();
    // Keep only newly SATISFIED guards (`guard_satisfied == true`).
    let flipped: Vec<u32> = child
        .flipped_guards
        .iter()
        .copied()
        .filter(|&fg_idx| child.quotient.guard_satisfied(fg_idx as usize))
        .map(|fg_idx| hg.guard_node_idx(fg_idx))
        .collect();
    (writes, flipped)
}

/// Evaluates `\varphi_{econ}(W_0 \to W_T)` on a committed world node `committed_node_id`,
/// cross-checking fail-closed with `loom_fuzz_oracle::judge_econ` (`0%` `sat_spurious`).
fn check_committed_world_conviction(
    tree: &StateTree,
    committed_node_id: StateNodeId,
    world_id: WorldId,
    initial_equity: &InitialEquitySnapshot,
    tracked_tokens: &[Address],
    min_profit_wei: U256,
) -> Option<WinningPath> {
    let node = tree.node(committed_node_id);
    let StateLevel::Committed(ref world) = node.level else {
        return None;
    };

    let mut term_db = tree.world_db_at(committed_node_id);
    let coalition = tree.coalition();
    let econ_report = eval_terminal_econ_delta(
        &mut term_db,
        &coalition,
        initial_equity,
        tracked_tokens,
        world.cumulative_gas_used,
        tree.config.gas_price_wei,
        world.block_timestamp,
        world.block_number,
    );

    if !econ_report.net_delta_wei.is_positive() {
        return None;
    }

    let committed_txs = tree.extract_committed_path(committed_node_id);
    if committed_txs.is_empty() {
        return None;
    }

    let witness_trace = build_oracle_witness_trace(tree, &committed_txs);
    let oracle_valuation = econ_report.to_oracle_valuation(min_profit_wei);

    // Fail-closed universal conservation oracle check (`0%` `sat_spurious`)!
    match judge_econ(&oracle_valuation, &witness_trace) {
        Verdict::Confirmed { .. } => Some(WinningPath {
            terminal_node: committed_node_id,
            terminal_world: world_id,
            actions: tree.extract_action_prefix(committed_node_id),
            committed_txs,
            econ_report,
            oracle_valuation,
            witness_trace,
        }),
        _ => None,
    }
}

fn build_oracle_witness_trace(
    tree: &StateTree,
    committed_txs: &[CommittedTxRecord],
) -> WitnessTrace {
    let primary_addr = tree
        .contract_addrs
        .first()
        .copied()
        .unwrap_or(Address::ZERO)
        .into_array();

    let mut steps = Vec::with_capacity(committed_txs.len());
    for (idx, tx) in committed_txs.iter().enumerate() {
        let calls: Vec<CallEvent> = tx
            .router_steps
            .iter()
            .map(|rs| CallEvent {
                step_idx: idx,
                depth: 1,
                from: tx.router_target.into_array(),
                to: rs.target.into_array(),
                code_addr: tx.router_target.into_array(),
                kind: CallKind::Call,
                pc: 0,
                selector: (rs.calldata.len() >= 4)
                    .then(|| [rs.calldata[0], rs.calldata[1], rs.calldata[2], rs.calldata[3]]),
                value: rs.value.to_be_bytes::<32>(),
                input: rs.calldata.clone(),
                output: Vec::new(),
                success: true,
            })
            .collect();

        steps.push(StepTrace {
            step: TxStep {
                target: tx.router_target.into_array(),
                caller: tx.caller.into_array(),
                value: tx.value.to_be_bytes::<32>(),
                calldata: tx.calldata.clone(),
                timestamp_delta: tx.warp_delta,
                block_delta: tx.roll_delta,
            },
            success: true,
            reverted: false,
            gas_used: tx.gas_used,
            return_data: Vec::new(),
            target_frame_hit: true,
            hit_pcs_in_target_frame: Vec::new(),
            calls,
            storage_writes: Vec::new(),
            logs: Vec::new(),
            storage_before: std::collections::BTreeMap::new(),
            storage_after: std::collections::BTreeMap::new(),
        });
    }

    WitnessTrace {
        contract_addr: primary_addr,
        victim_code_addr: primary_addr,
        steps,
        prestate: std::collections::BTreeMap::new(),
        codes: std::collections::BTreeMap::new(),
        balances: std::collections::BTreeMap::new(),
        block_number: tree.config.initial_block_number,
        timestamp: tree.config.initial_timestamp,
    }
}

fn accumulate_ingest(dst: &mut IngestStats, src: IngestStats) {
    dst.econ_win_samples += src.econ_win_samples;
    dst.econ_fail_samples += src.econ_fail_samples;
    dst.her_accepted_guards += src.her_accepted_guards;
    dst.her_samples += src.her_samples;
    dst.rejected_depth1_trivial += src.rejected_depth1_trivial;
    dst.rejected_not_in_unsat_cones += src.rejected_not_in_unsat_cones;
    dst.rejected_non_causal += src.rejected_non_causal;
}
