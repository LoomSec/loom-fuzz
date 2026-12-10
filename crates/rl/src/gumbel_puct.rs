//! Closed-Loop Gumbel-PUCT (`N = 16–32`) + Day-0 Structural Prior +
//! Sound Cross-Contract UNSAT Sibling Masking Theorem (`UnsatMaskState`).
//!
//! Strictly implements `docs/design.md` §6.2 & §6.3:
//! - Prior Formula: `log P(a | s, g) = -d_{H_lep(s)}(a, g) + ell_theta(a | s, g)`
//!   (pure parameter-free `-d` when `ell_theta == 0` on Day-0).
//! - Gumbel-Top-k Sequential Halving (Danihelka et al. 2022) with completed Q-values
//!   `sigma(q_hat) = (c_visit + max_b N(b)) * c_scale * q_hat` and zero magic reward weights.
//! - Sound Cross-Contract UNSAT Sibling Masking Theorem:
//!   IF AND ONLY IF `UnsatCoreCone::is_100pct_sharded_closed == true` (100% closed sharded
//!   `(ContractId, SlotFamily)` leaves, zero unsharded existential `ReturnData`), hard-mask
//!   any sibling action `a'` whose `Writes(a') ∩ read_slots == ∅` until a transition writes
//!   `>= 1` slot in `read_slots`. If `is_100pct_sharded_closed == false`, strictly refuse
//!   hard-masking (zero unsound pruning).

use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Default finite penalty for causally unreachable actions (`hop_distance == u32::MAX`).
pub const DEFAULT_UNREACHABLE_PENALTY: f32 = 16.0;

/// Day-0 + neural residual log-prior:
/// `log P(a | s, g) = -d_{H_lep(s)}(a, g) + ell_theta(a | s, g)`.
///
/// When `nn_logits[i] == 0.0` (Day-0), returns strictly `-(hop_distances[i] as f32)`
/// for reachable actions (and `-unreachable_penalty` for `u32::MAX`).
pub fn compute_log_prior(
    hop_distances: &[u32],
    nn_logits: &[f32],
    unreachable_penalty: f32,
) -> Vec<f32> {
    assert_eq!(
        hop_distances.len(),
        nn_logits.len(),
        "hop_distances and nn_logits length mismatch"
    );
    hop_distances
        .iter()
        .zip(nn_logits.iter())
        .map(|(&d, &ell)| {
            let neg_d = if d == u32::MAX {
                -unreachable_penalty
            } else {
                -(d as f32)
            };
            neg_d + ell
        })
        .collect()
}

/// Convert raw hop distances `d` into `-d` offsets suitable for `RelMpnn::loss_and_backward`.
pub fn hop_distances_to_neg_prior(hop_distances: &[u32], unreachable_penalty: f32) -> Vec<f32> {
    hop_distances
        .iter()
        .map(|&d| {
            if d == u32::MAX {
                -unreachable_penalty
            } else {
                -(d as f32)
            }
        })
        .collect()
}

// ============================================================================
// Sound Cross-Contract UNSAT Sibling Masking Theorem (`design.md` §6.3)
// ============================================================================

/// Minimal UNSAT core read cone `U` returned by Tier-0/Tier-1 `.lep` algebra or `QF_BV`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnsatCoreCone {
    /// Canonical `SlotFamilyId`s read inside the minimal UNSAT core `U`.
    pub read_slots: Vec<u32>,
    /// True **IF AND ONLY IF** 100% of state leaves in `U` are closed sharded
    /// `(ContractId, SlotFamily)` leaves, with ZERO unsharded existential `ReturnData` (`r_call`).
    pub is_100pct_sharded_closed: bool,
}

/// Per-state sound UNSAT sibling masking tracker (cheaply cloneable along CoW state tree edges).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UnsatMaskState {
    active_closed_cones: Vec<UnsatCoreCone>,
}

impl UnsatMaskState {
    pub fn new() -> Self {
        Self {
            active_closed_cones: Vec::new(),
        }
    }

    /// Number of currently active 100%-sharded-closed UNSAT cones enforcing sibling hard-masking.
    #[inline]
    pub fn active_cone_count(&self) -> usize {
        self.active_closed_cones.len()
    }

    #[inline]
    pub fn active_cones(&self) -> &[UnsatCoreCone] {
        &self.active_closed_cones
    }

    /// Record an UNSAT core cone at the current state `s`.
    ///
    /// **Soundness Boundary**:
    /// - If `cone.is_100pct_sharded_closed == false`, strictly REFUSES hard-masking and returns `false`
    ///   (zero unsound pruning on unsharded external callees!).
    /// - If `cone.read_slots.is_empty()`, returns `false` (no storage-slot write can distinguish siblings).
    /// - Otherwise registers the closed cone and returns `true`.
    pub fn record_unsat(&mut self, mut cone: UnsatCoreCone) -> bool {
        if !cone.is_100pct_sharded_closed {
            return false;
        }
        if cone.read_slots.is_empty() {
            return false;
        }
        cone.read_slots.sort_unstable();
        cone.read_slots.dedup();
        if !self
            .active_closed_cones
            .iter()
            .any(|c| c.read_slots == cone.read_slots)
        {
            self.active_closed_cones.push(cone);
        }
        true
    }

    /// Returns `true` if sibling action `a'` (with static write set `action_writes`) is
    /// provably algebraically useless for unlocking all active closed UNSAT cones at state `s`
    /// (i.e. `Writes(a') ∩ U == ∅` for every active closed cone `U`) and must be hard-masked.
    pub fn is_action_masked(&self, action_writes: &[u32]) -> bool {
        if self.active_closed_cones.is_empty() {
            return false;
        }
        // Soundness with multiple active cones: an action is masked iff its writes do NOT
        // intersect ANY active closed cone's read_slots.
        let intersects_any = self.active_closed_cones.iter().any(|cone| {
            action_writes
                .iter()
                .any(|w| cone.read_slots.binary_search(w).is_ok())
        });
        !intersects_any
    }

    /// Apply the sound sibling mask across a slice of candidate action write sets, returning
    /// `legal_mask[i] == true` if action `i` is allowed and `false` if hard-masked.
    pub fn filter_legal_actions(&self, candidate_writes: &[&[u32]]) -> Vec<bool> {
        candidate_writes
            .iter()
            .map(|writes| !self.is_action_masked(writes))
            .collect()
    }

    /// Lift any active closed UNSAT cone whose `read_slots` was written by a concrete transition.
    /// Returns the number of lifted cones.
    pub fn on_transition_writes(&mut self, written_slots: &[u32]) -> usize {
        if self.active_closed_cones.is_empty() || written_slots.is_empty() {
            return 0;
        }
        let written: HashSet<u32> = written_slots.iter().copied().collect();
        let before = self.active_closed_cones.len();
        self.active_closed_cones
            .retain(|cone| !cone.read_slots.iter().any(|slot| written.contains(slot)));
        before - self.active_closed_cones.len()
    }

    /// Clone state and apply transition writes (convenience for CoW child states).
    pub fn after_transition(&self, written_slots: &[u32]) -> Self {
        let mut next = self.clone();
        next.on_transition_writes(written_slots);
        next
    }
}

// ============================================================================
// Closed-Loop Gumbel-Top-k Sequential Halving PUCT (Danihelka et al. 2022)
// ============================================================================

/// Configuration for Closed-Loop Gumbel-PUCT (`N = 16–32`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GumbelPuctConfig {
    /// Simulation budget `N` per root search step (typically `16..=32`).
    pub sim_budget: usize,
    /// Maximum number of top Gumbel-perturbed actions `m` considered in Sequential Halving.
    pub max_considered_actions: usize,
    /// Standard Danihelka et al. (2022) Q-transform visit offset `c_visit` (default `50.0`).
    pub c_visit: f32,
    /// Standard Q-transform scale `c_scale` (default `1.0`).
    pub c_scale: f32,
    /// Scale of Gumbel noise (`1.0` during exploration/training; `0.0` for deterministic greedy eval).
    pub gumbel_scale: f32,
}

impl Default for GumbelPuctConfig {
    fn default() -> Self {
        Self {
            sim_budget: 16,
            max_considered_actions: 16,
            c_visit: 50.0,
            c_scale: 1.0,
            gumbel_scale: 1.0,
        }
    }
}

/// Output of `GumbelPuct::search_root`.
#[derive(Debug, Clone)]
pub struct GumbelSearchResult {
    /// Selected root action index (`None` iff all actions were masked / dead subtree).
    pub best_action: Option<usize>,
    /// Improved policy target `pi_Gumbel(. | s, g)` over all actions (sums to 1 over legal actions;
    /// 0 for masked actions). Directly feeds `D_KL(pi_Gumbel || pi_theta)`.
    pub pi_gumbel: Vec<f32>,
    /// Completed Q-values `completed_q[a]` for each action (`v_mix` for unvisited legal actions).
    pub completed_q: Vec<f32>,
    /// Root visit counts `N(a)` allocated by Sequential Halving.
    pub visits: Vec<u32>,
    /// Empirical mean Q-values `Q(a)` for visited actions (0.0 if unvisited).
    pub mean_q: Vec<f32>,
    /// Mixed root value estimate `v_mix`.
    pub v_mix: f32,
    /// Total simulations executed (`<= sim_budget`).
    pub total_sims: usize,
}

/// Closed-Loop Gumbel-PUCT planner (stateless config wrapper).
#[derive(Debug, Clone, Copy)]
pub struct GumbelPuct {
    pub config: GumbelPuctConfig,
}

impl GumbelPuct {
    pub fn new(config: GumbelPuctConfig) -> Self {
        Self { config }
    }

    /// Execute Gumbel-Top-k Sequential Halving PUCT at the root state `s`.
    ///
    /// - `log_prior`: `log P(a | s, g) = -d(a, g) + ell_theta(a | s, g)`
    /// - `legal_mask`: `true` for legal unmasked actions (`false` for UNSAT-masked siblings)
    /// - `root_value`: network value estimate `V_theta(s, g) in (0, 1)`
    /// - `rng`: deterministic PRNG for Gumbel noise
    /// - `simulate`: closure invoked for each simulation of candidate action `a`, returning
    ///   backed-up value `v in [0, 1]` from the CoW state tree rollout/evaluation.
    pub fn search_root<F>(
        &self,
        log_prior: &[f32],
        legal_mask: &[bool],
        root_value: f32,
        rng: &mut DeterministicRng,
        mut simulate: F,
    ) -> GumbelSearchResult
    where
        F: FnMut(usize) -> f32,
    {
        assert_eq!(
            log_prior.len(),
            legal_mask.len(),
            "log_prior and legal_mask length mismatch"
        );
        let num_actions = log_prior.len();
        let legal_indices: Vec<usize> = (0..num_actions).filter(|&i| legal_mask[i]).collect();

        // Dead subtree / zero legal actions.
        if legal_indices.is_empty() {
            return GumbelSearchResult {
                best_action: None,
                pi_gumbel: vec![0.0; num_actions],
                completed_q: vec![0.0; num_actions],
                visits: vec![0; num_actions],
                mean_q: vec![0.0; num_actions],
                v_mix: 0.0,
                total_sims: 0,
            };
        }

        // Single legal action fast path.
        if legal_indices.len() == 1 {
            let a = legal_indices[0];
            let mut pi = vec![0.0f32; num_actions];
            pi[a] = 1.0;
            let mut visits = vec![0u32; num_actions];
            let mut mean_q = vec![0.0f32; num_actions];
            let mut completed_q = vec![0.0f32; num_actions];
            let mut total_sims = 0usize;
            if self.config.sim_budget > 0 {
                let v = simulate(a).clamp(0.0, 1.0);
                visits[a] = 1;
                mean_q[a] = v;
                completed_q[a] = v;
                total_sims = 1;
            } else {
                completed_q[a] = root_value.clamp(0.0, 1.0);
            }
            let v_mix = completed_q[a];
            return GumbelSearchResult {
                best_action: Some(a),
                pi_gumbel: pi,
                completed_q,
                visits,
                mean_q,
                v_mix,
                total_sims,
            };
        }

        // 1. Sample Gumbel noise for each legal action and pick Top-m candidates.
        let mut gumbel = vec![0.0f32; num_actions];
        for &a in &legal_indices {
            gumbel[a] = if self.config.gumbel_scale > 0.0 {
                rng.sample_gumbel() * self.config.gumbel_scale
            } else {
                0.0
            };
        }

        let sim_budget = self.config.sim_budget.max(1);
        let m = self
            .config
            .max_considered_actions
            .max(1)
            .min(legal_indices.len())
            .min(sim_budget);

        let mut candidates = legal_indices.clone();
        candidates.sort_by(|&a, &b| {
            let sa = gumbel[a] + log_prior[a];
            let sb = gumbel[b] + log_prior[b];
            sb.total_cmp(&sa)
        });
        candidates.truncate(m);

        // 2. Sequential Halving across ceil(log2(m)) phases.
        let mut visits = vec![0u32; num_actions];
        let mut value_sums = vec![0.0f32; num_actions];
        let mut remaining_budget = sim_budget;
        let mut total_sims = 0usize;
        let total_phases = ceil_log2(m).max(1);

        let mut active = candidates;
        while active.len() > 1 && remaining_budget > 0 {
            let k = active.len();
            // Danihelka et al. (2022) per-phase allocation: floor(N / (log2(m) * |active|))
            let visits_per_cand = (sim_budget / (total_phases * k)).max(1);
            for _ in 0..visits_per_cand {
                for &a in &active {
                    if remaining_budget == 0 {
                        break;
                    }
                    let v = simulate(a).clamp(0.0, 1.0);
                    visits[a] += 1;
                    value_sums[a] += v;
                    remaining_budget -= 1;
                    total_sims += 1;
                }
                if remaining_budget == 0 {
                    break;
                }
            }

            let max_n = visits.iter().copied().max().unwrap_or(0) as f32;
            let sigma_scale = (self.config.c_visit + max_n) * self.config.c_scale;
            active.sort_by(|&a, &b| {
                let qa = if visits[a] > 0 {
                    value_sums[a] / (visits[a] as f32)
                } else {
                    root_value
                };
                let qb = if visits[b] > 0 {
                    value_sums[b] / (visits[b] as f32)
                } else {
                    root_value
                };
                let sa = gumbel[a] + log_prior[a] + sigma_scale * qa;
                let sb = gumbel[b] + log_prior[b] + sigma_scale * qb;
                sb.total_cmp(&sa)
            });

            let next_len = (k / 2).max(1);
            active.truncate(next_len);
        }

        // Spend any leftover budget (from integer floor division) on the surviving finalist.
        while remaining_budget > 0 && !active.is_empty() {
            let a = active[0];
            let v = simulate(a).clamp(0.0, 1.0);
            visits[a] += 1;
            value_sums[a] += v;
            remaining_budget -= 1;
            total_sims += 1;
        }

        // 3. Compute completed Q-values and improved policy pi_Gumbel (Danihelka et al. Eq. 10-11).
        let (pi_gumbel, completed_q, mean_q, v_mix) = compute_improved_policy(
            log_prior,
            legal_mask,
            &visits,
            &value_sums,
            root_value.clamp(0.0, 1.0),
            self.config.c_visit,
            self.config.c_scale,
        );

        let max_n = visits.iter().copied().max().unwrap_or(0) as f32;
        let sigma_scale = (self.config.c_visit + max_n) * self.config.c_scale;
        let best_action = active
            .iter()
            .copied()
            .max_by(|&a, &b| {
                let sa = gumbel[a] + log_prior[a] + sigma_scale * completed_q[a];
                let sb = gumbel[b] + log_prior[b] + sigma_scale * completed_q[b];
                sa.total_cmp(&sb)
            });

        GumbelSearchResult {
            best_action,
            pi_gumbel,
            completed_q,
            visits,
            mean_q,
            v_mix,
            total_sims,
        }
    }

    /// Non-root interior tree node selection rule from Danihelka et al. (2022) Eq. 14:
    /// `argmax_{a in L} (pi_improved(a) - N(a) / (1 + sum_b N(b)))`.
    pub fn select_interior_action(
        &self,
        log_prior: &[f32],
        legal_mask: &[bool],
        visits: &[u32],
        value_sums: &[f32],
        node_value: f32,
    ) -> Option<usize> {
        let (pi_improved, _, _, _) = compute_improved_policy(
            log_prior,
            legal_mask,
            visits,
            value_sums,
            node_value.clamp(0.0, 1.0),
            self.config.c_visit,
            self.config.c_scale,
        );
        let total_visits: u32 = visits.iter().copied().sum();
        let denom = 1.0 + (total_visits as f32);

        (0..log_prior.len())
            .filter(|&a| legal_mask[a])
            .max_by(|&a, &b| {
                let sa = pi_improved[a] - (visits[a] as f32) / denom;
                let sb = pi_improved[b] - (visits[b] as f32) / denom;
                sa.total_cmp(&sb)
            })
    }
}

/// Compute `(pi_gumbel, completed_q, mean_q, v_mix)` using Danihelka et al. (2022)
/// completed Q-values and monotonic policy improvement transform.
pub fn compute_improved_policy(
    log_prior: &[f32],
    legal_mask: &[bool],
    visits: &[u32],
    value_sums: &[f32],
    node_value: f32,
    c_visit: f32,
    c_scale: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32) {
    let n = log_prior.len();
    let prior_pi = masked_softmax(log_prior, legal_mask);
    let mut mean_q = vec![0.0f32; n];
    let mut total_visits = 0u32;
    let mut max_visits = 0u32;
    let mut visited_pi_sum = 0.0f32;
    let mut visited_pi_q_sum = 0.0f32;

    for a in 0..n {
        if !legal_mask[a] {
            continue;
        }
        let na = visits[a];
        if na > 0 {
            let qa = value_sums[a] / (na as f32);
            mean_q[a] = qa;
            total_visits += na;
            if na > max_visits {
                max_visits = na;
            }
            visited_pi_sum += prior_pi[a];
            visited_pi_q_sum += prior_pi[a] * qa;
        }
    }

    let v_mix = if total_visits > 0 && visited_pi_sum > 1e-12 {
        let weighted_q = visited_pi_q_sum / visited_pi_sum;
        (node_value + (total_visits as f32) * weighted_q) / (1.0 + total_visits as f32)
    } else {
        node_value
    };

    let mut completed_q = vec![0.0f32; n];
    let sigma_scale = (c_visit + max_visits as f32) * c_scale;
    let mut improved_logits = vec![f32::NEG_INFINITY; n];

    for a in 0..n {
        if !legal_mask[a] {
            continue;
        }
        let cq = if visits[a] > 0 { mean_q[a] } else { v_mix };
        completed_q[a] = cq;
        improved_logits[a] = log_prior[a] + sigma_scale * cq;
    }

    let pi_gumbel = masked_softmax(&improved_logits, legal_mask);
    (pi_gumbel, completed_q, mean_q, v_mix)
}

/// Numerically stable softmax restricted to entries with `mask[i] == true`.
pub fn masked_softmax(logits: &[f32], mask: &[bool]) -> Vec<f32> {
    let n = logits.len();
    let mut out = vec![0.0f32; n];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..n {
        if mask[i] && logits[i] > max_l {
            max_l = logits[i];
        }
    }
    if !max_l.is_finite() {
        return out;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        if mask[i] {
            let e = (logits[i] - max_l).exp();
            out[i] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for i in 0..n {
            if mask[i] {
                out[i] *= inv;
            }
        }
    }
    out
}

#[inline]
fn ceil_log2(x: usize) -> usize {
    if x <= 1 {
        return 0;
    }
    (usize::BITS - (x - 1).leading_zeros()) as usize
}
