//! Depth-`>= 2` Cross-Morphism Causal-Cone Hindsight Experience Replay (HER) Buffer.
//!
//! Strictly implements `docs/design.md` §6.4:
//! Generates pure binary (`z in {0.0, 1.0}`) training tuples exclusively from:
//! 1. Economic wins (`econ_win == true`) -> `(g = Econ, z = 1.0)`;
//! 2. Refuted dead subtrees / economic failures (`econ_win == false`) -> `(g = Econ, z = 0.0)`;
//! 3. **Depth-`>= 2` Cross-Morphism Causal-Cone HER**:
//!    For any frontier guard `g*` **first** flipped at step index `k >= 1` (depth `k + 1 >= 2`)
//!    that:
//!    - IS present in `depth1_unsat_cones` (provably UNSAT at depth 1 from `W_0`), AND
//!    - has a non-empty minimal UNSAT read cone `U = depth1_unsat_cones[g*]`, AND
//!    - whose strictly preceding prefix steps `0..k` wrote `>= 1` `SlotFamilyId` in `U`:
//!    relabel prefix steps `0..=k` with `(g = GoalSpec::Node(g*), z = 1.0)`.
//!
//! Strictly rejects depth-1 trivial flips (`k == 0`), guards absent from `depth1_unsat_cones`,
//! and non-causal flips where `writes(0..k) ∩ U == ∅`.

use crate::mpnn::{ActionTarget, GoalSpec, D_DYN_IN};
use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

pub type GuardNodeId = u32;
pub type SlotFamilyId = u32;

/// One decision step recorded along a state-tree trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeStep {
    /// Sparse dynamic state deltas `(node_idx, [f32; 12])` relative to `E_static`.
    pub state_delta: Vec<(u32, [f32; D_DYN_IN])>,
    /// Original goal conditioned on during search (typically `GoalSpec::Econ`).
    pub goal: GoalSpec,
    /// Legal actions available at this step.
    pub legal_actions: Vec<ActionTarget>,
    /// Day-0 structural hop distances `d_{H_lep(s)}(a, goal)` aligned with `legal_actions`.
    /// Empty means zero prior offset (`0.0` for all actions).
    pub prior_hop_distances: Vec<u32>,
    /// Improved Gumbel-PUCT policy distribution `pi_Gumbel(. | s, g)` aligned with `legal_actions`.
    pub pi_gumbel: Vec<f32>,
    /// Index into `legal_actions` of the concrete action executed at this step.
    pub action_taken: usize,
    /// `SlotFamilyId`s concretely written by this step's transition.
    pub writes_slots: Vec<SlotFamilyId>,
    /// `FrontierGuard` node IDs newly flipped to satisfied during this step.
    pub flipped_guards: Vec<GuardNodeId>,
}

/// Complete episode trajectory ingested into `HerReplayBuffer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeTrajectory {
    /// Identifier of the bundle / `StaticEmbedding` this episode ran on.
    pub bundle_id: u64,
    pub steps: Vec<EpisodeStep>,
    /// True iff `Delta V_net(W_0 -> W_T) - C_gas > 0` in raw `revm` (`phi_econ`).
    pub econ_win: bool,
    /// True if terminated in an algebraically refuted dead subtree (also labeled `z = 0.0`).
    pub refuted_dead_subtree: bool,
}

/// Provenance tag for a pure binary training tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SampleSource {
    /// Economic win `(g = Econ, z = 1.0)`.
    EconWin,
    /// Refuted dead subtree or economic failure `(g = Econ, z = 0.0)`.
    EconFail,
    /// Depth-`>= 2` cross-morphism causal-cone HER `(g = Node(guard_id), z = 1.0)`.
    HerDepthGe2 {
        guard_id: GuardNodeId,
        /// 1-based depth at which `guard_id` was first flipped (`>= 2`).
        flip_depth: usize,
    },
}

/// Pure binary `(z in {0.0, 1.0})` training tuple emitted by `HerReplayBuffer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingSample {
    pub bundle_id: u64,
    pub state_delta: Vec<(u32, [f32; D_DYN_IN])>,
    pub goal: GoalSpec,
    pub legal_actions: Vec<ActionTarget>,
    pub prior_hop_distances: Vec<u32>,
    pub pi_gumbel: Vec<f32>,
    /// Strictly `0.0` or `1.0` (zero magic reward-shaping weights!).
    pub target_z: f32,
    pub source: SampleSource,
}

/// Configuration for `HerReplayBuffer`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HerConfig {
    /// Maximum number of `TrainingSample`s retained in FIFO ring buffers.
    pub max_capacity: usize,
    /// When relabeling a prefix to a hindsight goal `Guard(g*)` different from the step's
    /// original rollout goal, replace `pi_gumbel` with a one-hot target on `action_taken`
    /// (`D_KL(delta_{a*} || pi_theta) = -ln pi_theta(a*)`, zero magic weights) so the policy
    /// learns the concrete action that achieved `g*`. Set `false` to retain `step.pi_gumbel`.
    pub relabel_policy_to_taken_action: bool,
}

impl Default for HerConfig {
    fn default() -> Self {
        Self {
            max_capacity: 65_536,
            relabel_policy_to_taken_action: true,
        }
    }
}

/// Telemetry returned by `HerReplayBuffer::ingest_episode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestStats {
    pub econ_win_samples: usize,
    pub econ_fail_samples: usize,
    pub her_accepted_guards: usize,
    pub her_samples: usize,
    pub rejected_depth1_trivial: usize,
    pub rejected_not_in_unsat_cones: usize,
    pub rejected_non_causal: usize,
}

/// Depth-`>= 2` Cross-Morphism Causal-Cone HER Replay Buffer.
#[derive(Debug, Clone)]
pub struct HerReplayBuffer {
    pub config: HerConfig,
    samples: VecDeque<TrainingSample>,
    total_econ_wins: usize,
    total_econ_fails: usize,
    total_her_samples: usize,
}

impl HerReplayBuffer {
    pub fn new(config: HerConfig) -> Self {
        Self {
            config,
            samples: VecDeque::with_capacity(config.max_capacity.min(4096)),
            total_econ_wins: 0,
            total_econ_fails: 0,
            total_her_samples: 0,
        }
    }

    pub fn with_capacity(max_capacity: usize) -> Self {
        Self::new(HerConfig {
            max_capacity,
            ..HerConfig::default()
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    #[inline]
    pub fn samples(&self) -> &VecDeque<TrainingSample> {
        &self.samples
    }

    #[inline]
    pub fn total_econ_wins(&self) -> usize {
        self.total_econ_wins
    }

    #[inline]
    pub fn total_econ_fails(&self) -> usize {
        self.total_econ_fails
    }

    #[inline]
    pub fn total_her_samples(&self) -> usize {
        self.total_her_samples
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }

    /// Ingest a trajectory episode using `depth1_unsat_cones` (mapping each guard provably
    /// UNSAT at depth 1 from `W_0` to its minimal UNSAT read cone `Vec<SlotFamilyId>`).
    pub fn ingest_episode(
        &mut self,
        episode: &EpisodeTrajectory,
        depth1_unsat_cones: &HashMap<GuardNodeId, Vec<SlotFamilyId>>,
    ) -> IngestStats {
        self.ingest_episode_with_goal_hops(episode, depth1_unsat_cones, None)
    }

    /// Variant of `ingest_episode` that optionally accepts per-guard hop distances
    /// `her_goal_hops(step_idx, guard_id) -> Vec<u32>` for relabeled HER samples.
    pub fn ingest_episode_with_goal_hops(
        &mut self,
        episode: &EpisodeTrajectory,
        depth1_unsat_cones: &HashMap<GuardNodeId, Vec<SlotFamilyId>>,
        her_goal_hops: Option<&dyn Fn(usize, GuardNodeId) -> Vec<u32>>,
    ) -> IngestStats {
        let mut stats = IngestStats::default();
        if episode.steps.is_empty() {
            return stats;
        }

        // 1 & 2. Primary economic win (z = 1.0) or refuted/failure (z = 0.0) tuples.
        let (econ_z, econ_source) = if episode.econ_win {
            (1.0f32, SampleSource::EconWin)
        } else {
            (0.0f32, SampleSource::EconFail)
        };

        for step in &episode.steps {
            self.push_sample(TrainingSample {
                bundle_id: episode.bundle_id,
                state_delta: step.state_delta.clone(),
                goal: GoalSpec::Econ,
                legal_actions: step.legal_actions.clone(),
                prior_hop_distances: step.prior_hop_distances.clone(),
                pi_gumbel: step.pi_gumbel.clone(),
                target_z: econ_z,
                source: econ_source,
            });
            if episode.econ_win {
                stats.econ_win_samples += 1;
                self.total_econ_wins += 1;
            } else {
                stats.econ_fail_samples += 1;
                self.total_econ_fails += 1;
            }
        }

        // 3. Depth >= 2 Cross-Morphism Causal-Cone HER.
        // Record the FIRST step index k at which each guard was flipped.
        let mut first_flip_step: Vec<(GuardNodeId, usize)> = Vec::new();
        let mut seen_guards: HashSet<GuardNodeId> = HashSet::new();
        for (k, step) in episode.steps.iter().enumerate() {
            for &g in &step.flipped_guards {
                if seen_guards.insert(g) {
                    first_flip_step.push((g, k));
                }
            }
        }

        // Prefix cumulative write sets: prefix_writes[k] = union_{t in 0..k} steps[t].writes_slots.
        let mut prefix_writes: Vec<HashSet<SlotFamilyId>> = Vec::with_capacity(episode.steps.len());
        let mut running_writes: HashSet<SlotFamilyId> = HashSet::new();
        for step in &episode.steps {
            prefix_writes.push(running_writes.clone());
            for &slot in &step.writes_slots {
                running_writes.insert(slot);
            }
        }

        for (guard_id, k) in first_flip_step {
            // Condition A: Depth >= 2 (0-indexed step k >= 1). Strictly reject k == 0!
            if k == 0 {
                stats.rejected_depth1_trivial += 1;
                continue;
            }

            // Condition B: Guard MUST be in depth1_unsat_cones with non-empty read cone U.
            let Some(unsat_read_cone) = depth1_unsat_cones.get(&guard_id) else {
                stats.rejected_not_in_unsat_cones += 1;
                continue;
            };
            if unsat_read_cone.is_empty() {
                stats.rejected_non_causal += 1;
                continue;
            }

            // Condition C: Strictly preceding prefix steps 0..k MUST write >= 1 SlotFamily in U.
            let written_before_k = &prefix_writes[k];
            let has_causal_write = unsat_read_cone
                .iter()
                .any(|slot| written_before_k.contains(slot));
            if !has_causal_write {
                stats.rejected_non_causal += 1;
                continue;
            }

            // Accepted! Relabel prefix steps 0..=k with (g = GoalSpec::Node(guard_id), z = 1.0).
            stats.her_accepted_guards += 1;
            let relabeled_goal = GoalSpec::Node(guard_id);
            for (t, step) in episode.steps[..=k].iter().enumerate() {
                let pi_target = if self.config.relabel_policy_to_taken_action
                    && step.goal != relabeled_goal
                    && step.action_taken < step.legal_actions.len()
                {
                    let mut one_hot = vec![0.0f32; step.legal_actions.len()];
                    one_hot[step.action_taken] = 1.0;
                    one_hot
                } else {
                    step.pi_gumbel.clone()
                };

                let hops = if let Some(ref f) = her_goal_hops {
                    f(t, guard_id)
                } else {
                    Vec::new()
                };

                self.push_sample(TrainingSample {
                    bundle_id: episode.bundle_id,
                    state_delta: step.state_delta.clone(),
                    goal: relabeled_goal,
                    legal_actions: step.legal_actions.clone(),
                    prior_hop_distances: hops,
                    pi_gumbel: pi_target,
                    target_z: 1.0,
                    source: SampleSource::HerDepthGe2 {
                        guard_id,
                        flip_depth: k + 1,
                    },
                });
                stats.her_samples += 1;
                self.total_her_samples += 1;
            }
        }

        stats
    }

    fn push_sample(&mut self, sample: TrainingSample) {
        if self.config.max_capacity == 0 {
            return;
        }
        while self.samples.len() >= self.config.max_capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    /// Sample a uniform mini-batch (with replacement) of references into the replay buffer.
    pub fn sample_batch<'a>(
        &'a self,
        batch_size: usize,
        rng: &mut DeterministicRng,
    ) -> Vec<&'a TrainingSample> {
        let n = self.samples.len();
        if n == 0 || batch_size == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let idx = rng.gen_range_usize(n);
            out.push(&self.samples[idx]);
        }
        out
    }

    /// Sample a class-balanced mini-batch drawing evenly across available positives (`z == 1.0`)
    /// and negatives (`z == 0.0`) so rare economic wins & HER unlocks are not drowned out.
    pub fn sample_balanced_batch<'a>(
        &'a self,
        batch_size: usize,
        rng: &mut DeterministicRng,
    ) -> Vec<&'a TrainingSample> {
        if self.samples.is_empty() || batch_size == 0 {
            return Vec::new();
        }
        let mut pos_idx = Vec::new();
        let mut neg_idx = Vec::new();
        for (i, s) in self.samples.iter().enumerate() {
            if s.target_z > 0.5 {
                pos_idx.push(i);
            } else {
                neg_idx.push(i);
            }
        }
        if pos_idx.is_empty() || neg_idx.is_empty() {
            return self.sample_batch(batch_size, rng);
        }

        let pos_count = batch_size / 2;
        let neg_count = batch_size - pos_count;
        let mut out = Vec::with_capacity(batch_size);
        for _ in 0..pos_count {
            let idx = pos_idx[rng.gen_range_usize(pos_idx.len())];
            out.push(&self.samples[idx]);
        }
        for _ in 0..neg_count {
            let idx = neg_idx[rng.gen_range_usize(neg_idx.len())];
            out.push(&self.samples[idx]);
        }
        out
    }
}
