//! UCB1 + RAW-priority + AFLFast rare-edge bandit scheduler over `(SnapshotId, FuncSelector)`.

use rustc_hash::FxHashMap;

use crate::guide::RawSlice;
use crate::rng::Rng;
use crate::vm::snapshot::SnapshotId;

/// Arm identity: `(state_snapshot_id, function_selector)`.
pub type ArmKey = (SnapshotId, u32);

#[derive(Clone, Copy, Debug)]
pub struct ArmStats {
    pub pulls: u64,
    pub total_reward: f64,
    pub raw_priority: f32,
    pub depth: u8,
    pub best_fitness: f32,
}

impl ArmStats {
    pub fn new(raw_priority: f32, depth: u8) -> Self {
        Self {
            pulls: 0,
            total_reward: 0.0,
            raw_priority,
            depth,
            best_fitness: f32::INFINITY,
        }
    }

    /// UCB1-Tuned score weighted by static RAW priority and depth discount.
    #[inline]
    pub fn ucb_score(&self, total_pulls: u64, exploration_c: f64) -> f64 {
        let depth_discount = 1.0 / (1.0 + 0.35 * f64::from(self.depth));
        let raw_w = f64::from(self.raw_priority.max(0.1));
        if self.pulls == 0 {
            return 1e6 * raw_w * depth_discount;
        }
        let mean = self.total_reward / (self.pulls as f64);
        let explore = exploration_c
            * (((total_pulls.max(2) as f64).ln()) / ((self.pulls + 1) as f64)).sqrt();
        // AFLFast-style progress bonus when close to target.
        let prox_bonus = if self.best_fitness.is_finite() {
            1.0 / (1.0 + f64::from(self.best_fitness))
        } else {
            0.0
        };
        (mean + 0.5 * prox_bonus + explore * raw_w) * depth_discount
    }
}

/// Multi-armed bandit allocating fuzzing energy across `(SnapshotId, FuncSelector)` arms.
#[derive(Clone, Debug)]
pub struct UcbBandit {
    arms: Vec<(ArmKey, ArmStats)>,
    index: FxHashMap<ArmKey, usize>,
    total_pulls: u64,
    exploration_c: f64,
}

impl Default for UcbBandit {
    fn default() -> Self {
        Self::new(1.414)
    }
}

impl UcbBandit {
    pub fn new(exploration_c: f64) -> Self {
        Self {
            arms: Vec::new(),
            index: FxHashMap::default(),
            total_pulls: 0,
            exploration_c,
        }
    }

    /// Registers `(snapshot_id, selector)` if not already present.
    pub fn register_arm(&mut self, key: ArmKey, depth: u8, raw_slice: &RawSlice) {
        if self.index.contains_key(&key) {
            return;
        }
        let prio = raw_slice.writer_priority(key.1);
        let idx = self.arms.len();
        self.arms.push((key, ArmStats::new(prio, depth)));
        self.index.insert(key, idx);
    }

    /// Registers the target selector + all RAW-slice writers for a newly admitted snapshot.
    pub fn register_snapshot_arms(
        &mut self,
        snapshot_id: SnapshotId,
        depth: u8,
        max_steps: usize,
        raw_slice: &RawSlice,
        extra_selectors: &[u32],
    ) {
        // Always allow firing the target selector from any snapshot.
        self.register_arm((snapshot_id, raw_slice.target_selector), depth, raw_slice);
        // Only register setup writers if we still have step depth budget remaining.
        if usize::from(depth) + 1 < max_steps {
            for &w in &raw_slice.ranked_writers {
                self.register_arm((snapshot_id, w), depth, raw_slice);
            }
            for &sel in extra_selectors {
                self.register_arm((snapshot_id, sel), depth, raw_slice);
            }
        }
    }

    /// Selects the highest-UCB arm (with tiny deterministic tie-breaking jitter via `rng`).
    pub fn select(&self, rng: &mut Rng) -> Option<ArmKey> {
        if self.arms.is_empty() {
            return None;
        }
        // Small epsilon-greedy exploration (5%) to prevent starvation.
        if rng.coin(1, 20) {
            let idx = rng.below_usize(self.arms.len());
            return Some(self.arms[idx].0);
        }
        let mut best_key = self.arms[0].0;
        let mut best_score = f64::NEG_INFINITY;
        for &(key, stats) in &self.arms {
            let score = stats.ucb_score(self.total_pulls, self.exploration_c);
            if score > best_score {
                best_score = score;
                best_key = key;
            }
        }
        Some(best_key)
    }

    /// Updates arm reward statistics after a run or micro-epoch.
    pub fn record_outcome(&mut self, key: ArmKey, pulls: u64, reward: f64, best_fitness: f32) {
        self.total_pulls = self.total_pulls.saturating_add(pulls);
        if let Some(&idx) = self.index.get(&key) {
            let s = &mut self.arms[idx].1;
            s.pulls = s.pulls.saturating_add(pulls);
            s.total_reward += reward;
            if best_fitness < s.best_fitness {
                s.best_fitness = best_fitness;
            }
        }
    }

    pub fn arm_count(&self) -> usize {
        self.arms.len()
    }
}
