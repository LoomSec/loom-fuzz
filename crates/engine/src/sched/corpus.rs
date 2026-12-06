//! CoW `StateSnapshot` corpus with strict novelty & RAW-slice admission.

use alloy_primitives::U256;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::sync::Arc;

use crate::guide::RawSlice;
use crate::types::{DiagnosticTrace, SlotRoot, TxSequence, TxStep};
use crate::vm::snapshot::{SnapshotId, StateDiff, StateSnapshot};

const MAX_SNAPSHOTS: usize = 512;
const MAX_ENTRIES_PER_ARM: usize = 32;

/// One elite candidate input evaluated on a specific `StateSnapshot`.
#[derive(Clone, Debug)]
pub struct CorpusEntry {
    pub snapshot_id: SnapshotId,
    pub step: TxStep,
    pub fitness: f32,
    pub coverage_hash: u64,
    pub stall_count: u32,
    pub taint_mask: Option<u64>,
    pub best_miss_pc: Option<u32>,
}

/// Shared stateful corpus synchronized across worker micro-epochs.
#[derive(Debug)]
pub struct SnapshotCorpus {
    pub snapshots: Vec<StateSnapshot>,
    pub seen_state_hashes: FxHashSet<u64>,
    pub path_freq: FxHashMap<u64, u32>,
    pub entries_by_arm: FxHashMap<(SnapshotId, u32), Vec<CorpusEntry>>,
    pub best_fitness: f32,
    pub best_sequence: Option<TxSequence>,
    pub best_trace: Option<DiagnosticTrace>,
    pub reached: bool,
    pub confirmed: bool,
    pub runs_to_confirm: Option<u64>,
}

impl Default for SnapshotCorpus {
    fn default() -> Self {
        Self::new()
    }
}

impl SnapshotCorpus {
    pub fn new() -> Self {
        let mut seen_state_hashes = FxHashSet::default();
        seen_state_hashes.insert(0);
        Self {
            snapshots: vec![StateSnapshot::root()],
            seen_state_hashes,
            path_freq: FxHashMap::default(),
            entries_by_arm: FxHashMap::default(),
            best_fitness: f32::INFINITY,
            best_sequence: None,
            best_trace: None,
            reached: false,
            confirmed: false,
            runs_to_confirm: None,
        }
    }

    pub fn snapshot(&self, id: SnapshotId) -> &StateSnapshot {
        &self.snapshots[id as usize]
    }

    /// Reconstructs the full replayable `TxSequence` for `(snapshot_id, step)`.
    pub fn full_sequence(&self, snapshot_id: SnapshotId, step: TxStep) -> TxSequence {
        let snap = self.snapshot(snapshot_id);
        let mut steps = Vec::with_capacity(snap.prefix_txs.len() + 1);
        steps.extend_from_slice(&snap.prefix_txs);
        steps.push(step);
        TxSequence { steps }
    }

    /// Records path execution frequency for AFLFast rare-edge energy scheduling.
    pub fn record_path_hit(&mut self, cov_hash: u64) -> u32 {
        let count = self.path_freq.entry(cov_hash).or_insert(0);
        *count = count.saturating_add(1);
        *count
    }

    /// Inserts an evaluated candidate into its `(snapshot_id, selector)` arm if it improves
    /// fitness or discovers a novel coverage path. Returns `true` if admitted.
    pub fn insert_entry(&mut self, entry: CorpusEntry) -> bool {
        let freq = self.record_path_hit(entry.coverage_hash);
        let key = (entry.snapshot_id, entry.step.selector());
        let list = self.entries_by_arm.entry(key).or_default();

        // Deduplicate by exact calldata + value + caller.
        if let Some(existing) = list.iter_mut().find(|e| e.step == entry.step) {
            if entry.fitness < existing.fitness {
                existing.fitness = entry.fitness;
                existing.stall_count = 0;
            }
            return false;
        }

        let dominated = list.len() >= MAX_ENTRIES_PER_ARM
            && freq > 1
            && list.last().is_some_and(|worst| entry.fitness >= worst.fitness);
        if dominated {
            return false;
        }

        list.push(entry);
        list.sort_by(|a, b| a.fitness.total_cmp(&b.fitness));
        if list.len() > MAX_ENTRIES_PER_ARM {
            list.truncate(MAX_ENTRIES_PER_ARM);
        }
        true
    }

    /// Strict snapshot admission policy preventing state-space explosion:
    /// Admits a post-tx state as a new CoW `StateSnapshot` ONLY IF:
    /// 1. `parent.depth + 1 < max_steps` and `snapshots.len() < MAX_SNAPSHOTS`,
    /// 2. `state_hash` is strictly novel, AND
    /// 3. It either mutates a slot in `raw_slice.relevant_slots`, strictly improves fitness,
    ///    or discovers a novel coverage path with non-empty storage writes.
    #[allow(clippy::too_many_arguments)]
    pub fn try_admit_snapshot(
        &mut self,
        parent_id: SnapshotId,
        tx: TxStep,
        diff: StateDiff,
        mutated_slot_roots: SmallVec<[SlotRoot; 8]>,
        new_artifacts: SmallVec<[U256; 16]>,
        fitness: f32,
        is_novel_cov: bool,
        state_hash: u64,
        max_steps: usize,
        raw_slice: &RawSlice,
    ) -> Option<SnapshotId> {
        if self.snapshots.len() >= MAX_SNAPSHOTS || diff.is_empty() {
            return None;
        }
        let parent = self.snapshots[parent_id as usize].clone();
        let next_depth = parent.depth.saturating_add(1);
        if usize::from(next_depth) >= max_steps {
            return None;
        }
        if !self.seen_state_hashes.insert(state_hash) {
            return None;
        }

        let touches_raw = mutated_slot_roots
            .iter()
            .any(|r| raw_slice.is_relevant_slot(*r));
        let improves_dist = fitness < parent.min_target_dist;
        if !touches_raw && !improves_dist && !is_novel_cov {
            return None;
        }

        let id = self.snapshots.len() as SnapshotId;
        let mut prefix = Vec::with_capacity(parent.prefix_txs.len() + 1);
        prefix.extend_from_slice(&parent.prefix_txs);
        prefix.push(tx);

        // Inherit parent artifacts + append newly harvested return/log/keccak IDs.
        let mut artifacts = parent.artifacts.clone();
        for a in new_artifacts {
            if !a.is_zero() && !artifacts.contains(&a) && artifacts.len() < 16 {
                artifacts.push(a);
            }
        }
        let mut roots = parent.mutated_slot_roots.clone();
        for r in mutated_slot_roots {
            if !roots.contains(&r) && roots.len() < 8 {
                roots.push(r);
            }
        }

        self.snapshots.push(StateSnapshot {
            id,
            parent: Some(parent_id),
            depth: next_depth,
            prefix_txs: Arc::from(prefix),
            diff: Arc::new(diff),
            mutated_slot_roots: roots,
            artifacts,
            min_target_dist: fitness.min(parent.min_target_dist),
            state_hash,
            timestamp_offset: parent.timestamp_offset,
        });
        Some(id)
    }

    /// Admits a synthesized multi-step precondition chain (e.g. Uniswap V2 swap + approve)
    /// as a funded root-level `StateSnapshot` without consuming target RAW depth budget.
    pub fn admit_provisioned_snapshot(
        &mut self,
        parent_id: SnapshotId,
        chain: Vec<TxStep>,
        diff: StateDiff,
        artifacts: SmallVec<[U256; 16]>,
        state_hash: u64,
    ) -> Option<SnapshotId> {
        if self.snapshots.len() >= MAX_SNAPSHOTS || chain.is_empty() {
            return None;
        }
        if !self.seen_state_hashes.insert(state_hash) {
            return None;
        }
        let parent = self.snapshots[parent_id as usize].clone();
        let id = self.snapshots.len() as SnapshotId;
        let mut prefix = Vec::with_capacity(parent.prefix_txs.len() + chain.len());
        prefix.extend_from_slice(&parent.prefix_txs);
        prefix.extend(chain);
        let mut merged_artifacts = parent.artifacts.clone();
        for a in artifacts {
            if !a.is_zero() && !merged_artifacts.contains(&a) && merged_artifacts.len() < 16 {
                merged_artifacts.push(a);
            }
        }
        self.snapshots.push(StateSnapshot {
            id,
            parent: Some(parent_id),
            depth: parent.depth, // Precondition setup does not exhaust target RAW step budget!
            prefix_txs: Arc::from(prefix),
            diff: Arc::new(diff),
            mutated_slot_roots: parent.mutated_slot_roots,
            artifacts: merged_artifacts,
            min_target_dist: parent.min_target_dist,
            state_hash,
            timestamp_offset: parent.timestamp_offset,
        });
        Some(id)
    }

    /// Updates global best candidate if `fitness < best_fitness`.
    pub fn maybe_update_best(&mut self, fitness: f32, seq: TxSequence) {
        if fitness < self.best_fitness {
            self.best_fitness = fitness;
            self.best_sequence = Some(seq);
        }
    }
}
