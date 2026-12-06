//! Copy-on-Write (CoW) EVM state snapshots (ItyFuzz-style).
//!
//! Instead of re-executing `[tx_0, ..., tx_{k-1}]` from genesis/fork on every
//! trial of `tx_k`, interesting post-transaction states are frozen as lightweight
//! immutable `Arc<StateDiff>` deltas containing ONLY modified accounts and slots.

use alloy_primitives::{Address, U256};
use revm::state::AccountInfo;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::types::{SlotRoot, TxStep};

/// Unique identifier for a snapshot in `SnapshotCorpus`.
pub type SnapshotId = u32;

/// Immutable delta of modified accounts and storage slots relative to `BaseState`.
#[derive(Clone, Debug, Default)]
pub struct StateDiff {
    /// Accounts created, mutated, or self-destructed (`None` = destroyed).
    pub accounts: FxHashMap<Address, Option<AccountInfo>>,
    /// Modified storage slots `(address, slot) -> value`.
    pub storage: FxHashMap<(Address, U256), U256>,
}

impl StateDiff {
    pub fn is_empty(&self) -> bool {
        self.accounts.is_empty() && self.storage.is_empty()
    }

    /// Computes a deterministic structural hash over storage slots in `filter`
    /// (or all modified slots if `filter` is empty) to deduplicate equivalent states.
    pub fn state_hash(&self, victim: Address, filter_slots: &[U256]) -> u64 {
        let mut h = rustc_hash::FxHasher::default();
        if !filter_slots.is_empty() {
            for &slot in filter_slots {
                if let Some(val) = self.storage.get(&(victim, slot)) {
                    slot.hash(&mut h);
                    val.hash(&mut h);
                }
            }
        } else {
            // Sort keys for order-independent hashing.
            let mut entries: SmallVec<[(&(Address, U256), &U256); 16]> =
                self.storage.iter().collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            for ((addr, slot), val) in entries {
                addr.hash(&mut h);
                slot.hash(&mut h);
                val.hash(&mut h);
            }
        }
        h.finish()
    }
}

/// One immutable stateful frontier node in the CoW snapshot tree.
#[derive(Clone, Debug)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub parent: Option<SnapshotId>,
    pub depth: u8,
    /// Exact sequence of transactions that produced this state from `BaseState`.
    pub prefix_txs: Arc<[TxStep]>,
    /// Cumulative delta relative to `BaseState` (O(1) overlay in `WorkerDb`).
    pub diff: Arc<StateDiff>,
    /// Canonical storage-slot roots modified along this path (for RAW guidance).
    pub mutated_slot_roots: SmallVec<[SlotRoot; 8]>,
    /// Concrete 32-byte artifacts harvested along this path (return words, log topics,
    /// created addresses, `KECCAK256` mapping keys written by `SSTORE`).
    pub artifacts: SmallVec<[U256; 16]>,
    /// Best continuous target fitness observed from this snapshot.
    pub min_target_dist: f32,
    /// Deduplication hash over RAW-relevant storage values.
    pub state_hash: u64,
    /// Cumulative `block.timestamp` advance (in seconds) relative to `EngineConfig::block_timestamp`.
    pub timestamp_offset: u64,
}

impl StateSnapshot {
    /// Root snapshot representing the unmodified `BaseState` (0 prior transactions).
    pub fn root() -> Self {
        Self {
            id: 0,
            parent: None,
            depth: 0,
            prefix_txs: Arc::from([]),
            diff: Arc::new(StateDiff::default()),
            mutated_slot_roots: SmallVec::new(),
            artifacts: SmallVec::new(),
            min_target_dist: f32::INFINITY,
            state_hash: 0,
            timestamp_offset: 0,
        }
    }
}
