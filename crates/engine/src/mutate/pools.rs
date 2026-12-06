//! Dynamic ring-buffer pools for comparison operands, storage, `KECCAK256` keys,
//! and runtime artifacts.
//!
//! Replaces the legacy frozen `BTreeSet` pools (which permanently dropped all new
//! discoveries after 256 items!). Ring-buffer eviction ensures fresh deep-branch
//! values always enter the mutation pool while maintaining O(1) dedup and bounded memory.

use alloy_primitives::{Address, B256, U256};
use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::Hash;

use crate::guide::raw::parse_keccak_slot_preimage;
use crate::inspect::fast::KeccakPreimage;
use crate::rng::Rng;
use crate::types::SlotRoot;

/// Fixed-capacity deduplicated ring buffer (never freezes!).
#[derive(Clone, Debug)]
pub struct RingPool<T: Eq + Hash + Clone> {
    items: Vec<T>,
    set: FxHashSet<T>,
    cap: usize,
    cursor: usize,
}

impl<T: Eq + Hash + Clone> RingPool<T> {
    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            items: Vec::with_capacity(cap.min(256)),
            set: FxHashSet::default(),
            cap,
            cursor: 0,
        }
    }

    /// Inserts `item` if not already present, evicting the oldest slot at `cursor` if full.
    #[inline]
    pub fn insert(&mut self, item: T) -> bool {
        if self.set.contains(&item) {
            return false;
        }
        if self.items.len() < self.cap {
            self.set.insert(item.clone());
            self.items.push(item);
        } else {
            let old = std::mem::replace(&mut self.items[self.cursor], item.clone());
            self.set.remove(&old);
            self.set.insert(item);
            self.cursor = (self.cursor + 1) % self.cap;
        }
        true
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }

    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> Option<&T> {
        if self.items.is_empty() {
            None
        } else {
            Some(&self.items[rng.below_usize(self.items.len())])
        }
    }
}

/// Complete dynamic feedback pools held per worker and synced across epochs.
#[derive(Clone, Debug)]
pub struct DynamicPools {
    /// High-priority static dictionary (from `loom-evm` IR / user `--dict-word`).
    pub static_dict: Vec<U256>,
    /// Lower-priority bytecode PUSH immediates.
    pub consts: Vec<U256>,
    pub addresses: Vec<Address>,
    pub callers: Vec<Address>,
    pub block_timestamp: u64,
    /// When `true` (live fork mode), address mutations draw from known/discovered
    /// addresses rather than random 20-byte bitflips that hammer RPC endpoints.
    pub fork_mode: bool,
    pub cmp: RingPool<U256>,
    pub storage: RingPool<(U256, U256)>,
    pub artifacts: RingPool<U256>,
    /// Recorded `KECCAK256` mapping keys indexed by `base_slot`.
    pub keccak_by_base: FxHashMap<U256, RingPool<U256>>,
    pub keccak_keys: RingPool<U256>,
    /// Digest -> `(SlotRoot, Option<key>)` cache for fast `SSTORE` slot classification.
    pub digest_to_slot: FxHashMap<B256, (SlotRoot, Option<U256>)>,
}

impl DynamicPools {
    pub fn new(
        static_dict: Vec<U256>,
        consts: Vec<U256>,
        mut addresses: Vec<Address>,
        callers: Vec<Address>,
        block_timestamp: u64,
    ) -> Self {
        // Promote 160-bit address-shaped words from `static_dict` into `addresses` automatically!
        let max_addr = (U256::from(1u64) << 160) - U256::from(1u64);
        let min_addr = U256::from(1u64) << 64;
        for &w in &static_dict {
            if w > min_addr && w <= max_addr {
                let bytes = w.to_be_bytes::<32>();
                let a = Address::from_slice(&bytes[12..32]);
                if !addresses.contains(&a) {
                    addresses.push(a);
                }
            }
        }
        Self {
            static_dict,
            consts,
            addresses,
            callers,
            block_timestamp,
            fork_mode: false,
            cmp: RingPool::with_capacity(1024),
            storage: RingPool::with_capacity(512),
            artifacts: RingPool::with_capacity(256),
            keccak_by_base: FxHashMap::default(),
            keccak_keys: RingPool::with_capacity(512),
            digest_to_slot: FxHashMap::default(),
        }
    }

    /// Absorbs runtime observations from a `FastInspector` run.
    pub fn absorb_observations(
        &mut self,
        cmp_obs: &[[U256; 2]],
        sload_obs: &[(U256, U256)],
        keccak_obs: &[KeccakPreimage],
        artifacts: &[U256],
    ) {
        for &[a, b] in cmp_obs {
            if !a.is_zero() {
                self.cmp.insert(a);
            }
            if !b.is_zero() {
                self.cmp.insert(b);
            }
        }
        for &kv in sload_obs {
            self.storage.insert(kv);
            if !kv.1.is_zero() {
                self.cmp.insert(kv.1);
                // Harvest on-chain stored contract/owner/token addresses into `addresses`!
                let max_addr = (U256::from(1u64) << 160) - U256::from(1u64);
                let min_addr = U256::from(1u64) << 96;
                if kv.1 > min_addr && kv.1 <= max_addr && self.addresses.len() < 128 {
                    let b = kv.1.to_be_bytes::<32>();
                    let a = Address::from_slice(&b[12..32]);
                    if !self.addresses.contains(&a) {
                        self.addresses.push(a);
                    }
                }
            }
        }
        for kp in keccak_obs {
            if let Some((root, key_opt)) = parse_keccak_slot_preimage(&kp.preimage) {
                if self.digest_to_slot.len() < 4096 {
                    self.digest_to_slot.insert(kp.digest, (root, key_opt));
                }
                if let (SlotRoot::Mapping(base), Some(key)) = (root, key_opt) {
                    if !key.is_zero() {
                        self.keccak_keys.insert(key);
                        self.keccak_by_base
                            .entry(base)
                            .or_insert_with(|| RingPool::with_capacity(64))
                            .insert(key);
                    }
                }
            }
        }
        for &art in artifacts {
            if !art.is_zero() {
                self.artifacts.insert(art);
            }
        }
    }

    /// Feeds revert-site diagnostic observations (`SLOAD` values, failing external `CALL`
    /// targets/revert data, last pre-revert `CMP` operands, and responder priority) back
    /// into the mutation pools.
    pub fn absorb_diagnostic_feedback(
        &mut self,
        diag: &crate::types::DiagnosticTrace,
        deployments: &[crate::types::Deployment],
    ) {
        // 1. Absorb all concrete `SLOAD` values (including live fork reads!) and packed addresses.
        for sr in &diag.storage_reads {
            self.storage.insert((sr.slot, sr.value));
            if !sr.value.is_zero() {
                self.cmp.insert(sr.value);
                for addr in crate::vm::extract_addresses_from_storage_word(sr.value) {
                    if !self.addresses.contains(&addr) && self.addresses.len() < 128 {
                        self.addresses.push(addr);
                    }
                }
            }
        }

        // 2. Absorb last pre-revert comparison operands (`a`, `b`, `b±1`).
        if let Some((_pc, a, b)) = diag.last_revert_cmp {
            if !a.is_zero() {
                self.cmp.insert(a);
            }
            if !b.is_zero() {
                self.cmp.insert(b);
                self.cmp.insert(b.wrapping_add(U256::from(1u64)));
                self.cmp.insert(b.wrapping_sub(U256::from(1u64)));
            }
        }

        // 3. Inspect failing external calls: harvest custom-error words & boost responders.
        let mut saw_failing_external_call = false;
        for c in &diag.calls {
            if !c.success {
                saw_failing_external_call = true;
                // Extract any 32-byte words from custom error / revert payload (after 4B selector).
                if c.output.len() >= 36 {
                    let mut off = 4usize;
                    while off + 32 <= c.output.len() && off < 164 {
                        let w = U256::from_be_slice(&c.output[off..off + 32]);
                        if !w.is_zero() {
                            self.cmp.insert(w);
                        }
                        off += 32;
                    }
                }
            }
        }

        // If an external call failed and responder contracts are deployed, ensure deployed
        // responder addresses appear with boosted priority in `self.addresses`.
        if saw_failing_external_call && !deployments.is_empty() {
            for dep in deployments {
                if self.addresses.len() < 128 {
                    self.addresses.insert(0, dep.address);
                }
            }
        }
    }

    /// Resolves a concrete storage slot `slot` into its canonical `SlotRoot` using recorded `KECCAK256` digests.
    pub fn classify_slot(&self, slot: U256) -> (SlotRoot, Option<U256>) {
        let digest = B256::from(slot.to_be_bytes::<32>());
        if let Some(&res) = self.digest_to_slot.get(&digest) {
            return res;
        }
        (SlotRoot::Scalar(slot), None)
    }

    /// Samples a high-value 256-bit word across all pools (static_dict, artifacts, keccak keys, cmp, storage, consts, timestamp).
    pub fn sample_word(&self, rng: &mut Rng) -> Option<U256> {
        let roll = rng.below(100);
        if roll < 22 && !self.static_dict.is_empty() {
            return Some(self.static_dict[rng.below_usize(self.static_dict.len())]);
        }
        if roll < 38 && !self.artifacts.is_empty() {
            return self.artifacts.sample(rng).copied();
        }
        if roll < 56 && !self.cmp.is_empty() {
            return self.cmp.sample(rng).copied();
        }
        if roll < 68 && !self.keccak_keys.is_empty() {
            return self.keccak_keys.sample(rng).copied();
        }
        if roll < 80 && !self.storage.is_empty() {
            return self.storage.sample(rng).map(|&(k, v)| {
                if rng.coin(9, 10) {
                    v
                } else {
                    k
                }
            });
        }
        if roll < 92 && !self.consts.is_empty() {
            return Some(self.consts[rng.below_usize(self.consts.len())]);
        }
        if roll < 98 && self.block_timestamp > 0 {
            let delta = match rng.below(6) {
                0 => 0u64,
                1 => 1,
                2 => 5,
                3 => 3600,
                4 => 40_005,
                _ => 86_400,
            };
            let ts = if rng.coin(4, 5) {
                self.block_timestamp.saturating_add(delta)
            } else {
                self.block_timestamp.saturating_sub(delta)
            };
            return Some(U256::from(ts));
        }
        self.cmp
            .sample(rng)
            .copied()
            .or_else(|| self.consts.first().copied())
    }
}

/// Scans bytecode PUSH1..PUSH32 immediates into a deduplicated constant vector.
pub fn extract_push_immediates(code: &[u8]) -> Vec<U256> {
    let mut set = FxHashSet::default();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < code.len() {
        let op = code[i];
        if (0x60..=0x7f).contains(&op) {
            let n = usize::from(op - 0x5f);
            let end = (i + 1 + n).min(code.len());
            let mut word = [0u8; 32];
            let imm = &code[i + 1..end];
            word[32 - imm.len()..].copy_from_slice(imm);
            let v = U256::from_be_bytes(word);
            if !v.is_zero() && set.insert(v) {
                out.push(v);
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}
