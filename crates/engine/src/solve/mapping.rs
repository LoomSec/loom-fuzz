//! Exact Mapping Domain Inversion (zero random address guessing!).
//!
//! When a failing guard reads `SLOAD(victim, keccak256(k || base_slot))` (identified
//! statically via `SlotRoot::Mapping(base_slot)` or dynamically via `KECCAK256` preimages),
//! evaluates the exact on-chain membership predicate `db.storage(victim, keccak256(k || base_slot)) != 0`
//! directly across all mined/known candidate keys `k`. Any verified `(k, val)` is a deterministic
//! $O(1)$ model injected directly into the tainted calldata slot (e.g., `NOON` `balanceOf[from] > 0`,
//! `rubic-proxy` `availableRouters[router] != 0`, `GuardBoundaryRouter` `services[service]`).

use alloy_primitives::{keccak256, Address, U256};

/// Computes Solidity's exact `keccak256(abi.encode(key, base_slot))` storage slot.
#[inline]
pub fn solidity_mapping_slot(key: U256, base_slot: U256) -> U256 {
    let mut preimage = [0u8; 64];
    preimage[0..32].copy_from_slice(&key.to_be_bytes::<32>());
    preimage[32..64].copy_from_slice(&base_slot.to_be_bytes::<32>());
    U256::from_be_bytes(keccak256(preimage).0)
}

/// Evaluates `read_storage(victim, keccak256(cand || base_slot)) != 0` across candidate keys
/// (bounded to `max_probes` to stay gentle on remote fork RPCs), returning all proven non-zero
/// `(key, stored_value)` pairs.
pub fn invert_mapping_domain<F>(
    victim: Address,
    base_slot: U256,
    candidates: &[U256],
    max_probes: usize,
    mut read_storage: F,
) -> Vec<(U256, U256)>
where
    F: FnMut(Address, U256) -> U256,
{
    let mut verified = Vec::new();
    for &key in candidates.iter().take(max_probes) {
        if key.is_zero() {
            continue;
        }
        let slot = solidity_mapping_slot(key, base_slot);
        let val = read_storage(victim, slot);
        if !val.is_zero() {
            verified.push((key, val));
            if verified.len() >= 8 {
                break;
            }
        }
    }
    verified
}
