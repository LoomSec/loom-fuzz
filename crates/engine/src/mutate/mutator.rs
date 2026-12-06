//! Taint-scoped, ABI-aware, and `msg.value`-aware transaction mutator.

use alloy_primitives::U256;
use std::collections::BTreeMap;

use crate::mutate::abi::{interesting_u256, mask_word_for_abi_type, random_calldata_for_schema};
use crate::mutate::pools::DynamicPools;
use crate::rng::Rng;
use crate::types::{AbiSchema, AbiType, TxStep};

/// Common ETH values (in wei) probed during `msg.value` mutation (covers fees like 0.5 ETH).
const ETH_VALUES: [u128; 10] = [
    0,
    1,
    1_000,
    1_000_000_000_000_000,      // 0.001 ETH
    10_000_000_000_000_000,     // 0.01 ETH
    100_000_000_000_000_000,    // 0.1 ETH
    500_000_000_000_000_000,    // 0.5 ETH
    1_000_000_000_000_000_000,  // 1 ETH
    5_000_000_000_000_000_000,  // 5 ETH
    10_000_000_000_000_000_000, // 10 ETH
];

/// Mutates a `TxStep` using dynamic pools, optional `AbiSchema`, and optional
/// taint word mask (`Some(mask)` focuses mutations on words affecting a stalled guard!).
pub fn mutate_step(
    parent: &TxStep,
    rng: &mut Rng,
    pools: &DynamicPools,
    schemas: &BTreeMap<u32, AbiSchema>,
    taint_mask: Option<u64>,
    snapshot_artifacts: &[U256],
) -> TxStep {
    let mut child = parent.clone();
    let sel = child.selector();

    // 1. Regenerate fresh ABI-structured calldata from schema (preserves nested offsets!).
    //    Use higher probability (35%) for nested Tuple/Array schemas (e.g. LiFi SwapData[], DePayRouter).
    if let Some(schema) = schemas.get(&sel) {
        let has_nested = schema.params.iter().any(|p| {
            matches!(p, AbiType::Tuple(_) | AbiType::Array(_) | AbiType::FixedArray(_, _))
        });
        let regen_num = if has_nested { 35 } else { 10 };
        if taint_mask.is_none() && rng.coin(regen_num, 100) {
            child.calldata = random_calldata_for_schema(schema, rng, pools);
            if schema.payable && rng.coin(1, 4) {
                child.value = sample_msg_value(rng, pools);
            }
            return child;
        }
    }

    // 2. Caller rotation (10% chance when multiple callers exist).
    if pools.callers.len() > 1 && rng.coin(1, 10) {
        child.caller = pools.callers[rng.below_usize(pools.callers.len())];
    }

    // 3. `msg.value` mutation (12% general, or 50% when tainted bit 63 is set!).
    let value_tainted = taint_mask.is_some_and(|m| (m & (1u64 << 63)) != 0);
    if (value_tainted && rng.coin(1, 2)) || rng.coin(3, 25) {
        child.value = mutate_msg_value(child.value, rng, pools);
        if value_tainted && rng.coin(1, 2) {
            return child;
        }
    }

    // 4. Select 1..=3 target argument words (respecting taint mask when present).
    let n_words = child.word_count().max(1);
    let k = if rng.coin(3, 4) {
        1
    } else {
        2 + rng.below_usize(2)
    };

    let schema_opt = schemas.get(&sel);
    for _ in 0..k {
        let word_idx = pick_word_index(n_words, taint_mask, rng);
        let cur = child.arg_word(word_idx);
        let param_ty = schema_opt.and_then(|s| param_type_at_word(s, word_idx));
        let is_address_slot = param_ty.is_some_and(|ty| matches!(ty, AbiType::Address))
            || (param_ty.is_none() && is_address_shaped(cur));
        let raw_next = if is_address_slot && !pools.addresses.is_empty() {
            mutate_address_word(cur, rng, pools, snapshot_artifacts)
        } else {
            mutate_word(cur, rng, pools, snapshot_artifacts)
        };
        // Enforce exact Solidity >=0.8 sub-256-bit ABI masking (`bool`, `uint64`, `int24`, `address`).
        let next = match param_ty {
            Some(ty) => mask_word_for_abi_type(raw_next, ty),
            None => raw_next,
        };
        child.set_arg_word(word_idx, next);
    }

    child
}

fn param_type_at_word(schema: &AbiSchema, word_idx: usize) -> Option<&AbiType> {
    let mut off = 0usize;
    for ty in &schema.params {
        let w = ty.head_words();
        if word_idx >= off && word_idx < off + w {
            return Some(ty);
        }
        off += w;
    }
    None
}

#[inline]
fn is_address_shaped(v: U256) -> bool {
    let max_addr = (U256::from(1u64) << 160) - U256::from(1u64);
    let min_addr = U256::from(1u64) << 96;
    v > min_addr && v <= max_addr
}

/// Schema-aware address word mutator: avoids generating thousands of nonexistent random
/// 20-byte addresses that trigger RPC `-32029` rate-limit storms in fork mode!
fn mutate_address_word(
    cur: U256,
    rng: &mut Rng,
    pools: &DynamicPools,
    snapshot_artifacts: &[U256],
) -> U256 {
    let roll = rng.below(100);
    // 82% draw directly from known/discovered/deployed/on-chain addresses.
    if roll < 82 {
        let addr = pools.addresses[rng.below_usize(pools.addresses.len())];
        return U256::from_be_slice(addr.as_slice());
    }
    // 10% try harvested snapshot artifacts (e.g. newly created pools/tokens).
    if roll < 92 && !snapshot_artifacts.is_empty() {
        let art = snapshot_artifacts[rng.below_usize(snapshot_artifacts.len())];
        let mask160 = (U256::from(1u64) << 160) - U256::from(1u64);
        return art & mask160;
    }
    // 6% try address-masked pool word (storage / cmp / static_dict).
    if roll < 98 || pools.fork_mode {
        if let Some(w) = pools.sample_word(rng) {
            let mask160 = (U256::from(1u64) << 160) - U256::from(1u64);
            let candidate = w & mask160;
            if !pools.fork_mode || is_address_shaped(candidate) {
                return candidate;
            }
        }
        let addr = pools.addresses[rng.below_usize(pools.addresses.len())];
        return U256::from_be_slice(addr.as_slice());
    }
    // Offline-only 2% random exploration.
    cur ^ (U256::from(1u64) << (rng.below(160) as usize))
}

fn pick_word_index(n_words: usize, taint_mask: Option<u64>, rng: &mut Rng) -> usize {
    if let Some(mask) = taint_mask {
        let arg_mask = mask & !(1u64 << 63);
        if arg_mask != 0 && rng.coin(4, 5) {
            let count = arg_mask.count_ones() as usize;
            let mut pick = rng.below_usize(count);
            let mut m = arg_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                if pick == 0 {
                    return idx;
                }
                pick -= 1;
                m &= m - 1;
            }
        }
    }
    rng.below_usize(n_words)
}

fn mutate_word(cur: U256, rng: &mut Rng, pools: &DynamicPools, snapshot_artifacts: &[U256]) -> U256 {
    let roll = rng.below(100);
    // High-priority causal artifact binding: bind producer RETURN/LOG/LP-balance artifacts
    // (e.g. `depositId = 15328`, acquired token balance) directly into consumer slots!
    if roll < 32 && !snapshot_artifacts.is_empty() {
        let base = snapshot_artifacts[rng.below_usize(snapshot_artifacts.len())];
        return match rng.below(5) {
            0..=3 => base,
            _ => (base >> 1usize).max(U256::from(1u64)),
        };
    }
    if roll < 52 {
        // Pool injection (static_dict, cmp, keccak keys, storage, consts, timestamp).
        if let Some(w) = pools.sample_word(rng) {
            return w;
        }
    }
    if roll < 56 && !pools.addresses.is_empty() {
        // Known address injection (victim, responders, attackers, external tokens).
        let addr = pools.addresses[rng.below_usize(pools.addresses.len())];
        return U256::from_be_slice(addr.as_slice());
    }
    if roll < 70 {
        // ±1 / ±delta boundary perturbation.
        let delta = match rng.below(6) {
            0 => U256::from(1u64),
            1 => U256::from(2u64),
            2 => U256::from(5u64),
            3 => U256::from(100u64),
            4 => U256::from(40_005u64),
            _ => U256::from(1u64) << (rng.below(64) as usize),
        };
        return if rng.coin(1, 2) {
            cur.wrapping_add(delta)
        } else {
            cur.wrapping_sub(delta)
        };
    }
    if roll < 82 {
        // Bit flip / byte splice.
        let bit = rng.below(256) as usize;
        return cur ^ (U256::from(1u64) << bit);
    }
    if roll < 92 {
        // Proportional scaling (10%..1000%).
        const PCTS: [u64; 6] = [10, 25, 50, 100, 200, 500];
        let pct = PCTS[rng.below_usize(PCTS.len())];
        return if rng.coin(1, 2) {
            cur.wrapping_mul(U256::from(100 + pct)) / U256::from(100u64)
        } else {
            cur.wrapping_mul(U256::from(100u64)) / U256::from(100 + pct)
        };
    }
    interesting_u256(rng)
}

fn sample_msg_value(rng: &mut Rng, pools: &DynamicPools) -> U256 {
    if rng.coin(3, 5) {
        U256::from(ETH_VALUES[rng.below_usize(ETH_VALUES.len())])
    } else if let Some(w) = pools.cmp.sample(rng) {
        // Cap absurd huge cmp words to reasonable ETH (< 1000 ETH) when injecting into msg.value.
        let max_eth = U256::from(1_000u128 * 1_000_000_000_000_000_000u128);
        if *w <= max_eth {
            *w
        } else {
            U256::from(ETH_VALUES[rng.below_usize(ETH_VALUES.len())])
        }
    } else {
        U256::from(ETH_VALUES[rng.below_usize(ETH_VALUES.len())])
    }
}

fn mutate_msg_value(cur: U256, rng: &mut Rng, pools: &DynamicPools) -> U256 {
    match rng.below(4) {
        0..=1 => sample_msg_value(rng, pools),
        2 => {
            if rng.coin(1, 2) {
                cur.saturating_add(U256::from(1u64))
            } else {
                cur.saturating_sub(U256::from(1u64))
            }
        }
        _ => U256::ZERO,
    }
}
