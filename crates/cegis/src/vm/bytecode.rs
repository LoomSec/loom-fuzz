//! Pre-analyzed `BytecodeCache` and exact SMT-driven callback contract synthesis.
//!
//! ZERO hardcoded selectors (`token1`, `owner`, `onERC721Received`, etc.):
//! `materialize_callback_contract` compiles an exact minimal EVM runtime bytecode strictly
//! from the `QF_AUFBV` SMT model's solved callback return words $r_k^*$ and nested `Splice`
//! body transactions.

use alloy_primitives::{keccak256, Address, Bytes, B256, U256};
use dashmap::DashMap;
use revm::bytecode::Bytecode;

/// Thread-safe cache of pre-analyzed `revm::bytecode::Bytecode` keyed by codehash.
#[derive(Default)]
pub struct BytecodeCache {
    by_hash: DashMap<B256, Bytecode>,
}

impl BytecodeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_analyze(&self, raw: &[u8]) -> (B256, Bytecode) {
        if raw.is_empty() {
            return (revm::primitives::KECCAK_EMPTY, Bytecode::new());
        }
        let hash = keccak256(raw);
        if let Some(existing) = self.by_hash.get(&hash) {
            return (hash, existing.clone());
        }
        let analyzed = Bytecode::new_legacy(Bytes::copy_from_slice(raw));
        self.by_hash.insert(hash, analyzed.clone());
        (hash, analyzed)
    }

    pub fn insert_analyzed(&self, hash: B256, code: Bytecode) {
        self.by_hash.entry(hash).or_insert(code);
    }

    pub fn get(&self, hash: &B256) -> Option<Bytecode> {
        self.by_hash.get(hash).map(|r| r.clone())
    }
}

/// One nested inner call embedded inside an SMT-materialized `Splice` callback contract.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterializedInnerCall {
    pub target: Address,
    pub value: U256,
    pub calldata: Vec<u8>,
}

/// Compiles an exact minimal EVM callback runtime contract strictly from:
/// - `inner_calls`: nested `Splice` body calls executed once on first entry (guarded by slot `0xdead`),
/// - `selector_returns`: `(selector, word)` pairs solved by `QF_AUFBV` SMT,
/// - `fallback_return`: exact 256-bit word solved by SMT for unmatched/empty-calldata callbacks.
///
/// Zero hardcoded selectors or protocol heuristics.
pub fn materialize_callback_contract(
    inner_calls: &[MaterializedInnerCall],
    selector_returns: &[(u32, U256)],
    fallback_return: U256,
) -> Vec<u8> {
    let multi: Vec<(u32, Vec<U256>)> = selector_returns
        .iter()
        .map(|&(sel, val)| (sel, vec![val]))
        .collect();
    materialize_callback_contract_multiword(inner_calls, &multi, &[fallback_return])
}

/// Compiles an exact minimal EVM callback runtime contract supporting arbitrary multi-word
/// ABI returns per selector (`selector -> Vec<U256>`) and multi-word fallback returns.
pub fn materialize_callback_contract_multiword(
    inner_calls: &[MaterializedInnerCall],
    selector_returns: &[(u32, Vec<U256>)],
    fallback_return: &[U256],
) -> Vec<u8> {
    if inner_calls.is_empty() {
        materialize_callback_contract_staged(&[], selector_returns, fallback_return)
    } else {
        materialize_callback_contract_staged(&[inner_calls.to_vec()], selector_returns, fallback_return)
    }
}

/// Emits CODECOPY + CALL + revert-propagation bytecode for a sequence of `MaterializedInnerCall` items.
fn emit_inner_call_seq(
    code: &mut Vec<u8>,
    calls: &[MaterializedInnerCall],
    payload_patches: &mut Vec<(usize, Vec<u8>)>,
    revert_patches: &mut Vec<usize>,
) {
    for ic in calls {
        let len = ic.calldata.len().min(4096) as u16;
        if len > 0 {
            code.push(0x61); // PUSH2 len
            code.extend_from_slice(&len.to_be_bytes());
            code.push(0x61); // PUSH2 <payload_off>
            let patch_at = code.len();
            code.extend_from_slice(&[0x00, 0x00]);
            code.extend_from_slice(&[0x60, 0x00, 0x39]); // PUSH1 0; CODECOPY
            payload_patches.push((patch_at, ic.calldata[..len as usize].to_vec()));
        }
        // CALL(gas, target, value, 0, len, 0, 0)
        code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00]); // retSize=0, retOffset=0
        code.push(0x61);
        code.extend_from_slice(&len.to_be_bytes()); // argsSize
        code.extend_from_slice(&[0x60, 0x00]); // argsOffset=0
        if ic.value.is_zero() {
            code.extend_from_slice(&[0x60, 0x00]);
        } else {
            code.push(0x7f); // PUSH32 value
            code.extend_from_slice(&ic.value.to_be_bytes::<32>());
        }
        code.push(0x73); // PUSH20 target
        code.extend_from_slice(ic.target.as_slice());
        // GAS; CALL; ISZERO; PUSH2 <revert_bubble_pc>; JUMPI
        code.extend_from_slice(&[0x5a, 0xf1, 0x15, 0x61]);
        revert_patches.push(code.len());
        code.extend_from_slice(&[0x00, 0x00, 0x57]);
    }
}

/// Compiles an exact minimal EVM callback runtime contract supporting `N >= 1` sequential
/// or nested `Step::Splice` callback stages dispatched via a unified monotonic invocation counter
/// at storage slot `0xdead` (incremented before executing each stage so both sequential
/// and nested re-entrant splices execute in exact pre-order without infinite recursion),
/// with inner-call revert propagation and a 2300-gas ETH stipend guard.
pub fn materialize_callback_contract_staged(
    stages: &[Vec<MaterializedInnerCall>],
    selector_returns: &[(u32, Vec<U256>)],
    fallback_return: &[U256],
) -> Vec<u8> {
    let mut code = Vec::with_capacity(256);
    let mut payload_patches: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut patches_to_dispatch: Vec<usize> = Vec::new();
    let mut revert_patches: Vec<usize> = Vec::new();

    // 0. ETH stipend guard: `WETH.withdraw()` / `.transfer(amt)` forwards only 2,300 gas.
    //    If remaining gas < 5,000, immediately STOP (~18 gas) so plain ETH transfers to
    //    `callback_addr` succeed instead of OOG-reverting on `SLOAD(0xdead)` / `SSTORE`.
    //    Full-gas re-entrant `.call{value: x}("")` carries >> 5,000 gas and runs normally.
    code.extend_from_slice(&[
        0x61, 0x13, 0x88, // PUSH2 5000
        0x5a, // GAS
        0x10, // LT  (GAS < 5000)
        0x61, // PUSH2 <stipend_stop_pc>
    ]);
    let patch_stipend_stop = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI

    // 1. Unified staged dispatch for all N >= 1 (skip if all stages are empty):
    //    idx = SLOAD(0xdead); if idx < stages.len():
    //      SSTORE(0xdead, idx + 1); run stages[idx]; jump to dispatch_pc.
    let active_stages: &[Vec<MaterializedInnerCall>] =
        if stages.iter().any(|s| !s.is_empty()) {
            stages
        } else {
            &[]
        };
    if !active_stages.is_empty() {
        let n_stages = active_stages.len().min(64);
        // Load idx = SLOAD(0xdead)
        code.extend_from_slice(&[0x61, 0xde, 0xad, 0x54]);
        let mut stage_patches = Vec::with_capacity(n_stages);
        for i in 0..n_stages {
            code.extend_from_slice(&[0x80, 0x60, i as u8, 0x14, 0x61]); // DUP1; PUSH1 i; EQ; PUSH2 <stage_i>
            stage_patches.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
        }
        // Exhausted all stages: POP idx; JUMP dispatch_pc
        code.extend_from_slice(&[0x50, 0x61]);
        patches_to_dispatch.push(code.len());
        code.extend_from_slice(&[0x00, 0x00, 0x56]); // JUMP

        for (i, stage_calls) in active_stages.iter().take(n_stages).enumerate() {
            let st_pc = code.len() as u16;
            let p = stage_patches[i];
            code[p..p + 2].copy_from_slice(&st_pc.to_be_bytes());
            code.push(0x5b); // JUMPDEST
            code.push(0x50); // POP idx
            // SSTORE(0xdead, i + 1) BEFORE inner calls (enables nested re-entrant splices!)
            code.extend_from_slice(&[0x60, (i + 1) as u8, 0x61, 0xde, 0xad, 0x55]);
            emit_inner_call_seq(&mut code, stage_calls, &mut payload_patches, &mut revert_patches);
            code.push(0x61); // PUSH2 <dispatch_pc>
            patches_to_dispatch.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x56]); // JUMP
        }
    }

    // 2. Return dispatch section.
    let dispatch_pc = code.len() as u16;
    if !patches_to_dispatch.is_empty() {
        for p in patches_to_dispatch {
            code[p..p + 2].copy_from_slice(&dispatch_pc.to_be_bytes());
        }
        code.push(0x5b); // JUMPDEST
    }

    // Deduplicate selector_returns (last wins).
    let mut dedup: Vec<(u32, Vec<U256>)> = Vec::new();
    for (sel, words) in selector_returns {
        if let Some(ex) = dedup.iter_mut().find(|(s, _)| s == sel) {
            ex.1 = words.clone();
        } else if dedup.len() < 128 {
            dedup.push((*sel, words.clone()));
        }
    }

    if dedup.is_empty() {
        emit_return_words(&mut code, fallback_return);
    } else {
        // If CALLDATASIZE < 4 -> fallback_pc
        code.extend_from_slice(&[0x60, 0x04, 0x36, 0x10, 0x61]);
        let patch_fb = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57]);

        // Load selector = CALLDATALOAD(0) >> 224
        code.extend_from_slice(&[0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c]);

        let mut rule_patches = Vec::with_capacity(dedup.len());
        for (sel, _) in &dedup {
            code.push(0x80); // DUP1
            code.push(0x63); // PUSH4 sel
            code.extend_from_slice(&sel.to_be_bytes());
            code.push(0x14); // EQ
            code.push(0x61); // PUSH2 <handler>
            rule_patches.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x57]);
        }

        let fb_pc = code.len() as u16;
        code[patch_fb..patch_fb + 2].copy_from_slice(&fb_pc.to_be_bytes());
        code.push(0x5b); // JUMPDEST
        emit_return_words(&mut code, fallback_return);

        for (i, (_, words)) in dedup.iter().enumerate() {
            let h_pc = code.len() as u16;
            let p = rule_patches[i];
            code[p..p + 2].copy_from_slice(&h_pc.to_be_bytes());
            code.push(0x5b); // JUMPDEST
            emit_return_words(&mut code, words);
        }
    }

    // 3. Stipend STOP target (reached only when GAS < 5000).
    let stipend_stop_pc = code.len() as u16;
    code[patch_stipend_stop..patch_stipend_stop + 2]
        .copy_from_slice(&stipend_stop_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP

    // 4. Inner-call revert propagation target (bubbles exact child returndata using PUSH1 0
    //    rather than PUSH0 for full pre-Shanghai compatibility on 13M/16M blocks).
    if !revert_patches.is_empty() {
        let revert_bubble_pc = code.len() as u16;
        for p in revert_patches {
            code[p..p + 2].copy_from_slice(&revert_bubble_pc.to_be_bytes());
        }
        code.extend_from_slice(&[
            0x5b, // JUMPDEST
            0x3d, // RETURNDATASIZE
            0x60, 0x00, // PUSH1 0 (srcOffset)
            0x60, 0x00, // PUSH1 0 (destOffset)
            0x3e, // RETURNDATACOPY
            0x3d, // RETURNDATASIZE
            0x60, 0x00, // PUSH1 0 (offset)
            0xfd, // REVERT
        ]);
    }

    // 5. Append embedded inner calldata payloads and patch CODECOPY offsets.
    for (patch_at, payload) in payload_patches {
        let off = code.len() as u16;
        code[patch_at..patch_at + 2].copy_from_slice(&off.to_be_bytes());
        code.extend_from_slice(&payload);
    }

    code
}

fn emit_return_words(code: &mut Vec<u8>, words: &[U256]) {
    let slice: &[U256] = if words.is_empty() {
        &[U256::ZERO]
    } else {
        words
    };
    for (idx, &val) in slice.iter().enumerate().take(16) {
        if val.is_zero() {
            code.extend_from_slice(&[0x60, 0x00]);
        } else {
            code.push(0x7f); // PUSH32
            code.extend_from_slice(&val.to_be_bytes::<32>());
        }
        let mem_off = (idx * 32) as u16;
        if mem_off < 256 {
            code.extend_from_slice(&[0x60, mem_off as u8, 0x52]); // PUSH1 off; MSTORE
        } else {
            code.push(0x61);
            code.extend_from_slice(&mem_off.to_be_bytes());
            code.push(0x52); // MSTORE
        }
    }
    let total_bytes = (slice.len().min(16) * 32) as u16;
    if total_bytes < 256 {
        code.extend_from_slice(&[0x60, total_bytes as u8]);
    } else {
        code.push(0x61);
        code.extend_from_slice(&total_bytes.to_be_bytes());
    }
    code.extend_from_slice(&[
        0x60, 0x00, // PUSH1 0
        0xf3, // RETURN
    ]);
}
