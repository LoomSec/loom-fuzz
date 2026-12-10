//! Pre-analyzed `BytecodeCache`, staged callback runtime contract synthesis,
//! and atomic multi-call router runtime bytecode synthesis.

use alloy_primitives::{keccak256, Address, Bytes, B256, U256};
use dashmap::DashMap;
use revm::bytecode::Bytecode;
use serde::{Deserialize, Serialize};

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

/// One nested inner call embedded inside a `Splice` callback or atomic router contract.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MaterializedInnerCall {
    pub target: Address,
    pub value: U256,
    pub calldata: Vec<u8>,
}

/// Compiles a minimal EVM callback runtime contract from:
/// - `inner_calls`: nested `Splice` body calls executed once on first entry,
/// - `selector_returns`: `(selector, word)` pairs,
/// - `fallback_return`: 256-bit word for unmatched/empty-calldata callbacks.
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

/// Compiles a minimal EVM callback runtime contract supporting multi-word
/// ABI returns per selector (`selector -> Vec<U256>`) and multi-word fallback returns.
pub fn materialize_callback_contract_multiword(
    inner_calls: &[MaterializedInnerCall],
    selector_returns: &[(u32, Vec<U256>)],
    fallback_return: &[U256],
) -> Vec<u8> {
    if inner_calls.is_empty() {
        materialize_callback_contract_staged(&[], selector_returns, fallback_return)
    } else {
        materialize_callback_contract_staged(
            &[inner_calls.to_vec()],
            selector_returns,
            fallback_return,
        )
    }
}

/// Compiles a minimal EVM router runtime contract that executes `calls` sequentially
/// inside a single atomic transaction when invoked by `authorized_caller` (and immediately
/// `STOP`s in ~25 gas on any incoming ETH `.transfer` / `.call{value}` refund from target
/// contracts where `CALLER != authorized_caller`).
pub fn materialize_router_contract_for_caller(
    authorized_caller: Address,
    calls: &[MaterializedInnerCall],
) -> Vec<u8> {
    let mut code = Vec::with_capacity(160 + calls.len() * 64);
    let mut payload_patches: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut revert_patches: Vec<usize> = Vec::new();

    // Receive / refund guard (~25 gas, safe under 2300-gas stipend AND full-gas `.call{value}`):
    // If `authorized_caller != Address::ZERO` and `CALLER != authorized_caller`, jump to `STOP`.
    let patch_receive_stop = if !authorized_caller.is_zero() {
        code.push(0x33); // CALLER
        code.push(0x73); // PUSH20 authorized_caller
        code.extend_from_slice(authorized_caller.as_slice());
        code.extend_from_slice(&[
            0x14, // EQ
            0x15, // ISZERO (CALLER != authorized_caller)
            0x61, // PUSH2 <receive_stop_pc>
        ]);
        let pos = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
        Some(pos)
    } else {
        None
    };

    emit_inner_call_seq(&mut code, calls, &mut payload_patches, &mut revert_patches);

    let receive_stop_pc = code.len() as u16;
    if let Some(pos) = patch_receive_stop {
        code[pos..pos + 2].copy_from_slice(&receive_stop_pc.to_be_bytes());
        code.push(0x5b); // JUMPDEST
    }
    code.push(0x00); // STOP

    if !revert_patches.is_empty() {
        let revert_bubble_pc = code.len() as u16;
        for p in revert_patches {
            code[p..p + 2].copy_from_slice(&revert_bubble_pc.to_be_bytes());
        }
        code.extend_from_slice(&[
            0x5b, // JUMPDEST
            0x3d, // RETURNDATASIZE
            0x60, 0x00, // PUSH1 0
            0x60, 0x00, // PUSH1 0
            0x3e, // RETURNDATACOPY
            0x3d, // RETURNDATASIZE
            0x60, 0x00, // PUSH1 0
            0xfd, // REVERT
        ]);
    }

    for (patch_at, payload) in payload_patches {
        let off = code.len() as u16;
        code[patch_at..patch_at + 2].copy_from_slice(&off.to_be_bytes());
        code.extend_from_slice(&payload);
    }

    code
}

/// Compiles a minimal EVM router runtime contract without caller restriction.
pub fn materialize_router_contract(calls: &[MaterializedInnerCall]) -> Vec<u8> {
    materialize_router_contract_for_caller(Address::ZERO, calls)
}

fn emit_inner_call_seq(
    code: &mut Vec<u8>,
    calls: &[MaterializedInnerCall],
    payload_patches: &mut Vec<(usize, Vec<u8>)>,
    revert_patches: &mut Vec<usize>,
) {
    for ic in calls {
        let len = ic.calldata.len().min(4096) as u16;
        if len > 0 {
            code.push(0x61);
            code.extend_from_slice(&len.to_be_bytes());
            code.push(0x61);
            let patch_at = code.len();
            code.extend_from_slice(&[0x00, 0x00]);
            code.extend_from_slice(&[0x60, 0x00, 0x39]); // PUSH1 0; CODECOPY
            payload_patches.push((patch_at, ic.calldata[..len as usize].to_vec()));
        }
        code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00]); // retSize=0, retOffset=0
        code.push(0x61);
        code.extend_from_slice(&len.to_be_bytes());
        code.extend_from_slice(&[0x60, 0x00]); // argsOffset=0
        if ic.value.is_zero() {
            code.extend_from_slice(&[0x60, 0x00]);
        } else {
            code.push(0x7f);
            code.extend_from_slice(&ic.value.to_be_bytes::<32>());
        }
        code.push(0x73);
        code.extend_from_slice(ic.target.as_slice());
        code.extend_from_slice(&[0x5a, 0xf1, 0x15, 0x61]); // GAS; CALL; ISZERO; PUSH2
        revert_patches.push(code.len());
        code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
    }
}

/// Compiles a minimal EVM callback runtime contract supporting `N >= 1` sequential
/// or nested `Splice` callback stages dispatched via a monotonic invocation counter
/// at storage slot `0xdead` (incremented before executing each stage so sequential
/// and nested re-entrant splices execute in pre-order without infinite recursion),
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

    // 2300-gas stipend guard: if GAS < 5000, jump straight to STOP.
    code.extend_from_slice(&[0x61, 0x13, 0x88, 0x5a, 0x10, 0x61]);
    let patch_stipend_stop = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);

    let active_stages: &[Vec<MaterializedInnerCall>] = if stages.iter().any(|s| !s.is_empty()) {
        stages
    } else {
        &[]
    };
    if !active_stages.is_empty() {
        let n_stages = active_stages.len().min(64);
        code.extend_from_slice(&[0x61, 0xde, 0xad, 0x54]); // SLOAD(0xdead)
        let mut stage_patches = Vec::with_capacity(n_stages);
        for i in 0..n_stages {
            code.extend_from_slice(&[0x80, 0x60, i as u8, 0x14, 0x61]);
            stage_patches.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x57]);
        }
        code.extend_from_slice(&[0x50, 0x61]);
        patches_to_dispatch.push(code.len());
        code.extend_from_slice(&[0x00, 0x00, 0x56]);

        for (i, stage_calls) in active_stages.iter().take(n_stages).enumerate() {
            let st_pc = code.len() as u16;
            let p = stage_patches[i];
            code[p..p + 2].copy_from_slice(&st_pc.to_be_bytes());
            code.push(0x5b); // JUMPDEST
            code.push(0x50); // POP idx
            code.extend_from_slice(&[0x60, (i + 1) as u8, 0x61, 0xde, 0xad, 0x55]);
            emit_inner_call_seq(
                &mut code,
                stage_calls,
                &mut payload_patches,
                &mut revert_patches,
            );
            code.push(0x61);
            patches_to_dispatch.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x56]);
        }
    }

    let dispatch_pc = code.len() as u16;
    if !patches_to_dispatch.is_empty() {
        for p in patches_to_dispatch {
            code[p..p + 2].copy_from_slice(&dispatch_pc.to_be_bytes());
        }
        code.push(0x5b);
    }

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
        code.extend_from_slice(&[0x60, 0x04, 0x36, 0x10, 0x61]);
        let patch_fb = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57]);

        code.extend_from_slice(&[0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c]);

        let mut rule_patches = Vec::with_capacity(dedup.len());
        for (sel, _) in &dedup {
            code.push(0x80);
            code.push(0x63);
            code.extend_from_slice(&sel.to_be_bytes());
            code.push(0x14);
            code.push(0x61);
            rule_patches.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x57]);
        }

        let fb_pc = code.len() as u16;
        code[patch_fb..patch_fb + 2].copy_from_slice(&fb_pc.to_be_bytes());
        code.push(0x5b);
        emit_return_words(&mut code, fallback_return);

        for (i, (_, words)) in dedup.iter().enumerate() {
            let h_pc = code.len() as u16;
            let p = rule_patches[i];
            code[p..p + 2].copy_from_slice(&h_pc.to_be_bytes());
            code.push(0x5b);
            emit_return_words(&mut code, words);
        }
    }

    let stipend_stop_pc = code.len() as u16;
    code[patch_stipend_stop..patch_stipend_stop + 2]
        .copy_from_slice(&stipend_stop_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b, 0x00]);

    if !revert_patches.is_empty() {
        let revert_bubble_pc = code.len() as u16;
        for p in revert_patches {
            code[p..p + 2].copy_from_slice(&revert_bubble_pc.to_be_bytes());
        }
        code.extend_from_slice(&[
            0x5b, 0x3d, 0x60, 0x00, 0x60, 0x00, 0x3e, 0x3d, 0x60, 0x00, 0xfd,
        ]);
    }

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
            code.push(0x7f);
            code.extend_from_slice(&val.to_be_bytes::<32>());
        }
        let mem_off = (idx * 32) as u16;
        if mem_off < 256 {
            code.extend_from_slice(&[0x60, mem_off as u8, 0x52]);
        } else {
            code.push(0x61);
            code.extend_from_slice(&mem_off.to_be_bytes());
            code.push(0x52);
        }
    }
    let total_bytes = (slice.len().min(16) * 32) as u16;
    if total_bytes < 256 {
        code.extend_from_slice(&[0x60, total_bytes as u8]);
    } else {
        code.push(0x61);
        code.extend_from_slice(&total_bytes.to_be_bytes());
    }
    code.extend_from_slice(&[0x60, 0x00, 0xf3]);
}
