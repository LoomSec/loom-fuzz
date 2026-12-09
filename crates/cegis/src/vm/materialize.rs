//! Exact Solidity ABI encoder, `(SkeletonProgram, SmtModel)` materializer,
//! and concrete `revm 42` sequence verifier.

use alloy_primitives::{Address, Bytes, TxKind, U256};
use loom_fuzz_bridge::{AbiType, FunctionAbi};
use revm::context::{BlockEnv, CfgEnv, Context, ContextTr, TxEnv};
use revm::context_interface::result::{ExecutionResult, HaltReason, SuccessReason};
use revm::handler::MainnetContext;
use revm::primitives::hardfork::SpecId;
use revm::{InspectCommitEvm, MainBuilder, MainContext};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::calculus::{parse_selector_hex, Expr, Role, SkeletonProgram, Step};
use crate::smt::SmtModel;
use crate::types::{
    Deployment, DiagnosticTrace, OutcomeKind, TxSequence, TxStep, FALLBACK_SELECTOR,
};
use crate::vm::bytecode::{materialize_callback_contract, MaterializedInnerCall};
use crate::vm::db::{BaseState, CegisDb};
use crate::vm::diagnostic::DiagnosticInspector;

type ExecCtx = MainnetContext<CegisDb>;

/// Concrete witness materialized deterministically from `(SkeletonProgram, SmtModel)`.
#[derive(Clone, Debug)]
pub struct MaterializedWitness {
    pub deployments: Vec<Deployment>,
    pub sequence: TxSequence,
    pub attacker: Address,
    pub callback_addr: Address,
}

/// Exact deterministic Solidity ABI calldata layout shared between symbolic `unroll.rs`
/// and concrete `materialize.rs` (guaranteeing 100% `calldatasize` and offset parity).
#[derive(Clone, Debug)]
pub struct AbiCalldataLayout {
    /// Total encoded calldata length in bytes (including 4-byte selector when present).
    pub total_bytes: usize,
    /// Fixed deterministic ABI header/length/offset words indexed by calldata byte offset.
    pub fixed_words: BTreeMap<usize, U256>,
    /// Exact calldata byte offset where each argument `i`'s primary 32-byte word resides.
    pub arg_word_offsets: Vec<usize>,
    /// Extra dynamic element word offsets `(param_idx, elem_idx, byte_offset)` when `dyn_elem_len > 1`.
    pub extra_word_offsets: Vec<(usize, usize, usize)>,
}

/// Computes the exact recursive Solidity ABI calldata layout for `(selector, abi, num_args)`
/// using the default dynamic element length `1`.
pub fn abi_layout_for_fn(
    selector: u32,
    abi: Option<&FunctionAbi>,
    num_args: usize,
) -> AbiCalldataLayout {
    abi_layout_for_fn_with_dyn_len(selector, abi, num_args, 1)
}

/// Computes the exact recursive Solidity ABI calldata layout for `(selector, abi, num_args)`
/// with parameterized dynamic array/bytes element count `dyn_elem_len ∈ {0, 1, 2, ...}`.
pub fn abi_layout_for_fn_with_dyn_len(
    selector: u32,
    abi: Option<&FunctionAbi>,
    num_args: usize,
    dyn_elem_len: usize,
) -> AbiCalldataLayout {
    let base_off = if selector != FALLBACK_SELECTOR { 4 } else { 0 };
    let mut fixed_words = BTreeMap::new();
    let mut arg_word_offsets = Vec::new();
    let mut extra_word_offsets = Vec::new();

    let Some(fabi) = abi.filter(|a| !a.params.is_empty()) else {
        for i in 0..num_args {
            arg_word_offsets.push(base_off + i * 32);
        }
        return AbiCalldataLayout {
            total_bytes: base_off + num_args * 32,
            fixed_words,
            arg_word_offsets,
            extra_word_offsets,
        };
    };

    let param_types: Vec<AbiType> = fabi.params.iter().map(|p| p.ty.clone()).collect();
    let total_body = layout_tuple_types(
        &param_types,
        base_off,
        dyn_elem_len,
        true,
        &mut fixed_words,
        &mut arg_word_offsets,
        &mut extra_word_offsets,
    );
    AbiCalldataLayout {
        total_bytes: base_off + total_body,
        fixed_words,
        arg_word_offsets,
        extra_word_offsets,
    }
}

/// Recursively lays out a Solidity ABI tuple (head + dynamic tails) starting at `tuple_base`,
/// returning total encoded byte length of this tuple.
#[allow(clippy::too_many_arguments)]
fn layout_tuple_types(
    types: &[AbiType],
    tuple_base: usize,
    dyn_elem_len: usize,
    top_level: bool,
    fixed_words: &mut BTreeMap<usize, U256>,
    arg_word_offsets: &mut Vec<usize>,
    extra_word_offsets: &mut Vec<(usize, usize, usize)>,
) -> usize {
    let head_len: usize = types.iter().map(|t| abi_head_words(t) * 32).sum();
    let mut head_cursor = 0usize;
    let mut tail_cursor = head_len;

    for (idx, ty) in types.iter().enumerate() {
        if abi_is_dynamic(ty) {
            fixed_words.insert(tuple_base + head_cursor, U256::from(tail_cursor as u64));
            head_cursor += 32;
            let tail_size = layout_dynamic_value(
                ty,
                tuple_base + tail_cursor,
                dyn_elem_len,
                if top_level { Some(idx) } else { None },
                fixed_words,
                arg_word_offsets,
                extra_word_offsets,
            );
            tail_cursor += tail_size;
        } else {
            let slot_off = tuple_base + head_cursor;
            arg_word_offsets.push(slot_off);
            head_cursor += abi_head_words(ty) * 32;
        }
    }
    tail_cursor
}

/// Recursively lays out one dynamic ABI value at `tail_base`, returning its encoded byte length.
#[allow(clippy::too_many_arguments)]
fn layout_dynamic_value(
    ty: &AbiType,
    tail_base: usize,
    dyn_elem_len: usize,
    top_param_idx: Option<usize>,
    fixed_words: &mut BTreeMap<usize, U256>,
    arg_word_offsets: &mut Vec<usize>,
    extra_word_offsets: &mut Vec<(usize, usize, usize)>,
) -> usize {
    match ty {
        AbiType::Bytes | AbiType::String => {
            if dyn_elem_len == 0 {
                fixed_words.insert(tail_base, U256::ZERO);
                arg_word_offsets.push(tail_base);
                return 32;
            }
            let byte_len = 32 * dyn_elem_len;
            fixed_words.insert(tail_base, U256::from(byte_len as u64));
            arg_word_offsets.push(tail_base + 32);
            if let Some(p_idx) = top_param_idx {
                for e_idx in 1..dyn_elem_len {
                    extra_word_offsets.push((p_idx, e_idx, tail_base + 32 + e_idx * 32));
                }
            }
            32 + byte_len
        }
        AbiType::Array { elem, len: None } => {
            if dyn_elem_len == 0 {
                fixed_words.insert(tail_base, U256::ZERO);
                arg_word_offsets.push(tail_base);
                return 32;
            }
            fixed_words.insert(tail_base, U256::from(dyn_elem_len as u64));
            let elems = vec![elem.as_ref().clone(); dyn_elem_len];
            let mut inner_offs = Vec::new();
            let mut inner_extras = Vec::new();
            let body_len = layout_tuple_types(
                &elems,
                tail_base + 32,
                1,
                false,
                fixed_words,
                &mut inner_offs,
                &mut inner_extras,
            );
            arg_word_offsets.push(inner_offs.first().copied().unwrap_or(tail_base + 32));
            if let Some(p_idx) = top_param_idx {
                for (e_idx, &off) in inner_offs.iter().enumerate().skip(1) {
                    extra_word_offsets.push((p_idx, e_idx, off));
                }
            }
            32 + body_len
        }
        AbiType::Array {
            elem,
            len: Some(n),
        } => {
            let elems = vec![elem.as_ref().clone(); (*n).max(1)];
            let mut inner_offs = Vec::new();
            let mut inner_extras = Vec::new();
            let body_len = layout_tuple_types(
                &elems,
                tail_base,
                dyn_elem_len.max(1),
                false,
                fixed_words,
                &mut inner_offs,
                &mut inner_extras,
            );
            arg_word_offsets.push(inner_offs.first().copied().unwrap_or(tail_base));
            if let Some(p_idx) = top_param_idx {
                for (e_idx, &off) in inner_offs.iter().enumerate().skip(1) {
                    extra_word_offsets.push((p_idx, e_idx, off));
                }
            }
            body_len
        }
        AbiType::Tuple(elems) => {
            let mut inner_offs = Vec::new();
            let mut inner_extras = Vec::new();
            let body_len = layout_tuple_types(
                elems,
                tail_base,
                dyn_elem_len.max(1),
                false,
                fixed_words,
                &mut inner_offs,
                &mut inner_extras,
            );
            arg_word_offsets.push(inner_offs.first().copied().unwrap_or(tail_base));
            if let Some(p_idx) = top_param_idx {
                for (e_idx, &off) in inner_offs.iter().enumerate().skip(1) {
                    extra_word_offsets.push((p_idx, e_idx, off));
                }
            }
            body_len
        }
        _ => {
            arg_word_offsets.push(tail_base);
            32
        }
    }
}

/// Encodes `selector || abi.encode(words...)` using the exact recursive layout from [`abi_layout_for_fn`].
pub fn encode_abi_words(
    selector: u32,
    words: &[U256],
    abi: Option<&FunctionAbi>,
) -> Vec<u8> {
    encode_abi_words_with_dyn_len(selector, words, &BTreeMap::new(), abi, 1)
}

/// Encodes `selector || abi.encode(words...)` with parameterized `dyn_elem_len` and extra
/// element words `(param_idx, elem_idx) -> U256` matching [`abi_layout_for_fn_with_dyn_len`] bit-for-bit.
pub fn encode_abi_words_with_dyn_len(
    selector: u32,
    words: &[U256],
    extra_words: &BTreeMap<(usize, usize), U256>,
    abi: Option<&FunctionAbi>,
    dyn_elem_len: usize,
) -> Vec<u8> {
    let layout = abi_layout_for_fn_with_dyn_len(selector, abi, words.len(), dyn_elem_len);
    let mut out = vec![0u8; layout.total_bytes];
    if selector != FALLBACK_SELECTOR && out.len() >= 4 {
        out[0..4].copy_from_slice(&selector.to_be_bytes());
    }
    for (&off, &val) in &layout.fixed_words {
        if off + 32 <= out.len() {
            out[off..off + 32].copy_from_slice(&val.to_be_bytes::<32>());
        }
    }
    for (idx, &off) in layout.arg_word_offsets.iter().enumerate() {
        // When `dyn_elem_len == 0` for a dynamic param, `off` is the fixed length=0 word: do not overwrite!
        if layout.fixed_words.contains_key(&off) {
            continue;
        }
        let raw = words.get(idx).copied().unwrap_or(U256::ZERO);
        let masked = abi
            .and_then(|f| f.params.get(idx))
            .map(|p| mask_leaf_word(&p.ty, raw))
            .unwrap_or(raw);
        if off + 32 <= out.len() {
            out[off..off + 32].copy_from_slice(&masked.to_be_bytes::<32>());
        }
    }
    for &(param_idx, elem_idx, off) in &layout.extra_word_offsets {
        if layout.fixed_words.contains_key(&off) {
            continue;
        }
        let raw = extra_words
            .get(&(param_idx, elem_idx))
            .copied()
            .unwrap_or(U256::ZERO);
        let masked = abi
            .and_then(|f| f.params.get(param_idx))
            .map(|p| mask_leaf_word(&p.ty, raw))
            .unwrap_or(raw);
        if off + 32 <= out.len() {
            out[off..off + 32].copy_from_slice(&masked.to_be_bytes::<32>());
        }
    }
    out
}

fn mask_leaf_word(ty: &AbiType, v: U256) -> U256 {
    match ty {
        AbiType::Array { elem, .. } => mask_leaf_word(elem, v),
        AbiType::Tuple(elems) if !elems.is_empty() => mask_leaf_word(&elems[0], v),
        other => mask_word_for_abi(other, v),
    }
}

fn abi_is_dynamic(ty: &AbiType) -> bool {
    match ty {
        AbiType::Bytes | AbiType::String | AbiType::Array { len: None, .. } => true,
        AbiType::Array {
            elem,
            len: Some(n),
        } => *n > 0 && abi_is_dynamic(elem),
        AbiType::Tuple(elems) => elems.iter().any(abi_is_dynamic),
        _ => false,
    }
}

fn abi_head_words(ty: &AbiType) -> usize {
    if abi_is_dynamic(ty) {
        return 1;
    }
    match ty {
        AbiType::Array {
            elem,
            len: Some(n),
        } => abi_head_words(elem) * (*n),
        AbiType::Tuple(elems) => elems.iter().map(abi_head_words).sum(),
        _ => 1,
    }
}

fn mask_word_for_abi(ty: &AbiType, v: U256) -> U256 {
    match ty {
        AbiType::Bool => U256::from(u64::from(!(v & U256::from(1u64)).is_zero())),
        AbiType::Address => {
            let mask = (U256::from(1u64) << 160usize) - U256::from(1u64);
            v & mask
        }
        AbiType::Uint(bits) => {
            if *bits >= 256 {
                v
            } else if *bits == 0 {
                U256::ZERO
            } else {
                let mask = (U256::from(1u64) << (*bits as usize)) - U256::from(1u64);
                v & mask
            }
        }
        AbiType::Int(bits) => sign_extend_u256(v, *bits),
        AbiType::FixedBytes(n) => {
            let keep = usize::from(*n).min(32);
            let mut b = v.to_be_bytes::<32>();
            for slot in &mut b[keep..] {
                *slot = 0;
            }
            U256::from_be_bytes(b)
        }
        _ => v,
    }
}

fn sign_extend_u256(v: U256, bits: u16) -> U256 {
    if bits >= 256 || bits == 0 {
        return v;
    }
    let b = bits as usize;
    let mask = (U256::from(1u64) << b) - U256::from(1u64);
    let low = v & mask;
    let sign_bit = U256::from(1u64) << (b - 1);
    if (low & sign_bit).is_zero() {
        low
    } else {
        low | !mask
    }
}

fn resolve_expr(
    expr: &Expr,
    model: &SmtModel,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
    let_vals: &BTreeMap<String, U256>,
) -> Result<U256, String> {
    match expr {
        Expr::Hole { name } => Ok(model.holes.get(name).copied().unwrap_or(U256::ZERO)),
        Expr::Ref { name } => Ok(let_vals
            .get(name)
            .or_else(|| model.raw_vars.get(name))
            .copied()
            .unwrap_or(U256::ZERO)),
        Expr::Role { role } => match role {
            Role::Attacker => Ok(U256::from_be_slice(attacker.as_slice())),
            Role::Callback => Ok(U256::from_be_slice(callback_addr.as_slice())),
            Role::Zero => Ok(U256::ZERO),
        },
        Expr::Contract { id } => {
            let addr = contract_addrs
                .get(*id as usize)
                .ok_or_else(|| format!("contract id c{id} out of range"))?;
            Ok(U256::from_be_slice(addr.as_slice()))
        }
        Expr::Hex { .. } | Expr::Uint { .. } => expr
            .as_u256_lit()
            .ok_or_else(|| format!("invalid literal expression {expr:?}")),
    }
}

fn expr_uses_callback(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Role {
            role: Role::Callback
        }
    )
}

/// Deterministically materializes `(SkeletonProgram, SmtModel)` into concrete EVM
/// `Deployments` (including any SMT-solved callback/splice contract bytecode) and `TxSequence`.
pub fn materialize_skeleton(
    prog: &SkeletonProgram,
    model: &SmtModel,
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
    callback_selector_hints: &BTreeMap<(u32, u32), u32>,
) -> Result<MaterializedWitness, String> {
    materialize_skeleton_with_dyn_len(
        prog,
        model,
        abis,
        contract_addrs,
        attacker,
        callback_addr,
        callback_selector_hints,
        1,
    )
}

/// Deterministically materializes `(SkeletonProgram, SmtModel)` with parameterized `dyn_elem_len`
/// matching the symbolic layout used during SMT unrolling bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn materialize_skeleton_with_dyn_len(
    prog: &SkeletonProgram,
    model: &SmtModel,
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
    callback_selector_hints: &BTreeMap<(u32, u32), u32>,
    dyn_elem_len: usize,
) -> Result<MaterializedWitness, String> {
    let mut deployments = Vec::new();
    let mut steps = Vec::new();
    let mut pending_ts = 0u64;
    let mut pending_blk = 0u64;
    let let_vals: BTreeMap<String, U256> = BTreeMap::new();

    let mut all_inner_calls: Vec<MaterializedInnerCall> = Vec::new();
    let mut selector_returns: Vec<(u32, U256)> = Vec::new();
    let mut fallback_return = U256::ZERO;
    let mut needs_callback_deploy = !model.callback_returns.is_empty();

    for (&(s_idx, cs), &val) in &model.callback_returns {
        if let Some(&sel) = callback_selector_hints.get(&(s_idx, cs)) {
            selector_returns.push((sel, val));
        } else {
            fallback_return = val;
        }
    }

    for (step_idx, step) in prog.steps.iter().enumerate() {
        let step_u32 = step_idx as u32;
        match step {
            Step::Warp { delta } => {
                let d = resolve_expr(
                    delta,
                    model,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    &let_vals,
                )?;
                pending_ts = pending_ts.saturating_add(u64::try_from(d).unwrap_or(u64::MAX / 2));
            }
            Step::Roll { delta } => {
                let d = resolve_expr(
                    delta,
                    model,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    &let_vals,
                )?;
                pending_blk = pending_blk.saturating_add(u64::try_from(d).unwrap_or(u64::MAX / 2));
            }
            Step::Let { .. } => {
                // Resolved via `model.raw_vars` when referenced in subsequent args.
            }
            Step::Call {
                contract,
                selector,
                args,
                value,
            } => {
                let target = *contract_addrs
                    .get(*contract as usize)
                    .ok_or_else(|| format!("contract c{contract} out of range"))?;
                let sel = parse_selector_hex(selector)?;
                let mut words = Vec::with_capacity(args.len());
                for a in args {
                    if expr_uses_callback(a) {
                        needs_callback_deploy = true;
                    }
                    words.push(resolve_expr(
                        a,
                        model,
                        contract_addrs,
                        attacker,
                        callback_addr,
                        &let_vals,
                    )?);
                }
                let val = resolve_expr(
                    value,
                    model,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    &let_vals,
                )?;
                let extra_words = collect_extra_abi_holes(model, step_u32);
                let calldata = encode_abi_words_with_dyn_len(
                    sel,
                    &words,
                    &extra_words,
                    abis.get(&(*contract, sel)),
                    dyn_elem_len,
                );
                steps.push(TxStep {
                    target,
                    caller: attacker,
                    value: val,
                    calldata,
                    timestamp_delta: std::mem::take(&mut pending_ts),
                    block_delta: std::mem::take(&mut pending_blk),
                });
            }
            Step::Splice {
                contract,
                selector,
                args,
                value,
                body,
                ..
            } => {
                needs_callback_deploy = true;
                let target = *contract_addrs
                    .get(*contract as usize)
                    .ok_or_else(|| format!("splice contract c{contract} out of range"))?;
                let sel = parse_selector_hex(selector)?;
                let mut words = Vec::with_capacity(args.len());
                let mut cb_in_args = false;
                for a in args {
                    if expr_uses_callback(a) {
                        cb_in_args = true;
                    }
                    words.push(resolve_expr(
                        a,
                        model,
                        contract_addrs,
                        attacker,
                        callback_addr,
                        &let_vals,
                    )?);
                }
                let val = resolve_expr(
                    value,
                    model,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    &let_vals,
                )?;
                let extra_words = collect_extra_abi_holes(model, step_u32);
                let calldata = encode_abi_words_with_dyn_len(
                    sel,
                    &words,
                    &extra_words,
                    abis.get(&(*contract, sel)),
                    dyn_elem_len,
                );

                // Collect inner calls for the callback contract.
                for bstep in body {
                    if let Step::Call {
                        contract: ic,
                        selector: isel,
                        args: iargs,
                        value: ival,
                    } = bstep
                    {
                        let itarget = *contract_addrs
                            .get(*ic as usize)
                            .ok_or_else(|| format!("splice body contract c{ic} out of range"))?;
                        let isel_u32 = parse_selector_hex(isel)?;
                        let mut iwords = Vec::with_capacity(iargs.len());
                        for ia in iargs {
                            iwords.push(resolve_expr(
                                ia,
                                model,
                                contract_addrs,
                                attacker,
                                callback_addr,
                                &let_vals,
                            )?);
                        }
                        let iv = resolve_expr(
                            ival,
                            model,
                            contract_addrs,
                            attacker,
                            callback_addr,
                            &let_vals,
                        )?;
                        let icd = encode_abi_words(isel_u32, &iwords, abis.get(&(*ic, isel_u32)));
                        all_inner_calls.push(MaterializedInnerCall {
                            target: itarget,
                            value: iv,
                            calldata: icd,
                        });
                    }
                }

                // If `callback` is passed explicitly as an argument, attacker calls victim;
                // otherwise `callback_addr` itself initiates the outer call so `msg.sender` callback hits it.
                let caller = if cb_in_args { attacker } else { callback_addr };
                steps.push(TxStep {
                    target,
                    caller,
                    value: val,
                    calldata,
                    timestamp_delta: std::mem::take(&mut pending_ts),
                    block_delta: std::mem::take(&mut pending_blk),
                });
            }
        }
    }

    if needs_callback_deploy {
        let runtime =
            materialize_callback_contract(&all_inner_calls, &selector_returns, fallback_return);
        deployments.push(Deployment {
            address: callback_addr,
            runtime: Bytes::from(runtime),
            balance: U256::ZERO,
        });
    }

    Ok(MaterializedWitness {
        deployments,
        sequence: TxSequence { steps },
        attacker,
        callback_addr,
    })
}

/// Executes a concrete `TxSequence` (+ SMT-materialized `deployments`) on `revm 42`, returning
/// both the full `DiagnosticTrace` and the terminal `CegisDb` (for liquidation-anchored econ checks).
#[allow(clippy::too_many_arguments)]
pub fn exec_concrete_sequence(
    base: Arc<BaseState>,
    deployments: &[Deployment],
    seq: &TxSequence,
    victim_code_addr: Address,
    victim_storage_addr: Address,
    hit_selector: u32,
    target_pcs: &[u32],
    gas_per_tx: u64,
    step_cap: u64,
    init_timestamp: u64,
    init_block_number: u64,
) -> (DiagnosticTrace, CegisDb) {
    let mut db = CegisDb::new(base);
    for dep in deployments {
        db.install_deployment(dep);
    }

    let ctx: ExecCtx = Context::mainnet()
        .with_db(db)
        .modify_cfg_chained(|c: &mut CfgEnv| {
            c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
            c.disable_nonce_check = true;
            c.disable_balance_check = false;
            c.disable_eip3607 = true;
        })
        .modify_block_chained(|b: &mut BlockEnv| {
            b.timestamp = U256::from(init_timestamp);
            b.number = U256::from(init_block_number);
        });

    let init_insp = DiagnosticInspector::new(
        victim_code_addr,
        victim_storage_addr,
        hit_selector,
        target_pcs,
        step_cap,
        0,
    );
    let mut evm = ctx.build_mainnet_with_inspector(init_insp);

    let mut trace = DiagnosticTrace {
        victim_address: victim_storage_addr,
        victim_code_address: victim_code_addr,
        ..Default::default()
    };
    let mut cur_ts = init_timestamp;
    let mut cur_blk = init_block_number;
    let mut all_visited_pcs = std::collections::BTreeSet::new();

    for (idx, step) in seq.steps.iter().enumerate() {
        cur_ts = cur_ts.saturating_add(step.timestamp_delta);
        cur_blk = cur_blk.saturating_add(step.block_delta);
        evm.ctx.block.timestamp = U256::from(cur_ts);
        evm.ctx.block.number = U256::from(cur_blk);

        // Ensure caller has at least `step.value + 1 ETH` only if caller wasn't pre-funded.
        let min_bal = step
            .value
            .saturating_add(U256::from(1_000_000_000_000_000_000u128));
        evm.ctx.db_mut().ensure_caller_balance(step.caller, min_bal);

        evm.inspector = DiagnosticInspector::new(
            victim_code_addr,
            victim_storage_addr,
            hit_selector,
            target_pcs,
            step_cap,
            idx as u32,
        );

        let tx = TxEnv::builder()
            .caller(step.caller)
            .kind(TxKind::Call(step.target))
            .value(step.value)
            .data(Bytes::copy_from_slice(&step.calldata))
            .gas_limit(gas_per_tx)
            .build()
            .expect("tx env");

        let (outcome, gas, gas_trunc, ret) = match evm.inspect_tx_commit(tx) {
            Ok(res) => map_exec_result(&res),
            Err(_) => (OutcomeKind::Invalid, gas_per_tx, true, Vec::new()),
        };

        let step_trunc = evm.inspector.step_capped || gas_trunc;
        if evm.inspector.reached && trace.arrival_step.is_none() {
            trace.arrival_step = Some(idx);
            trace.arrival_pc = evm.inspector.arrival_pc;
        }
        if trace.arrival_step.is_none() || trace.arrival_step == Some(idx) {
            trace.truncated |= step_trunc;
        }
        trace.gas_used = trace.gas_used.saturating_add(gas);
        trace.step_outcomes.push(outcome);
        trace.step_return_data.push(ret);
        trace.calls.append(&mut evm.inspector.calls);
        trace
            .storage_writes
            .append(&mut evm.inspector.storage_writes);
        trace
            .storage_reads
            .append(&mut evm.inspector.storage_reads);
        for (addr, code) in std::mem::take(&mut evm.inspector.touched_codes) {
            trace.touched_codes.entry(addr).or_insert(code);
        }
        if !outcome.is_success() && evm.inspector.last_victim_jumpi_pc.is_some() {
            trace.last_revert_jumpi_pc = evm.inspector.last_victim_jumpi_pc;
        }
        for kp in std::mem::take(&mut evm.inspector.keccak_preimages) {
            if trace.keccak_preimages.len() < 128 && !trace.keccak_preimages.contains(&kp) {
                trace.keccak_preimages.push(kp);
            }
        }
        for kr in std::mem::take(&mut evm.inspector.keccak_raw_preimages) {
            if trace.keccak_raw_preimages.len() < 128 && !trace.keccak_raw_preimages.contains(&kr) {
                trace.keccak_raw_preimages.push(kr);
            }
        }
        for (a, sz) in std::mem::take(&mut evm.inspector.ext_codesizes) {
            trace.ext_codesizes.insert(a, sz);
        }
        for (a, h) in std::mem::take(&mut evm.inspector.ext_codehashes) {
            trace.ext_codehashes.insert(a, h);
        }
        for (a, bal) in std::mem::take(&mut evm.inspector.observed_balances) {
            trace.observed_balances.insert(a, bal);
        }
        all_visited_pcs.extend(evm.inspector.visited_pcs.iter().copied());
        trace.logs.append(&mut evm.inspector.logs);
    }
    trace.visited_pcs = all_visited_pcs.into_iter().collect();

    let terminal_db = evm.ctx.journaled_state.database;
    (trace, terminal_db)
}

fn collect_extra_abi_holes(model: &SmtModel, step_idx: u32) -> BTreeMap<(usize, usize), U256> {
    let prefix = format!("__abi_s{step_idx}_p");
    let mut out = BTreeMap::new();
    for (name, &val) in &model.holes {
        if let Some(rest) = name.strip_prefix(&prefix) {
            if let Some((p_str, e_str)) = rest.split_once("_e") {
                if let (Ok(p), Ok(e)) = (p_str.parse::<usize>(), e_str.parse::<usize>()) {
                    out.insert((p, e), val);
                }
            }
        }
    }
    out
}

fn map_exec_result(res: &ExecutionResult) -> (OutcomeKind, u64, bool, Vec<u8>) {
    match res {
        ExecutionResult::Success {
            reason,
            gas,
            output,
            ..
        } => {
            let kind = match reason {
                SuccessReason::Return => OutcomeKind::Return,
                SuccessReason::Stop => OutcomeKind::Stop,
                SuccessReason::SelfDestruct => OutcomeKind::SelfDestruct,
            };
            (kind, gas.tx_gas_used(), false, output.data().to_vec())
        }
        ExecutionResult::Revert { gas, output, .. } => {
            (OutcomeKind::Revert, gas.tx_gas_used(), false, output.to_vec())
        }
        ExecutionResult::Halt { reason, gas, .. } => {
            let oog = matches!(reason, HaltReason::OutOfGas(_));
            let kind = if oog {
                OutcomeKind::OutOfGas
            } else {
                OutcomeKind::Invalid
            };
            (kind, gas.tx_gas_used(), oog, Vec::new())
        }
    }
}
