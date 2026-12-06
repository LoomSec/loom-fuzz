//! Thin adapter between `loom-fuzz-bridge` / `loom-evm` static analysis artifacts
//! and `loom-fuzz-engine`'s `TargetSpec`, `FastGuidance`, `RawDepGraph`, and initial seeds.

use alloy_primitives::{Address, Bytes, U256};
use loom_evm::cfg::Program as CfgProgram;
use loom_evm::ep::Program as EpProgram;
use loom_fuzz_bridge::{
    AbiType as BridgeAbiType, FuzzAnalysis, SlotRoot as BridgeSlotRoot,
};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::guide::{
    build_fast_guidance_from_cfg, extract_slot_roots, parse_selector_name, RawDepGraph,
};
use crate::inspect::FastGuidance;
use crate::mutate::parse_signature;
use crate::types::{
    AbiSchema, AbiType, GuardTermHint, SlotRoot, TargetSpec, TxSequence, TxStep, FALLBACK_SELECTOR,
};

/// Assembled static analysis input consumed by `loom-fuzz-engine`.
pub struct EngineInput {
    pub target: TargetSpec,
    pub guidance: Arc<FastGuidance>,
    pub raw_graph: RawDepGraph,
    pub guard_slots: Vec<SlotRoot>,
    pub initial_seeds: Vec<TxSequence>,
    pub feasible: bool,
}

fn map_slot_root(r: &BridgeSlotRoot) -> SlotRoot {
    match r {
        BridgeSlotRoot::Scalar(b) => SlotRoot::Scalar(U256::from_be_bytes(*b)),
        BridgeSlotRoot::FixedArray(b) => SlotRoot::Mapping(U256::from_be_bytes(*b)),
        BridgeSlotRoot::Mapping { root, .. } => SlotRoot::Mapping(U256::from_be_bytes(*root)),
    }
}

fn map_abi_type(ty: &BridgeAbiType) -> AbiType {
    match ty {
        BridgeAbiType::Uint(b) => AbiType::Uint(*b),
        BridgeAbiType::Int(b) => AbiType::Int(*b),
        BridgeAbiType::Address => AbiType::Address,
        BridgeAbiType::Bool => AbiType::Bool,
        BridgeAbiType::Bytes32 => AbiType::BytesFixed(32),
        BridgeAbiType::FixedBytes(n) => AbiType::BytesFixed(*n),
        BridgeAbiType::Bytes => AbiType::Bytes,
        BridgeAbiType::String => AbiType::String,
        BridgeAbiType::Array { elem, len: None } => AbiType::Array(Box::new(map_abi_type(elem))),
        BridgeAbiType::Array {
            elem,
            len: Some(n),
        } => AbiType::FixedArray(Box::new(map_abi_type(elem)), *n),
        BridgeAbiType::Tuple(elems) => AbiType::Tuple(elems.iter().map(map_abi_type).collect()),
        BridgeAbiType::UnknownWord => AbiType::Uint(256),
    }
}

/// Converts one detected hit from `loom_fuzz_bridge::FuzzAnalysis` into a ready-to-fuzz
/// `EngineInput` (including exact ICFG `FastGuidance`, `RawDepGraph`, ABI schemas,
/// `ReducedProduct`-solved initial seeds, and feasibility status).
pub fn from_bridge_hit(
    analysis: &FuzzAnalysis,
    hit_idx: usize,
    callers: Vec<Address>,
    victim_storage_override: Option<Address>,
) -> Option<EngineInput> {
    let hit = analysis.detection.hits.get(hit_idx)?;
    let plan = analysis.seed_plans.get(hit_idx)?;
    let unit = analysis.bundle.contract(hit.contract)?;

    let victim_code_addr = Address::from(hit.address);
    let victim_storage_addr = victim_storage_override.unwrap_or(victim_code_addr);
    let selector = hit
        .selector
        .map(u32::from_be_bytes)
        .unwrap_or(FALLBACK_SELECTOR);

    let mut target_pcs = vec![hit.target.pc];
    for sec in &hit.secondary_sites {
        if !target_pcs.contains(&sec.pc) {
            target_pcs.push(sec.pc);
        }
    }

    let guidance = Arc::new(build_fast_guidance_from_cfg(
        &unit.cfg,
        unit.runtime_code(),
        victim_code_addr,
        victim_storage_addr,
        selector,
        &target_pcs,
    ));

    // Convert `loom_fuzz_bridge::RawDepGraph` for this contract into `engine::RawDepGraph`.
    let mut raw_graph = RawDepGraph::new();
    for access in analysis.raw_deps.per_func.values() {
        if access.contract != hit.contract {
            continue;
        }
        let sel = access
            .selector
            .map(u32::from_be_bytes)
            .unwrap_or(FALLBACK_SELECTOR);
        for s in &access.read_slots {
            raw_graph.add_read(sel, map_slot_root(s));
        }
        for s in &access.write_slots {
            raw_graph.add_write(sel, map_slot_root(s));
        }
    }

    let guard_slots: Vec<SlotRoot> = plan.guard_slots.iter().map(map_slot_root).collect();

    // Convert recovered ABI schemas.
    let mut schemas = BTreeMap::new();
    let mut target_has_dynamic_tail = false;
    let mut target_head_words = 4usize;
    if let Some(abi_map) = analysis.abis.get(hit.contract as usize) {
        for (sel_opt, fabi) in abi_map {
            let sel = sel_opt.map(u32::from_be_bytes).unwrap_or(FALLBACK_SELECTOR);
            let mut params: Vec<AbiType> = fabi.params.iter().map(|p| map_abi_type(&p.ty)).collect();
            let hw = (fabi.head_width / 32).max(params.len()).max(1);
            if params.is_empty() {
                params = vec![AbiType::Uint(256); hw];
            }
            // When signature is unknown (`sigdb` miss) but `loom-evm` observed dynamic calldata
            // slices (`Term::Calldata`/`CalldataAt`), mark the last head slot as `bytes` so the
            // ABI encoder produces valid head-offset pointers + tail lengths for Solidity 0.8+.
            if fabi.signature.is_none()
                && fabi.has_dynamic_calldata
                && !params.iter().any(AbiType::is_dynamic)
            {
                if let Some(last) = params.last_mut() {
                    *last = AbiType::Bytes;
                }
            }
            if sel == selector {
                target_has_dynamic_tail = fabi.has_dynamic_calldata;
                target_head_words = params.iter().map(AbiType::head_words).sum::<usize>().max(1);
            }
            schemas.insert(
                sel,
                AbiSchema {
                    selector: sel,
                    name: fabi.signature.clone(),
                    params,
                    payable: fabi.payable,
                },
            );
        }
    }

    // Build static dictionary from `ContractDictionary`.
    let mut static_dict = Vec::new();
    if let Some(dict) = analysis.dictionaries.get(hit.contract as usize) {
        for w in &dict.words {
            static_dict.push(U256::from_be_bytes(*w));
        }
        for a in &dict.addresses {
            static_dict.push(U256::from_be_slice(a));
        }
        for s in &dict.storage_slots {
            static_dict.push(U256::from_be_bytes(*s));
        }
    }
    static_dict.sort_unstable();
    static_dict.dedup();

    // Convert dominating guards into Stage A `GuardTermHint`s sharing one `Arc<terms>`.
    let shared_terms = Arc::new(unit.program.graph().terms.clone());
    let guard_terms: Vec<GuardTermHint> = hit
        .dominating_guards
        .iter()
        .map(|g| GuardTermHint {
            pc: g.pc,
            want_taken: g.polarity,
            cond: g.cond.clone(),
            terms: shared_terms.clone(),
        })
        .collect();

    // Build initial deterministic seeds from `TargetSeedPlan::initial_calldata`.
    let seed_caller = plan
        .caller_exact
        .map(Address::from)
        .or_else(|| callers.first().copied())
        .unwrap_or_else(|| Address::from([0x33u8; 20]));
    let seed_value = plan
        .call_value_exact
        .map(U256::from_be_bytes)
        .unwrap_or_else(|| U256::from_be_bytes(plan.call_value_min));

    let mut initial_seeds = Vec::new();
    for cd in &plan.initial_calldata {
        // When dynamic calldata was statically detected, emit the ABI tail-valid variant FIRST
        // so Solidity 0.8+ decoder checks don't tie-break in favor of truncated/offset-0 seeds.
        if target_has_dynamic_tail && cd.len() >= 4 {
            let head_bytes = target_head_words * 32;
            let mut repaired = cd.clone();
            if repaired.len() < 4 + head_bytes + 32 {
                repaired.resize(4 + head_bytes + 32, 0);
            }
            let ptr_off = 4 + (target_head_words - 1) * 32;
            repaired[ptr_off..ptr_off + 32]
                .copy_from_slice(&U256::from(head_bytes as u64).to_be_bytes::<32>());
            initial_seeds.push(TxSequence::single(TxStep {
                target: victim_storage_addr,
                caller: seed_caller,
                value: seed_value,
                calldata: repaired,
            }));
        }
        initial_seeds.push(TxSequence::single(TxStep {
            target: victim_storage_addr,
            caller: seed_caller,
            value: seed_value,
            calldata: cd.clone(),
        }));
    }

    let mut eff_callers = callers;
    if let Some(c) = plan.caller_exact {
        let a = Address::from(c);
        if !eff_callers.contains(&a) {
            eff_callers.insert(0, a);
        }
    }

    let target = TargetSpec {
        victim_address: victim_storage_addr,
        victim_code_address: victim_code_addr,
        victim_code: Bytes::copy_from_slice(unit.runtime_code()),
        selector,
        target_pcs,
        static_dict,
        callers: eff_callers,
        schemas,
        guard_terms,
    };

    Some(EngineInput {
        target,
        guidance,
        raw_graph,
        guard_slots,
        initial_seeds,
        feasible: plan.feasible,
    })
}

/// Direct builder from raw `loom_evm` `ep::Program` + `cfg::Program` + embedded `sigdb::default_db()`.
#[allow(clippy::too_many_arguments)]
pub fn from_loom_evm(
    ep: &EpProgram,
    cfg: &CfgProgram,
    victim_address: Address,
    victim_code_address: Address,
    selector: u32,
    target_pcs: Vec<u32>,
    guard_terms: Vec<GuardTermHint>,
    extra_dict: Vec<U256>,
    callers: Vec<Address>,
) -> EngineInput {
    let code = ep.code();
    let guidance = Arc::new(build_fast_guidance_from_cfg(
        cfg,
        code,
        victim_code_address,
        victim_address,
        selector,
        &target_pcs,
    ));

    let raw_graph = RawDepGraph::from_ep_program(ep);

    let sigdb = loom_evm::sigdb::default_db();
    let mut schemas = BTreeMap::new();
    for entry_name in ep.entries().keys() {
        let sel = parse_selector_name(entry_name);
        if sel == FALLBACK_SELECTOR {
            continue;
        }
        if let Some(&sig) = sigdb.functions(sel).first() {
            if let Some(schema) = parse_signature(sel, sig) {
                schemas.insert(sel, schema);
                continue;
            }
        }
        schemas.insert(sel, AbiSchema::unknown(sel, 4));
    }

    let mut guard_slots = Vec::new();
    for g in &guard_terms {
        for root in extract_slot_roots(&g.cond, &g.terms) {
            if !guard_slots.contains(&root) {
                guard_slots.push(root);
            }
        }
    }

    let mut static_dict = extra_dict;
    for term in ep.graph().terms.values() {
        if let loom_evm::term::model::Term::Const { value } = term {
            let u = U256::from_be_bytes(value.0);
            if !u.is_zero() {
                static_dict.push(u);
            }
        }
    }
    static_dict.sort_unstable();
    static_dict.dedup();

    let target = TargetSpec {
        victim_address,
        victim_code_address,
        victim_code: Bytes::copy_from_slice(code),
        selector,
        target_pcs,
        static_dict,
        callers,
        schemas,
        guard_terms,
    };

    EngineInput {
        target,
        guidance,
        raw_graph,
        guard_slots,
        initial_seeds: Vec::new(),
        feasible: true,
    }
}
