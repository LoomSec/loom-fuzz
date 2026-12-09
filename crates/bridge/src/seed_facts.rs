//! Static feasibility pruning & deterministic seed compilation (`ReducedProduct`),
//! ABI recovery (`loom_evm::sigdb` + `ep::Graph`), and per-contract constant dictionaries.

use std::collections::{BTreeMap, BTreeSet};

use loom_evm::bytecode::Bytecode;
use loom_evm::ep::graph::views::dominating_guards;
use loom_evm::ep::graph::{Graph, Node, NodeOp};
use loom_evm::ep::model::HaltKind;
use loom_evm::ep::Program as EpProgram;
use loom_evm::reason::dst::SigOp;
use loom_evm::reason::interval::{
    big_to_word, equality_bound, order_bound, unsigned_big, word_max, Range,
};
use loom_evm::reason::product::ReducedProduct;
use loom_evm::sigdb;
use loom_evm::term::model::{BinaryOp, Term, UnaryOp};
use loom_evm::term::tnum::{low_bit_mask_width, TNum};
use loom_evm::term::InputKind;
use loom_evm::word::Word;
use num_bigint::BigInt;
use num_traits::One;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::detect::{GuardConstraint, Hit};
use crate::icfg::parse_selector_key;
use crate::raw_dep::{classify_slot_term, collect_storage_slots_in_term, SlotRoot};

/// Parsed Solidity ABI parameter type.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AbiType {
    Uint(u16),
    Int(u16),
    Address,
    Bool,
    Bytes32,
    FixedBytes(u8),
    Bytes,
    String,
    Array {
        elem: Box<AbiType>,
        len: Option<usize>,
    },
    Tuple(Vec<AbiType>),
    UnknownWord,
}

impl AbiType {
    /// True if this ABI type is dynamically encoded (uses a 32-byte head offset pointer).
    pub fn is_dynamic(&self) -> bool {
        match self {
            Self::Bytes | Self::String => true,
            Self::Array { len: None, .. } => true,
            Self::Array {
                elem,
                len: Some(_),
            } => elem.is_dynamic(),
            Self::Tuple(elems) => elems.iter().any(Self::is_dynamic),
            _ => false,
        }
    }

    /// Number of 32-byte words this type occupies in the static ABI head.
    pub fn head_words(&self) -> usize {
        if self.is_dynamic() {
            return 1;
        }
        match self {
            Self::Array {
                elem,
                len: Some(n),
            } => elem.head_words().saturating_mul(*n),
            Self::Tuple(elems) => elems.iter().map(Self::head_words).sum(),
            _ => 1,
        }
    }

    /// Known-bit `TNum` domain implied by this ABI type (e.g. `address` -> 160 bits, `bool` -> 1 bit).
    pub fn tnum_hint(&self) -> TNum {
        match *self {
            Self::Address => TNum::ADDRESS,
            Self::Bool => TNum::BOOL,
            Self::Uint(bits) if bits < 256 => TNum::low_bits(u32::from(bits)),
            _ => TNum::UNKNOWN,
        }
    }
}

/// One top-level parameter slot in a function's ABI head.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AbiParam {
    /// Byte offset inside calldata (starts at `4`, increments by `32 * head_words`).
    pub offset: u64,
    pub ty: AbiType,
    pub is_dynamic: bool,
}

/// Recovered ABI schema for one external function entry.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FunctionAbi {
    pub selector: Option<[u8; 4]>,
    /// Best matched signature from `sigdb::default_db()` (e.g. `"transfer(address,uint256)"`).
    pub signature: Option<String>,
    /// All `sigdb` candidate signatures matching this 4-byte selector.
    pub candidate_signatures: Vec<String>,
    /// Top-level parameters (from `sigdb` if available, else inferred from `ep::Graph` offsets).
    pub params: Vec<AbiParam>,
    /// Minimum ABI head byte width after the 4-byte selector (multiple of 32 when known).
    pub head_width: usize,
    /// False if every non-reverting path is guarded by `msg.value == 0`.
    pub payable: bool,
    /// Distinct calldata word offsets directly observed in `ep::Graph`.
    pub observed_word_offsets: Vec<u64>,
    /// True if dynamic calldata slices (`Term::Calldata` / `Term::CalldataAt`) were observed.
    pub has_dynamic_calldata: bool,
}

/// Extracted `ReducedProduct` domain for one 32-byte calldata word at `offset`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct WordConstraint {
    /// Calldata byte offset (`4`, `36`, `68`, ...).
    pub offset: u64,
    /// Singleton exact value if uniquely determined (`min == max` or `TNum::as_const`).
    pub exact: Option<[u8; 32]>,
    /// Tristate known-1 bits (`TNum.value`).
    pub tnum_value: [u8; 32],
    /// Tristate unknown bits (`TNum.mask`).
    pub tnum_mask: [u8; 32],
    /// Inclusive lower bound (`[0, 2^256-1]`).
    pub min: [u8; 32],
    /// Inclusive upper bound (`[0, 2^256-1]`).
    pub max: [u8; 32],
    /// True if DST congruence merged this word with `msg.sender`.
    pub equals_caller: bool,
    /// True if DST congruence merged this word with `address(this)`.
    pub equals_this: bool,
    /// Storage slot roots equal to this calldata word under dominating guards.
    pub equals_storage_slots: Vec<SlotRoot>,
    /// Explicitly excluded constant values (`word != c`).
    pub not_equal: Vec<[u8; 32]>,
}

/// Static feasibility verdict & deterministic initial seed plan for one [`Hit`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TargetSeedPlan {
    /// False when `ReducedProduct::is_unsat()` proves the hit's dominating guards contradictory.
    pub feasible: bool,
    pub selector: Option<[u8; 4]>,
    pub min_calldata_size: Option<u64>,
    pub max_calldata_size: Option<u64>,
    pub call_value_min: [u8; 32],
    pub call_value_max: [u8; 32],
    pub call_value_exact: Option<[u8; 32]>,
    pub caller_exact: Option<[u8; 20]>,
    pub caller_equals_storage_slots: Vec<SlotRoot>,
    pub word_constraints: BTreeMap<u64, WordConstraint>,
    pub guard_slots: BTreeSet<SlotRoot>,
    /// Deterministic ABI-valid initial calldata candidates synthesized from solved constraints.
    pub initial_calldata: Vec<Vec<u8>>,
}

/// Per-contract static constant / address / selector / slot dictionary.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ContractDictionary {
    pub words: Vec<[u8; 32]>,
    pub addresses: Vec<[u8; 20]>,
    pub selectors: Vec<[u8; 4]>,
    pub storage_slots: Vec<[u8; 32]>,
}

/// Recovers [`FunctionAbi`] for every external entry in an `ep::Program` using
/// pure static bytecode ABI grammar decompilation (`abi_decompile`), optionally
/// enriched with human-readable signatures from `loom_evm::sigdb::default_db()`.
pub fn recover_contract_abis(program: &EpProgram) -> BTreeMap<Option<[u8; 4]>, FunctionAbi> {
    recover_contract_abis_filtered(program, None)
}

/// Recovers [`FunctionAbi`] only for selectors in `selector_filter` (or all entries when `None`).
pub fn recover_contract_abis_filtered(
    program: &EpProgram,
    selector_filter: Option<&BTreeSet<Option<[u8; 4]>>>,
) -> BTreeMap<Option<[u8; 4]>, FunctionAbi> {
    let graph = program.graph();
    let ridx = crate::raw_dep::RegionIndex::build(graph);
    let mut out = BTreeMap::new();
    let mut db_opt: Option<&sigdb::SigDb> = None;

    for entry_key in graph.entries.keys() {
        let selector = parse_selector_key(entry_key);
        if let Some(allowed) = selector_filter {
            if !allowed.contains(&selector) {
                continue;
            }
        }

        // 1. Primary source of truth: pure static bytecode ABI grammar decompiler (zero SigDb!).
        let mut abi = crate::abi_decompile::decompile_entry_abi_indexed(
            graph, &ridx, entry_key, selector,
        );

        // 2. Optional SigDb enrichment: attach human-readable signature(s) and refine only
        //    matching scalar types where bytecode had no stricter bitwidth/structure proof.
        let candidate_signatures: Vec<String> = selector
            .map(|sel| {
                let db = *db_opt.get_or_insert_with(sigdb::default_db);
                let key = u32::from_be_bytes(sel);
                db.functions(key).iter().map(|s| (*s).to_string()).collect()
            })
            .unwrap_or_default();

        let mut best_sig: Option<(String, Vec<AbiParam>, usize)> = None;
        for sig in &candidate_signatures {
            if let Some(types) = parse_abi_signature(sig) {
                let (params, width) = layout_abi_params(&types);
                let better = match &best_sig {
                    None => true,
                    Some((_, _, prev_w)) => {
                        width.abs_diff(abi.head_width) < prev_w.abs_diff(abi.head_width)
                    }
                };
                if better {
                    best_sig = Some((sig.clone(), params, width));
                }
            }
        }

        abi.candidate_signatures = candidate_signatures;
        if let Some((sig, sig_params, sig_width)) = best_sig {
            abi.signature = Some(sig);
            // Merge SigDb params only when head widths match cleanly and bytecode didn't already
            // prove a richer dynamic/sub-256-bit structure.
            if sig_width == abi.head_width && sig_params.len() == abi.params.len() {
                for (dst, src) in abi.params.iter_mut().zip(sig_params) {
                    let dst_generic = matches!(dst.ty, AbiType::Uint(256) | AbiType::UnknownWord);
                    let same_dyn = dst.is_dynamic == src.is_dynamic;
                    if dst_generic && same_dyn {
                        dst.ty = src.ty;
                    }
                }
            } else if abi.params.is_empty() && !sig_params.is_empty() {
                abi.has_dynamic_calldata |= sig_params.iter().any(|p| p.is_dynamic);
                abi.head_width = abi.head_width.max(sig_width);
                abi.params = sig_params;
            }
        }

        out.insert(selector, abi);
    }

    out
}

/// Parses a canonical Solidity function signature (e.g. `"swap(address,uint256,(address,bytes)[])"`)
/// into its top-level [`AbiType`] list.
pub fn parse_abi_signature(sig: &str) -> Option<Vec<AbiType>> {
    let start = sig.find('(')?;
    let end = sig.rfind(')')?;
    if end < start {
        return None;
    }
    let inner = sig[start + 1..end].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let parts = split_top_level_commas(inner)?;
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        out.push(parse_abi_type(part.trim())?);
    }
    Some(out)
}

fn parse_abi_type(raw: &str) -> Option<AbiType> {
    // Handle array suffixes from right to left (`T[]` or `T[N]`).
    if let Some(open) = raw.rfind('[') {
        if raw.ends_with(']') {
            // Ensure `[` is outside any tuple parens.
            let prefix = &raw[..open];
            let mut depth = 0i32;
            for ch in prefix.chars() {
                match ch {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
            }
            if depth == 0 {
                let len_str = &raw[open + 1..raw.len() - 1];
                let len = if len_str.is_empty() {
                    None
                } else {
                    Some(len_str.parse::<usize>().ok()?)
                };
                let elem = parse_abi_type(prefix)?;
                return Some(AbiType::Array {
                    elem: Box::new(elem),
                    len,
                });
            }
        }
    }

    if raw.starts_with('(') && raw.ends_with(')') {
        let inner = raw[1..raw.len() - 1].trim();
        if inner.is_empty() {
            return Some(AbiType::Tuple(Vec::new()));
        }
        let parts = split_top_level_commas(inner)?;
        let mut elems = Vec::with_capacity(parts.len());
        for p in parts {
            elems.push(parse_abi_type(p.trim())?);
        }
        return Some(AbiType::Tuple(elems));
    }

    match raw {
        "address" => Some(AbiType::Address),
        "bool" => Some(AbiType::Bool),
        "bytes" => Some(AbiType::Bytes),
        "string" => Some(AbiType::String),
        "bytes32" => Some(AbiType::Bytes32),
        "uint" => Some(AbiType::Uint(256)),
        "int" => Some(AbiType::Int(256)),
        other => {
            if let Some(bits) = other.strip_prefix("uint") {
                let n: u16 = bits.parse().ok()?;
                if (8..=256).contains(&n) && n.is_multiple_of(8) {
                    return Some(AbiType::Uint(n));
                }
            }
            if let Some(bits) = other.strip_prefix("int") {
                let n: u16 = bits.parse().ok()?;
                if (8..=256).contains(&n) && n.is_multiple_of(8) {
                    return Some(AbiType::Int(n));
                }
            }
            if let Some(n) = other.strip_prefix("bytes") {
                let k: u8 = n.parse().ok()?;
                if (1..=32).contains(&k) {
                    return Some(if k == 32 {
                        AbiType::Bytes32
                    } else {
                        AbiType::FixedBytes(k)
                    });
                }
            }
            None
        }
    }
}

fn split_top_level_commas(s: &str) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            ',' if depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    parts.push(&s[start..]);
    Some(parts)
}

fn layout_abi_params(types: &[AbiType]) -> (Vec<AbiParam>, usize) {
    let mut params = Vec::with_capacity(types.len());
    let mut offset = 4u64;
    for ty in types {
        let is_dynamic = ty.is_dynamic();
        params.push(AbiParam {
            offset,
            ty: ty.clone(),
            is_dynamic,
        });
        offset += (ty.head_words() as u64) * 32;
    }
    (params, (offset as usize).saturating_sub(4))
}

/// Runs `loom_evm::reason::product::ReducedProduct` over a [`Hit`]'s dominating guards
/// to prune statically infeasible targets and synthesize deterministic initial calldata seeds.
pub fn analyze_hit_feasibility(
    program: &EpProgram,
    hit: &Hit,
    abi: Option<&FunctionAbi>,
) -> TargetSeedPlan {
    analyze_guards_with_reduced_product(
        program.graph(),
        hit.selector,
        &hit.dominating_guards,
        abi,
    )
}

/// Core `ReducedProduct` solver over an arbitrary list of [`GuardConstraint`]s.
pub fn analyze_guards_with_reduced_product(
    graph: &Graph,
    selector: Option<[u8; 4]>,
    guards: &[GuardConstraint],
    abi: Option<&FunctionAbi>,
) -> TargetSeedPlan {
    let mut interner = TermInterner::new(graph);
    let mut product = ReducedProduct::new();
    let mut neq_consts: BTreeMap<u32, Vec<Word>> = BTreeMap::new();
    let mut guard_slots = BTreeSet::new();

    // Seed ABI type TNum hints for known parameters.
    if let Some(fn_abi) = abi {
        for param in &fn_abi.params {
            let hint = param.ty.tnum_hint();
            if hint != TNum::UNKNOWN {
                let id = interner.intern(&Term::CalldataWord {
                    offset: param.offset,
                });
                product.assert_tnum(id, hint);
            }
        }
    }

    // Seed built-in domain facts (`Caller` and `Address` are 160-bit values).
    let caller_id = interner.intern(&Term::Caller);
    product.assert_tnum(caller_id, TNum::ADDRESS);
    let this_id = interner.intern(&Term::Env {
        kind: InputKind::Address,
        index: None,
    });
    product.assert_tnum(this_id, TNum::ADDRESS);
    let call_value_id = interner.intern(&Term::CallValue);
    product.ensure(call_value_id);
    let cd_size_id = interner.intern(&Term::CalldataSize);
    product.ensure(cd_size_id);

    // Assert every dominating guard into ReducedProduct.
    for g in guards {
        collect_storage_slots_in_term(graph, &g.cond, &mut guard_slots, 0);
        assert_guard_term(
            &mut interner,
            &mut product,
            &mut neq_consts,
            &g.cond,
            g.polarity,
            0,
        );
    }

    product.saturate();

    // Check explicit `x != c` contradictions after saturation.
    let mut unsat = product.is_unsat();
    if !unsat {
        for (&id, forbidden) in &neq_consts {
            if let Some(exact) = product.const_of(id) {
                if forbidden.contains(&exact) {
                    unsat = true;
                    break;
                }
            }
        }
    }

    // Extract calldatasize bounds.
    let cd_range = product.range_of(cd_size_id);
    let min_calldata_size = big_to_word(&cd_range.lo).and_then(Word::as_u64);
    let max_calldata_size = if cd_range.hi < word_max() {
        big_to_word(&cd_range.hi).and_then(Word::as_u64)
    } else {
        None
    };

    // Extract msg.value bounds.
    let cv_range = product.range_of(call_value_id);
    let call_value_min = big_to_word(&cv_range.lo).unwrap_or(Word::ZERO).0;
    let call_value_max = big_to_word(&cv_range.hi)
        .unwrap_or(Word([0xff; 32]))
        .0;
    let call_value_exact = product.const_of(call_value_id).map(|w| w.0);

    // Extract caller equality facts.
    let caller_exact = product.const_of(caller_id).map(|w| {
        let mut a = [0u8; 20];
        a.copy_from_slice(&w.0[12..32]);
        a
    });
    let caller_rep = product.dst.find_const(caller_id);
    let this_rep = product.dst.find_const(this_id);

    let mut caller_equals_storage_slots = Vec::new();
    for (&slot_id, &root) in &interner.storage_slot_ids {
        if product.dst.find_const(slot_id) == caller_rep {
            caller_equals_storage_slots.push(root);
        }
    }
    caller_equals_storage_slots.sort();
    caller_equals_storage_slots.dedup();

    // Extract per-calldata-word constraints.
    let mut word_constraints = BTreeMap::new();
    for (&offset, &wid) in &interner.calldata_word_ids {
        let rep = product.dst.find_const(wid);
        let tnum = product.tnum_of(wid);
        let range = product.range_of(wid);
        let exact = product.const_of(wid).map(|w| w.0);
        let min = big_to_word(&range.lo).unwrap_or(Word::ZERO).0;
        let max = big_to_word(&range.hi).unwrap_or(Word([0xff; 32])).0;

        let mut eq_slots = Vec::new();
        for (&slot_id, &root) in &interner.storage_slot_ids {
            if product.dst.find_const(slot_id) == rep {
                eq_slots.push(root);
            }
        }
        eq_slots.sort();
        eq_slots.dedup();

        let mut not_eq = Vec::new();
        for &member in product.dst.class_members(rep) {
            if let Some(list) = neq_consts.get(&member) {
                for w in list {
                    if !not_eq.contains(&w.0) {
                        not_eq.push(w.0);
                    }
                }
            }
        }

        word_constraints.insert(
            offset,
            WordConstraint {
                offset,
                exact,
                tnum_value: tnum.value.0,
                tnum_mask: tnum.mask.0,
                min,
                max,
                equals_caller: rep == caller_rep,
                equals_this: rep == this_rep,
                equals_storage_slots: eq_slots,
                not_equal: not_eq,
            },
        );
    }

    let initial_calldata = if unsat {
        Vec::new()
    } else {
        synthesize_initial_calldata(
            selector,
            abi,
            min_calldata_size,
            &word_constraints,
        )
    };

    TargetSeedPlan {
        feasible: !unsat,
        selector,
        min_calldata_size,
        max_calldata_size,
        call_value_min,
        call_value_max,
        call_value_exact,
        caller_exact,
        caller_equals_storage_slots,
        word_constraints,
        guard_slots,
        initial_calldata,
    }
}

/// Builds a rich per-contract dictionary from `ep::Graph` constants, storage slots,
/// selectors, and raw bytecode `PUSH` immediates.
pub fn extract_contract_dictionary(program: &EpProgram) -> ContractDictionary {
    let graph = program.graph();
    let mut words: BTreeSet<[u8; 32]> = BTreeSet::new();
    let mut addresses: BTreeSet<[u8; 20]> = BTreeSet::new();
    let mut selectors: BTreeSet<[u8; 4]> = BTreeSet::new();
    let mut storage_slots: BTreeSet<[u8; 32]> = BTreeSet::new();

    for key in graph.entries.keys() {
        if let Some(sel) = parse_selector_key(key) {
            selectors.insert(sel);
        }
    }

    // Collect constants & actual storage slots from all interned terms (O(V), no recursive walk on non-storage terms).
    for term in graph.terms.values() {
        match term {
            Term::Const { value } => {
                record_const_word(*value, &mut words, &mut addresses);
            }
            Term::Storage { slot, .. } | Term::StorageRead { slot, .. } => {
                if let Some(root) = classify_slot_term(graph, slot, 0) {
                    storage_slots.insert(root.base_slot_bytes());
                }
            }
            _ => {}
        }
    }
    // Also collect explicit SSTORE / Read node storage slots.
    for node in graph.nodes.values() {
        match &node.op {
            NodeOp::Effect {
                kind: loom_evm::ep::model::EffectKind::Sstore,
                args,
                ..
            } => {
                if let Some(slot) = args.get("slot") {
                    if let Some(root) = classify_slot_term(graph, slot, 0) {
                        storage_slots.insert(root.base_slot_bytes());
                    }
                }
            }
            NodeOp::Read { slot, .. } => {
                if let Some(root) = classify_slot_term(graph, slot, 0) {
                    storage_slots.insert(root.base_slot_bytes());
                }
            }
            _ => {}
        }
    }

    // Collect constants from bytecode PUSH immediates (handles un-folded constants & addresses).
    if let Ok(bc) = Bytecode::decode(program.code().to_vec()) {
        for inst in bc.instructions() {
            let Some(width) = inst.opcode.push_width() else {
                continue;
            };
            if inst.immediate.len() != width {
                continue;
            }
            if width == 4 {
                let mut sel = [0u8; 4];
                sel.copy_from_slice(&inst.immediate);
                if sel != [0, 0, 0, 0] && sel != [0xff, 0xff, 0xff, 0xff] {
                    selectors.insert(sel);
                }
            }
            let mut padded = [0u8; 32];
            padded[32 - width..].copy_from_slice(&inst.immediate);
            let w = Word(padded);
            record_const_word(w, &mut words, &mut addresses);
            if width == 20 {
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&inst.immediate);
                if !is_mask_address(&addr) {
                    addresses.insert(addr);
                }
            }
        }
    }

    ContractDictionary {
        words: words.into_iter().collect(),
        addresses: addresses.into_iter().collect(),
        selectors: selectors.into_iter().collect(),
        storage_slots: storage_slots.into_iter().collect(),
    }
}

fn record_const_word(
    w: Word,
    words: &mut BTreeSet<[u8; 32]>,
    addresses: &mut BTreeSet<[u8; 20]>,
) {
    words.insert(w.0);
    // Heuristic for embedded 20-byte addresses: top 12 bytes zero, non-trivial low 20 bytes.
    if w.0[..12].iter().all(|&b| b == 0) {
        let mut addr = [0u8; 20];
        addr.copy_from_slice(&w.0[12..32]);
        let nonzero_bytes = addr.iter().filter(|&&b| b != 0).count();
        if nonzero_bytes >= 6 && !is_mask_address(&addr) {
            addresses.insert(addr);
        }
    }
}

fn is_mask_address(addr: &[u8; 20]) -> bool {
    addr.iter().all(|&b| b == 0xff) || addr.iter().all(|&b| b == 0)
}

// ---------------------------------------------------------------------------
// Internal helpers for ReducedProduct translation
// ---------------------------------------------------------------------------

struct TermInterner<'a> {
    graph: &'a Graph,
    next_id: u32,
    by_term: FxHashMap<Term, u32>,
    calldata_word_ids: BTreeMap<u64, u32>,
    storage_slot_ids: BTreeMap<u32, SlotRoot>,
}

impl<'a> TermInterner<'a> {
    fn new(graph: &'a Graph) -> Self {
        Self {
            graph,
            next_id: 1,
            by_term: FxHashMap::default(),
            calldata_word_ids: BTreeMap::new(),
            storage_slot_ids: BTreeMap::new(),
        }
    }

    fn resolve<'b>(&'b self, mut term: &'b Term) -> &'b Term {
        let mut hops = 0;
        while let Term::Ref { id } = term {
            hops += 1;
            if hops > 32 {
                break;
            }
            match self.graph.terms.get(id) {
                Some(next) => term = next,
                None => break,
            }
        }
        term
    }

    fn intern(&mut self, term: &Term) -> u32 {
        let resolved = self.resolve(term).clone();
        // Canonicalize `CalldataAt { offset: Const(off) }` -> `CalldataWord { offset: off }`
        // so both forms share one DST class, TNum, Range, and `word_constraints` entry!
        let canonical = match &resolved {
            Term::CalldataAt { offset } => {
                if let Term::Const { value } = self.resolve(offset) {
                    if let Some(off) = value.as_u64() {
                        Term::CalldataWord { offset: off }
                    } else {
                        resolved
                    }
                } else {
                    resolved
                }
            }
            _ => resolved,
        };
        if let Some(&id) = self.by_term.get(&canonical) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.by_term.insert(canonical.clone(), id);

        match &canonical {
            Term::CalldataWord { offset } => {
                self.calldata_word_ids.entry(*offset).or_insert(id);
            }
            Term::Storage { slot, .. } | Term::StorageRead { slot, .. } => {
                if let Some(root) = classify_slot_term(self.graph, slot, 0) {
                    self.storage_slot_ids.insert(id, root);
                }
            }
            _ => {}
        }
        id
    }

    fn intern_with_product(&mut self, product: &mut ReducedProduct, term: &Term, depth: u32) -> u32 {
        let resolved = self.resolve(term).clone();
        let id = self.intern(&resolved);
        if depth > 24 {
            product.ensure(id);
            return id;
        }
        match &resolved {
            Term::Const { value } => {
                product.assert_const(id, *value);
            }
            Term::Caller | Term::Origin => {
                product.assert_tnum(id, TNum::ADDRESS);
            }
            Term::Env {
                kind: InputKind::Address | InputKind::Coinbase,
                ..
            } => {
                product.assert_tnum(id, TNum::ADDRESS);
            }
            Term::Cast { bits, value } => {
                let inner = self.intern_with_product(product, value, depth + 1);
                let mask_tnum = TNum::low_bits(*bits);
                let inner_tnum = product.tnum_of(inner);
                if inner_tnum.fits_in_mask(mask_tnum.possible_ones()) {
                    // Redundant cast (e.g. `address(calldata_word)` where word is already 160-bit)
                    product.assert_eq(id, inner);
                } else {
                    product.assert_tnum(id, inner_tnum.bit_and(mask_tnum));
                }
            }
            Term::Binary { op, left, right } => {
                let l_id = self.intern_with_product(product, left, depth + 1);
                let r_id = self.intern_with_product(product, right, depth + 1);
                product.register_compound(id, SigOp::Binary(*op), vec![l_id, r_id]);

                // Bitwise mask propagation: `x & ((1 << k) - 1)`
                if *op == BinaryOp::And {
                    let lt = product.tnum_of(l_id);
                    let rt = product.tnum_of(r_id);
                    product.assert_tnum(id, lt.bit_and(rt));
                    if let Some(c) = product.const_of(r_id) {
                        if let Some(bits) = low_bit_mask_width(c) {
                            let mask = TNum::low_bits(bits);
                            if lt.fits_in_mask(mask.possible_ones()) {
                                product.assert_eq(id, l_id);
                            }
                        }
                    } else if let Some(c) = product.const_of(l_id) {
                        if let Some(bits) = low_bit_mask_width(c) {
                            let mask = TNum::low_bits(bits);
                            if rt.fits_in_mask(mask.possible_ones()) {
                                product.assert_eq(id, r_id);
                            }
                        }
                    }
                } else if *op == BinaryOp::Or {
                    product.assert_tnum(id, product.tnum_of(l_id).bit_or(product.tnum_of(r_id)));
                } else if *op == BinaryOp::Xor {
                    product.assert_tnum(id, product.tnum_of(l_id).bit_xor(product.tnum_of(r_id)));
                } else if *op == BinaryOp::Shr {
                    if let Some(shift) = product.const_of(l_id).and_then(Word::as_u32) {
                        product.assert_tnum(id, product.tnum_of(r_id).shr_const(shift));
                    } else if let Some(shift) = product.const_of(r_id).and_then(Word::as_u32) {
                        product.assert_tnum(id, product.tnum_of(l_id).shr_const(shift));
                    }
                } else if *op == BinaryOp::Shl {
                    if let Some(shift) = product.const_of(r_id).and_then(Word::as_u32) {
                        product.assert_tnum(id, product.tnum_of(l_id).shl_const(shift));
                    }
                }
            }
            Term::Unary { op, value } => {
                let v_id = self.intern_with_product(product, value, depth + 1);
                product.register_compound(id, SigOp::Unary(*op), vec![v_id]);
                if matches!(op, UnaryOp::IsZero | UnaryOp::NonZero) {
                    product.assert_tnum(id, TNum::BOOL);
                }
            }
            _ => {
                product.ensure(id);
            }
        }
        id
    }
}

fn assert_guard_term(
    interner: &mut TermInterner<'_>,
    product: &mut ReducedProduct,
    neq_consts: &mut BTreeMap<u32, Vec<Word>>,
    term: &Term,
    polarity: bool,
    depth: u32,
) {
    if depth > 24 {
        return;
    }
    let resolved = interner.resolve(term).clone();
    match &resolved {
        Term::Const { value } => {
            let is_true = !value.is_zero();
            if is_true != polarity {
                // Force unsat via empty interval `[1, 0]`
                let dummy = interner.intern(&Term::word(0));
                product.assert_range(
                    dummy,
                    Range {
                        lo: BigInt::one(),
                        hi: BigInt::from(0),
                    },
                );
            }
        }
        Term::Unary {
            op: UnaryOp::IsZero,
            value,
        } => {
            assert_guard_term(interner, product, neq_consts, value, !polarity, depth + 1);
        }
        Term::Unary {
            op: UnaryOp::NonZero,
            value,
        } => {
            assert_guard_term(interner, product, neq_consts, value, polarity, depth + 1);
        }
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } if polarity => {
            // `a && b == true` -> assert both `a` and `b` when they are boolean comparisons.
            if is_boolean_expr(interner, left) && is_boolean_expr(interner, right) {
                assert_guard_term(interner, product, neq_consts, left, true, depth + 1);
                assert_guard_term(interner, product, neq_consts, right, true, depth + 1);
                return;
            }
            // Otherwise bitwise `(x & mask) != 0`
            let l_id = interner.intern_with_product(product, left, depth + 1);
            let r_id = interner.intern_with_product(product, right, depth + 1);
            let combined = interner.intern_with_product(product, &resolved, depth + 1);
            product.assert_tnum(combined, product.tnum_of(l_id).bit_and(product.tnum_of(r_id)));
            product.assert_range(
                combined,
                Range {
                    lo: BigInt::one(),
                    hi: word_max(),
                },
            );
        }
        Term::Binary {
            op: BinaryOp::Or,
            left,
            right,
        } if !polarity => {
            // `!(a || b)` -> `!a && !b`
            assert_guard_term(interner, product, neq_consts, left, false, depth + 1);
            assert_guard_term(interner, product, neq_consts, right, false, depth + 1);
        }
        Term::Binary { op, left, right } => {
            let l_id = interner.intern_with_product(product, left, depth + 1);
            let r_id = interner.intern_with_product(product, right, depth + 1);

            // Also unwrap trivial low-bit mask wrappers (`(x & 0xffff...) == c`) onto `x` when `c` fits!
            let l_unwrapped = unwrap_redundant_mask(interner, product, left, r_id);
            let r_unwrapped = unwrap_redundant_mask(interner, product, right, l_id);

            match op {
                BinaryOp::Eq => {
                    if polarity {
                        product.assert_eq(l_id, r_id);
                        if let Some(u) = l_unwrapped {
                            product.assert_eq(u, r_id);
                        }
                        if let Some(u) = r_unwrapped {
                            product.assert_eq(l_id, u);
                        }
                    } else {
                        assert_not_equal(product, neq_consts, l_id, r_id);
                    }
                }
                BinaryOp::Ne => {
                    if polarity {
                        assert_not_equal(product, neq_consts, l_id, r_id);
                    } else {
                        product.assert_eq(l_id, r_id);
                        if let Some(u) = l_unwrapped {
                            product.assert_eq(u, r_id);
                        }
                        if let Some(u) = r_unwrapped {
                            product.assert_eq(l_id, u);
                        }
                    }
                }
                BinaryOp::Lt => assert_order(product, l_id, r_id, "<", polarity),
                BinaryOp::Le => assert_order(product, l_id, r_id, "<=", polarity),
                BinaryOp::Gt => assert_order(product, l_id, r_id, ">", polarity),
                BinaryOp::Ge => assert_order(product, l_id, r_id, ">=", polarity),
                BinaryOp::SGe | BinaryOp::SLt | BinaryOp::SLe | BinaryOp::SGt => {
                    // Handle Solidity 0.8 ABI length check `(calldatasize - 4) s>= N`
                    if let Some(min_sz) =
                        extract_min_calldatasize(interner.graph, &resolved, polarity)
                    {
                        let cd_id = interner.intern(&Term::CalldataSize);
                        product.assert_range(
                            cd_id,
                            Range {
                                lo: BigInt::from(min_sz),
                                hi: word_max(),
                            },
                        );
                    }
                }
                _ => {
                    let id = interner.intern_with_product(product, &resolved, depth + 1);
                    if !polarity {
                        product.assert_const(id, Word::ZERO);
                    } else {
                        product.assert_range(
                            id,
                            Range {
                                lo: BigInt::one(),
                                hi: word_max(),
                            },
                        );
                    }
                }
            }
        }
        _ => {
            let id = interner.intern_with_product(product, &resolved, depth + 1);
            if !polarity {
                product.assert_const(id, Word::ZERO);
            } else {
                product.assert_range(
                    id,
                    Range {
                        lo: BigInt::one(),
                        hi: word_max(),
                    },
                );
            }
        }
    }
}

fn unwrap_redundant_mask(
    interner: &mut TermInterner<'_>,
    product: &mut ReducedProduct,
    side: &Term,
    other_id: u32,
) -> Option<u32> {
    let resolved = interner.resolve(side).clone();
    match resolved {
        Term::Cast { bits, value } => {
            let mask = TNum::low_bits(bits);
            if product.tnum_of(other_id).fits_in_mask(mask.possible_ones()) {
                let inner_id = interner.intern(&value);
                product.assert_tnum(inner_id, mask);
                return Some(inner_id);
            }
            None
        }
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            let l_id = interner.intern(&left);
            let r_id = interner.intern(&right);
            if let Some(c) = product.const_of(r_id) {
                if let Some(bits) = low_bit_mask_width(c) {
                    let mask = TNum::low_bits(bits);
                    if product.tnum_of(other_id).fits_in_mask(mask.possible_ones()) {
                        product.assert_tnum(l_id, mask);
                        return Some(l_id);
                    }
                }
            } else if let Some(c) = product.const_of(l_id) {
                if let Some(bits) = low_bit_mask_width(c) {
                    let mask = TNum::low_bits(bits);
                    if product.tnum_of(other_id).fits_in_mask(mask.possible_ones()) {
                        product.assert_tnum(r_id, mask);
                        return Some(r_id);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn assert_not_equal(
    product: &mut ReducedProduct,
    neq_consts: &mut BTreeMap<u32, Vec<Word>>,
    l_id: u32,
    r_id: u32,
) {
    if let Some(c) = product.const_of(r_id) {
        if let Some(r) = equality_bound(unsigned_big(c), false) {
            product.assert_range(l_id, r);
        }
        neq_consts.entry(l_id).or_default().push(c);
    }
    if let Some(c) = product.const_of(l_id) {
        if let Some(r) = equality_bound(unsigned_big(c), false) {
            product.assert_range(r_id, r);
        }
        neq_consts.entry(r_id).or_default().push(c);
    }
}

fn assert_order(
    product: &mut ReducedProduct,
    l_id: u32,
    r_id: u32,
    rel: &str,
    polarity: bool,
) {
    // Normalize polarity: flip relation when polarity is false.
    let eff = match (rel, polarity) {
        ("<", true) | (">=", false) => "<",
        ("<=", true) | (">", false) => "<=",
        (">", true) | ("<=", false) => ">",
        (">=", true) | ("<", false) => ">=",
        _ => return,
    };

    match eff {
        "<" => product.assert_lt(l_id, r_id),
        "<=" => product.assert_le(l_id, r_id),
        ">" => product.assert_lt(r_id, l_id),
        ">=" => product.assert_le(r_id, l_id),
        _ => {}
    }

    if let Some(c) = product.const_of(r_id) {
        let bound = match eff {
            "<" => order_bound(unsigned_big(c), "lt", true),
            "<=" => order_bound(unsigned_big(c), "gt", false),
            ">" => order_bound(unsigned_big(c), "gt", true),
            ">=" => order_bound(unsigned_big(c), "lt", false),
            _ => return,
        };
        product.assert_range(l_id, bound);
    }
    if let Some(c) = product.const_of(l_id) {
        let bound = match eff {
            // `c < r`  <=>  `r > c`
            "<" => order_bound(unsigned_big(c), "gt", true),
            // `c <= r` <=>  `r >= c`
            "<=" => order_bound(unsigned_big(c), "lt", false),
            // `c > r`  <=>  `r < c`
            ">" => order_bound(unsigned_big(c), "lt", true),
            // `c >= r` <=>  `r <= c`
            ">=" => order_bound(unsigned_big(c), "gt", false),
            _ => return,
        };
        product.assert_range(r_id, bound);
    }
}

fn is_boolean_expr(interner: &TermInterner<'_>, term: &Term) -> bool {
    matches!(
        interner.resolve(term),
        Term::Binary {
            op: BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::SLt
                | BinaryOp::SLe
                | BinaryOp::SGt
                | BinaryOp::SGe,
            ..
        } | Term::Unary {
            op: UnaryOp::IsZero | UnaryOp::NonZero,
            ..
        }
    )
}

fn synthesize_initial_calldata(
    selector: Option<[u8; 4]>,
    abi: Option<&FunctionAbi>,
    min_calldata_size: Option<u64>,
    constraints: &BTreeMap<u64, WordConstraint>,
) -> Vec<Vec<u8>> {
    let mut head_bytes = abi.map_or(0, |a| a.head_width);
    for &off in constraints.keys() {
        let end = (off as usize).saturating_add(32).saturating_sub(4);
        head_bytes = head_bytes.max(end);
    }
    if let Some(min_sz) = min_calldata_size {
        let needed = (min_sz as usize).saturating_sub(4);
        head_bytes = head_bytes.max(needed);
    }
    // Round head to 32-byte words when selector is present and head > 0.
    if head_bytes > 0 && !head_bytes.is_multiple_of(32) {
        head_bytes = head_bytes.div_ceil(32) * 32;
    }

    let dyn_offsets: Vec<u64> = abi
        .map(|a| {
            a.params
                .iter()
                .filter(|p| p.is_dynamic)
                .map(|p| p.offset)
                .collect()
        })
        .unwrap_or_default();

    // Base seed: pick canonical midpoint/min feasible value per word + valid dynamic pointers.
    let build_variant = |pick_mode: u8| -> Vec<u8> {
        let mut buf = Vec::with_capacity(4 + head_bytes + dyn_offsets.len() * 64);
        if let Some(sel) = selector {
            buf.extend_from_slice(&sel);
        }
        buf.resize(buf.len() + head_bytes, 0u8);

        // Fill dynamic ABI pointers pointing right after the static head.
        let mut tail_rel = head_bytes as u64;
        for &off in &dyn_offsets {
            let idx = off as usize;
            if idx + 32 <= buf.len() {
                buf[idx..idx + 32].copy_from_slice(&Word::from_u64(tail_rel).0);
                // Append empty dynamic item (length = 0 word)
                buf.extend_from_slice(&[0u8; 32]);
                tail_rel += 32;
            }
        }

        // Apply solved word constraints.
        for (&off, c) in constraints {
            if dyn_offsets.contains(&off) && c.exact.is_none() {
                continue;
            }
            let idx = off as usize;
            if idx + 32 > buf.len() {
                buf.resize(idx + 32, 0u8);
            }
            let val = pick_word_for_constraint(c, pick_mode);
            buf[idx..idx + 32].copy_from_slice(&val);
        }
        buf
    };

    let mut seeds = Vec::new();
    for mode in 0..3 {
        let candidate = build_variant(mode);
        if !seeds.contains(&candidate) {
            seeds.push(candidate);
        }
    }
    seeds
}

fn pick_word_for_constraint(c: &WordConstraint, mode: u8) -> [u8; 32] {
    if let Some(exact) = c.exact {
        return exact;
    }
    let lo = Word(c.min);
    let hi = Word(c.max);
    let tnum = TNum {
        value: Word(c.tnum_value),
        mask: Word(c.tnum_mask),
    };
    let project = |w: Word| -> Word {
        // Force known bits from TNum while preserving unknown bits from `w`.
        (w & tnum.mask).bit_or(tnum.value)
    };

    let candidate = match mode {
        0 => {
            // Lower boundary (or lo + 1 if lo is excluded)
            if c.not_equal.contains(&lo.0) && lo < hi {
                lo.wrapping_add(Word::from_u64(1))
            } else {
                lo
            }
        }
        1 => {
            // Upper boundary (capped at reasonable value if unbounded)
            let cap = Word::from_u64(1_000_000);
            if hi > cap && lo < cap {
                cap
            } else if c.not_equal.contains(&hi.0) && hi > lo {
                hi.wrapping_sub(Word::from_u64(1))
            } else {
                hi
            }
        }
        _ => {
            // Interior witness `lo + 1` (or `1` if `[0, hi]`)
            let one = Word::from_u64(1);
            if lo < hi {
                lo.wrapping_add(one)
            } else {
                lo
            }
        }
    };

    let mut chosen = project(candidate);
    if c.not_equal.contains(&chosen.0) && chosen < hi {
        chosen = project(chosen.wrapping_add(Word::from_u64(1)));
    }
    chosen.0
}

// ---------------------------------------------------------------------------
// EP Graph helpers for payable & calldatasize detection
// ---------------------------------------------------------------------------

fn extract_min_calldatasize(graph: &Graph, term: &Term, polarity: bool) -> Option<u64> {
    let mut cur = term;
    let mut hops = 0;
    while let Term::Ref { id } = cur {
        hops += 1;
        if hops > 16 {
            return None;
        }
        cur = graph.terms.get(id)?;
    }
    match cur {
        Term::Unary {
            op: UnaryOp::IsZero,
            value,
        } => extract_min_calldatasize(graph, value, !polarity),
        Term::Binary { op, left, right } => {
            let l = deref_term(graph, left);
            let r = deref_term(graph, right);
            let is_cdsize = |t: &Term| {
                matches!(
                    t,
                    Term::CalldataSize
                        | Term::Env {
                            kind: InputKind::CallDataSize,
                            ..
                        }
                )
            };
            match (op, polarity, l, r) {
                (BinaryOp::Lt, false, x, Term::Const { value })
                | (BinaryOp::Ge, true, x, Term::Const { value })
                    if is_cdsize(x) =>
                {
                    value.as_u64()
                }
                (BinaryOp::Gt, false, Term::Const { value }, x)
                | (BinaryOp::Le, true, Term::Const { value }, x)
                    if is_cdsize(x) =>
                {
                    value.as_u64()
                }
                // Solidity 0.8 ABI head check: `(msg.data.length - 0x4) s>= HEAD_LEN`
                (
                    BinaryOp::SGe | BinaryOp::Ge,
                    true,
                    Term::Binary {
                        op: BinaryOp::Sub,
                        left: sub_l,
                        right: sub_r,
                    },
                    Term::Const { value },
                )
                | (
                    BinaryOp::SLt | BinaryOp::Lt,
                    false,
                    Term::Binary {
                        op: BinaryOp::Sub,
                        left: sub_l,
                        right: sub_r,
                    },
                    Term::Const { value },
                ) => {
                    if is_cdsize(deref_term(graph, sub_l)) {
                        if let Term::Const { value: base } = deref_term(graph, sub_r) {
                            return base.as_u64()?.checked_add(value.as_u64()?);
                        }
                    }
                    None
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn deref_term<'a>(graph: &'a Graph, mut term: &'a Term) -> &'a Term {
    let mut hops = 0;
    while let Term::Ref { id } = term {
        hops += 1;
        if hops > 16 {
            break;
        }
        match graph.terms.get(id) {
            Some(next) => term = next,
            None => break,
        }
    }
    term
}

pub(crate) fn is_entry_payable_nodes(graph: &Graph, nodes: &[&Node]) -> bool {
    // Fast pre-check: if no guard in this entry checks `msg.value == 0`, it is payable immediately
    // without calling `dominating_guards` on every halt node.
    let has_callvalue_zero_guard = nodes.iter().any(|n| match &n.op {
        NodeOp::Decision { guard } | NodeOp::Assume { guard, .. } => graph
            .guards
            .get(guard)
            .is_some_and(|gn| {
                is_callvalue_zero_guard(graph, &gn.cond, true)
                    || is_callvalue_zero_guard(graph, &gn.cond, false)
            }),
        _ => false,
    });
    if !has_callvalue_zero_guard {
        return true;
    }

    let normal_halts: Vec<&Node> = nodes
        .iter()
        .copied()
        .filter(|n| {
            matches!(
                n.op,
                NodeOp::Halt {
                    outcome: HaltKind::Return | HaltKind::Stop,
                    ..
                }
            )
        })
        .collect();
    if normal_halts.is_empty() {
        return true;
    }
    // Non-payable iff EVERY normal halt is dominated by `msg.value == 0`.
    let all_require_zero_value = normal_halts.iter().all(|halt| {
        dominating_guards(graph, halt.id).into_iter().any(|(gid, pol)| {
            graph
                .guards
                .get(&gid)
                .is_some_and(|gn| is_callvalue_zero_guard(graph, &gn.cond, pol))
        })
    });
    !all_require_zero_value
}

fn is_callvalue_zero_guard(graph: &Graph, cond: &Term, polarity: bool) -> bool {
    match deref_term(graph, cond) {
        Term::CallValue => !polarity,
        Term::Unary {
            op: UnaryOp::IsZero,
            value,
        } => is_callvalue_zero_guard(graph, value, !polarity),
        Term::Unary {
            op: UnaryOp::NonZero,
            value,
        } => is_callvalue_zero_guard(graph, value, polarity),
        Term::Binary {
            op: BinaryOp::Eq,
            left,
            right,
        } if polarity => matches!(
            (deref_term(graph, left), deref_term(graph, right)),
            (Term::CallValue, Term::Const { value }) | (Term::Const { value }, Term::CallValue)
                if value.is_zero()
        ),
        _ => false,
    }
}
