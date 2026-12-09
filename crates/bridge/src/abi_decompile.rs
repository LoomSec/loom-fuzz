//! Pure Static Bytecode ABI Grammar Decompiler (zero `SigDb` dependence).
//!
//! Reconstructs exact Solidity/Vyper ABI schemas (`FunctionAbi` / `AbiParam` / `AbiType`,
//! including arbitrary-depth nested dynamic `Tuple`, `Array`, `Bytes`, and exact sub-256-bit
//! `Bool` / `Address` / `Uint(k)` / `Int(k)` / `FixedBytes(n)` types) by running a structural
//! fixed-point pass directly over `loom_evm::ep::Program::graph()`.
//!
//! ## Formal Calldata Base Lattice (`BaseExpr`)
//! Every dynamic ABI scope is anchored at a symbolic base offset in calldata:
//! - `BaseExpr::Root` (`0x4`, immediately after the 4-byte function selector), or
//! - `BaseExpr::Deref { parent, field_off }` (`parent + calldata_at(parent + field_off)`).
//!
//! From guard predicates and expressions in an entry (and its applied helpers), we extract:
//! 1. **Tuple Head Widths**: `(msg.data.length - base) s>= 32*k` (or `>= 32*k`) => `base` has `k` head slots.
//! 2. **Dynamic Pointer Slots**: `p <= u64::MAX`, `base + p + 0x1f s< msg.data.length`, or any dereference
//!    `calldata_at(base + p + ...)` / `calldata(base + p + ..., ...)` => slot `(base, field_off)` points to
//!    child scope `Deref(base, field_off)`.
//! 3. **Dynamic Node Classification** (for `child = Deref(base, field_off)`):
//!    - Has tuple head-size check `(msg.data.length - child) s>= 32*k` or accesses static fields at `child + 32*j` (`j >= 1`)
//!      => `AbiType::Tuple(fields[0..k])` (recursively solved).
//!    - Length word `L = calldata_at(child)` scaled by stride `32` (`L << 5` or `L * 32`) or `32*m`
//!      => `AbiType::Array { elem, len: None }` (refining `elem` for nested `bytes[]` / struct arrays / typed scalars).
//!    - Length word `L = calldata_at(child)` used with stride `1` (`child + 0x20 + L <= msg.data.length` or
//!      `Calldata { offset: child + 0x20, length: L }`) => `AbiType::Bytes`.
//! 4. **Exact Bitwidth / Sign Type Refinement** on any slot `(base, field_off)`:
//!    - `x == nonzero(x)` => `AbiType::Bool`
//!    - `x == signextend(b, x)` (`b < 31`) => `AbiType::Int(8 * (b + 1))`
//!    - `x == (x & low_mask(k))` or `x == Cast(k, x)`:
//!      `k == 1` => `Bool`, `k == 160` => `Address`, `k` in `8..=248` (`8 | k`) => `Uint(k)`
//!    - `x == (x & high_mask(8*n))` => `AbiType::FixedBytes(n)`

use std::collections::{BTreeMap, BTreeSet};

use loom_evm::ep::graph::{Graph, NodeOp};
use loom_evm::ep::Program as EpProgram;
use loom_evm::term::model::{BinaryOp, Term, UnaryOp};
use loom_evm::term::tnum::low_bit_mask_width;
use loom_evm::term::InputKind;
use loom_evm::word::Word;
use rustc_hash::FxHashSet;

use crate::icfg::parse_selector_key;
use crate::raw_dep::RegionIndex;
use crate::seed_facts::{AbiParam, AbiType, FunctionAbi};

/// Symbolic calldata base offset for recursive ABI decoding.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BaseExpr {
    /// Function argument root (`0x4`, right after the 4-byte selector).
    Root,
    /// Dynamic offset dereference: `parent + calldata_at(parent + field_off)`.
    Deref {
        parent: Box<BaseExpr>,
        field_off: u64,
    },
}

impl BaseExpr {
    fn depth(&self) -> usize {
        match self {
            Self::Root => 0,
            Self::Deref { parent, .. } => 1 + parent.depth(),
        }
    }
}

/// Linear decomposition of a calldata address term: `base + const_offset`.
#[derive(Clone, Debug, Eq, PartialEq)]
struct CalldataAddr {
    base: BaseExpr,
    offset: u64,
}

/// Collected structural facts for one dynamic or root scope `BaseExpr`.
#[derive(Clone, Debug, Default)]
struct ScopeFacts {
    /// Minimum tuple head bytes observed via `(calldatasize - base) >= H` (multiple of 32).
    head_bytes: u64,
    /// Observed static field offsets `0, 32, 64, ...` accessed via `calldata_at(base + field_off)`.
    accessed_fields: BTreeSet<u64>,
    /// Fields proven to be dynamic offset pointers (`p <= u64::MAX` or dereferenced as `Deref(base, off)`).
    dynamic_fields: BTreeSet<u64>,
    /// Scalar type refinements per field offset (higher priority overwrites lower).
    field_types: BTreeMap<u64, (u8, AbiType)>,
    /// Observed length-word bounds check at `base + 0` (`calldata_at(base) <= u64::MAX`).
    has_len_word: bool,
    /// Observed element stride (in bytes) multiplying `L = calldata_at(base)` (`1` = `bytes`, `32` = `T[]`, `32*m` = `struct[m][]`).
    len_stride: Option<u64>,
    /// True if `Term::Calldata { offset: base + 32, length: calldata_at(base) }` was observed.
    has_raw_byte_slice: bool,
    /// True if an inner loop / helper indicates array elements are themselves dynamic pointers (e.g. `bytes[]` / `Tuple[]`).
    array_elem_is_dynamic: bool,
    /// Element scalar type hint when elements of this array are checked with a mask/signextend.
    array_elem_scalar: Option<(u8, AbiType)>,
}

/// Decompiles ABI schemas for every external entry in `program` purely from bytecode `ep::Graph`
/// (ZERO `SigDb` lookups).
pub fn decompile_contract_abis(program: &EpProgram) -> BTreeMap<Option<[u8; 4]>, FunctionAbi> {
    let graph = program.graph();
    let ridx = RegionIndex::build(graph);
    let mut out = BTreeMap::new();
    for entry_key in graph.entries.keys() {
        let selector = parse_selector_key(entry_key);
        let abi = decompile_entry_abi_indexed(graph, &ridx, entry_key, selector);
        out.insert(selector, abi);
    }
    out
}

/// Decompiles a single function entry's [`FunctionAbi`] purely from `ep::Program::graph()`
/// (ZERO `SigDb` lookups).
pub fn decompile_entry_abi(
    program: &EpProgram,
    entry_key: &str,
    selector: Option<[u8; 4]>,
) -> FunctionAbi {
    let graph = program.graph();
    let ridx = RegionIndex::build(graph);
    decompile_entry_abi_indexed(graph, &ridx, entry_key, selector)
}

pub(crate) fn decompile_entry_abi_indexed(
    graph: &Graph,
    ridx: &RegionIndex<'_>,
    entry_key: &str,
    selector: Option<[u8; 4]>,
) -> FunctionAbi {
    let entry_only_nodes = ridx.entry_nodes(entry_key);
    let nodes = ridx.entry_and_helper_nodes(entry_key);

    let mut scopes: BTreeMap<BaseExpr, ScopeFacts> = BTreeMap::new();
    scopes.entry(BaseExpr::Root).or_default();
    let mut observed_root_offsets: BTreeSet<u64> = BTreeSet::new();
    let mut has_dynamic_calldata = false;
    let mut visited_terms: FxHashSet<u32> = FxHashSet::default();
    let mut visited_guards: FxHashSet<u32> = FxHashSet::default();

    // Pass 1: Scan all guards, effects, reads, and applied helpers to populate `scopes`.
    for &node in &nodes {
        match &node.op {
            NodeOp::Decision { guard } | NodeOp::Assume { guard, .. } => {
                if let Some(gn) = graph.guards.get(guard) {
                    analyze_guard_expr(
                        graph,
                        &gn.cond,
                        &mut scopes,
                        &mut has_dynamic_calldata,
                        &mut visited_guards,
                    );
                    scan_term_accesses(
                        graph,
                        &gn.cond,
                        &mut scopes,
                        &mut observed_root_offsets,
                        &mut has_dynamic_calldata,
                        &mut visited_terms,
                        0,
                    );
                }
            }
            NodeOp::Effect { kind, args, .. } => {
                for (role, term) in args {
                    scan_term_accesses(
                        graph,
                        term,
                        &mut scopes,
                        &mut observed_root_offsets,
                        &mut has_dynamic_calldata,
                        &mut visited_terms,
                        0,
                    );
                    // Usage-based type hint: target of CALL/STATICCALL/DELEGATECALL is an Address.
                    if role == "target" && kind.is_call() {
                        record_address_usage(graph, term, &mut scopes);
                    }
                }
            }
            NodeOp::Read { slot, .. } => {
                scan_term_accesses(
                    graph,
                    slot,
                    &mut scopes,
                    &mut observed_root_offsets,
                    &mut has_dynamic_calldata,
                    &mut visited_terms,
                    0,
                );
            }
            NodeOp::Halt { data, .. } => {
                scan_term_accesses(
                    graph,
                    data,
                    &mut scopes,
                    &mut observed_root_offsets,
                    &mut has_dynamic_calldata,
                    &mut visited_terms,
                    0,
                );
            }
            NodeOp::Apply { application } => {
                if let Some(app) = graph.applications.get(application) {
                    for arg in app.bindings.values() {
                        scan_term_accesses(
                            graph,
                            arg,
                            &mut scopes,
                            &mut observed_root_offsets,
                            &mut has_dynamic_calldata,
                            &mut visited_terms,
                            0,
                        );
                    }
                    // Inspect applied helper body for dynamic array element decoding (e.g. `bytes[]` / `struct[]`)
                    // by correlating helper's `Formal` pointer/length args with caller's `Deref` scopes.
                    inspect_helper_for_array_elements(graph, ridx, app, &mut scopes);
                }
            }
            _ => {}
        }
    }

    // Pass 2: Propagate child Deref existence back to parent `dynamic_fields` until fixpoint.
    let all_bases: Vec<BaseExpr> = scopes.keys().cloned().collect();
    for base in all_bases {
        let mut cur = base;
        while let BaseExpr::Deref { parent, field_off } = cur {
            let p_facts = scopes.entry((*parent).clone()).or_default();
            p_facts.dynamic_fields.insert(field_off);
            p_facts.accessed_fields.insert(field_off);
            has_dynamic_calldata = true;
            cur = *parent;
        }
    }

    // Pass 3: Reconstruct top-level `AbiParam` list recursively from `BaseExpr::Root`.
    let root_head_words = infer_tuple_word_count(scopes.get(&BaseExpr::Root));
    let mut params = Vec::with_capacity(root_head_words);
    for idx in 0..root_head_words {
        let field_off = (idx as u64) * 32;
        let ty = reconstruct_field_type(&BaseExpr::Root, field_off, &scopes, 0);
        let is_dynamic = ty.is_dynamic();
        if is_dynamic {
            has_dynamic_calldata = true;
        }
        params.push(AbiParam {
            offset: 4 + field_off,
            ty,
            is_dynamic,
        });
    }

    let head_width = root_head_words * 32;
    let payable = crate::seed_facts::is_entry_payable_nodes(graph, &entry_only_nodes);
    if !params.is_empty() {
        has_dynamic_calldata = params.iter().any(|p| p.is_dynamic);
    }

    FunctionAbi {
        selector,
        signature: None,
        candidate_signatures: Vec::new(),
        params,
        head_width,
        payable,
        observed_word_offsets: observed_root_offsets.into_iter().collect(),
        has_dynamic_calldata,
    }
}

fn infer_tuple_word_count(facts: Option<&ScopeFacts>) -> usize {
    let Some(f) = facts else {
        return 0;
    };
    let mut max_bytes = f.head_bytes;
    for &off in &f.accessed_fields {
        if off.is_multiple_of(32) && off < 32 * 32 {
            max_bytes = max_bytes.max(off + 32);
        }
    }
    for &off in &f.dynamic_fields {
        if off.is_multiple_of(32) && off < 32 * 32 {
            max_bytes = max_bytes.max(off + 32);
        }
    }
    for &off in f.field_types.keys() {
        if off.is_multiple_of(32) && off < 32 * 32 {
            max_bytes = max_bytes.max(off + 32);
        }
    }
    (max_bytes as usize).div_ceil(32).min(32)
}

fn reconstruct_field_type(
    parent: &BaseExpr,
    field_off: u64,
    scopes: &BTreeMap<BaseExpr, ScopeFacts>,
    depth: usize,
) -> AbiType {
    if depth >= 6 {
        return AbiType::Uint(256);
    }

    let parent_facts = scopes.get(parent);
    let is_dyn = parent_facts.is_some_and(|f| f.dynamic_fields.contains(&field_off));
    if is_dyn {
        let child = BaseExpr::Deref {
            parent: Box::new(parent.clone()),
            field_off,
        };
        return reconstruct_dynamic_scope(&child, scopes, depth + 1);
    }

    // Static scalar field refined from guards / masks / signextend / usage.
    if let Some((_, ty)) = parent_facts.and_then(|f| f.field_types.get(&field_off)) {
        return ty.clone();
    }
    AbiType::Uint(256)
}

fn reconstruct_dynamic_scope(
    scope: &BaseExpr,
    scopes: &BTreeMap<BaseExpr, ScopeFacts>,
    depth: usize,
) -> AbiType {
    if depth >= 6 {
        return AbiType::Bytes;
    }
    let Some(f) = scopes.get(scope) else {
        return AbiType::Bytes;
    };

    // 1. Dynamic Tuple: explicit tuple head-size check `(calldatasize - scope) >= 32*k`,
    //    OR accesses static fields at `scope + 32*j` (`j >= 1`) without a length-word check.
    let has_nonzero_fields = f.accessed_fields.iter().any(|&off| off >= 32)
        || f.dynamic_fields.iter().any(|&off| off >= 32)
        || f.field_types.keys().any(|&off| off >= 32);
    let is_tuple = f.head_bytes >= 32
        || (!f.has_len_word && f.len_stride.is_none() && !f.has_raw_byte_slice && has_nonzero_fields)
        || (!f.has_len_word && !f.dynamic_fields.is_empty());

    if is_tuple {
        let n_fields = infer_tuple_word_count(Some(f)).max(1);
        let mut fields = Vec::with_capacity(n_fields);
        for idx in 0..n_fields {
            fields.push(reconstruct_field_type(scope, (idx as u64) * 32, scopes, depth + 1));
        }
        return AbiType::Tuple(fields);
    }

    // 2. Dynamic Array (`T[]`): length multiplied by stride >= 32 (e.g. `L << 5` / `L * 32`).
    if let Some(stride) = f.len_stride {
        if stride >= 32 {
            let elem = if f.array_elem_is_dynamic {
                // Dynamic element (e.g. `bytes[]` or dynamic struct array `SwapData[]`):
                // NEVER downgrade to a static scalar — require `t.is_dynamic()`, else `Bytes`.
                f.array_elem_scalar
                    .as_ref()
                    .map(|(_, t)| t.clone())
                    .filter(AbiType::is_dynamic)
                    .unwrap_or(AbiType::Bytes)
            } else if stride > 32 && stride.is_multiple_of(32) {
                // Static struct array `struct[m][]` where each element is `m` words.
                let m = (stride / 32).min(16) as usize;
                AbiType::Tuple(vec![AbiType::Uint(256); m])
            } else if let Some((_, ty)) = &f.array_elem_scalar {
                ty.clone()
            } else {
                AbiType::Uint(256)
            };
            return AbiType::Array {
                elem: Box::new(elem),
                len: None,
            };
        }
    }

    // 3. Dynamic `bytes` / `string` (stride 1 or `Term::Calldata` slice).
    if f.has_raw_byte_slice || f.len_stride == Some(1) || f.has_len_word {
        return AbiType::Bytes;
    }

    AbiType::Bytes
}

// ---------------------------------------------------------------------------
// Term & Guard Structural Extractors
// ---------------------------------------------------------------------------

fn analyze_guard_expr(
    graph: &Graph,
    term: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
    has_dynamic: &mut bool,
    visited: &mut FxHashSet<u32>,
) {
    if let Term::Ref { id } = term {
        if !visited.insert(*id) {
            return;
        }
    }
    let t = deref(graph, term);
    match t {
        Term::Unary {
            op: UnaryOp::IsZero | UnaryOp::NonZero,
            value,
        } => {
            analyze_guard_expr(graph, value, scopes, has_dynamic, visited);
        }
        Term::Binary {
            op: BinaryOp::And | BinaryOp::Or,
            left,
            right,
        } => {
            analyze_guard_expr(graph, left, scopes, has_dynamic, visited);
            analyze_guard_expr(graph, right, scopes, has_dynamic, visited);
        }
        Term::Binary { op, left, right } => {
            let l = deref(graph, left);
            let r = deref(graph, right);

            // (A) Exact scalar type validation guards:
            //   - `x == nonzero(x)` -> Bool
            //   - `x == signextend(b, x)` -> Int(8*(b+1))
            //   - `x == (x & mask)` / `x == Cast(bits, x)` -> Address / Uint(k) / FixedBytes(n)
            if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
                check_scalar_type_guard(graph, l, r, scopes);
                check_scalar_type_guard(graph, r, l, scopes);
            }

            // (B) Dynamic offset guard: `calldata_at(base + off) <= 0xffffffffffffffff`
            if matches!(op, BinaryOp::Le | BinaryOp::Lt | BinaryOp::Ge | BinaryOp::Gt) {
                check_u64_offset_or_len_guard(graph, *op, l, r, scopes, has_dynamic);
            }

            // (C) Tuple head-size guard: `(msg.data.length - base) s>= H` (or `>= H`)
            check_tuple_head_size_guard(graph, *op, l, r, scopes);

            // (D) Pointer-in-bounds check:
            //     `(calldata_at(base + off) + 0x1f + base) s< msg.data.length`
            //  or `calldata_at(base + off) s< (msg.data.length - base) - 0x1f`
            check_pointer_in_bounds_guard(graph, *op, l, r, scopes, has_dynamic);

            // (E) Dynamic length stride check (`bytes` stride=1 vs `T[]` stride=32):
            //     `base + 0x20 + L <= msg.data.length` / `base + 0x20 + (L << 5) <= msg.data.length`
            //     `base + 0x20 s<= msg.data.length - L` / `base + 0x20 s<= msg.data.length - (L << 5)`
            check_length_stride_guard(graph, *op, l, r, scopes, has_dynamic);
        }
        _ => {}
    }
}

fn check_scalar_type_guard(
    graph: &Graph,
    lhs: &Term,
    rhs: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
) {
    let Some(addr) = parse_calldata_word_load(graph, lhs, 0) else {
        return;
    };

    let inferred: Option<(u8, AbiType)> = match rhs {
        // `x == nonzero(x)` -> Bool
        Term::Unary {
            op: UnaryOp::NonZero,
            value,
        } if parse_calldata_word_load(graph, deref(graph, value), 0).as_ref() == Some(&addr) => {
            Some((10, AbiType::Bool))
        }
        // `x == iszero(iszero(x))` -> Bool
        Term::Unary {
            op: UnaryOp::IsZero,
            value,
        } => match deref(graph, value) {
            Term::Unary {
                op: UnaryOp::IsZero,
                value: inner,
            } if parse_calldata_word_load(graph, deref(graph, inner), 0).as_ref()
                == Some(&addr) =>
            {
                Some((10, AbiType::Bool))
            }
            _ => None,
        },
        // `x == (b signextend x)` -> Int(8 * (b + 1))
        Term::Binary {
            op: BinaryOp::SignExtend,
            left: byte_idx,
            right: val,
        } if parse_calldata_word_load(graph, deref(graph, val), 0).as_ref() == Some(&addr) => {
            if let Term::Const { value: b } = deref(graph, byte_idx) {
                b.as_u64()
                    .filter(|&k| k < 31)
                    .map(|k| (10, AbiType::Int(((k + 1) * 8) as u16)))
            } else {
                None
            }
        }
        // `x == Cast(bits, x)`
        Term::Cast { bits, value }
            if parse_calldata_word_load(graph, deref(graph, value), 0).as_ref() == Some(&addr) =>
        {
            bitwidth_to_abi_type(*bits).map(|ty| (10, ty))
        }
        // `x == (x & mask)` or `x == (mask & x)`
        Term::Binary {
            op: BinaryOp::And,
            left: a,
            right: b,
        } => {
            let a = deref(graph, a);
            let b = deref(graph, b);
            let mask_word = if parse_calldata_word_load(graph, a, 0).as_ref() == Some(&addr) {
                match b {
                    Term::Const { value } => Some(*value),
                    _ => None,
                }
            } else if parse_calldata_word_load(graph, b, 0).as_ref() == Some(&addr) {
                match a {
                    Term::Const { value } => Some(*value),
                    _ => None,
                }
            } else {
                None
            };
            mask_word.and_then(mask_to_abi_type).map(|ty| (10, ty))
        }
        _ => None,
    };

    if let Some((prio, ty)) = inferred {
        record_field_type(scopes, &addr.base, addr.offset, prio, ty);
    }
}

fn check_u64_offset_or_len_guard(
    graph: &Graph,
    op: BinaryOp,
    l: &Term,
    r: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
    has_dynamic: &mut bool,
) {
    let u64_max = Word::from_u64(u64::MAX);
    let subject = match (op, l, r) {
        (BinaryOp::Le, x, Term::Const { value }) if *value == u64_max => Some(x),
        (BinaryOp::Ge, Term::Const { value }, x) if *value == u64_max => Some(x),
        (BinaryOp::Gt, x, Term::Const { value }) if *value == u64_max => Some(x),
        (BinaryOp::Lt, Term::Const { value }, x) if *value == u64_max => Some(x),
        _ => None,
    };
    let Some(subj) = subject else {
        return;
    };
    let Some(addr) = parse_calldata_word_load(graph, subj, 0) else {
        return;
    };

    // Distinguish:
    // - `calldata_at(Deref(parent, off) + 0) <= u64::MAX`: length word of dynamic array/bytes at `Deref`
    //   UNLESS `Deref` already has a tuple head check, in which case field 0 is a nested dynamic pointer!
    // - `calldata_at(Root + off) <= u64::MAX`: top-level dynamic pointer!
    match &addr.base {
        BaseExpr::Root => {
            let f = scopes.entry(BaseExpr::Root).or_default();
            f.dynamic_fields.insert(addr.offset);
            f.accessed_fields.insert(addr.offset);
            *has_dynamic = true;
        }
        BaseExpr::Deref { .. } => {
            let f = scopes.entry(addr.base.clone()).or_default();
            if addr.offset == 0 {
                f.has_len_word = true;
            } else {
                f.dynamic_fields.insert(addr.offset);
                f.accessed_fields.insert(addr.offset);
                *has_dynamic = true;
            }
        }
    }
}

fn check_tuple_head_size_guard(
    graph: &Graph,
    op: BinaryOp,
    l: &Term,
    r: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
) {
    // Match `(msg.data.length - base) s>= H` (or `>= H` / `s< H` / `< H`).
    let (diff_term, bound_word) = match (op, l, r) {
        (BinaryOp::SGe | BinaryOp::Ge | BinaryOp::SLt | BinaryOp::Lt, lhs, Term::Const { value }) => {
            (lhs, *value)
        }
        (BinaryOp::SLe | BinaryOp::Le | BinaryOp::SGt | BinaryOp::Gt, Term::Const { value }, rhs) => {
            (rhs, *value)
        }
        _ => return,
    };
    let Some(bound) = bound_word.as_u64() else {
        return;
    };
    if bound < 32 || !bound.is_multiple_of(32) || bound > 32 * 32 {
        return;
    }

    // Check if `diff_term` is `msg.data.length - base`.
    if let Some(base) = parse_calldatasize_minus_base(graph, diff_term) {
        let f = scopes.entry(base).or_default();
        f.head_bytes = f.head_bytes.max(bound);
    }
}

fn check_pointer_in_bounds_guard(
    graph: &Graph,
    op: BinaryOp,
    l: &Term,
    r: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
    has_dynamic: &mut bool,
) {
    // Form 1 (top-level): `(calldata_at(0x4 + off) + 0x23) s< msg.data.length`
    // Form 2 (nested): `calldata_at(base + off) s< ((msg.data.length - base_minus_4) - 0x23)`
    if !matches!(op, BinaryOp::SLt | BinaryOp::Lt | BinaryOp::SGe | BinaryOp::Ge) {
        return;
    }

    // Form 1: LHS = `calldata_at(base + off) + base + 0x1f`, RHS = `CalldataSize`
    if is_calldatasize(r) {
        if let Some(addr) = parse_pointer_plus_header(graph, l) {
            let f = scopes.entry(addr.base).or_default();
            f.dynamic_fields.insert(addr.offset);
            f.accessed_fields.insert(addr.offset);
            *has_dynamic = true;
            return;
        }
    }

    // Form 2: LHS = `calldata_at(base + off)`, RHS = `(msg.data.length - ...) - 0x23` (or `- 0x1f`)
    if let Some(addr) = parse_calldata_word_load(graph, l, 0) {
        if contains_calldatasize(graph, r, 0) && contains_sub(graph, r, 0) {
            let f = scopes.entry(addr.base).or_default();
            f.dynamic_fields.insert(addr.offset);
            f.accessed_fields.insert(addr.offset);
            *has_dynamic = true;
        }
    }
}

fn check_length_stride_guard(
    graph: &Graph,
    op: BinaryOp,
    l: &Term,
    r: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
    has_dynamic: &mut bool,
) {
    if !matches!(
        op,
        BinaryOp::Le | BinaryOp::SLe | BinaryOp::Lt | BinaryOp::SLt | BinaryOp::Ge | BinaryOp::SGe | BinaryOp::Gt | BinaryOp::SGt
    ) {
        return;
    }
    if !contains_calldatasize(graph, l, 0) && !contains_calldatasize(graph, r, 0) {
        return;
    }

    // Look for `L << shift` or `L * stride` where `L = calldata_at(child + 0)`.
    let mut found_scaled: Vec<(BaseExpr, u64)> = Vec::new();
    find_scaled_length_terms(graph, l, &mut found_scaled, 0);
    find_scaled_length_terms(graph, r, &mut found_scaled, 0);

    if !found_scaled.is_empty() {
        for (child_base, stride) in found_scaled {
            let f = scopes.entry(child_base).or_default();
            f.has_len_word = true;
            f.len_stride = Some(f.len_stride.map_or(stride, |prev| prev.max(stride)));
            *has_dynamic = true;
        }
        return;
    }

    // Otherwise look for unscaled `L = calldata_at(child + 0)` paired with `child + 0x20` vs `CalldataSize`
    // (Solidity `bytes`/`string` bounds check: `(child + 0x20) s<= msg.data.length - calldata_at(child)`).
    let mut unscaled: Vec<BaseExpr> = Vec::new();
    find_unscaled_length_terms(graph, l, &mut unscaled, 0);
    find_unscaled_length_terms(graph, r, &mut unscaled, 0);
    for child_base in unscaled {
        let f = scopes.entry(child_base).or_default();
        f.has_len_word = true;
        if f.len_stride.is_none() {
            f.len_stride = Some(1);
        }
        *has_dynamic = true;
    }
}

fn scan_term_accesses(
    graph: &Graph,
    term: &Term,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
    observed_root_offsets: &mut BTreeSet<u64>,
    has_dynamic: &mut bool,
    visited: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 40 {
        return;
    }
    if let Term::Ref { id } = term {
        if !visited.insert(*id) {
            return;
        }
    }
    let t = deref(graph, term);
    match t {
        Term::CalldataWord { offset } => {
            if *offset >= 4 {
                observed_root_offsets.insert(*offset);
                let field_off = offset - 4;
                scopes
                    .entry(BaseExpr::Root)
                    .or_default()
                    .accessed_fields
                    .insert(field_off);
            }
        }
        Term::CalldataAt { offset } => {
            if let Some(addr) = parse_calldata_addr(graph, offset, 0) {
                if addr.base == BaseExpr::Root {
                    observed_root_offsets.insert(4 + addr.offset);
                } else {
                    *has_dynamic = true;
                }
                scopes
                    .entry(addr.base)
                    .or_default()
                    .accessed_fields
                    .insert(addr.offset);
            } else {
                *has_dynamic = true;
                scan_term_accesses(
                    graph,
                    offset,
                    scopes,
                    observed_root_offsets,
                    has_dynamic,
                    visited,
                    depth + 1,
                );
            }
        }
        Term::Calldata { offset, length } => {
            *has_dynamic = true;
            // `calldata(child + 0x20, calldata_at(child))` -> `child` is `AbiType::Bytes`!
            if let Some(addr) = parse_calldata_addr(graph, offset, 0) {
                if addr.offset == 32 && matches!(addr.base, BaseExpr::Deref { .. }) {
                    let f = scopes.entry(addr.base.clone()).or_default();
                    f.has_raw_byte_slice = true;
                    f.has_len_word = true;
                    if f.len_stride.is_none() {
                        f.len_stride = Some(1);
                    }
                }
            }
            scan_term_accesses(
                graph,
                offset,
                scopes,
                observed_root_offsets,
                has_dynamic,
                visited,
                depth + 1,
            );
            scan_term_accesses(
                graph,
                length,
                scopes,
                observed_root_offsets,
                has_dynamic,
                visited,
                depth + 1,
            );
        }
        // Usage-based mask hint (priority 5, below explicit Solidity >=0.8 validation guards priority 10).
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            let l = deref(graph, left);
            let r = deref(graph, right);
            if let (Some(addr), Term::Const { value: mask }) = (parse_calldata_word_load(graph, l, 0), r)
            {
                if let Some(ty) = mask_to_abi_type(*mask) {
                    record_field_type(scopes, &addr.base, addr.offset, 5, ty);
                }
            } else if let (Term::Const { value: mask }, Some(addr)) =
                (l, parse_calldata_word_load(graph, r, 0))
            {
                if let Some(ty) = mask_to_abi_type(*mask) {
                    record_field_type(scopes, &addr.base, addr.offset, 5, ty);
                }
            }
            scan_term_accesses(
                graph,
                left,
                scopes,
                observed_root_offsets,
                has_dynamic,
                visited,
                depth + 1,
            );
            scan_term_accesses(
                graph,
                right,
                scopes,
                observed_root_offsets,
                has_dynamic,
                visited,
                depth + 1,
            );
        }
        // Usage-based SignExtend hint (priority 5).
        Term::Binary {
            op: BinaryOp::SignExtend,
            left,
            right,
        } => {
            let l = deref(graph, left);
            let r = deref(graph, right);
            if let (Term::Const { value: b }, Some(addr)) = (l, parse_calldata_word_load(graph, r, 0)) {
                if let Some(k) = b.as_u64().filter(|&k| k < 31) {
                    record_field_type(scopes, &addr.base, addr.offset, 5, AbiType::Int(((k + 1) * 8) as u16));
                }
            }
            scan_term_accesses(
                graph,
                left,
                scopes,
                observed_root_offsets,
                has_dynamic,
                visited,
                depth + 1,
            );
            scan_term_accesses(
                graph,
                right,
                scopes,
                observed_root_offsets,
                has_dynamic,
                visited,
                depth + 1,
            );
        }
        _ => {
            for child in loom_evm::term::views::children(t) {
                scan_term_accesses(
                    graph,
                    child,
                    scopes,
                    observed_root_offsets,
                    has_dynamic,
                    visited,
                    depth + 1,
                );
            }
        }
    }
}

fn record_address_usage(graph: &Graph, term: &Term, scopes: &mut BTreeMap<BaseExpr, ScopeFacts>) {
    let t = deref(graph, term);
    if let Some(addr) = parse_calldata_word_load(graph, t, 0) {
        record_field_type(scopes, &addr.base, addr.offset, 6, AbiType::Address);
        return;
    }
    if let Term::Binary {
        op: BinaryOp::And,
        left,
        right,
    } = t
    {
        record_address_usage(graph, left, scopes);
        record_address_usage(graph, right, scopes);
    } else if let Term::Cast { bits: 160, value } = t {
        record_address_usage(graph, value, scopes);
    }
}

/// Inspects applied helper regions (e.g. Solidity's generated `abi_decode_t_array$_t_bytes_memory_ptr_$`)
/// to detect when an array's elements are themselves dynamic (`bytes[]` or dynamic struct arrays).
fn inspect_helper_for_array_elements(
    graph: &Graph,
    ridx: &RegionIndex<'_>,
    app: &loom_evm::ep::Application,
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
) {
    // Identify if any bound argument is `child + 0x20` (data pointer) or `calldata_at(child)` (length)
    // for a `BaseExpr::Deref` array scope.
    let mut array_bases: BTreeSet<BaseExpr> = BTreeSet::new();
    for arg in app.bindings.values() {
        let t = deref(graph, arg);
        if let Some(addr) = parse_calldata_addr(graph, t, 0) {
            if matches!(addr.base, BaseExpr::Deref { .. }) && (addr.offset == 0 || addr.offset == 32) {
                array_bases.insert(addr.base);
            }
        }
        if let Some(addr) = parse_calldata_word_load(graph, t, 0) {
            if matches!(addr.base, BaseExpr::Deref { .. }) && addr.offset == 0 {
                array_bases.insert(addr.base);
            }
        }
    }
    if array_bases.is_empty() {
        return;
    }

    // Check helper's (and nested loop-body helpers') guards & terms for inner dynamic pointer
    // decoding (`CalldataAt(CalldataAt(...))` or `Term::Calldata` slice inside the loop body),
    // and dynamic tuple element head checks (`(msg.data.length - elem) s>= 32*k`).
    let hnodes = ridx.transitive_helper_nodes(app.callee, 16);
    let mut has_inner_dyn_deref = false;
    let mut elem_type_hint: Option<(u8, AbiType)> = None;
    let mut elem_tuple_bytes: u64 = 0;
    let mut elem_tuple_fields: BTreeMap<u64, AbiType> = BTreeMap::new();
    let mut elem_tuple_dyn_offsets: BTreeSet<u64> = BTreeSet::new();

    for hn in &hnodes {
        match &hn.op {
            NodeOp::Decision { guard } | NodeOp::Assume { guard, .. } => {
                if let Some(gn) = graph.guards.get(guard) {
                    if term_contains_nested_calldata_deref(graph, &gn.cond, 0) {
                        has_inner_dyn_deref = true;
                    }
                    if let Some(h) = extract_helper_tuple_head_bytes(graph, &gn.cond) {
                        elem_tuple_bytes = elem_tuple_bytes.max(h);
                    }
                    collect_helper_elem_field_hints(
                        graph,
                        &gn.cond,
                        &mut elem_tuple_fields,
                        &mut elem_tuple_dyn_offsets,
                    );
                    if let Some(ty) = extract_generic_mask_type_in_term(graph, &gn.cond, 0) {
                        elem_type_hint = Some((7, ty));
                    }
                }
            }
            NodeOp::Effect { args, .. } => {
                for a in args.values() {
                    if term_contains_nested_calldata_deref(graph, a, 0) {
                        has_inner_dyn_deref = true;
                    }
                }
            }
            _ => {}
        }
    }

    if has_inner_dyn_deref && elem_tuple_bytes >= 64 {
        let n_words = (elem_tuple_bytes as usize / 32).min(16);
        let mut fields = Vec::with_capacity(n_words);
        for i in 0..n_words {
            let off = (i as u64) * 32;
            if elem_tuple_dyn_offsets.contains(&off) {
                fields.push(AbiType::Bytes);
            } else if let Some(ty) = elem_tuple_fields.get(&off) {
                fields.push(ty.clone());
            } else {
                fields.push(AbiType::Uint(256));
            }
        }
        if !fields.iter().any(AbiType::is_dynamic) {
            if let Some(last) = fields.last_mut() {
                *last = AbiType::Bytes;
            }
        }
        elem_type_hint = Some((9, AbiType::Tuple(fields)));
    }

    for base in array_bases {
        let f = scopes.entry(base).or_default();
        if has_inner_dyn_deref {
            f.array_elem_is_dynamic = true;
        }
        if let Some(hint) = &elem_type_hint {
            if f.array_elem_scalar.as_ref().is_none_or(|(p, _)| hint.0 > *p) {
                f.array_elem_scalar = Some(hint.clone());
            }
        }
    }
}

/// Extracts `H` (multiple of 32, `64..=512`) from a dynamic tuple element head guard
/// `(msg.data.length - elem_ptr) s>= H` inside a loop-body helper.
fn extract_helper_tuple_head_bytes(graph: &Graph, term: &Term) -> Option<u64> {
    let t = deref(graph, term);
    match t {
        Term::Unary {
            op: UnaryOp::IsZero | UnaryOp::NonZero,
            value,
        } => extract_helper_tuple_head_bytes(graph, value),
        Term::Binary { op, left, right } => {
            let l = deref(graph, left);
            let r = deref(graph, right);
            let (diff, bound) = match (op, l, r) {
                (BinaryOp::SGe | BinaryOp::Ge | BinaryOp::SLt | BinaryOp::Lt, lhs, Term::Const { value }) => {
                    (lhs, *value)
                }
                (BinaryOp::SLe | BinaryOp::Le | BinaryOp::SGt | BinaryOp::Gt, Term::Const { value }, rhs) => {
                    (rhs, *value)
                }
                _ => return None,
            };
            let h = bound.as_u64()?;
            if (64..=32 * 16).contains(&h)
                && h.is_multiple_of(32)
                && contains_calldatasize(graph, diff, 0)
                && contains_sub(graph, diff, 0)
            {
                Some(h)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Collects per-offset field types (`calldata_at(elem_ptr + off)`) and dynamic field offsets
/// inside an array-element helper's guards.
fn collect_helper_elem_field_hints(
    graph: &Graph,
    term: &Term,
    fields: &mut BTreeMap<u64, AbiType>,
    dyn_offsets: &mut BTreeSet<u64>,
) {
    let t = deref(graph, term);
    match t {
        Term::Unary {
            op: UnaryOp::IsZero | UnaryOp::NonZero,
            value,
        } => collect_helper_elem_field_hints(graph, value, fields, dyn_offsets),
        Term::Binary {
            op: BinaryOp::And | BinaryOp::Or,
            left,
            right,
        } => {
            collect_helper_elem_field_hints(graph, left, fields, dyn_offsets);
            collect_helper_elem_field_hints(graph, right, fields, dyn_offsets);
        }
        Term::Binary { op, left, right } => {
            let l = deref(graph, left);
            let r = deref(graph, right);
            if matches!(op, BinaryOp::Eq) {
                if let Some(off) = extract_helper_calldata_field_offset(graph, l) {
                    if let Some(ty) = extract_rhs_scalar_type(graph, r) {
                        fields.entry(off).or_insert(ty);
                    }
                } else if let Some(off) = extract_helper_calldata_field_offset(graph, r) {
                    if let Some(ty) = extract_rhs_scalar_type(graph, l) {
                        fields.entry(off).or_insert(ty);
                    }
                }
            }
            if matches!(op, BinaryOp::Le | BinaryOp::Lt | BinaryOp::SLt | BinaryOp::SGe) {
                let u64_max = Word::from_u64(u64::MAX);
                if matches!(r, Term::Const { value } if *value == u64_max)
                    || (contains_calldatasize(graph, r, 0) && contains_sub(graph, r, 0))
                {
                    if let Some(off) = extract_helper_calldata_field_offset(graph, l) {
                        dyn_offsets.insert(off);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Extracts constant word offset `off` (`0, 32, 64, ...`) from `calldata_at(elem_ptr + off)`.
fn extract_helper_calldata_field_offset(graph: &Graph, term: &Term) -> Option<u64> {
    let Term::CalldataAt { offset } = deref(graph, term) else {
        return None;
    };
    let o = deref(graph, offset);
    if let Term::Binary {
        op: BinaryOp::Add,
        left,
        right,
    } = o
    {
        if let Term::Const { value } = deref(graph, left) {
            let v = value.as_u64()?;
            if v < 32 * 16 && v.is_multiple_of(32) {
                return Some(v);
            }
        }
        if let Term::Const { value } = deref(graph, right) {
            let v = value.as_u64()?;
            if v < 32 * 16 && v.is_multiple_of(32) {
                return Some(v);
            }
        }
        return Some(0);
    }
    Some(0)
}

fn extract_rhs_scalar_type(graph: &Graph, rhs: &Term) -> Option<AbiType> {
    match deref(graph, rhs) {
        Term::Unary {
            op: UnaryOp::NonZero,
            ..
        } => Some(AbiType::Bool),
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            if let Term::Const { value } = deref(graph, left) {
                return mask_to_abi_type(*value);
            }
            if let Term::Const { value } = deref(graph, right) {
                return mask_to_abi_type(*value);
            }
            None
        }
        Term::Binary {
            op: BinaryOp::SignExtend,
            left,
            ..
        } => {
            if let Term::Const { value } = deref(graph, left) {
                let k = value.as_u64().filter(|&k| k < 31)?;
                return Some(AbiType::Int(((k + 1) * 8) as u16));
            }
            None
        }
        Term::Cast { bits, .. } => bitwidth_to_abi_type(*bits),
        _ => None,
    }
}

fn term_contains_nested_calldata_deref(graph: &Graph, term: &Term, depth: u32) -> bool {
    if depth > 24 {
        return false;
    }
    let t = deref(graph, term);
    match t {
        Term::Calldata { offset, .. } => term_contains_calldata_at(graph, offset, 0),
        Term::CalldataAt { offset } => term_contains_calldata_at(graph, offset, 0),
        _ => loom_evm::term::views::children(t)
            .into_iter()
            .any(|c| term_contains_nested_calldata_deref(graph, c, depth + 1)),
    }
}

fn term_contains_calldata_at(graph: &Graph, term: &Term, depth: u32) -> bool {
    if depth > 20 {
        return false;
    }
    let t = deref(graph, term);
    match t {
        Term::CalldataAt { .. } | Term::CalldataWord { .. } => true,
        _ => loom_evm::term::views::children(t)
            .into_iter()
            .any(|c| term_contains_calldata_at(graph, c, depth + 1)),
    }
}

fn extract_generic_mask_type_in_term(graph: &Graph, term: &Term, depth: u32) -> Option<AbiType> {
    if depth > 16 {
        return None;
    }
    let t = deref(graph, term);
    if let Term::Binary {
        op: BinaryOp::Eq,
        left,
        right,
    } = t
    {
        let l = deref(graph, left);
        let r = deref(graph, right);
        if matches!(l, Term::CalldataAt { .. }) || matches!(r, Term::CalldataAt { .. }) {
            let other = if matches!(l, Term::CalldataAt { .. }) {
                r
            } else {
                l
            };
            if let Term::Unary {
                op: UnaryOp::NonZero,
                ..
            } = other
            {
                return Some(AbiType::Bool);
            }
            if let Term::Binary {
                op: BinaryOp::And,
                left: a,
                right: b,
            } = other
            {
                if let Term::Const { value } = deref(graph, a) {
                    if let Some(ty) = mask_to_abi_type(*value) {
                        return Some(ty);
                    }
                }
                if let Term::Const { value } = deref(graph, b) {
                    if let Some(ty) = mask_to_abi_type(*value) {
                        return Some(ty);
                    }
                }
            }
            if let Term::Binary {
                op: BinaryOp::SignExtend,
                left: b,
                ..
            } = other
            {
                if let Term::Const { value } = deref(graph, b) {
                    if let Some(k) = value.as_u64().filter(|&k| k < 31) {
                        return Some(AbiType::Int(((k + 1) * 8) as u16));
                    }
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Symbolic Linear Calldata Address Parser
// ---------------------------------------------------------------------------

/// Parses a `Term` that loads a 32-byte word from calldata into `CalldataAddr { base, offset }`.
fn parse_calldata_word_load(graph: &Graph, term: &Term, depth: u32) -> Option<CalldataAddr> {
    if depth > 12 {
        return None;
    }
    match deref(graph, term) {
        Term::CalldataWord { offset } if *offset >= 4 => Some(CalldataAddr {
            base: BaseExpr::Root,
            offset: offset - 4,
        }),
        Term::CalldataAt { offset } => parse_calldata_addr(graph, offset, depth + 1),
        _ => None,
    }
}

/// Decomposes an additive expression into `(BaseExpr, offset_from_base)`.
///
/// Examples:
/// - `0x4` -> `(Root, 0)`
/// - `0x24` -> `(Root, 32)`
/// - `calldata_at(0x4) + 0x4` -> `(Deref(Root, 0), 0)`
/// - `calldata_at(0x24) + 0x24` -> `(Deref(Root, 32), 32)`
/// - `(calldata_at(0x24) + calldata_at(calldata_at(0x24) + 0x4)) + 0x4` -> `(Deref(Deref(Root, 32), 0), 0)`
fn parse_calldata_addr(graph: &Graph, term: &Term, depth: u32) -> Option<CalldataAddr> {
    if depth > 10 {
        return None;
    }
    let mut const_sum: u64 = 0;
    let mut loads: Vec<CalldataAddr> = Vec::new();
    if !flatten_add_terms(graph, term, &mut const_sum, &mut loads, depth) {
        return None;
    }
    if const_sum < 4 {
        return None;
    }
    let rel_offset = const_sum - 4;
    if loads.is_empty() {
        return Some(CalldataAddr {
            base: BaseExpr::Root,
            offset: rel_offset,
        });
    }

    // Reconstruct chain of dereferences rooted at `BaseExpr::Root`:
    // e.g. loads = [(Root, 32), (Deref(Root, 32), 0)] -> current base becomes Deref(Deref(Root, 32), 0)!
    let mut remaining = loads;
    let mut current_base = BaseExpr::Root;
    while !remaining.is_empty() {
        let pos = remaining.iter().position(|l| l.base == current_base)?;
        let next = remaining.remove(pos);
        if current_base.depth() >= 5 {
            return None;
        }
        current_base = BaseExpr::Deref {
            parent: Box::new(current_base),
            field_off: next.offset,
        };
    }

    Some(CalldataAddr {
        base: current_base,
        offset: rel_offset,
    })
}

fn flatten_add_terms(
    graph: &Graph,
    term: &Term,
    const_sum: &mut u64,
    loads: &mut Vec<CalldataAddr>,
    depth: u32,
) -> bool {
    if depth > 20 {
        return false;
    }
    match deref(graph, term) {
        Term::Const { value } => {
            let Some(v) = value.as_u64() else {
                return false;
            };
            *const_sum = const_sum.wrapping_add(v);
            true
        }
        Term::Binary {
            op: BinaryOp::Add,
            left,
            right,
        } => {
            flatten_add_terms(graph, left, const_sum, loads, depth + 1)
                && flatten_add_terms(graph, right, const_sum, loads, depth + 1)
        }
        other => {
            if let Some(addr) = parse_calldata_word_load(graph, other, depth + 1) {
                loads.push(addr);
                true
            } else {
                false
            }
        }
    }
}

/// Parses `msg.data.length - base` (in either `(len - p) - 4` or `len - (p + 4)` form) -> `BaseExpr`.
fn parse_calldatasize_minus_base(graph: &Graph, term: &Term) -> Option<BaseExpr> {
    let mut has_len = false;
    let mut sub_const: u64 = 0;
    let mut sub_loads: Vec<CalldataAddr> = Vec::new();
    if !collect_calldatasize_diff(graph, term, &mut has_len, &mut sub_const, &mut sub_loads, 0) {
        return None;
    }
    if !has_len || sub_const != 4 {
        return None;
    }
    if sub_loads.is_empty() {
        return Some(BaseExpr::Root);
    }
    let mut remaining = sub_loads;
    let mut current_base = BaseExpr::Root;
    while !remaining.is_empty() {
        let pos = remaining.iter().position(|l| l.base == current_base)?;
        let next = remaining.remove(pos);
        current_base = BaseExpr::Deref {
            parent: Box::new(current_base),
            field_off: next.offset,
        };
    }
    Some(current_base)
}

fn collect_calldatasize_diff(
    graph: &Graph,
    term: &Term,
    has_len: &mut bool,
    sub_const: &mut u64,
    sub_loads: &mut Vec<CalldataAddr>,
    depth: u32,
) -> bool {
    if depth > 16 {
        return false;
    }
    match deref(graph, term) {
        t if is_calldatasize(t) => {
            *has_len = true;
            true
        }
        Term::Binary {
            op: BinaryOp::Sub,
            left,
            right,
        } => {
            collect_calldatasize_diff(graph, left, has_len, sub_const, sub_loads, depth + 1)
                && flatten_add_terms(graph, right, sub_const, sub_loads, depth + 1)
        }
        _ => false,
    }
}

/// Parses `(calldata_at(0x4 + off) + 0x23)` (i.e. `p + 4 + 31`) -> `(Root, off)`.
fn parse_pointer_plus_header(graph: &Graph, term: &Term) -> Option<CalldataAddr> {
    let mut csum = 0u64;
    let mut loads = Vec::new();
    if !flatten_add_terms(graph, term, &mut csum, &mut loads, 0) {
        return None;
    }
    // Header check adds `4 + 31 = 0x23` (or `4 + 32 = 0x24`).
    if csum != 0x23 && csum != 0x24 {
        return None;
    }
    if loads.len() == 1 {
        return Some(loads.remove(0));
    }
    None
}

fn find_scaled_length_terms(
    graph: &Graph,
    term: &Term,
    out: &mut Vec<(BaseExpr, u64)>,
    depth: u32,
) {
    if depth > 24 {
        return;
    }
    let t = deref(graph, term);
    match t {
        Term::Binary {
            op: BinaryOp::Shl,
            left,
            right,
        } => {
            // Note: in `loom-evm`, `Term::Binary(Shl, value, shift)` or `(shift, value)` depending on IR normalization!
            // Check both operand orders cleanly.
            let l = deref(graph, left);
            let r = deref(graph, right);
            if let (Some(addr), Term::Const { value: sh }) = (parse_calldata_word_load(graph, l, 0), r) {
                if addr.offset == 0 && matches!(addr.base, BaseExpr::Deref { .. }) {
                    if let Some(s) = sh.as_u32().filter(|&s| (5..=10).contains(&s)) {
                        out.push((addr.base, 1u64 << s));
                    }
                }
            }
            if let (Term::Const { value: sh }, Some(addr)) = (l, parse_calldata_word_load(graph, r, 0)) {
                if addr.offset == 0 && matches!(addr.base, BaseExpr::Deref { .. }) {
                    if let Some(s) = sh.as_u32().filter(|&s| (5..=10).contains(&s)) {
                        out.push((addr.base, 1u64 << s));
                    }
                }
            }
        }
        Term::Binary {
            op: BinaryOp::Mul,
            left,
            right,
        } => {
            let l = deref(graph, left);
            let r = deref(graph, right);
            if let (Some(addr), Term::Const { value: m }) = (parse_calldata_word_load(graph, l, 0), r) {
                if addr.offset == 0 && matches!(addr.base, BaseExpr::Deref { .. }) {
                    if let Some(stride) = m.as_u64().filter(|&s| s >= 32 && s.is_multiple_of(32)) {
                        out.push((addr.base, stride));
                    }
                }
            }
            if let (Term::Const { value: m }, Some(addr)) = (l, parse_calldata_word_load(graph, r, 0)) {
                if addr.offset == 0 && matches!(addr.base, BaseExpr::Deref { .. }) {
                    if let Some(stride) = m.as_u64().filter(|&s| s >= 32 && s.is_multiple_of(32)) {
                        out.push((addr.base, stride));
                    }
                }
            }
        }
        _ => {
            for c in loom_evm::term::views::children(t) {
                find_scaled_length_terms(graph, c, out, depth + 1);
            }
        }
    }
}

fn find_unscaled_length_terms(
    graph: &Graph,
    term: &Term,
    out: &mut Vec<BaseExpr>,
    depth: u32,
) {
    if depth > 24 {
        return;
    }
    let t = deref(graph, term);
    if let Some(addr) = parse_calldata_word_load(graph, t, 0) {
        if addr.offset == 0 && matches!(addr.base, BaseExpr::Deref { .. }) {
            out.push(addr.base);
            return;
        }
    }
    for c in loom_evm::term::views::children(t) {
        find_unscaled_length_terms(graph, c, out, depth + 1);
    }
}

fn is_calldatasize(term: &Term) -> bool {
    matches!(
        term,
        Term::CalldataSize
            | Term::Env {
                kind: InputKind::CallDataSize,
                ..
            }
    )
}

fn contains_calldatasize(graph: &Graph, term: &Term, depth: u32) -> bool {
    if depth > 20 {
        return false;
    }
    let t = deref(graph, term);
    if is_calldatasize(t) {
        return true;
    }
    loom_evm::term::views::children(t)
        .into_iter()
        .any(|c| contains_calldatasize(graph, c, depth + 1))
}

fn contains_sub(graph: &Graph, term: &Term, depth: u32) -> bool {
    if depth > 20 {
        return false;
    }
    let t = deref(graph, term);
    if matches!(t, Term::Binary { op: BinaryOp::Sub, .. }) {
        return true;
    }
    loom_evm::term::views::children(t)
        .into_iter()
        .any(|c| contains_sub(graph, c, depth + 1))
}

fn mask_to_abi_type(mask: Word) -> Option<AbiType> {
    if let Some(bits) = low_bit_mask_width(mask) {
        return bitwidth_to_abi_type(bits);
    }
    // Check high-aligned fixed-bytes mask: `0xff..ff00..00` (bytes1..bytes31).
    let leading_ff = mask.0.iter().take_while(|&&b| b == 0xff).count();
    if (1..32).contains(&leading_ff) && mask.0[leading_ff..].iter().all(|&b| b == 0) {
        return Some(AbiType::FixedBytes(leading_ff as u8));
    }
    None
}

fn bitwidth_to_abi_type(bits: u32) -> Option<AbiType> {
    match bits {
        1 => Some(AbiType::Bool),
        160 => Some(AbiType::Address),
        b if (8..=248).contains(&b) && b.is_multiple_of(8) => Some(AbiType::Uint(b as u16)),
        _ => None,
    }
}

fn record_field_type(
    scopes: &mut BTreeMap<BaseExpr, ScopeFacts>,
    base: &BaseExpr,
    field_off: u64,
    priority: u8,
    ty: AbiType,
) {
    let f = scopes.entry(base.clone()).or_default();
    f.accessed_fields.insert(field_off);
    match f.field_types.get(&field_off) {
        Some((prev_p, _)) if *prev_p > priority => {}
        _ => {
            f.field_types.insert(field_off, (priority, ty));
        }
    }
}

fn deref<'a>(graph: &'a Graph, mut term: &'a Term) -> &'a Term {
    let mut hops = 0;
    while let Term::Ref { id } = term {
        hops += 1;
        if hops > 24 {
            break;
        }
        match graph.terms.get(id) {
            Some(next) => term = next,
            None => break,
        }
    }
    term
}
