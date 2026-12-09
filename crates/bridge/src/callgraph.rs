//! Formal Inter-Contract Call-Graph Reachability Closure (`DELEGATECALL` / `CALL` / `STATICCALL`).
//!
//! Computes exact reachable `(contract_idx, Option<[u8; 4]>)` pairs across multi-contract
//! bundles (proxies, Diamond facets, routers -> vaults) directly from `ep::Program::graph()`
//! and `AnalysisBundle::links`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use loom_evm::ep::graph::{Graph, NodeOp};
use loom_evm::ep::model::EffectKind;
use loom_evm::term::model::{BinaryOp, CopySource, MemoryChain, Term};
use loom_evm::word::Word;
use serde::{Deserialize, Serialize};

use crate::icfg::parse_selector_key;
use crate::loader::AnalysisBundle;
use crate::raw_dep::RegionIndex;

/// Kind of inter-contract EVM call edge.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallEdgeKind {
    Call,
    Staticcall,
    Delegatecall,
    Callcode,
}

impl CallEdgeKind {
    pub(crate) fn from_effect_kind(kind: EffectKind) -> Option<Self> {
        match kind {
            EffectKind::Call => Some(Self::Call),
            EffectKind::Staticcall => Some(Self::Staticcall),
            EffectKind::Delegatecall => Some(Self::Delegatecall),
            EffectKind::Callcode => Some(Self::Callcode),
            _ => None,
        }
    }
}

/// One directed inter-contract call edge recovered from `ep::Graph` + `AnalysisBundle::links`.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct CallGraphEdge {
    pub from_contract: u32,
    pub from_selector: Option<[u8; 4]>,
    pub pc: u32,
    pub kind: CallEdgeKind,
    pub to_contract: u32,
    /// Concrete 4-byte callee selector when statically resolved (`None` when forwarded/dynamic/fallback).
    pub to_selector: Option<[u8; 4]>,
    /// True when the call forwards the caller's calldata from offset 0 (e.g. proxy `DELEGATECALL`).
    pub preserves_selector: bool,
}

/// Reachability closure over `(contract_idx, Option<[u8; 4]>)` computed from root entries.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct CallGraphClosure {
    pub edges: Vec<CallGraphEdge>,
    pub reachable: BTreeSet<(u32, Option<[u8; 4]>)>,
}

impl CallGraphClosure {
    /// True if `(contract, selector)` is reachable from the root entries.
    pub fn contains(&self, contract: u32, selector: Option<[u8; 4]>) -> bool {
        self.reachable.contains(&(contract, selector))
    }

    /// Returns all contract indices touched in the reachability closure.
    pub fn contracts(&self) -> BTreeSet<u32> {
        self.reachable.iter().map(|&(c, _)| c).collect()
    }
}

/// Extracts all inter-contract call edges across an [`AnalysisBundle`].
pub fn build_intercontract_callgraph(bundle: &AnalysisBundle) -> Vec<CallGraphEdge> {
    let mut addr_to_idx: BTreeMap<[u8; 20], Vec<u32>> = BTreeMap::new();
    for unit in &bundle.contracts {
        if unit.address != [0u8; 20] {
            addr_to_idx.entry(unit.address).or_default().push(unit.index);
        }
    }

    let mut linked_targets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(from, to) in &bundle.links {
        let list = linked_targets.entry(from).or_default();
        if !list.contains(&to) {
            list.push(to);
        }
    }

    // Identify logic/impl candidates for proxy DELEGATECALL when manifest links are omitted.
    let logic_candidates: Vec<u32> = bundle
        .contracts
        .iter()
        .filter(|u| {
            let r = u.role.to_ascii_lowercase();
            r.contains("logic") || r.contains("impl") || r.contains("facet") || r.contains("route")
        })
        .map(|u| u.index)
        .collect();

    let mut edges = BTreeSet::new();

    for unit in &bundle.contracts {
        let graph = unit.program.graph();
        let ridx = RegionIndex::build(graph);
        for entry_key in graph.entries.keys() {
            let from_sel = parse_selector_key(entry_key);
            let nodes = ridx.entry_and_helper_nodes(entry_key);

            for node in nodes {
                let NodeOp::Effect { kind, args, .. } = &node.op else {
                    continue;
                };
                let Some(edge_kind) = CallEdgeKind::from_effect_kind(*kind) else {
                    continue;
                };

                // 1. Resolve target contract index(es).
                let mut targets: Vec<u32> = Vec::new();
                if let Some(target_term) = args.get("target") {
                    if let Some(addr) = extract_const_address(graph, target_term, 0) {
                        if let Some(idxs) = addr_to_idx.get(&addr) {
                            targets.extend(idxs.iter().copied());
                        }
                    }
                }
                if targets.is_empty() {
                    if let Some(linked) = linked_targets.get(&unit.index) {
                        targets.extend(linked.iter().copied());
                    }
                }
                if targets.is_empty()
                    && *kind == EffectKind::Delegatecall
                    && bundle.contracts.len() > 1
                {
                    if !logic_candidates.is_empty() {
                        for &lc in &logic_candidates {
                            if lc != unit.index {
                                targets.push(lc);
                            }
                        }
                    } else if unit.index == 0 {
                        for other in &bundle.contracts {
                            if other.index != unit.index {
                                targets.push(other.index);
                            }
                        }
                    }
                }
                if targets.is_empty() {
                    continue;
                }

                // 2. Resolve target selector / forwarding semantics.
                let (to_selector, preserves_selector) = resolve_call_selector(graph, *kind, args);

                for to_contract in targets {
                    edges.insert(CallGraphEdge {
                        from_contract: unit.index,
                        from_selector: from_sel,
                        pc: node.site.pc,
                        kind: edge_kind,
                        to_contract,
                        to_selector,
                        preserves_selector,
                    });
                }
            }
        }
    }

    // Also include explicit proxy -> impl manifest links as selector-preserving edges
    // even if the proxy bytecode delegates via an opaque assembly pattern.
    for &(from, to) in &bundle.links {
        if !edges
            .iter()
            .any(|e| e.from_contract == from && e.to_contract == to)
        {
            edges.insert(CallGraphEdge {
                from_contract: from,
                from_selector: None,
                pc: 0,
                kind: CallEdgeKind::Delegatecall,
                to_contract: to,
                to_selector: None,
                preserves_selector: true,
            });
        }
    }

    edges.into_iter().collect()
}

/// Computes the exact inter-contract reachability closure from `roots` (`(contract_idx, selector)`).
///
/// Key formal semantics:
/// - Starting from `(c, Some(sel))`: traverses outgoing edges from `(c, Some(sel))` AND
///   from `(c, None)` (proxy `fallback()`), propagating `sel` along `preserves_selector`
///   `DELEGATECALL` edges!
/// - Starting from `(c, None)`: traverses outgoing edges from `(c, None)`.
pub fn reachable_entries(
    bundle: &AnalysisBundle,
    roots: &[(u32, Option<[u8; 4]>)],
) -> CallGraphClosure {
    let all_edges = build_intercontract_callgraph(bundle);
    let mut by_from: BTreeMap<(u32, Option<[u8; 4]>), Vec<&CallGraphEdge>> = BTreeMap::new();
    for edge in &all_edges {
        by_from
            .entry((edge.from_contract, edge.from_selector))
            .or_default()
            .push(edge);
    }

    let mut reachable: BTreeSet<(u32, Option<[u8; 4]>)> = BTreeSet::new();
    let mut used_edges: BTreeSet<CallGraphEdge> = BTreeSet::new();
    let mut queue: VecDeque<(u32, Option<[u8; 4]>)> = VecDeque::new();

    for &root in roots {
        if reachable.insert(root) {
            queue.push_back(root);
        }
    }

    while let Some((cur_contract, cur_sel)) = queue.pop_front() {
        // Outgoing edges from the exact `(cur_contract, cur_sel)` entry,
        // PLUS fallback `(cur_contract, None)` when `cur_sel` is `Some(_)` (proxy dispatch!).
        let mut candidate_edges: Vec<&CallGraphEdge> = Vec::new();
        if let Some(exact) = by_from.get(&(cur_contract, cur_sel)) {
            candidate_edges.extend(exact.iter().copied());
        }
        if cur_sel.is_some() {
            if let Some(fb) = by_from.get(&(cur_contract, None)) {
                candidate_edges.extend(fb.iter().copied());
            }
        }

        for edge in candidate_edges {
            let next_sel = if edge.preserves_selector {
                cur_sel
            } else {
                edge.to_selector
            };
            let next_node = (edge.to_contract, next_sel);
            used_edges.insert(edge.clone());
            if reachable.insert(next_node) {
                queue.push_back(next_node);
            }
            // If callee doesn't define `next_sel` explicitly, also allow fallback on callee
            // if callee has a fallback/receive entry.
            if let Some(sel) = next_sel {
                if let Some(callee) = bundle.contract(edge.to_contract) {
                    let has_sel = callee
                        .program
                        .graph()
                        .entries
                        .keys()
                        .any(|k| parse_selector_key(k) == Some(sel));
                    if !has_sel {
                        let has_fb = callee
                            .program
                            .graph()
                            .entries
                            .keys()
                            .any(|k| parse_selector_key(k).is_none());
                        if has_fb && reachable.insert((edge.to_contract, None)) {
                            queue.push_back((edge.to_contract, None));
                        }
                    }
                }
            }
        }
    }

    CallGraphClosure {
        edges: used_edges.into_iter().collect(),
        reachable,
    }
}

fn resolve_call_selector(
    graph: &Graph,
    kind: EffectKind,
    args: &BTreeMap<String, Term>,
) -> (Option<[u8; 4]>, bool) {
    // 1. Check `args["input"]` for verbatim calldata forwarding from offset 0 (`DELEGATECALL` proxy!).
    if let Some(input) = args.get("input") {
        if is_calldata_forward_from_zero(graph, input, 0) {
            return (None, true);
        }
    }

    // 2. Check pre-extracted `args["selector"]` emitted by `loom-evm` on call effects.
    if let Some(sel_term) = args.get("selector") {
        if let Some(sel) = extract_selector_word(graph, sel_term, 0) {
            return (Some(sel), false);
        }
    }

    // 3. Extract constant 4-byte prefix directly from `args["input"]`.
    if let Some(input) = args.get("input") {
        if let Some(sel) = extract_const_prefix4(graph, input, 0) {
            return (Some(sel), false);
        }
    }

    // 4. For `DELEGATECALL` with opaque/dynamic input, conservatively preserve caller selector.
    if kind == EffectKind::Delegatecall {
        return (None, true);
    }

    (None, false)
}

fn is_calldata_forward_from_zero(graph: &Graph, term: &Term, depth: u32) -> bool {
    if depth > 16 {
        return false;
    }
    match deref(graph, term) {
        Term::Calldata { offset, .. } => matches!(
            deref(graph, offset),
            Term::Const { value } if value.is_zero()
        ),
        Term::MemoryRead { chain, address, .. } => {
            memory_chain_copies_calldata_zero(graph, chain, deref(graph, address), 0)
        }
        Term::Slice { value, offset, .. } => {
            matches!(deref(graph, offset), Term::Const { value: v } if v.is_zero())
                && is_calldata_forward_from_zero(graph, value, depth + 1)
        }
        _ => false,
    }
}

fn memory_chain_copies_calldata_zero(
    graph: &Graph,
    chain: &MemoryChain,
    target_addr: &Term,
    depth: u32,
) -> bool {
    if depth > 16 {
        return false;
    }
    match chain {
        MemoryChain::Ref { id } => graph
            .memory_chains
            .get(id)
            .is_some_and(|c| memory_chain_copies_calldata_zero(graph, c, target_addr, depth + 1)),
        MemoryChain::Copy {
            destination,
            source: CopySource::Calldata { offset },
            ..
        } => {
            let zero_src = matches!(deref(graph, offset), Term::Const { value } if value.is_zero());
            zero_src && deref(graph, destination) == target_addr
        }
        MemoryChain::Copy { parent, .. } | MemoryChain::Write { parent, .. } => {
            memory_chain_copies_calldata_zero(graph, parent, target_addr, depth + 1)
        }
        MemoryChain::Merge {
            taken, otherwise, ..
        } => {
            memory_chain_copies_calldata_zero(graph, taken, target_addr, depth + 1)
                || memory_chain_copies_calldata_zero(graph, otherwise, target_addr, depth + 1)
        }
        _ => false,
    }
}

fn extract_selector_word(graph: &Graph, term: &Term, depth: u32) -> Option<[u8; 4]> {
    if depth > 16 {
        return None;
    }
    match deref(graph, term) {
        Term::Const { value } => {
            // Either high-aligned (`0xdeadbeef0000...`) or low-aligned (`0x0000...deadbeef`).
            if value.0[4..].iter().all(|&b| b == 0) && value.0[..4].iter().any(|&b| b != 0) {
                return Some([value.0[0], value.0[1], value.0[2], value.0[3]]);
            }
            if value.0[..28].iter().all(|&b| b == 0) && value.0[28..].iter().any(|&b| b != 0) {
                return Some([value.0[28], value.0[29], value.0[30], value.0[31]]);
            }
            None
        }
        Term::BytesWord { value, offset } => {
            if matches!(deref(graph, offset), Term::Const { value: v } if v.is_zero()) {
                extract_const_prefix4(graph, value, depth + 1)
            } else {
                None
            }
        }
        Term::Binary {
            op: BinaryOp::Shl,
            left,
            right,
        } => {
            if let (Term::Const { value: v }, Term::Const { value: sh }) =
                (deref(graph, left), deref(graph, right))
            {
                if sh.as_u32() == Some(224) {
                    return Some([v.0[28], v.0[29], v.0[30], v.0[31]]);
                }
            }
            None
        }
        Term::Binary {
            op: BinaryOp::Shr,
            left,
            right,
        } => {
            if let (Term::Const { value: v }, Term::Const { value: sh }) =
                (deref(graph, left), deref(graph, right))
            {
                if sh.as_u32() == Some(224) {
                    return Some([v.0[0], v.0[1], v.0[2], v.0[3]]);
                }
            }
            None
        }
        _ => None,
    }
}

fn extract_const_prefix4(graph: &Graph, term: &Term, depth: u32) -> Option<[u8; 4]> {
    if depth > 20 {
        return None;
    }
    match deref(graph, term) {
        Term::Bytes { value } if value.len() >= 4 => {
            Some([value[0], value[1], value[2], value[3]])
        }
        Term::Const { value } => {
            if value.0[..4].iter().any(|&b| b != 0) {
                Some([value.0[0], value.0[1], value.0[2], value.0[3]])
            } else {
                None
            }
        }
        Term::Concat { parts } => {
            let mut buf = Vec::with_capacity(4);
            for part in parts {
                match deref(graph, part) {
                    Term::Bytes { value } => buf.extend_from_slice(value),
                    Term::Const { value } => buf.extend_from_slice(&value.0),
                    other => {
                        if buf.is_empty() {
                            return extract_const_prefix4(graph, other, depth + 1);
                        }
                        break;
                    }
                }
                if buf.len() >= 4 {
                    return Some([buf[0], buf[1], buf[2], buf[3]]);
                }
            }
            None
        }
        Term::Slice { value, offset, .. } => {
            if matches!(deref(graph, offset), Term::Const { value: v } if v.is_zero()) {
                extract_const_prefix4(graph, value, depth + 1)
            } else {
                None
            }
        }
        Term::Splice {
            older,
            overlay,
            offset,
            ..
        } => {
            if matches!(deref(graph, offset), Term::Const { value: v } if v.is_zero()) {
                extract_const_prefix4(graph, overlay, depth + 1)
                    .or_else(|| extract_const_prefix4(graph, older, depth + 1))
            } else {
                extract_const_prefix4(graph, older, depth + 1)
            }
        }
        _ => None,
    }
}

fn extract_const_address(graph: &Graph, term: &Term, depth: u32) -> Option<[u8; 20]> {
    if depth > 16 {
        return None;
    }
    match deref(graph, term) {
        Term::Const { value } => word_to_nonzero_addr(*value),
        Term::Cast { bits: 160, value } => extract_const_address(graph, value, depth + 1),
        Term::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            if let (Term::Const { value: a }, Term::Const { value: b }) =
                (deref(graph, left), deref(graph, right))
            {
                return word_to_nonzero_addr(*a & *b);
            }
            extract_const_address(graph, left, depth + 1)
                .or_else(|| extract_const_address(graph, right, depth + 1))
        }
        _ => None,
    }
}

fn word_to_nonzero_addr(w: Word) -> Option<[u8; 20]> {
    let mut addr = [0u8; 20];
    addr.copy_from_slice(&w.0[12..32]);
    if addr == [0u8; 20] || addr == [0xff; 20] {
        return None;
    }
    Some(addr)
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
