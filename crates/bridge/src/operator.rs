//! Closed Symbolic Transition Operators (`\Phi_e(W, x)`) & Non-Commutative Callback Splits.
//!
//! Directly extracts per-entry, per-branch symbolic transition operators from
//! `loom_evm::ep::Program::graph()` (`NodeOp::{Effect, Read, Decision, Assume, Apply, Loop, Halt}`)
//! for exact `QF_ABV` unrolling in `crates/cegis` and graph export in `graph_export.rs`.
//!
//! For every external call site `c` on a branch `b`, uses exact DAG reachability
//! (equivalent to `loom_evm::ep::graph::views::before`, accelerated via an `O(V + E)`
//! adjacency index) to split the branch into non-commutative pre-call and post-call
//! transition segments:
//!
//! ```text
//!   \Phi_e = \Phi_e^{post} \circ \Phi_e^{pre}
//! ```
//!
//! so callback splices `splice(c.sel@k <= [body])` can unroll `\Phi_e^{pre}`, then
//! `[body]` over the intermediate storage world `W_pre`, then `\Phi_e^{post}` over the
//! post-callback world `W_mid` with a free symbolic return variable `ret_var_id`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use loom_evm::ep::graph::views::dominating_guards;
use loom_evm::ep::graph::{EdgeKind, Graph, GuardId, Node, NodeId, NodeOp};
use loom_evm::ep::model::{EffectKind, HaltKind};
use loom_evm::ep::render::term_text;
use loom_evm::ep::Program as EpProgram;
use loom_evm::term::model::Term;
use loom_evm::word::Word;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::callgraph::CallEdgeKind;
use crate::detect::GuardConstraint;
use crate::icfg::{format_selector, parse_selector_key};
use crate::raw_dep::{classify_slot_term, RegionIndex, SlotRoot};

/// One symbolic storage write (`SSTORE` or EIP-1153 `TSTORE`) extracted from `ep::Graph`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SymbolicWrite {
    pub node_id: u32,
    pub pc: u32,
    /// `true` for EIP-1153 transient storage (`TSTORE`), `false` for persistent `SSTORE`.
    pub transient: bool,
    pub slot: Term,
    pub value: Term,
    pub slot_root: Option<SlotRoot>,
    pub rendered_slot: String,
    pub rendered_value: String,
}

/// One symbolic storage read (`SLOAD` / `NodeOp::Read`) extracted from `ep::Graph`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SymbolicRead {
    pub node_id: u32,
    pub pc: u32,
    pub slot: Term,
    pub slot_root: Option<SlotRoot>,
    pub rendered_slot: String,
}

/// One external call site (`CALL`/`STATICCALL`/`DELEGATECALL`/`CALLCODE`) inside a branch,
/// split into exact pre-call (`\Phi_e^{pre}`) and post-call (`\Phi_e^{post}`) writes & guards.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExternalCallSite {
    /// Zero-based index of this external call site within its [`BranchOperator`].
    pub call_idx: u32,
    /// `ep::Graph` node ID (`NodeId.0`).
    pub node_id: u32,
    /// Exact bytecode PC of the call opcode.
    pub pc: u32,
    /// EVM call kind (`Call`, `Staticcall`, `Delegatecall`, `Callcode`).
    pub kind: CallEdgeKind,
    /// Resolved target address `Term`.
    pub target: Term,
    /// Resolved ETH value `Term` (`Word::ZERO` for `STATICCALL`/`DELEGATECALL`).
    pub value: Term,
    /// Resolved calldata input bytes `Term`.
    pub input: Term,
    /// Call instance ID matching `Term::ReturnData { call }` and `Term::CallOk { call }`.
    pub ret_var_id: u32,
    /// Human/model-readable rendering of `target`.
    pub rendered_target: String,
    /// Storage writes strictly preceding this call (`before(w, call)`).
    pub pre_writes: Vec<SymbolicWrite>,
    /// Storage writes strictly following this call (`before(call, w)`).
    pub post_writes: Vec<SymbolicWrite>,
    /// Dominating guards required to reach this call site.
    pub pre_guards: Vec<GuardConstraint>,
    /// Branch path guards checked AFTER this call returns (`path_guards \ pre_guards`).
    pub post_guards: Vec<GuardConstraint>,
}

/// One closed symbolic branch operator `\Phi_{e,b}(W, x)` terminating at an `ep::Graph` halt node.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BranchOperator {
    pub contract: u32,
    pub selector: Option<[u8; 4]>,
    pub func_display: String,
    /// Deterministic zero-based branch index within `(contract, selector)`.
    pub branch_id: u32,
    /// Terminal `NodeOp::Halt` node ID (`NodeId.0`) and bytecode PC.
    pub halt_node_id: u32,
    pub halt_pc: u32,
    /// Dominating path guards required to execute this branch.
    pub path_guards: Vec<GuardConstraint>,
    /// Ordered storage writes reaching this branch.
    pub storage_writes: Vec<SymbolicWrite>,
    /// Symbolic storage read slot `Term`s reaching this branch.
    pub storage_reads: Vec<Term>,
    /// Detailed storage read records (with `NodeId`, PC, and `SlotRoot`).
    pub storage_read_sites: Vec<SymbolicRead>,
    /// External call sites reaching this branch, each carrying exact `(pre, post)` splits.
    pub external_calls: Vec<ExternalCallSite>,
    /// Symbolic return payload `Term` for `RETURN` halts (when non-empty).
    pub return_data: Option<Term>,
    /// `true` for normal exits (`STOP` / `RETURN`); `false` for `REVERT` / `INVALID` / `SELFDESTRUCT`.
    pub halts_normal: bool,
}

/// All symbolic branch operators extracted for one external entry `(contract, selector)`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EntryOperators {
    pub contract: u32,
    pub selector: Option<[u8; 4]>,
    pub func_display: String,
    pub branches: Vec<BranchOperator>,
}

/// Extraction options for [`extract_contract_operators_with_options`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OperatorExtractOptions {
    /// Include reverting halt branches (`REVERT`/`INVALID`) in addition to normal exits.
    /// When `false` (default), reverting branches are emitted only if an entry has zero normal exits.
    pub include_reverts: bool,
    /// Maximum number of branches emitted per entry (guards against pathological graphs).
    pub max_branches_per_entry: usize,
}

impl Default for OperatorExtractOptions {
    fn default() -> Self {
        Self {
            include_reverts: false,
            max_branches_per_entry: 32,
        }
    }
}

/// Extracts closed symbolic [`BranchOperator`]s for every external entry of `program`
/// (normal exits by default, falling back to revert branches only when an entry has no normal exit).
pub fn extract_contract_operators(
    contract: u32,
    program: &EpProgram,
) -> BTreeMap<Option<[u8; 4]>, EntryOperators> {
    extract_contract_operators_with_options(contract, program, OperatorExtractOptions::default())
}

/// Extracts closed symbolic [`BranchOperator`]s for every external entry with custom options.
pub fn extract_contract_operators_with_options(
    contract: u32,
    program: &EpProgram,
    opts: OperatorExtractOptions,
) -> BTreeMap<Option<[u8; 4]>, EntryOperators> {
    let graph = program.graph();
    let ridx = RegionIndex::build(graph);
    let dag = DagIndex::build(graph);

    let mut out = BTreeMap::new();
    for entry_key in graph.entries.keys() {
        let selector = parse_selector_key(entry_key);
        let ops = extract_entry_operators_indexed(contract, graph, &ridx, &dag, entry_key, selector, opts);
        out.insert(selector, ops);
    }
    out
}

/// Extracts closed symbolic [`BranchOperator`]s for a single entry key (e.g. `"0xdeadbeef"` or `"fallback"`).
pub fn extract_entry_operators(
    contract: u32,
    program: &EpProgram,
    entry_key: &str,
) -> EntryOperators {
    let graph = program.graph();
    let ridx = RegionIndex::build(graph);
    let dag = DagIndex::build(graph);
    let selector = parse_selector_key(entry_key);
    extract_entry_operators_indexed(
        contract,
        graph,
        &ridx,
        &dag,
        entry_key,
        selector,
        OperatorExtractOptions::default(),
    )
}

/// Pre-indexed `O(V + E)` forward and reverse adjacency over `ep::Graph` (skipping `LoopBack`),
/// providing exact `loom_evm::ep::graph::views::before` semantics in microseconds.
pub(crate) struct DagIndex {
    fwd: FxHashMap<NodeId, Vec<NodeId>>,
    rev: FxHashMap<NodeId, Vec<NodeId>>,
}

impl DagIndex {
    pub(crate) fn build(graph: &Graph) -> Self {
        let mut fwd: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();
        let mut rev: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();
        for edge in &graph.edges {
            if matches!(edge.kind, EdgeKind::LoopBack { .. }) {
                continue;
            }
            fwd.entry(edge.from).or_default().push(edge.to);
            rev.entry(edge.to).or_default().push(edge.from);
        }
        Self { fwd, rev }
    }

    /// All nodes `u` such that `before(u, target)` holds (`u != target`).
    fn strict_ancestors(&self, target: NodeId) -> FxHashSet<NodeId> {
        let mut seen = FxHashSet::default();
        let mut work = VecDeque::new();
        if let Some(preds) = self.rev.get(&target) {
            for &p in preds {
                if p != target && seen.insert(p) {
                    work.push_back(p);
                }
            }
        }
        while let Some(cur) = work.pop_front() {
            if let Some(preds) = self.rev.get(&cur) {
                for &p in preds {
                    if p != target && seen.insert(p) {
                        work.push_back(p);
                    }
                }
            }
        }
        seen
    }

    /// All nodes `v` such that `before(source, v)` holds (`v != source`).
    fn strict_descendants(&self, source: NodeId) -> FxHashSet<NodeId> {
        let mut seen = FxHashSet::default();
        let mut work = VecDeque::new();
        if let Some(succs) = self.fwd.get(&source) {
            for &s in succs {
                if s != source && seen.insert(s) {
                    work.push_back(s);
                }
            }
        }
        while let Some(cur) = work.pop_front() {
            if let Some(succs) = self.fwd.get(&cur) {
                for &s in succs {
                    if s != source && seen.insert(s) {
                        work.push_back(s);
                    }
                }
            }
        }
        seen
    }
}

fn extract_entry_operators_indexed(
    contract: u32,
    graph: &Graph,
    ridx: &RegionIndex<'_>,
    dag: &DagIndex,
    entry_key: &str,
    selector: Option<[u8; 4]>,
    opts: OperatorExtractOptions,
) -> EntryOperators {
    let func_display = format_selector(selector);
    let entry_nodes = ridx.entry_nodes(entry_key);
    if entry_nodes.is_empty() {
        return EntryOperators {
            contract,
            selector,
            func_display,
            branches: Vec::new(),
        };
    }

    // Partition halts in the entry region into normal exits (`STOP`/`RETURN`) and abnormal exits.
    let mut normal_halts: Vec<&Node> = Vec::new();
    let mut abnormal_halts: Vec<&Node> = Vec::new();
    for &n in &entry_nodes {
        if let NodeOp::Halt { outcome, .. } = n.op {
            if matches!(outcome, HaltKind::Stop | HaltKind::Return) {
                normal_halts.push(n);
            } else {
                abnormal_halts.push(n);
            }
        }
    }
    normal_halts.sort_by_key(|n| (n.site.pc, n.id.0));
    abnormal_halts.sort_by_key(|n| (n.site.pc, n.id.0));

    let selected_halts: Vec<&Node> = if opts.include_reverts {
        normal_halts
            .into_iter()
            .chain(abnormal_halts)
            .take(opts.max_branches_per_entry)
            .collect()
    } else if !normal_halts.is_empty() {
        normal_halts
            .into_iter()
            .take(opts.max_branches_per_entry)
            .collect()
    } else {
        abnormal_halts
            .into_iter()
            .take(opts.max_branches_per_entry.min(8))
            .collect()
    };

    // Index all effect & read nodes inside this entry (plus helper summaries called via Apply).
    let entry_node_map: FxHashMap<NodeId, &Node> =
        entry_nodes.iter().map(|&n| (n.id, n)).collect();

    // Cache helper effects (writes, reads, calls) for any `NodeOp::Apply` encountered.
    let mut helper_cache: FxHashMap<u32, HelperEffects> = FxHashMap::default();

    let mut branches = Vec::with_capacity(selected_halts.len());
    for (bidx, halt) in selected_halts.into_iter().enumerate() {
        let (halts_normal, return_data) = match &halt.op {
            NodeOp::Halt { outcome, data } => {
                let normal = matches!(outcome, HaltKind::Stop | HaltKind::Return);
                let ret = if matches!(outcome, HaltKind::Return) {
                    let resolved = resolve_term_shallow(graph, data);
                    if matches!(&resolved, Term::Bytes { value } if value.is_empty()) {
                        None
                    } else {
                        Some(resolved)
                    }
                } else {
                    None
                };
                (normal, ret)
            }
            _ => (false, None),
        };

        let path_guards = resolve_dominating_guards(graph, halt.id);
        let ancestors = dag.strict_ancestors(halt.id);

        // Collect every entry node strictly preceding `halt` (ordered deterministically).
        let mut branch_nodes: Vec<&Node> = ancestors
            .iter()
            .filter_map(|id| entry_node_map.get(id).copied())
            .collect();
        branch_nodes.sort_by_key(|n| (n.site.pc, n.id.0));

        // Gather writes, reads, and external call nodes (expanding `Apply` into helper writes/reads/calls
        // anchored at the `Apply` node's `NodeId` for exact pre/post ordering!).
        let mut raw_writes: Vec<(NodeId, SymbolicWrite)> = Vec::new();
        let mut raw_reads: Vec<SymbolicRead> = Vec::new();
        let mut raw_calls: Vec<(NodeId, RawCallNode)> = Vec::new();

        for &n in &branch_nodes {
            match &n.op {
                NodeOp::Effect {
                    kind,
                    args,
                    call_instance,
                    ..
                } => {
                    if let Some(w) = extract_write_node(graph, n.id, n.site.pc, *kind, args) {
                        raw_writes.push((n.id, w));
                    } else if let Some(c) =
                        extract_call_node(graph, n.id, n.site.pc, *kind, args, *call_instance)
                    {
                        raw_calls.push((n.id, c));
                    }
                }
                NodeOp::Read { slot, .. } => {
                    raw_reads.push(extract_read_node(graph, n.id, n.site.pc, slot));
                }
                NodeOp::Apply { application } => {
                    if let Some(app) = graph.applications.get(application) {
                        let heff = helper_cache
                            .entry(app.callee)
                            .or_insert_with(|| collect_helper_effects(graph, ridx, app.callee));
                        for w in &heff.writes {
                            raw_writes.push((n.id, w.clone()));
                        }
                        for r in &heff.reads {
                            raw_reads.push(r.clone());
                        }
                        for c in &heff.calls {
                            raw_calls.push((n.id, c.clone()));
                        }
                    }
                }
                _ => {}
            }
        }

        // Deduplicate reads cleanly by `(node_id, rendered_slot)` while keeping order.
        let mut seen_reads = BTreeSet::new();
        raw_reads.retain(|r| seen_reads.insert((r.node_id, r.rendered_slot.clone())));

        // Build per-call-site exact non-commutative `(pre, post)` write & guard splits!
        let mut external_calls = Vec::with_capacity(raw_calls.len());
        for (cidx, (anchor_id, call)) in raw_calls.into_iter().enumerate() {
            let call_ancestors = dag.strict_ancestors(anchor_id);
            let call_descendants = dag.strict_descendants(anchor_id);

            let mut pre_writes = Vec::new();
            let mut post_writes = Vec::new();
            for (w_anchor, w) in &raw_writes {
                if call_ancestors.contains(w_anchor) {
                    pre_writes.push(w.clone());
                } else if call_descendants.contains(w_anchor) {
                    post_writes.push(w.clone());
                }
            }

            let pre_guards = resolve_dominating_guards(graph, anchor_id);
            let pre_guard_keys: BTreeSet<(u32, bool)> = pre_guards
                .iter()
                .map(|g| (g.guard_id, g.polarity))
                .collect();
            let post_guards: Vec<GuardConstraint> = path_guards
                .iter()
                .filter(|g| !pre_guard_keys.contains(&(g.guard_id, g.polarity)))
                .cloned()
                .collect();

            external_calls.push(ExternalCallSite {
                call_idx: cidx as u32,
                node_id: call.node_id,
                pc: call.pc,
                kind: call.kind,
                target: call.target,
                value: call.value,
                input: call.input,
                ret_var_id: call.ret_var_id,
                rendered_target: call.rendered_target,
                pre_writes,
                post_writes,
                pre_guards,
                post_guards,
            });
        }

        let storage_writes: Vec<SymbolicWrite> =
            raw_writes.into_iter().map(|(_, w)| w).collect();
        let storage_reads: Vec<Term> = raw_reads.iter().map(|r| r.slot.clone()).collect();

        branches.push(BranchOperator {
            contract,
            selector,
            func_display: func_display.clone(),
            branch_id: bidx as u32,
            halt_node_id: halt.id.0,
            halt_pc: halt.site.pc,
            path_guards,
            storage_writes,
            storage_reads,
            storage_read_sites: raw_reads,
            external_calls,
            return_data,
            halts_normal,
        });
    }

    EntryOperators {
        contract,
        selector,
        func_display,
        branches,
    }
}

#[derive(Clone, Debug, Default)]
struct HelperEffects {
    writes: Vec<SymbolicWrite>,
    reads: Vec<SymbolicRead>,
    calls: Vec<RawCallNode>,
}

#[derive(Clone, Debug)]
struct RawCallNode {
    node_id: u32,
    pc: u32,
    kind: CallEdgeKind,
    target: Term,
    value: Term,
    input: Term,
    ret_var_id: u32,
    rendered_target: String,
}

fn collect_helper_effects(graph: &Graph, ridx: &RegionIndex<'_>, callee: u32) -> HelperEffects {
    let mut eff = HelperEffects::default();
    let mut hnodes = ridx.transitive_helper_nodes(callee, 16);
    hnodes.sort_by_key(|n| (n.site.pc, n.id.0));
    for hn in hnodes {
        match &hn.op {
            NodeOp::Effect {
                kind,
                args,
                call_instance,
                ..
            } => {
                if let Some(w) = extract_write_node(graph, hn.id, hn.site.pc, *kind, args) {
                    eff.writes.push(w);
                } else if let Some(c) =
                    extract_call_node(graph, hn.id, hn.site.pc, *kind, args, *call_instance)
                {
                    eff.calls.push(c);
                }
            }
            NodeOp::Read { slot, .. } => {
                eff.reads
                    .push(extract_read_node(graph, hn.id, hn.site.pc, slot));
            }
            _ => {}
        }
    }
    eff
}

fn extract_write_node(
    graph: &Graph,
    node_id: NodeId,
    pc: u32,
    kind: EffectKind,
    args: &BTreeMap<String, Term>,
) -> Option<SymbolicWrite> {
    let transient = match kind {
        EffectKind::Sstore => false,
        EffectKind::Tstore => true,
        _ => return None,
    };
    let slot_raw = args.get("slot")?;
    let val_raw = args
        .get("new")
        .or_else(|| args.get("value"))
        .unwrap_or(slot_raw);
    let slot = resolve_term_shallow(graph, slot_raw);
    let value = resolve_term_shallow(graph, val_raw);
    let slot_root = classify_slot_term(graph, slot_raw, 0);
    let rendered_slot = render_term_compact(graph, slot_raw);
    let rendered_value = render_term_compact(graph, val_raw);

    Some(SymbolicWrite {
        node_id: node_id.0,
        pc,
        transient,
        slot,
        value,
        slot_root,
        rendered_slot,
        rendered_value,
    })
}

fn extract_read_node(graph: &Graph, node_id: NodeId, pc: u32, slot_raw: &Term) -> SymbolicRead {
    SymbolicRead {
        node_id: node_id.0,
        pc,
        slot: resolve_term_shallow(graph, slot_raw),
        slot_root: classify_slot_term(graph, slot_raw, 0),
        rendered_slot: render_term_compact(graph, slot_raw),
    }
}

fn extract_call_node(
    graph: &Graph,
    node_id: NodeId,
    pc: u32,
    kind: EffectKind,
    args: &BTreeMap<String, Term>,
    call_instance: Option<u32>,
) -> Option<RawCallNode> {
    let edge_kind = CallEdgeKind::from_effect_kind(kind)?;
    let target_raw = args.get("target")?;
    let target = resolve_term_shallow(graph, target_raw);
    let value = args
        .get("value")
        .map(|t| resolve_term_shallow(graph, t))
        .unwrap_or(Term::Const { value: Word::ZERO });
    let input = args
        .get("input")
        .map(|t| resolve_term_shallow(graph, t))
        .unwrap_or_else(|| Term::Bytes { value: Vec::new() });
    let ret_var_id = call_instance
        .or_else(|| {
            args.get("call").and_then(|t| match resolve_term_shallow(graph, t) {
                Term::Const { value } => value.as_u32(),
                _ => None,
            })
        })
        .unwrap_or(node_id.0);
    let rendered_target = render_term_compact(graph, target_raw);

    Some(RawCallNode {
        node_id: node_id.0,
        pc,
        kind: edge_kind,
        target,
        value,
        input,
        ret_var_id,
        rendered_target,
    })
}

fn resolve_dominating_guards(graph: &Graph, node: NodeId) -> Vec<GuardConstraint> {
    let guard_pairs: BTreeSet<(GuardId, bool)> = dominating_guards(graph, node);
    let mut out = Vec::with_capacity(guard_pairs.len());
    for (gid, polarity) in guard_pairs {
        if let Some(gnode) = graph.guards.get(&gid) {
            let cond = resolve_term_shallow(graph, &gnode.cond);
            let raw = render_term_compact(graph, &gnode.cond);
            let rendered = if polarity { raw } else { format!("!({raw})") };
            out.push(GuardConstraint {
                guard_id: gid.0,
                pc: gnode.site.pc,
                cond,
                polarity,
                rendered,
            });
        }
    }
    out.sort_by_key(|g| (g.pc, g.guard_id, !g.polarity));
    out
}

pub(crate) fn resolve_term_shallow(graph: &Graph, term: &Term) -> Term {
    let mut cur = term;
    let mut hops = 0;
    while let Term::Ref { id } = cur {
        hops += 1;
        if hops > 24 {
            break;
        }
        match graph.terms.get(id) {
            Some(next) => cur = next,
            None => break,
        }
    }
    cur.clone()
}

pub(crate) fn render_term_compact(graph: &Graph, term: &Term) -> String {
    match term {
        Term::Ref { id } => term_text(graph, *id),
        Term::Const { value } => {
            if let Some(u) = value.as_u64() {
                format!("0x{u:x}")
            } else {
                let mut s = String::with_capacity(66);
                s.push_str("0x");
                for b in value.0 {
                    use std::fmt::Write as _;
                    let _ = write!(&mut s, "{b:02x}");
                }
                s
            }
        }
        Term::Bytes { value } => {
            if value.is_empty() {
                "0x".to_string()
            } else {
                let mut s = String::with_capacity(2 + value.len() * 2);
                s.push_str("0x");
                for b in value.iter().take(32) {
                    s.push_str(&format!("{b:02x}"));
                }
                if value.len() > 32 {
                    s.push_str("...");
                }
                s
            }
        }
        other => format!("{other:?}"),
    }
}
