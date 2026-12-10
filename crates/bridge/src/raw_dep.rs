//! Storage-slot Read-After-Write (`RawDepGraph`) extractor.
//!
//! Combines a built-in LoomQL static-fact query (using `slot_family`, `world_read`,
//! `effect`, `required_guard`, `storage_dependency`) with direct `ep::Graph` term
//! traversal so multi-step fuzzers immediately know which functions write the exact
//! scalar slots or mapping base slots checked by target guards.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use loom_evm::ep::graph::{EdgeKind, Graph, Node, NodeOp, RegionId};
use loom_evm::ep::model::EffectKind;
use loom_evm::ep::Program as EpProgram;
use loom_evm::lq::{run_with_config, QueryConfig};
use loom_evm::term::model::{BinaryOp, StorageChain, Term};
use loom_evm::word::Word;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::error::BridgeError;
use crate::icfg::{format_selector, parse_selector_key};
use crate::loader::AnalysisBundle;

/// Built-in LoomQL query extracting per-function storage write, read, and guard slot families.
const STATIC_RAW_FACTS_LQ: &str = r#"
.decl fn_write_slot(c:contract, f:func, fam:str).
fn_write_slot(c, f, fam) :-
    home(f, c),
    effect(f, n, "sstore", _),
    effect_arg(f, n, "slot", slot),
    slot_family(f, slot, fam).

.decl fn_read_slot(c:contract, f:func, fam:str).
fn_read_slot(c, f, fam) :-
    home(f, c),
    world_read(f, _, "storage", slot, _),
    slot_family(f, slot, fam).

.decl fn_guard_slot(c:contract, f:func, fam:str).
fn_guard_slot(c, f, fam) :-
    home(f, c),
    outcome(f, n, "stop", _),
    required_guard(f, n, _, _, g),
    storage_dependency(f, g, slot),
    slot_family(f, slot, fam).
fn_guard_slot(c, f, fam) :-
    home(f, c),
    outcome(f, n, "return", _),
    required_guard(f, n, _, _, g),
    storage_dependency(f, g, slot),
    slot_family(f, slot, fam).

.query fn_write_slot.
.query fn_read_slot.
.query fn_guard_slot.
"#;

/// Compiler-faithful canonical storage layout root (mirrors `loom-evm` `SlotFamily`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SlotRoot {
    /// Concrete scalar slot `k` (e.g. slot 0, 1, EIP-1967 slot).
    Scalar([u8; 32]),
    /// Fixed-size array / struct base `base + idx`.
    FixedArray([u8; 32]),
    /// Solidity/Vyper mapping or dynamic array rooted at `root`, `depth` keccak hops deep,
    /// with optional constant struct field offset (`None` = dynamic element index).
    Mapping {
        root: [u8; 32],
        depth: u8,
        field_off: Option<u64>,
    },
}

impl SlotRoot {
    /// Parses a LoomQL `slot_family` key string (`s:<word>`, `a:<word>`, `h:<depth>:<off|*>:<word>`).
    pub fn parse_family_key(key: &str) -> Option<Self> {
        if let Some(rest) = key.strip_prefix("s:") {
            return parse_word_32(rest).map(Self::Scalar);
        }
        if let Some(rest) = key.strip_prefix("a:") {
            return parse_word_32(rest).map(Self::FixedArray);
        }
        if let Some(rest) = key.strip_prefix("h:") {
            let mut parts = rest.splitn(3, ':');
            let depth: u8 = parts.next()?.parse().ok()?;
            let off_str = parts.next()?;
            let field_off = if off_str == "*" {
                None
            } else {
                Some(off_str.parse::<u64>().ok()?)
            };
            let root = parse_word_32(parts.next()?)?;
            return Some(Self::Mapping {
                root,
                depth,
                field_off,
            });
        }
        None
    }

    /// Formats this [`SlotRoot`] as a canonical LoomQL `slot_family` key string
    /// (`s:0x...`, `a:0x...`, `h:<depth>:<off|*>:<word>`).
    pub fn family_key(&self) -> String {
        fn fmt_word_trim(bytes: &[u8; 32]) -> String {
            let first = bytes.iter().position(|&b| b != 0);
            match first {
                None => "0x0".to_string(),
                Some(idx) => {
                    let mut s = format!("0x{:x}", bytes[idx]);
                    for &b in &bytes[idx + 1..] {
                        use std::fmt::Write as _;
                        let _ = write!(&mut s, "{b:02x}");
                    }
                    s
                }
            }
        }
        match self {
            Self::Scalar(w) => format!("s:{}", fmt_word_trim(w)),
            Self::FixedArray(w) => format!("a:{}", fmt_word_trim(w)),
            Self::Mapping {
                root,
                depth,
                field_off,
            } => {
                let off = match field_off {
                    Some(o) => o.to_string(),
                    None => "*".to_string(),
                };
                format!("h:{depth}:{off}:{}", fmt_word_trim(root))
            }
        }
    }

    /// Returns whether two storage layout roots may alias at runtime.
    pub fn may_alias(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => a == b,
            (Self::FixedArray(a), Self::FixedArray(b)) => a == b,
            (Self::FixedArray(base), Self::Scalar(k))
            | (Self::Scalar(k), Self::FixedArray(base)) => {
                let w_base = Word(*base);
                let w_k = Word(*k);
                w_k >= w_base && w_k.wrapping_sub(w_base).as_u64().is_some_and(|d| d < 32)
            }
            (
                Self::Mapping {
                    root: r1,
                    depth: d1,
                    field_off: o1,
                },
                Self::Mapping {
                    root: r2,
                    depth: d2,
                    field_off: o2,
                },
            ) => r1 == r2 && d1 == d2 && (o1 == o2 || o1.is_none() || o2.is_none()),
            _ => false,
        }
    }

    /// Returns the base slot word (`[u8; 32]`) for dictionary seeding.
    pub fn base_slot_bytes(&self) -> [u8; 32] {
        match *self {
            Self::Scalar(w) | Self::FixedArray(w) | Self::Mapping { root: w, .. } => w,
        }
    }
}

/// Per-function storage read/write/guard slot summary.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct FuncSlotAccess {
    pub contract: u32,
    pub selector: Option<[u8; 4]>,
    pub func_display: String,
    pub read_slots: BTreeSet<SlotRoot>,
    pub write_slots: BTreeSet<SlotRoot>,
    pub guard_slots: BTreeSet<SlotRoot>,
}

/// Directed Read-After-Write edge: `writer_selector` writes slot(s) that `reader_selector` reads.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RawEdge {
    pub contract: u32,
    pub writer_selector: Option<[u8; 4]>,
    pub reader_selector: Option<[u8; 4]>,
    pub shared_slots: Vec<SlotRoot>,
}

/// Cross-function Storage-Slot Read-After-Write dependency graph.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RawDepGraph {
    pub per_func: BTreeMap<(u32, Option<[u8; 4]>), FuncSlotAccess>,
    pub edges: Vec<RawEdge>,
}

impl RawDepGraph {
    /// Fast graph-only RAW extraction (skips the secondary LoomQL query, ideal for huge shards
    /// where `ep::Graph` already contains all `Sstore`/`Read`/`Decision` storage slot terms).
    pub fn extract_fast(bundle: &AnalysisBundle) -> Self {
        let mut per_func: BTreeMap<(u32, Option<[u8; 4]>), FuncSlotAccess> = BTreeMap::new();
        for unit in &bundle.contracts {
            for key in unit.program.graph().entries.keys() {
                let sel = parse_selector_key(key);
                per_func
                    .entry((unit.index, sel))
                    .or_insert_with(|| FuncSlotAccess {
                        contract: unit.index,
                        selector: sel,
                        func_display: format_selector(sel),
                        ..Default::default()
                    });
            }
            augment_from_ep_graph(unit.index, &unit.program, &mut per_func);
        }
        let edges = build_raw_edges(&per_func);
        Self { per_func, edges }
    }

    /// Extracts the complete [`RawDepGraph`] for an [`AnalysisBundle`] using both
    /// LoomQL (`slot_family` + `world_read` + `required_guard`) and direct `ep::Graph` traversal.
    pub fn extract(bundle: &AnalysisBundle) -> Result<Self, BridgeError> {
        let mut per_func: BTreeMap<(u32, Option<[u8; 4]>), FuncSlotAccess> = BTreeMap::new();

        // Seed map with every external entry in every contract.
        for unit in &bundle.contracts {
            for key in unit.program.graph().entries.keys() {
                let sel = parse_selector_key(key);
                per_func
                    .entry((unit.index, sel))
                    .or_insert_with(|| FuncSlotAccess {
                        contract: unit.index,
                        selector: sel,
                        func_display: format_selector(sel),
                        ..Default::default()
                    });
            }
        }

        // 1. Run built-in LoomQL static-fact query (gets interprocedural WPDS + SlotFamily).
        let program_refs = bundle.program_refs();
        let bindings = bundle.bindings();
        let output = run_with_config(
            STATIC_RAW_FACTS_LQ,
            &program_refs,
            &bindings,
            &bundle.links,
            QueryConfig {
                fuel: u64::MAX,
                explain: false,
                ..Default::default()
            },
        )
        .map_err(BridgeError::LoomQl)?;

        for qres in output.queries {
            for row in qres.rows {
                if row.len() < 3 {
                    continue;
                }
                let Ok(contract) = row[0].parse::<u32>() else {
                    continue;
                };
                let func_str = &row[1];
                // Skip internal helper functions (`helper@0x...`); their effects are
                // already projected into calling entries by LoomQL's FuncView.
                if func_str.starts_with("helper@") {
                    continue;
                }
                let selector = parse_selector_key(func_str);
                let Some(slot) = SlotRoot::parse_family_key(&row[2]) else {
                    continue;
                };
                let entry = per_func
                    .entry((contract, selector))
                    .or_insert_with(|| FuncSlotAccess {
                        contract,
                        selector,
                        func_display: format_selector(selector),
                        ..Default::default()
                    });
                match qres.predicate.as_str() {
                    "fn_write_slot" => {
                        entry.write_slots.insert(slot);
                    }
                    "fn_read_slot" => {
                        entry.read_slots.insert(slot);
                    }
                    "fn_guard_slot" => {
                        entry.guard_slots.insert(slot);
                        entry.read_slots.insert(slot);
                    }
                    _ => {}
                }
            }
        }

        // 2. Augment directly from each contract's `ep::Graph` (catches inline StorageRead
        // terms inside guards/expressions and fallback functions).
        for unit in &bundle.contracts {
            augment_from_ep_graph(unit.index, &unit.program, &mut per_func);
        }

        // 3. Build directed RAW edges `(writer -> reader)` within each contract.
        let edges = build_raw_edges(&per_func);
        Ok(Self { per_func, edges })
    }

    /// Returns all selectors in `contract` that write a slot may-aliasing `slot`.
    pub fn writers_for_slot(&self, contract: u32, slot: &SlotRoot) -> Vec<Option<[u8; 4]>> {
        let mut out = Vec::new();
        for access in self.per_func.values() {
            if access.contract != contract {
                continue;
            }
            if access.write_slots.iter().any(|w| w.may_alias(slot)) {
                out.push(access.selector);
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// Returns all selectors that write any slot in `target_guard_slots`.
    pub fn writers_for_target_guards(
        &self,
        contract: u32,
        target_guard_slots: &BTreeSet<SlotRoot>,
    ) -> Vec<Option<[u8; 4]>> {
        let mut out = BTreeSet::new();
        for slot in target_guard_slots {
            for sel in self.writers_for_slot(contract, slot) {
                out.insert(sel);
            }
        }
        out.into_iter().collect()
    }

    /// Computes the backward RAW dependency slice up to `max_depth` hops from
    /// `(target_selector, target_guard_slots)`, returning candidate prerequisite
    /// selectors ordered nearest-writer first.
    pub fn backward_slice(
        &self,
        contract: u32,
        target_selector: Option<[u8; 4]>,
        target_guard_slots: &BTreeSet<SlotRoot>,
        max_depth: usize,
    ) -> Vec<Option<[u8; 4]>> {
        let mut result: Vec<Option<[u8; 4]>> = Vec::new();
        let mut visited: BTreeSet<Option<[u8; 4]>> = BTreeSet::new();
        let mut queue: VecDeque<(Option<[u8; 4]>, usize)> = VecDeque::new();

        // Depth 1: direct writers of the target's guard slots (or target function's guard slots).
        let seed_slots: BTreeSet<SlotRoot> = if !target_guard_slots.is_empty() {
            target_guard_slots.clone()
        } else {
            self.per_func
                .get(&(contract, target_selector))
                .map(|a| {
                    if !a.guard_slots.is_empty() {
                        a.guard_slots.clone()
                    } else {
                        a.read_slots.clone()
                    }
                })
                .unwrap_or_default()
        };

        for writer in self.writers_for_target_guards(contract, &seed_slots) {
            if visited.insert(writer) {
                result.push(writer);
                if max_depth > 1 {
                    queue.push_back((writer, 1));
                }
            }
        }

        // Deeper hops: writers of slots read by prerequisite writers' guards.
        while let Some((func_sel, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            let Some(access) = self.per_func.get(&(contract, func_sel)) else {
                continue;
            };
            let needed: BTreeSet<SlotRoot> = if !access.guard_slots.is_empty() {
                access.guard_slots.clone()
            } else {
                access.read_slots.clone()
            };
            for writer in self.writers_for_target_guards(contract, &needed) {
                if visited.insert(writer) {
                    result.push(writer);
                    queue.push_back((writer, depth + 1));
                }
            }
        }

        result
    }
}

use crate::operator::GuardConstraint;

/// Extracts every [`SlotRoot`] referenced inside a slice of [`GuardConstraint`]s.
pub fn extract_guard_slots(program: &EpProgram, guards: &[GuardConstraint]) -> BTreeSet<SlotRoot> {
    let graph = program.graph();
    let mut out = BTreeSet::new();
    for g in guards {
        collect_storage_slots_in_term(graph, &g.cond, &mut out, 0);
    }
    out
}

fn build_raw_edges(per_func: &BTreeMap<(u32, Option<[u8; 4]>), FuncSlotAccess>) -> Vec<RawEdge> {
    let mut edges = Vec::new();
    let entries: Vec<&FuncSlotAccess> = per_func.values().collect();
    for writer in &entries {
        if writer.write_slots.is_empty() {
            continue;
        }
        for reader in &entries {
            if writer.contract != reader.contract {
                continue;
            }
            if reader.read_slots.is_empty() && reader.guard_slots.is_empty() {
                continue;
            }
            let mut shared = BTreeSet::new();
            for ws in &writer.write_slots {
                for rs in reader.read_slots.iter().chain(reader.guard_slots.iter()) {
                    if ws.may_alias(rs) {
                        shared.insert(*ws);
                    }
                }
            }
            if !shared.is_empty() {
                edges.push(RawEdge {
                    contract: writer.contract,
                    writer_selector: writer.selector,
                    reader_selector: reader.selector,
                    shared_slots: shared.into_iter().collect(),
                });
            }
        }
    }
    edges.sort_by(|a, b| {
        (a.contract, a.writer_selector, a.reader_selector).cmp(&(
            b.contract,
            b.writer_selector,
            b.reader_selector,
        ))
    });
    edges
}

/// Pre-indexed `O(V + E)` view of an `ep::Graph` for fast `O(|fn|)` entry/helper node lookup
/// (avoids `loom_evm::ep::graph::views::entry_nodes`'s repeated `O(V + R*E)` scans on large shards).
pub(crate) struct RegionIndex<'a> {
    graph: &'a Graph,
    nodes_by_region: FxHashMap<RegionId, Vec<&'a Node>>,
    region_adj: FxHashMap<RegionId, Vec<RegionId>>,
}

impl<'a> RegionIndex<'a> {
    pub(crate) fn build(graph: &'a Graph) -> Self {
        let mut nodes_by_region: FxHashMap<RegionId, Vec<&'a Node>> = FxHashMap::default();
        for node in graph.nodes.values() {
            nodes_by_region.entry(node.region).or_default().push(node);
        }
        let mut region_adj: FxHashMap<RegionId, Vec<RegionId>> = FxHashMap::default();
        for edge in &graph.edges {
            if matches!(edge.kind, EdgeKind::LoopBack { .. } | EdgeKind::Apply { .. }) {
                continue;
            }
            if let (Some(from_n), Some(to_n)) =
                (graph.nodes.get(&edge.from), graph.nodes.get(&edge.to))
            {
                if from_n.region != to_n.region {
                    let adj = region_adj.entry(from_n.region).or_default();
                    if !adj.contains(&to_n.region) {
                        adj.push(to_n.region);
                    }
                }
            }
        }
        Self {
            graph,
            nodes_by_region,
            region_adj,
        }
    }

    pub(crate) fn region_nodes(&self, root: RegionId) -> Vec<&'a Node> {
        let mut visited: FxHashSet<RegionId> = FxHashSet::default();
        let mut work = VecDeque::new();
        visited.insert(root);
        work.push_back(root);
        let mut out = Vec::new();
        while let Some(r) = work.pop_front() {
            if let Some(ns) = self.nodes_by_region.get(&r) {
                out.extend(ns.iter().copied());
            }
            if let Some(nexts) = self.region_adj.get(&r) {
                for &nr in nexts {
                    if visited.insert(nr) {
                        work.push_back(nr);
                    }
                }
            }
        }
        out
    }

    pub(crate) fn entry_nodes(&self, entry_key: &str) -> Vec<&'a Node> {
        let Some(&region) = self.graph.entries.get(entry_key) else {
            return Vec::new();
        };
        self.region_nodes(region)
    }

    pub(crate) fn helper_nodes(&self, callee: u32) -> Vec<&'a Node> {
        let Some(&region) = self.graph.helpers.get(&callee) else {
            return Vec::new();
        };
        self.region_nodes(region)
    }

    pub(crate) fn transitive_helper_nodes(&self, root_callee: u32, max_helpers: usize) -> Vec<&'a Node> {
        let mut nodes = Vec::new();
        let mut queue = VecDeque::from([root_callee]);
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        seen.insert(root_callee);
        while let Some(callee) = queue.pop_front() {
            let hnodes = self.helper_nodes(callee);
            for &hn in &hnodes {
                if let NodeOp::Apply { application } = hn.op {
                    if seen.len() < max_helpers {
                        if let Some(app) = self.graph.applications.get(&application) {
                            if seen.insert(app.callee) {
                                queue.push_back(app.callee);
                            }
                        }
                    }
                }
            }
            nodes.extend(hnodes);
        }
        nodes
    }

    pub(crate) fn entry_and_helper_nodes(&self, entry_key: &str) -> Vec<&'a Node> {
        let mut nodes = self.entry_nodes(entry_key);
        let mut helper_queue: Vec<u32> = Vec::new();
        let mut seen_helpers: FxHashSet<u32> = FxHashSet::default();
        for &n in &nodes {
            if let NodeOp::Apply { application } = n.op {
                if let Some(app) = self.graph.applications.get(&application) {
                    if seen_helpers.insert(app.callee) {
                        helper_queue.push(app.callee);
                    }
                }
            }
        }
        while let Some(callee) = helper_queue.pop() {
            let hnodes = self.helper_nodes(callee);
            for &hn in &hnodes {
                if let NodeOp::Apply { application } = hn.op {
                    if let Some(app) = self.graph.applications.get(&application) {
                        if seen_helpers.insert(app.callee) {
                            helper_queue.push(app.callee);
                        }
                    }
                }
            }
            nodes.extend(hnodes);
        }
        nodes
    }
}

fn augment_from_ep_graph(
    contract: u32,
    program: &EpProgram,
    per_func: &mut BTreeMap<(u32, Option<[u8; 4]>), FuncSlotAccess>,
) {
    let graph = program.graph();
    let ridx = RegionIndex::build(graph);
    for entry_key in graph.entries.keys() {
        let sel = parse_selector_key(entry_key);
        let access = per_func
            .entry((contract, sel))
            .or_insert_with(|| FuncSlotAccess {
                contract,
                selector: sel,
                func_display: format_selector(sel),
                ..Default::default()
            });

        // Gather all nodes in this entry plus transitively applied helpers via O(1) RegionIndex.
        let nodes = ridx.entry_and_helper_nodes(entry_key);

        let mut visited_terms: FxHashSet<u32> = FxHashSet::default();
        let mut visited_chains: FxHashSet<u32> = FxHashSet::default();

        for node in nodes {
            match &node.op {
                NodeOp::Effect {
                    kind: EffectKind::Sstore,
                    args,
                    ..
                } => {
                    if let Some(slot_term) = args.get("slot") {
                        if let Some(root) = classify_slot_term(graph, slot_term, 0) {
                            access.write_slots.insert(root);
                        }
                    }
                    if let Some(val_term) = args.get("new") {
                        collect_storage_slots_memo(
                            graph,
                            val_term,
                            &mut access.read_slots,
                            &mut visited_terms,
                            &mut visited_chains,
                            0,
                        );
                    }
                }
                NodeOp::Effect { args, .. } => {
                    for arg in args.values() {
                        collect_storage_slots_memo(
                            graph,
                            arg,
                            &mut access.read_slots,
                            &mut visited_terms,
                            &mut visited_chains,
                            0,
                        );
                    }
                }
                NodeOp::Read { slot, .. } => {
                    if let Some(root) = classify_slot_term(graph, slot, 0) {
                        access.read_slots.insert(root);
                    }
                }
                NodeOp::Decision { guard } | NodeOp::Assume { guard, .. } => {
                    if let Some(gnode) = graph.guards.get(guard) {
                        let mut gslots = BTreeSet::new();
                        let mut gv_t = FxHashSet::default();
                        let mut gv_c = FxHashSet::default();
                        collect_storage_slots_memo(
                            graph,
                            &gnode.cond,
                            &mut gslots,
                            &mut gv_t,
                            &mut gv_c,
                            0,
                        );
                        access.read_slots.extend(gslots.iter().copied());
                        access.guard_slots.extend(gslots);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Recursively collects every [`SlotRoot`] read inside a `Term` (DAG-memoized by `Term::Ref`).
pub(crate) fn collect_storage_slots_in_term(
    graph: &Graph,
    term: &Term,
    out: &mut BTreeSet<SlotRoot>,
    depth: u32,
) {
    let mut visited_terms = FxHashSet::default();
    let mut visited_chains = FxHashSet::default();
    collect_storage_slots_memo(graph, term, out, &mut visited_terms, &mut visited_chains, depth);
}

fn collect_storage_slots_memo(
    graph: &Graph,
    term: &Term,
    out: &mut BTreeSet<SlotRoot>,
    visited_terms: &mut FxHashSet<u32>,
    visited_chains: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 48 {
        return;
    }
    match term {
        Term::Ref { id } => {
            if !visited_terms.insert(*id) {
                return;
            }
            if let Some(inner) = graph.terms.get(id) {
                collect_storage_slots_memo(graph, inner, out, visited_terms, visited_chains, depth + 1);
            }
        }
        Term::Storage { slot, .. } => {
            if let Some(root) = classify_slot_term(graph, slot, 0) {
                out.insert(root);
            }
            collect_storage_slots_memo(graph, slot, out, visited_terms, visited_chains, depth + 1);
        }
        Term::StorageRead { chain, slot } => {
            if let Some(root) = classify_slot_term(graph, slot, 0) {
                out.insert(root);
            }
            collect_storage_slots_memo(graph, slot, out, visited_terms, visited_chains, depth + 1);
            collect_storage_slots_in_chain(graph, chain, out, visited_terms, visited_chains, depth + 1);
        }
        _ => {
            for child in loom_evm::term::views::children(term) {
                collect_storage_slots_memo(graph, child, out, visited_terms, visited_chains, depth + 1);
            }
        }
    }
}

fn collect_storage_slots_in_chain(
    graph: &Graph,
    chain: &StorageChain,
    out: &mut BTreeSet<SlotRoot>,
    visited_terms: &mut FxHashSet<u32>,
    visited_chains: &mut FxHashSet<u32>,
    depth: u32,
) {
    if depth > 32 {
        return;
    }
    match chain {
        StorageChain::Ref { id } => {
            if !visited_chains.insert(*id) {
                return;
            }
            if let Some(inner) = graph.storage_chains.get(id) {
                collect_storage_slots_in_chain(graph, inner, out, visited_terms, visited_chains, depth + 1);
            }
        }
        StorageChain::Write {
            parent,
            slot,
            value,
        } => {
            collect_storage_slots_in_chain(graph, parent, out, visited_terms, visited_chains, depth + 1);
            collect_storage_slots_memo(graph, slot, out, visited_terms, visited_chains, depth + 1);
            collect_storage_slots_memo(graph, value, out, visited_terms, visited_chains, depth + 1);
        }
        StorageChain::Merge {
            cond,
            taken,
            otherwise,
        } => {
            collect_storage_slots_memo(graph, cond, out, visited_terms, visited_chains, depth + 1);
            collect_storage_slots_in_chain(graph, taken, out, visited_terms, visited_chains, depth + 1);
            collect_storage_slots_in_chain(graph, otherwise, out, visited_terms, visited_chains, depth + 1);
        }
        StorageChain::Family { parent, count, .. } => {
            collect_storage_slots_in_chain(graph, parent, out, visited_terms, visited_chains, depth + 1);
            collect_storage_slots_memo(graph, count, out, visited_terms, visited_chains, depth + 1);
        }
        StorageChain::Zero
        | StorageChain::Version { .. }
        | StorageChain::Apply { .. }
        | StorageChain::Boundary => {}
    }
}

/// Classifies a symbolic slot `Term` into a canonical [`SlotRoot`].
pub(crate) fn classify_slot_term(graph: &Graph, term: &Term, depth: u32) -> Option<SlotRoot> {
    if depth > 32 {
        return None;
    }
    match term {
        Term::Ref { id } => graph
            .terms
            .get(id)
            .and_then(|t| classify_slot_term(graph, t, depth + 1)),
        Term::Const { value } => Some(SlotRoot::Scalar(value.0)),
        Term::Bytes { value } if value.len() == 32 => {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(value);
            Some(SlotRoot::Scalar(arr))
        }
        Term::Mapping { base, .. } => match classify_slot_term(graph, base, depth + 1)? {
            SlotRoot::Scalar(root) | SlotRoot::FixedArray(root) => Some(SlotRoot::Mapping {
                root,
                depth: 1,
                field_off: Some(0),
            }),
            SlotRoot::Mapping {
                root,
                depth: d,
                field_off: _,
            } => Some(SlotRoot::Mapping {
                root,
                depth: d.saturating_add(1),
                field_off: Some(0),
            }),
        },
        Term::Keccak { value } => classify_keccak_payload(graph, value, depth + 1),
        Term::Binary {
            op: BinaryOp::Add,
            left,
            right,
        } => {
            if let (Some(SlotRoot::Scalar(a)), Some(SlotRoot::Scalar(b))) = (
                classify_slot_term(graph, left, depth + 1),
                classify_slot_term(graph, right, depth + 1),
            ) {
                return Some(SlotRoot::Scalar(Word(a).wrapping_add(Word(b)).0));
            }
            // `mapping_slot + field_offset` or `base + dyn_idx`
            if let Some(m) = add_mapping_offset(graph, left, right, depth + 1)
                .or_else(|| add_mapping_offset(graph, right, left, depth + 1))
            {
                return Some(m);
            }
            if let Some(SlotRoot::Scalar(base)) = classify_slot_term(graph, left, depth + 1) {
                return Some(SlotRoot::FixedArray(base));
            }
            if let Some(SlotRoot::Scalar(base)) = classify_slot_term(graph, right, depth + 1) {
                return Some(SlotRoot::FixedArray(base));
            }
            None
        }
        _ => None,
    }
}

fn add_mapping_offset(
    graph: &Graph,
    mapped_side: &Term,
    off_side: &Term,
    depth: u32,
) -> Option<SlotRoot> {
    let SlotRoot::Mapping {
        root,
        depth: d,
        field_off,
    } = classify_slot_term(graph, mapped_side, depth)?
    else {
        return None;
    };
    let const_off = eval_const_slot(graph, off_side, depth).and_then(Word::as_u64);
    let new_off = match (field_off, const_off) {
        (Some(a), Some(b)) => a.checked_add(b),
        _ => None,
    };
    Some(SlotRoot::Mapping {
        root,
        depth: d,
        field_off: new_off,
    })
}

fn classify_keccak_payload(graph: &Graph, payload: &Term, depth: u32) -> Option<SlotRoot> {
    if depth > 32 {
        return None;
    }
    match payload {
        Term::Ref { id } => graph
            .terms
            .get(id)
            .and_then(|t| classify_keccak_payload(graph, t, depth + 1)),
        Term::Concat { parts } if parts.len() >= 2 => {
            // Solidity mapping: keccak256(key || slot) -> last part is base slot.
            // Vyper mapping: keccak256(slot || key) -> first part is base slot.
            let last = parts.last()?;
            if let Some(base) = classify_slot_term(graph, last, depth + 1) {
                return Some(nest_mapping(base));
            }
            let first = parts.first()?;
            if let Some(base) = classify_slot_term(graph, first, depth + 1) {
                return Some(nest_mapping(base));
            }
            None
        }
        // Dynamic array data slot: keccak256(slot)
        other => classify_slot_term(graph, other, depth + 1).map(nest_mapping),
    }
}

fn nest_mapping(base: SlotRoot) -> SlotRoot {
    match base {
        SlotRoot::Scalar(root) | SlotRoot::FixedArray(root) => SlotRoot::Mapping {
            root,
            depth: 1,
            field_off: Some(0),
        },
        SlotRoot::Mapping { root, depth, .. } => SlotRoot::Mapping {
            root,
            depth: depth.saturating_add(1),
            field_off: Some(0),
        },
    }
}

fn eval_const_slot(graph: &Graph, term: &Term, depth: u32) -> Option<Word> {
    if depth > 16 {
        return None;
    }
    match term {
        Term::Ref { id } => graph
            .terms
            .get(id)
            .and_then(|t| eval_const_slot(graph, t, depth + 1)),
        Term::Const { value } => Some(*value),
        _ => None,
    }
}

fn parse_word_32(text: &str) -> Option<[u8; 32]> {
    let trimmed = text.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if hex.is_empty() || hex.len() > 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let padded = format!("{hex:0>64}");
        let mut out = [0u8; 32];
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&padded[2 * i..2 * i + 2], 16).ok()?;
        }
        return Some(out);
    }
    let val: u64 = trimmed.parse().ok()?;
    Some(Word::from_u64(val).0)
}
