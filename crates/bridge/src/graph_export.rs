//! Heterogeneous `.lep` Graph Serializer (`ExportedGraph`, schema `loom-graph@1`).
//!
//! Exports a closed [`AnalysisBundle`] into the permutation-canonical JSON contract defined in
//! `docs/neural-cegis.md` §7.1 for direct consumption by the GPU `.lep` Graphormer
//! (`python/loom_synth/model.py`) and `loom-fuzz export-graph`:
//!
//! - **6 Typed Node Kinds** (`ExportNodeKind`): `Contract`, `Entry`, `Branch`, `SlotRoot`,
//!   `Guard`, `CallSite` — each carrying a fixed-dimension normalized `features: Vec<f32>` vector
//!   and canonical join keys (`contract`, `selector`, `pc`, `guard_id`, `call_site`) matching
//!   `UnsatCore.guards[*].guard_id`.
//! - **7 Typed Edge Kinds** (`ExportEdgeKind`): `Contains`, `RawRead`, `RawWrite`, `GuardOf`,
//!   `CallbackSplitPre`, `CallbackSplitPost`, `InterContractCall`.
//! - **Per-Entry ABI & Compact `.lep` Algebraic IR** (`compact_lep_ir`): derived directly from
//!   [`crate::abi_decompile`] (0% `SigDb` dependence for structure/types) and [`crate::operator`]
//!   (`BranchOperator` guards, writes, and `(pre, post)` external call sites).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::callgraph::{build_intercontract_callgraph, CallEdgeKind};
use crate::icfg::format_selector;
use crate::loader::AnalysisBundle;
use crate::operator::{extract_contract_operators, BranchOperator, EntryOperators};
use crate::raw_dep::{RawDepGraph, SlotRoot};
use crate::seed_facts::{recover_contract_abis, AbiType, FunctionAbi};

/// Canonical schema tag for [`ExportedGraph`] (`docs/neural-cegis.md` §7.1).
pub const GRAPH_EXPORT_SCHEMA: &str = "loom-graph@1";

/// Fixed dimension of [`GraphNodeExport::features`].
pub const NODE_FEATURE_DIM: usize = 16;

/// One parameter in [`ExportedEntry::params`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExportedParam {
    pub name: String,
    pub ty: String,
}

/// One external callable entry exported inside [`ExportedContract::entries`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExportedEntry {
    pub selector: String,
    pub signature: Option<String>,
    pub payable: bool,
    pub params: Vec<ExportedParam>,
    pub compact_lep_ir: String,
    pub branch_count: usize,
}

/// One contract exported inside [`ExportedGraph::contracts`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExportedContract {
    pub id: u32,
    pub address: String,
    pub codehash: String,
    pub role: String,
    pub entries: Vec<ExportedEntry>,
}

/// Heterogeneous node kind (`docs/neural-cegis.md` §7.1).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum ExportNodeKind {
    Contract,
    Entry,
    Branch,
    SlotRoot,
    Guard,
    CallSite,
}

impl ExportNodeKind {
    fn one_hot_index(self) -> usize {
        match self {
            Self::Contract => 0,
            Self::Entry => 1,
            Self::Branch => 2,
            Self::SlotRoot => 3,
            Self::Guard => 4,
            Self::CallSite => 5,
        }
    }
}

/// One node in [`ExportedGraph::nodes`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphNodeExport {
    pub id: u32,
    pub kind: ExportNodeKind,
    pub contract: u32,
    pub selector: Option<String>,
    pub pc: Option<u32>,
    pub guard_id: Option<String>,
    pub call_site: Option<u32>,
    pub features: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_key: Option<String>,
}

/// Heterogeneous directed edge kind (`docs/neural-cegis.md` §7.1).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum ExportEdgeKind {
    Contains,
    RawRead,
    RawWrite,
    GuardOf,
    CallbackSplitPre,
    CallbackSplitPost,
    InterContractCall,
}

/// One directed edge in [`ExportedGraph::edges`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct GraphEdgeExport {
    pub src: u32,
    pub dst: u32,
    pub kind: ExportEdgeKind,
}

/// Full heterogeneous `.lep` graph export matching `docs/neural-cegis.md` §7.1 (`loom-graph@1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedGraph {
    pub schema: String,
    pub fork_block: Option<u64>,
    pub contracts: Vec<ExportedContract>,
    pub nodes: Vec<GraphNodeExport>,
    pub edges: Vec<GraphEdgeExport>,
}

/// Options controlling [`export_bundle_graph`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GraphExportOptions {
    /// Optional Ethereum fork block number recorded in `ExportedGraph.fork_block`.
    pub fork_block: Option<u64>,
    /// Maximum characters emitted per entry's `compact_lep_ir` (default: 1024).
    pub max_ir_chars_per_entry: usize,
}

impl Default for GraphExportOptions {
    fn default() -> Self {
        Self {
            fork_block: None,
            max_ir_chars_per_entry: 1024,
        }
    }
}

/// Formats the canonical `guard_id` string shared between `ExportedGraph` (§7.1) and
/// `UnsatCore` (§7.3): `"c{contract}_{sel_no_0x}_pc{pc:x}_{guard_id}"`.
pub fn format_canonical_guard_id(
    contract: u32,
    selector: Option<[u8; 4]>,
    pc: u32,
    guard_id: u32,
) -> String {
    let sel_part = match selector {
        Some(b) => format!("{:02x}{:02x}{:02x}{:02x}", b[0], b[1], b[2], b[3]),
        None => "fallback".to_string(),
    };
    format!("c{contract}_{sel_part}_pc{pc:x}_{guard_id}")
}

/// Formats an [`AbiType`] into its canonical Solidity ABI type string (e.g. `"uint256[]"`,
/// `"(bytes,bytes[],uint256)"`, `"address"`).
pub fn format_abi_type(ty: &AbiType) -> String {
    match ty {
        AbiType::Uint(bits) => format!("uint{bits}"),
        AbiType::Int(bits) => format!("int{bits}"),
        AbiType::Address => "address".to_string(),
        AbiType::Bool => "bool".to_string(),
        AbiType::Bytes32 => "bytes32".to_string(),
        AbiType::FixedBytes(n) => format!("bytes{n}"),
        AbiType::Bytes => "bytes".to_string(),
        AbiType::String => "string".to_string(),
        AbiType::Array { elem, len: None } => format!("{}[]", format_abi_type(elem)),
        AbiType::Array {
            elem,
            len: Some(k),
        } => format!("{}[{k}]", format_abi_type(elem)),
        AbiType::Tuple(fields) => {
            let inner: Vec<String> = fields.iter().map(format_abi_type).collect();
            format!("({})", inner.join(","))
        }
        AbiType::UnknownWord => "bytes32".to_string(),
    }
}

/// Exports an entire [`AnalysisBundle`] into a permutation-canonical [`ExportedGraph`]
/// (`loom-graph@1`).
pub fn export_bundle_graph(bundle: &AnalysisBundle, opts: GraphExportOptions) -> ExportedGraph {
    let raw_deps = RawDepGraph::extract_fast(bundle);
    let call_edges = build_intercontract_callgraph(bundle);

    let mut per_contract_abis: Vec<BTreeMap<Option<[u8; 4]>, FunctionAbi>> =
        Vec::with_capacity(bundle.contracts.len());
    let mut per_contract_ops: Vec<BTreeMap<Option<[u8; 4]>, EntryOperators>> =
        Vec::with_capacity(bundle.contracts.len());

    for unit in &bundle.contracts {
        per_contract_abis.push(recover_contract_abis(&unit.program));
        per_contract_ops.push(extract_contract_operators(unit.index, &unit.program));
    }

    let mut nodes: Vec<GraphNodeExport> = Vec::new();
    let mut edge_set: BTreeSet<GraphEdgeExport> = BTreeSet::new();

    // Lookup tables for wiring typed edges deterministically.
    let mut contract_node_ids: BTreeMap<u32, u32> = BTreeMap::new();
    let mut entry_node_ids: BTreeMap<(u32, Option<[u8; 4]>), u32> = BTreeMap::new();
    let mut slot_node_ids: BTreeMap<(u32, SlotRoot), u32> = BTreeMap::new();
    let mut guard_node_ids: BTreeMap<String, u32> = BTreeMap::new();
    // `(contract, selector, pc)` -> CallSite node IDs for InterContractCall wiring.
    type CallsitePcMap = BTreeMap<(u32, Option<[u8; 4]>, u32), Vec<u32>>;
    let mut callsite_by_pc: CallsitePcMap = BTreeMap::new();

    let push_node = |nodes: &mut Vec<GraphNodeExport>, node: GraphNodeExport| -> u32 {
        let id = nodes.len() as u32;
        let mut n = node;
        n.id = id;
        nodes.push(n);
        id
    };

    let get_or_create_slot_node = |nodes: &mut Vec<GraphNodeExport>,
                                   slot_node_ids: &mut BTreeMap<(u32, SlotRoot), u32>,
                                   contract: u32,
                                   slot: SlotRoot|
     -> u32 {
        if let Some(&id) = slot_node_ids.get(&(contract, slot)) {
            return id;
        }
        let is_mapping = matches!(slot, SlotRoot::Mapping { .. });
        let depth = match slot {
            SlotRoot::Scalar(_) => 0.0,
            SlotRoot::FixedArray(_) => 0.25,
            SlotRoot::Mapping { depth, .. } => (depth as f32 / 4.0).min(1.0),
        };
        let mut feats = base_features(ExportNodeKind::SlotRoot);
        feats[14] = if is_mapping { 1.0 } else { 0.0 };
        feats[15] = depth;
        let id = nodes.len() as u32;
        nodes.push(GraphNodeExport {
            id,
            kind: ExportNodeKind::SlotRoot,
            contract,
            selector: None,
            pc: None,
            guard_id: None,
            call_site: None,
            features: feats,
            slot_key: Some(slot.family_key()),
        });
        slot_node_ids.insert((contract, slot), id);
        id
    };

    // Pass 1: Emit Contract, Entry, Branch, Guard, CallSite, and SlotRoot nodes + intra-contract edges.
    let mut exported_contracts = Vec::with_capacity(bundle.contracts.len());
    for unit in &bundle.contracts {
        let abis = &per_contract_abis[unit.index as usize];
        let ops_map = &per_contract_ops[unit.index as usize];

        let mut c_feats = base_features(ExportNodeKind::Contract);
        c_feats[8] = norm_count(abis.len(), 64.0);
        let c_node_id = push_node(
            &mut nodes,
            GraphNodeExport {
                id: 0,
                kind: ExportNodeKind::Contract,
                contract: unit.index,
                selector: None,
                pc: None,
                guard_id: None,
                call_site: None,
                features: c_feats,
                slot_key: None,
            },
        );
        contract_node_ids.insert(unit.index, c_node_id);

        // Deterministic union of selectors in BTreeSet order.
        let mut all_selectors: BTreeSet<Option<[u8; 4]>> = BTreeSet::new();
        all_selectors.extend(abis.keys().copied());
        all_selectors.extend(ops_map.keys().copied());

        let mut exported_entries = Vec::with_capacity(all_selectors.len());
        for sel in all_selectors {
            let sel_str = format_selector(sel);
            let abi = abis.get(&sel);
            let entry_ops = ops_map.get(&sel);
            let branches: &[BranchOperator] = entry_ops
                .map(|e| e.branches.as_slice())
                .unwrap_or(&[]);

            let params: Vec<ExportedParam> = abi
                .map(|a| {
                    a.params
                        .iter()
                        .enumerate()
                        .map(|(i, p)| ExportedParam {
                            name: format!("p{i}"),
                            ty: format_abi_type(&p.ty),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let payable = abi.is_some_and(|a| a.payable);
            let has_dyn = abi.is_some_and(|a| a.has_dynamic_calldata);
            let signature = abi.and_then(|a| a.signature.clone());
            let compact_lep_ir = render_compact_entry_ir(
                &sel_str,
                &params,
                payable,
                branches,
                opts.max_ir_chars_per_entry,
            );

            exported_entries.push(ExportedEntry {
                selector: sel_str.clone(),
                signature,
                payable,
                params: params.clone(),
                compact_lep_ir,
                branch_count: branches.len(),
            });

            // Emit Entry node.
            let mut e_feats = base_features(ExportNodeKind::Entry);
            e_feats[6] = if payable { 1.0 } else { 0.0 };
            e_feats[7] = if has_dyn { 1.0 } else { 0.0 };
            e_feats[8] = norm_count(params.len(), 16.0);
            e_feats[9] = norm_count(branches.len(), 16.0);
            let e_node_id = push_node(
                &mut nodes,
                GraphNodeExport {
                    id: 0,
                    kind: ExportNodeKind::Entry,
                    contract: unit.index,
                    selector: Some(sel_str.clone()),
                    pc: None,
                    guard_id: None,
                    call_site: None,
                    features: e_feats,
                    slot_key: None,
                },
            );
            entry_node_ids.insert((unit.index, sel), e_node_id);
            edge_set.insert(GraphEdgeExport {
                src: c_node_id,
                dst: e_node_id,
                kind: ExportEdgeKind::Contains,
            });

            // Wire entry-level RAW reads & writes from RawDepGraph.
            if let Some(access) = raw_deps.per_func.get(&(unit.index, sel)) {
                for &slot in access.read_slots.iter().chain(access.guard_slots.iter()) {
                    let s_id = get_or_create_slot_node(&mut nodes, &mut slot_node_ids, unit.index, slot);
                    edge_set.insert(GraphEdgeExport {
                        src: e_node_id,
                        dst: s_id,
                        kind: ExportEdgeKind::RawRead,
                    });
                }
                for &slot in &access.write_slots {
                    let s_id = get_or_create_slot_node(&mut nodes, &mut slot_node_ids, unit.index, slot);
                    edge_set.insert(GraphEdgeExport {
                        src: e_node_id,
                        dst: s_id,
                        kind: ExportEdgeKind::RawWrite,
                    });
                }
            }

            // Emit Branch, Guard, and CallSite nodes for every branch operator.
            for br in branches {
                let mut b_feats = base_features(ExportNodeKind::Branch);
                b_feats[6] = if br.halts_normal { 1.0 } else { 0.0 };
                b_feats[9] = norm_count(br.path_guards.len(), 32.0);
                b_feats[10] = norm_count(br.storage_writes.len(), 16.0);
                b_feats[11] = norm_count(br.external_calls.len(), 8.0);
                let b_node_id = push_node(
                    &mut nodes,
                    GraphNodeExport {
                        id: 0,
                        kind: ExportNodeKind::Branch,
                        contract: unit.index,
                        selector: Some(sel_str.clone()),
                        pc: Some(br.halt_pc),
                        guard_id: None,
                        call_site: None,
                        features: b_feats,
                        slot_key: None,
                    },
                );
                edge_set.insert(GraphEdgeExport {
                    src: e_node_id,
                    dst: b_node_id,
                    kind: ExportEdgeKind::Contains,
                });

                // Branch storage writes & reads -> SlotRoot nodes.
                for w in &br.storage_writes {
                    if let Some(slot) = w.slot_root {
                        let s_id =
                            get_or_create_slot_node(&mut nodes, &mut slot_node_ids, unit.index, slot);
                        edge_set.insert(GraphEdgeExport {
                            src: b_node_id,
                            dst: s_id,
                            kind: ExportEdgeKind::RawWrite,
                        });
                    }
                }
                for r in &br.storage_read_sites {
                    if let Some(slot) = r.slot_root {
                        let s_id =
                            get_or_create_slot_node(&mut nodes, &mut slot_node_ids, unit.index, slot);
                        edge_set.insert(GraphEdgeExport {
                            src: b_node_id,
                            dst: s_id,
                            kind: ExportEdgeKind::RawRead,
                        });
                    }
                }

                // Path guards -> Guard nodes + GuardOf edges.
                for g in &br.path_guards {
                    let gid_str = format_canonical_guard_id(unit.index, sel, g.pc, g.guard_id);
                    let g_node_id = if let Some(&existing) = guard_node_ids.get(&gid_str) {
                        existing
                    } else {
                        let mut g_feats = base_features(ExportNodeKind::Guard);
                        g_feats[6] = if g.polarity { 1.0 } else { 0.0 };
                        let id = push_node(
                            &mut nodes,
                            GraphNodeExport {
                                id: 0,
                                kind: ExportNodeKind::Guard,
                                contract: unit.index,
                                selector: Some(sel_str.clone()),
                                pc: Some(g.pc),
                                guard_id: Some(gid_str.clone()),
                                call_site: None,
                                features: g_feats,
                                slot_key: None,
                            },
                        );
                        guard_node_ids.insert(gid_str, id);
                        id
                    };
                    edge_set.insert(GraphEdgeExport {
                        src: g_node_id,
                        dst: b_node_id,
                        kind: ExportEdgeKind::GuardOf,
                    });
                }

                // External call sites -> CallSite nodes + CallbackSplitPre / CallbackSplitPost edges!
                for cs in &br.external_calls {
                    let mut cs_feats = base_features(ExportNodeKind::CallSite);
                    cs_feats[9] = norm_count(cs.pre_guards.len(), 32.0);
                    cs_feats[10] = norm_count(cs.pre_writes.len(), 16.0);
                    cs_feats[11] = norm_count(cs.post_writes.len(), 16.0);
                    cs_feats[12] = if cs.kind == CallEdgeKind::Delegatecall {
                        1.0
                    } else {
                        0.0
                    };
                    cs_feats[13] = if cs.kind == CallEdgeKind::Staticcall {
                        1.0
                    } else {
                        0.0
                    };
                    let cs_node_id = push_node(
                        &mut nodes,
                        GraphNodeExport {
                            id: 0,
                            kind: ExportNodeKind::CallSite,
                            contract: unit.index,
                            selector: Some(sel_str.clone()),
                            pc: Some(cs.pc),
                            guard_id: None,
                            call_site: Some(cs.call_idx),
                            features: cs_feats,
                            slot_key: None,
                        },
                    );
                    callsite_by_pc
                        .entry((unit.index, sel, cs.pc))
                        .or_default()
                        .push(cs_node_id);

                    edge_set.insert(GraphEdgeExport {
                        src: b_node_id,
                        dst: cs_node_id,
                        kind: ExportEdgeKind::Contains,
                    });

                    // Pre-call writes -> CallbackSplitPre; Post-call writes -> CallbackSplitPost.
                    for w in &cs.pre_writes {
                        if let Some(slot) = w.slot_root {
                            let s_id = get_or_create_slot_node(
                                &mut nodes,
                                &mut slot_node_ids,
                                unit.index,
                                slot,
                            );
                            edge_set.insert(GraphEdgeExport {
                                src: cs_node_id,
                                dst: s_id,
                                kind: ExportEdgeKind::CallbackSplitPre,
                            });
                        }
                    }
                    for w in &cs.post_writes {
                        if let Some(slot) = w.slot_root {
                            let s_id = get_or_create_slot_node(
                                &mut nodes,
                                &mut slot_node_ids,
                                unit.index,
                                slot,
                            );
                            edge_set.insert(GraphEdgeExport {
                                src: cs_node_id,
                                dst: s_id,
                                kind: ExportEdgeKind::CallbackSplitPost,
                            });
                        }
                    }
                    for g in &cs.pre_guards {
                        let gid_str = format_canonical_guard_id(unit.index, sel, g.pc, g.guard_id);
                        if let Some(&g_node_id) = guard_node_ids.get(&gid_str) {
                            edge_set.insert(GraphEdgeExport {
                                src: g_node_id,
                                dst: cs_node_id,
                                kind: ExportEdgeKind::GuardOf,
                            });
                        }
                    }
                }
            }
        }

        let role = if unit.role.is_empty() {
            if unit.index == 0 {
                "victim".to_string()
            } else {
                "auxiliary".to_string()
            }
        } else {
            unit.role.clone()
        };

        exported_contracts.push(ExportedContract {
            id: unit.index,
            address: format_address(unit.address),
            codehash: format!("0x{}", unit.codehash_hex()),
            role,
            entries: exported_entries,
        });
    }

    // Pass 2: Wire InterContractCall edges from `build_intercontract_callgraph`.
    for ce in &call_edges {
        // Resolve destination node: exact callee Entry if statically known, else Contract node.
        let dst_node = ce
            .to_selector
            .and_then(|sel| entry_node_ids.get(&(ce.to_contract, Some(sel))).copied())
            .or_else(|| {
                if ce.preserves_selector {
                    entry_node_ids
                        .get(&(ce.to_contract, ce.from_selector))
                        .copied()
                } else {
                    None
                }
            })
            .or_else(|| contract_node_ids.get(&ce.to_contract).copied());

        let Some(dst) = dst_node else {
            continue;
        };

        if let Some(cs_ids) = callsite_by_pc.get(&(ce.from_contract, ce.from_selector, ce.pc)) {
            for &src in cs_ids {
                edge_set.insert(GraphEdgeExport {
                    src,
                    dst,
                    kind: ExportEdgeKind::InterContractCall,
                });
            }
        } else if let Some(&src) = entry_node_ids
            .get(&(ce.from_contract, ce.from_selector))
            .or_else(|| contract_node_ids.get(&ce.from_contract))
        {
            edge_set.insert(GraphEdgeExport {
                src,
                dst,
                kind: ExportEdgeKind::InterContractCall,
            });
        }
    }

    ExportedGraph {
        schema: GRAPH_EXPORT_SCHEMA.to_string(),
        fork_block: opts.fork_block,
        contracts: exported_contracts,
        nodes,
        edges: edge_set.into_iter().collect(),
    }
}

fn base_features(kind: ExportNodeKind) -> Vec<f32> {
    let mut f = vec![0.0f32; NODE_FEATURE_DIM];
    f[kind.one_hot_index()] = 1.0;
    f
}

fn norm_count(count: usize, scale: f32) -> f32 {
    (count as f32 / scale).min(1.0)
}

fn format_address(addr: [u8; 20]) -> String {
    let mut s = String::with_capacity(42);
    s.push_str("0x");
    for b in addr {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Builds a compact, canonical algebraic `.lep` IR summary for one entry (bounded by `max_chars`).
fn render_compact_entry_ir(
    selector: &str,
    params: &[ExportedParam],
    payable: bool,
    branches: &[BranchOperator],
    max_chars: usize,
) -> String {
    let param_str: String = params
        .iter()
        .map(|p| format!("{}:{}", p.name, p.ty))
        .collect::<Vec<_>>()
        .join(",");
    let pay_tag = if payable { " payable" } else { "" };
    let mut out = format!("fn {selector}({param_str}){pay_tag} {{ ");

    for (idx, br) in branches.iter().take(4).enumerate() {
        if idx > 0 {
            out.push_str(" | ");
        }
        let exit_tag = if br.halts_normal { "ok" } else { "rev" };
        out.push_str(&format!("b{}({exit_tag}):", br.branch_id));
        let mut stmts: Vec<String> = Vec::new();
        for g in br.path_guards.iter().take(4) {
            stmts.push(format!("guard {}", truncate_inline(&g.rendered, 80)));
        }
        for w in br.storage_writes.iter().take(4) {
            let op = if w.transient { "tstore" } else { "sstore" };
            stmts.push(format!(
                "{op}[{}]={}",
                truncate_inline(&w.rendered_slot, 48),
                truncate_inline(&w.rendered_value, 48)
            ));
        }
        for c in br.external_calls.iter().take(4) {
            stmts.push(format!(
                "{:?}@{}({}, pre_w={}, post_w={})",
                c.kind,
                c.call_idx,
                truncate_inline(&c.rendered_target, 48),
                c.pre_writes.len(),
                c.post_writes.len()
            ));
        }
        if stmts.is_empty() {
            out.push_str(" noop");
        } else {
            out.push(' ');
            out.push_str(&stmts.join("; "));
        }
        if out.len() >= max_chars {
            break;
        }
    }

    if out.len() + 2 > max_chars {
        let mut cut = max_chars.saturating_sub(5);
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push_str("... }");
    } else {
        out.push_str(" }");
    }
    out
}

fn truncate_inline(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        return s.to_string();
    }
    let mut cut = max_len.saturating_sub(3);
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}...", &s[..cut])
}
