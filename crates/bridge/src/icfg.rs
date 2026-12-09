//! Context-sensitive ICFG view over `loom_evm::cfg::Program`.
//!
//! Eliminates the raw-bytecode all-JUMPDEST collapse by exporting exact
//! internal function boundaries, stack-disambiguated intraprocedural edges,
//! internal call-site continuation tables, and natural loops.

use std::collections::{BTreeMap, BTreeSet};

use loom_evm::cfg::{EdgeKind as RawCfgEdgeKind, Program as CfgProgram};
use loom_evm::ep::graph::views::entry_nodes;
use loom_evm::ep::Program as EpProgram;
use serde::{Deserialize, Serialize};

mod continuation_map_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(
        map: &BTreeMap<(u32, u32), Vec<(u32, u32)>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let entries: Vec<((u32, u32), &Vec<(u32, u32)>)> =
            map.iter().map(|(&k, v)| (k, v)).collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<(u32, u32), Vec<(u32, u32)>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<((u32, u32), Vec<(u32, u32)>)>::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// A context-sensitive vertex `(func_entry, pc)` in the exact ICFG.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct IcfgVertex {
    pub func_entry: u32,
    pub pc: u32,
}

/// Simplified intraprocedural CFG edge kind.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CfgEdgeKind {
    Fallthrough,
    BranchTaken,
    BranchFallthrough,
    Jump,
    /// Summary edge skipping the callee body directly to its return continuation PC.
    CallSummary { callee: u32 },
}

/// An internal call site linking `caller_entry` at `call_pc` to `callee_entry`,
/// returning to `continuation_pc` in the caller.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct InternalCallEdge {
    pub caller_entry: u32,
    pub call_pc: u32,
    pub callee_entry: u32,
    pub continuation_pc: u32,
    pub is_pointer: bool,
}

/// Natural loop summary inside one internal function.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LoopSummary {
    pub header: u32,
    pub body: BTreeSet<u32>,
    pub back_edge_sources: Vec<u32>,
}

/// Per-function exact CFG facts recovered from `loom_evm::cfg::Function`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FunctionIcfg {
    /// Entry PC of this function (`0` for the contract dispatcher/root).
    pub entry: u32,
    /// Every reachable instruction PC inside this function.
    pub pcs: BTreeSet<u32>,
    /// Deduplicated intraprocedural `(from_pc, to_pc, kind)` edges.
    pub edges: Vec<(u32, u32, CfgEdgeKind)>,
    /// Outgoing internal calls from this function.
    pub calls: Vec<InternalCallEdge>,
    /// Return/exit jump PCs of this function.
    pub exit_pcs: BTreeSet<u32>,
    /// Dominating natural-loop headers.
    pub loop_headers: BTreeSet<u32>,
    /// Natural loops inside this function.
    pub natural_loops: Vec<LoopSummary>,
}

/// Context-sensitive ICFG + call-site continuation tables for one contract.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExactIcfg {
    /// Byte length of the contract runtime bytecode.
    pub code_len: usize,
    /// Valid `JUMPDEST` PCs.
    pub jumpdests: BTreeSet<u32>,
    /// Exact per-function CFGs keyed by `func_entry` PC.
    pub functions: BTreeMap<u32, FunctionIcfg>,
    /// All internal call edges (direct + resolved pointer candidates).
    pub call_edges: Vec<InternalCallEdge>,
/// Call-site continuation table: `(caller_entry, call_pc) -> [(callee_entry, continuation_pc)]`.
    #[serde(with = "continuation_map_serde")]
    pub continuation_map: BTreeMap<(u32, u32), Vec<(u32, u32)>>,
    /// Reverse index: `pc -> [func_entry]` containing that PC.
    pub pc_to_functions: BTreeMap<u32, Vec<u32>>,
    /// Exact PCs where `JUMPI` appears (branch sites).
    pub branch_pcs: BTreeSet<u32>,
}

impl ExactIcfg {
    /// Projects `loom_evm::cfg::Program` into an indexed context-sensitive ICFG.
    pub fn from_cfg(cfg: &CfgProgram, code_len: usize) -> Self {
        let mut branch_pcs = BTreeSet::new();
        for inst in &cfg.instructions {
            if inst.opcode == 0x57 {
                // JUMPI
                branch_pcs.insert(inst.pc);
            }
        }

        let mut call_edges = Vec::with_capacity(cfg.call_graph.len());
        let mut calls_by_caller: BTreeMap<u32, Vec<InternalCallEdge>> = BTreeMap::new();
        let mut continuation_map: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();

        for edge in &cfg.call_graph {
            let item = InternalCallEdge {
                caller_entry: edge.caller,
                call_pc: edge.pc,
                callee_entry: edge.callee,
                continuation_pc: edge.continuation,
                is_pointer: edge.pointer,
            };
            call_edges.push(item);
            calls_by_caller.entry(edge.caller).or_default().push(item);
            let list = continuation_map
                .entry((edge.caller, edge.pc))
                .or_default();
            let pair = (edge.callee, edge.continuation);
            if !list.contains(&pair) {
                list.push(pair);
            }
        }

        let mut functions = BTreeMap::new();
        let mut pc_to_functions: BTreeMap<u32, Vec<u32>> = BTreeMap::new();

        for func in &cfg.functions {
            let mut pcs = BTreeSet::new();
            for node in &func.nodes {
                pcs.insert(node.pc);
            }
            for &pc in &pcs {
                let owners = pc_to_functions.entry(pc).or_default();
                if !owners.contains(&func.entry) {
                    owners.push(func.entry);
                }
            }

            let mut edge_set: BTreeSet<(u32, u32, CfgEdgeKind)> = BTreeSet::new();
            for e in &func.edges {
                let kind = match e.kind {
                    RawCfgEdgeKind::Fallthrough => CfgEdgeKind::Fallthrough,
                    RawCfgEdgeKind::BranchTaken => CfgEdgeKind::BranchTaken,
                    RawCfgEdgeKind::BranchFallthrough => CfgEdgeKind::BranchFallthrough,
                    RawCfgEdgeKind::Jump => CfgEdgeKind::Jump,
                    RawCfgEdgeKind::Call(callee) => CfgEdgeKind::CallSummary { callee },
                };
                edge_set.insert((e.from.pc, e.to.pc, kind));
            }

            let exit_pcs: BTreeSet<u32> = func.exits.iter().map(|ex| ex.pc).collect();
            let natural_loops = func
                .shape
                .loops
                .iter()
                .map(|lp| {
                    let mut back_edge_sources: Vec<u32> =
                        lp.back_edges.iter().map(|e| e.from.pc).collect();
                    back_edge_sources.sort_unstable();
                    back_edge_sources.dedup();
                    LoopSummary {
                        header: lp.header,
                        body: lp.body.clone(),
                        back_edge_sources,
                    }
                })
                .collect();

            let mut fn_calls = calls_by_caller.remove(&func.entry).unwrap_or_default();
            fn_calls.sort();
            fn_calls.dedup();

            functions.insert(
                func.entry,
                FunctionIcfg {
                    entry: func.entry,
                    pcs,
                    edges: edge_set.into_iter().collect(),
                    calls: fn_calls,
                    exit_pcs,
                    loop_headers: func.shape.headers.clone(),
                    natural_loops,
                },
            );
        }

        call_edges.sort();
        call_edges.dedup();

        Self {
            code_len,
            jumpdests: cfg.jumpdests.clone(),
            functions,
            call_edges,
            continuation_map,
            pc_to_functions,
            branch_pcs,
        }
    }

    /// Maps each external selector in `ep` to the set of bytecode PCs observed
    /// in its EP entry region (useful for identifying selector-specific entry blocks).
    pub fn selector_pcs(&self, ep: &EpProgram) -> BTreeMap<Option<[u8; 4]>, BTreeSet<u32>> {
        let graph = ep.graph();
        let mut out = BTreeMap::new();
        for name in graph.entries.keys() {
            let sel = parse_selector_key(name);
            let mut pcs = BTreeSet::new();
            for node in entry_nodes(graph, name) {
                pcs.insert(node.site.pc);
            }
            out.insert(sel, pcs);
        }
        out
    }

    /// Returns all internal function entries that contain `pc`.
    pub fn functions_containing_pc(&self, pc: u32) -> &[u32] {
        self.pc_to_functions
            .get(&pc)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Parses an EP entry key (`"0xdeadbeef"` -> `Some([0xde, 0xad, 0xbe, 0xef])`,
/// `"fallback"` / `"receive"` / other -> `None`).
pub fn parse_selector_key(key: &str) -> Option<[u8; 4]> {
    let raw = key
        .trim()
        .strip_prefix("0x")
        .or_else(|| key.trim().strip_prefix("0X"))?;
    if raw.len() != 8 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 4];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&raw[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// Formats an optional 4-byte selector as `"0xdeadbeef"` or `"fallback"`.
pub fn format_selector(selector: Option<[u8; 4]>) -> String {
    match selector {
        Some(bytes) => format!(
            "0x{:02x}{:02x}{:02x}{:02x}",
            bytes[0], bytes[1], bytes[2], bytes[3]
        ),
        None => "fallback".to_string(),
    }
}
