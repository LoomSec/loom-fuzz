//! Context-sensitive Interprocedural CFG (ICFG) harmonic target distance &
//! frontier `BranchHint` builder.
//!
//! Consumes `loom_evm::cfg::Program` directly — avoiding the broken flat-bytecode
//! all-JUMPDEST collapse of the legacy fuzzer — and produces a dense O(1)
//! `FastGuidance` table for `FastInspector`.

use alloy_primitives::Address;
use loom_evm::cfg::{EdgeKind, Program as CfgProgram};
use revm::bytecode::opcode;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::inspect::{
    FastGuidance, FLAG_CALLSITE, FLAG_CMP, FLAG_FRONTIER_JUMPI, FLAG_JUMPDEST, FLAG_KECCAK,
    FLAG_SLOAD, FLAG_SSTORE, FLAG_TARGET, HINT_NONE, HINT_WANT_FALLTHROUGH, HINT_WANT_TAKEN,
};

const WEIGHT_INTRA: f32 = 1.0;
const WEIGHT_CALL: f32 = 10.0;
const HARMONIC_EPS: f32 = 1.0;

#[derive(Clone, Copy, Debug)]
struct ReverseEdge {
    from: usize,
    weight: f32,
}

#[derive(Clone, Copy, Debug)]
struct HeapItem {
    dist: f32,
    node: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on `dist`.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Builds a context-sensitive `FastGuidance` from `loom_evm::cfg::Program` + raw bytecode.
///
/// Vertices are `(func_entry, pc)` pairs so shared PCs or helpers are disambiguated
/// by function context, with CFL call-return edges connecting `(callee, exit_pc)`
/// strictly to `(caller, continuation_pc)` (never across unrelated callers).
pub fn build_fast_guidance_from_cfg(
    cfg: &CfgProgram,
    code: &[u8],
    victim_code_addr: Address,
    victim_storage_addr: Address,
    hit_selector: u32,
    target_pcs: &[u32],
) -> FastGuidance {
    let code_len = code.len();
    let mut pc_flags = vec![0u8; code_len];
    let mut pc_dist = vec![f32::INFINITY; code_len];
    let mut pc_post_dist = vec![f32::INFINITY; code_len];
    let mut frontier_hints = vec![HINT_NONE; code_len];
    let mut post_frontier_hints = vec![HINT_NONE; code_len];
    let mut pc_to_block = vec![u16::MAX; code_len];
    let mut callsite_continuations = FxHashMap::default();

    // 1. Index ICFG vertices `(func_entry, pc)` and collect call sites.
    let mut node_to_idx: FxHashMap<(u32, u32), usize> = FxHashMap::default();
    let mut idx_to_node: Vec<(u32, u32)> = Vec::new();
    let intern = |node_to_idx: &mut FxHashMap<(u32, u32), usize>,
                  idx_to_node: &mut Vec<(u32, u32)>,
                  func: u32,
                  pc: u32|
     -> usize {
        if let Some(&id) = node_to_idx.get(&(func, pc)) {
            return id;
        }
        let id = idx_to_node.len();
        idx_to_node.push((func, pc));
        node_to_idx.insert((func, pc), id);
        id
    };

    // Per-function JUMPI outgoing edges: `(func, jumpi_pc) -> (Option<taken_idx>, Option<fall_idx>)`.
    let mut jumpi_edges: FxHashMap<(u32, u32), (Option<usize>, Option<usize>)> =
        FxHashMap::default();

    // Index callee exit PCs so CFL return edges connect callee exits -> caller continuation.
    let mut func_exits: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
    for f in &cfg.functions {
        for nk in &f.nodes {
            intern(&mut node_to_idx, &mut idx_to_node, f.entry, nk.pc);
        }
        for ex in &f.exits {
            let id = intern(&mut node_to_idx, &mut idx_to_node, f.entry, ex.pc);
            func_exits.entry(f.entry).or_default().push(id);
        }
        for cs in &f.calls {
            callsite_continuations.insert(cs.pc, cs.continuation);
            if (cs.pc as usize) < code_len {
                pc_flags[cs.pc as usize] |= FLAG_CALLSITE;
            }
        }
    }

    let mut rev_adj: Vec<Vec<ReverseEdge>> = vec![Vec::new(); idx_to_node.len()];
    let ensure_rev = |rev: &mut Vec<Vec<ReverseEdge>>, len: usize| {
        if rev.len() < len {
            rev.resize_with(len, Vec::new);
        }
    };

    for f in &cfg.functions {
        for edge in &f.edges {
            let u = intern(&mut node_to_idx, &mut idx_to_node, f.entry, edge.from.pc);
            let v = intern(&mut node_to_idx, &mut idx_to_node, f.entry, edge.to.pc);
            ensure_rev(&mut rev_adj, idx_to_node.len());
            match edge.kind {
                EdgeKind::BranchTaken => {
                    rev_adj[v].push(ReverseEdge {
                        from: u,
                        weight: WEIGHT_INTRA,
                    });
                    jumpi_edges.entry((f.entry, edge.from.pc)).or_default().0 = Some(v);
                }
                EdgeKind::BranchFallthrough => {
                    rev_adj[v].push(ReverseEdge {
                        from: u,
                        weight: WEIGHT_INTRA,
                    });
                    jumpi_edges.entry((f.entry, edge.from.pc)).or_default().1 = Some(v);
                }
                EdgeKind::Fallthrough | EdgeKind::Jump => {
                    rev_adj[v].push(ReverseEdge {
                        from: u,
                        weight: WEIGHT_INTRA,
                    });
                }
                EdgeKind::Call(callee) => {
                    // Caller call-site -> callee entry (weight = WEIGHT_CALL).
                    let callee_entry = intern(&mut node_to_idx, &mut idx_to_node, callee, callee);
                    ensure_rev(&mut rev_adj, idx_to_node.len());
                    rev_adj[callee_entry].push(ReverseEdge {
                        from: u,
                        weight: WEIGHT_CALL,
                    });
                    // Caller continuation is reachable after callee returns (weight = WEIGHT_INTRA).
                    // CFL-matched: only the exact continuation `v` receives return flow from `callee`.
                    rev_adj[v].push(ReverseEdge {
                        from: u,
                        weight: WEIGHT_INTRA + WEIGHT_CALL,
                    });
                    if let Some(exits) = func_exits.get(&callee) {
                        for &ex_id in exits {
                            rev_adj[v].push(ReverseEdge {
                                from: ex_id,
                                weight: WEIGHT_INTRA,
                            });
                        }
                    }
                }
            }
        }
    }

    // Also incorporate `cfg.call_graph` edges for pointer/indirect calls recovered by `loom-evm`.
    for cg in &cfg.call_graph {
        let u = intern(&mut node_to_idx, &mut idx_to_node, cg.caller, cg.pc);
        let callee_entry = intern(&mut node_to_idx, &mut idx_to_node, cg.callee, cg.callee);
        let cont = intern(&mut node_to_idx, &mut idx_to_node, cg.caller, cg.continuation);
        ensure_rev(&mut rev_adj, idx_to_node.len());
        rev_adj[callee_entry].push(ReverseEdge {
            from: u,
            weight: WEIGHT_CALL,
        });
        rev_adj[cont].push(ReverseEdge {
            from: u,
            weight: WEIGHT_INTRA + WEIGHT_CALL,
        });
        callsite_continuations.entry(cg.pc).or_insert(cg.continuation);
        if (cg.pc as usize) < code_len {
            pc_flags[cg.pc as usize] |= FLAG_CALLSITE;
        }
    }

    let n = idx_to_node.len();
    let target_set: FxHashSet<u32> = target_pcs.iter().copied().collect();

    // Map every bytecode PC to its enclosing basic-block start PC (and terminating JUMPI PC).
    // Basic blocks start at PC 0, every JUMPDEST, AND the instruction immediately following
    // any block terminator (JUMPI fallthroughs in Solidity 0.8+ have NO JUMPDEST!).
    let mut pc_to_block_start = vec![0u32; code_len];
    let mut block_start_to_jumpi: FxHashMap<u32, usize> = FxHashMap::default();
    let mut normal_exit_block_starts: FxHashSet<u32> = FxHashSet::default();
    let mut block_starts: Vec<bool> = vec![false; code_len];
    {
        let mut cur_start = 0u32;
        let mut next_starts_block = true;
        let mut bi = 0usize;
        while bi < code_len {
            let op = code[bi];
            if next_starts_block || op == opcode::JUMPDEST {
                cur_start = bi as u32;
                block_starts[bi] = true;
                next_starts_block = false;
            }
            pc_to_block_start[bi] = cur_start;
            if op == opcode::JUMPI {
                block_start_to_jumpi.insert(cur_start, bi);
                next_starts_block = true;
            } else if matches!(op, opcode::STOP | opcode::RETURN) {
                normal_exit_block_starts.insert(cur_start);
                next_starts_block = true;
            } else if matches!(
                op,
                opcode::JUMP | opcode::REVERT | opcode::INVALID | opcode::SELFDESTRUCT
            ) {
                next_starts_block = true;
            }
            if (opcode::PUSH1..=opcode::PUSH32).contains(&op) {
                let push_len = usize::from(op - opcode::PUSH1 + 1);
                for k in 1..=push_len {
                    if bi + k < code_len {
                        pc_to_block_start[bi + k] = cur_start;
                    }
                }
                bi += 1 + push_len;
            } else {
                bi += 1;
            }
        }
    }

    // 2. Per-target reverse Dijkstra + AFLGo harmonic mean aggregation.
    // Match target vertices by exact PC OR enclosing basic-block start PC.
    let mut harmonic_inv_sum = vec![0.0f32; n];
    let mut harmonic_cnt = vec![0u32; n];

    for &tpc in &target_set {
        let t_block_start = pc_to_block_start
            .get(tpc as usize)
            .copied()
            .unwrap_or(tpc);
        let mut dist = vec![f32::INFINITY; n];
        let mut heap = BinaryHeap::new();
        for (idx, &(_func, pc)) in idx_to_node.iter().enumerate() {
            if pc == tpc || pc == t_block_start {
                dist[idx] = 0.0;
                heap.push(HeapItem { dist: 0.0, node: idx });
            }
        }
        while let Some(HeapItem { dist: d, node: v }) = heap.pop() {
            if d > dist[v] {
                continue;
            }
            for e in &rev_adj[v] {
                let nd = d + e.weight;
                if nd < dist[e.from] {
                    dist[e.from] = nd;
                    heap.push(HeapItem {
                        dist: nd,
                        node: e.from,
                    });
                }
            }
        }
        for i in 0..n {
            if dist[i].is_finite() {
                harmonic_inv_sum[i] += 1.0 / (dist[i] + HARMONIC_EPS);
                harmonic_cnt[i] += 1;
            }
        }
    }

    let mut node_dist = vec![f32::INFINITY; n];
    for i in 0..n {
        if harmonic_cnt[i] > 0 {
            let h = (harmonic_cnt[i] as f32) / harmonic_inv_sum[i] - HARMONIC_EPS;
            node_dist[i] = h.max(0.0);
        }
    }

    // 2b. Suffix non-reverting exit distance `d_post(v) = d_ICFG(v, NormalExit)`
    //     where `NormalExit = {STOP, RETURN}` (strictly excluding `REVERT`/`INVALID`!).
    let mut post_node_dist = vec![f32::INFINITY; n];
    {
        let mut heap = BinaryHeap::new();
        for (idx, &(_func, pc)) in idx_to_node.iter().enumerate() {
            let b_start = pc_to_block_start
                .get(pc as usize)
                .copied()
                .unwrap_or(pc);
            let is_normal_exit = normal_exit_block_starts.contains(&pc)
                || normal_exit_block_starts.contains(&b_start)
                || matches!(
                    code.get(pc as usize).copied(),
                    Some(opcode::STOP | opcode::RETURN)
                );
            if is_normal_exit {
                post_node_dist[idx] = 0.0;
                heap.push(HeapItem {
                    dist: 0.0,
                    node: idx,
                });
            }
        }
        while let Some(HeapItem { dist: d, node: v }) = heap.pop() {
            if d > post_node_dist[v] {
                continue;
            }
            for e in &rev_adj[v] {
                let nd = d + e.weight;
                if nd < post_node_dist[e.from] {
                    post_node_dist[e.from] = nd;
                    heap.push(HeapItem {
                        dist: nd,
                        node: e.from,
                    });
                }
            }
        }
    }

    // Project vertex distances onto dense `pc_dist` / `pc_post_dist` (taking minimum across contexts)
    // and populate context overrides when one PC appears in multiple functions with different distances.
    let mut ctx_dist: FxHashMap<(u16, u32), f32> = FxHashMap::default();
    let mut pc_func_dists: FxHashMap<u32, Vec<(u32, f32)>> = FxHashMap::default();
    for (idx, &(func, pc)) in idx_to_node.iter().enumerate() {
        let d = node_dist[idx];
        if d.is_finite() && (pc as usize) < code_len {
            if d < pc_dist[pc as usize] {
                pc_dist[pc as usize] = d;
            }
            pc_func_dists.entry(pc).or_default().push((func, d));
        }
        let pd = post_node_dist[idx];
        if pd.is_finite() && (pc as usize) < code_len && pd < pc_post_dist[pc as usize] {
            pc_post_dist[pc as usize] = pd;
        }
    }
    // Store context overrides keyed by FNV hash of caller continuation for disambiguated PCs.
    for cg in &cfg.call_graph {
        let mut h: u32 = 0x811c_9dc5 ^ cg.continuation;
        h = h.wrapping_mul(0x0100_0193);
        let ctx_hash = (h ^ (h >> 16)) as u16;
        if let Some(entries) = pc_func_dists.get(&cg.callee) {
            for &(func, d) in entries {
                if func == cg.callee {
                    ctx_dist.insert((ctx_hash, cg.callee), d);
                }
            }
        }
    }

    // 3. Populate frontier `BranchHint`s for every JUMPI where taken vs fallthrough distances differ.
    // Note: `edge.from.pc` in `loom_evm::cfg` is the block-start PC; map it to the block's JUMPI PC!
    for (&(_func, from_pc), &(taken_opt, fall_opt)) in &jumpi_edges {
        let jpc = if (from_pc as usize) < code_len && code[from_pc as usize] == opcode::JUMPI {
            from_pc as usize
        } else if let Some(&found) = block_start_to_jumpi.get(&from_pc) {
            found
        } else {
            continue;
        };
        if jpc >= code_len {
            continue;
        }
        let d_taken = taken_opt.map_or(f32::INFINITY, |i| node_dist[i]);
        let d_fall = fall_opt.map_or(f32::INFINITY, |i| node_dist[i]);
        if (d_taken - d_fall).abs() > 1e-4 || (d_taken.is_finite() != d_fall.is_finite()) {
            let hint = if d_taken < d_fall {
                HINT_WANT_TAKEN
            } else {
                HINT_WANT_FALLTHROUGH
            };
            frontier_hints[jpc] = hint;
            pc_flags[jpc] |= FLAG_FRONTIER_JUMPI;
        }
        let pd_taken = taken_opt.map_or(f32::INFINITY, |i| post_node_dist[i]);
        let pd_fall = fall_opt.map_or(f32::INFINITY, |i| post_node_dist[i]);
        if (pd_taken - pd_fall).abs() > 1e-4 || (pd_taken.is_finite() != pd_fall.is_finite()) {
            let hint = if pd_taken < pd_fall {
                HINT_WANT_TAKEN
            } else {
                HINT_WANT_FALLTHROUGH
            };
            post_frontier_hints[jpc] = hint;
            pc_flags[jpc] |= FLAG_FRONTIER_JUMPI;
        }
    }

    // 4. Linear opcode scan (skipping PUSH immediates!) to fill `pc_flags`, `pc_to_block`, `block_to_pc`.
    let block_to_pc = scan_bytecode_flags(code, &target_set, &mut pc_flags, &mut pc_to_block);
    let num_blocks = block_to_pc.len().max(1);

    // Propagate block distance across all instructions inside each basic block if not set.
    let mut cur_dist = f32::INFINITY;
    let mut cur_post_dist = f32::INFINITY;
    let mut i = 0usize;
    while i < code_len {
        let op = code[i];
        if block_starts[i] || pc_dist[i].is_finite() {
            cur_dist = pc_dist[i];
        } else if cur_dist.is_finite() {
            pc_dist[i] = cur_dist;
        }
        if block_starts[i] || pc_post_dist[i].is_finite() {
            cur_post_dist = pc_post_dist[i];
        } else if cur_post_dist.is_finite() {
            pc_post_dist[i] = cur_post_dist;
        }
        if (opcode::PUSH1..=opcode::PUSH32).contains(&op) {
            i += 1 + usize::from(op - opcode::PUSH1 + 1);
        } else {
            i += 1;
        }
    }

    FastGuidance {
        victim_code_addr,
        victim_storage_addr,
        hit_selector,
        pc_flags,
        pc_dist,
        pc_post_dist,
        ctx_dist,
        frontier_hints,
        post_frontier_hints,
        pc_to_block,
        block_to_pc,
        num_blocks,
        callsite_continuations,
    }
}

/// Convenience builder directly from raw runtime bytecode using `loom_evm::exact` + `cfg::recover_exact`
/// (falls back to clean intra-block distance if bytecode is synthetic/truncated).
pub fn build_fast_guidance_from_bytecode(
    code: &[u8],
    victim_code_addr: Address,
    victim_storage_addr: Address,
    hit_selector: u32,
    target_pcs: &[u32],
) -> FastGuidance {
    loom_evm::exact::reset_chain_arena();
    if let loom_evm::exact::BuildResult::Complete { artifact, .. } =
        loom_evm::exact::ExactBuilder::build(loom_evm::exact::BuildInput::new(code.to_vec()))
    {
        let cfg = loom_evm::cfg::recover_exact(&artifact);
        if !cfg.functions.is_empty() {
            return build_fast_guidance_from_cfg(
                &cfg,
                code,
                victim_code_addr,
                victim_storage_addr,
                hit_selector,
                target_pcs,
            );
        }
    }
    build_fallback_guidance(
        code,
        victim_code_addr,
        victim_storage_addr,
        hit_selector,
        target_pcs,
    )
}

/// Clean fallback guidance for tiny hand-assembled test bytecodes without full Solidity dispatchers.
fn build_fallback_guidance(
    code: &[u8],
    victim_code_addr: Address,
    victim_storage_addr: Address,
    hit_selector: u32,
    target_pcs: &[u32],
) -> FastGuidance {
    let code_len = code.len();
    let mut pc_flags = vec![0u8; code_len];
    let mut pc_dist = vec![f32::INFINITY; code_len];
    let mut pc_post_dist = vec![f32::INFINITY; code_len];
    let mut frontier_hints = vec![HINT_NONE; code_len];
    let mut post_frontier_hints = vec![HINT_NONE; code_len];
    let mut pc_to_block = vec![u16::MAX; code_len];
    let target_set: FxHashSet<u32> = target_pcs.iter().copied().collect();

    // Parse basic blocks and direct PUSH->JUMP/JUMPI edges in O(N) (never O(N^2)!).
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, last_instr)
    let mut block_at_pc = vec![usize::MAX; code_len];
    let mut prev_push: Vec<Option<usize>> = vec![None; code_len];
    let mut i = 0usize;
    let mut start: Option<usize> = None;
    let mut last_instr = 0usize;
    let mut last_push_val: Option<usize> = None;

    while i < code_len {
        let op = code[i];
        if op == opcode::JUMPDEST {
            if let Some(s) = start.take() {
                blocks.push((s, i - 1, last_instr));
            }
            start = Some(i);
            last_push_val = None;
        } else if start.is_none() {
            start = Some(i);
        }
        prev_push[i] = last_push_val;
        last_instr = i;
        if (opcode::PUSH1..=opcode::PUSH32).contains(&op) {
            let n = usize::from(op - opcode::PUSH1 + 1);
            let end = (i + 1 + n).min(code_len);
            let val = if n <= 4 && end == i + 1 + n {
                let mut v = 0usize;
                for &b in &code[i + 1..end] {
                    v = (v << 8) | (b as usize);
                }
                Some(v)
            } else {
                None
            };
            last_push_val = val;
            i = end;
        } else {
            last_push_val = None;
            let is_term = matches!(
                op,
                opcode::JUMP
                    | opcode::JUMPI
                    | opcode::STOP
                    | opcode::RETURN
                    | opcode::REVERT
                    | opcode::INVALID
                    | opcode::SELFDESTRUCT
            );
            if is_term {
                if let Some(s) = start.take() {
                    blocks.push((s, i, i));
                }
            }
            i += 1;
        }
    }
    if let Some(s) = start {
        blocks.push((s, code_len - 1, last_instr));
    }
    for (bi, &(s, e, _)) in blocks.iter().enumerate() {
        block_at_pc[s..=e].fill(bi);
    }

    let mut rev: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    let mut jumpi_info: Vec<(usize, Option<usize>, Option<usize>)> = Vec::new();
    for (bi, &(_, _, last)) in blocks.iter().enumerate() {
        let op = code[last];
        match op {
            opcode::JUMP => {
                if let Some(dest) = prev_push[last] {
                    if dest < code_len && code[dest] == opcode::JUMPDEST {
                        let dst_b = block_at_pc[dest];
                        if dst_b != usize::MAX {
                            rev[dst_b].push(bi);
                        }
                    }
                }
            }
            opcode::JUMPI => {
                let taken = prev_push[last]
                    .filter(|&d| d < code_len && code[d] == opcode::JUMPDEST)
                    .map(|d| block_at_pc[d])
                    .filter(|&b| b != usize::MAX);
                let fall = (bi + 1 < blocks.len()).then_some(bi + 1);
                if let Some(tb) = taken {
                    rev[tb].push(bi);
                }
                if let Some(fb) = fall {
                    rev[fb].push(bi);
                }
                jumpi_info.push((last, taken, fall));
            }
            opcode::STOP
            | opcode::RETURN
            | opcode::REVERT
            | opcode::INVALID
            | opcode::SELFDESTRUCT => {}
            _ => {
                if bi + 1 < blocks.len() {
                    rev[bi + 1].push(bi);
                }
            }
        }
    }

    // Reverse BFS from target blocks.
    let mut bdist = vec![f32::INFINITY; blocks.len()];
    let mut q = std::collections::VecDeque::new();
    for &tpc in &target_set {
        if (tpc as usize) < code_len {
            let b = block_at_pc[tpc as usize];
            if b != usize::MAX && !bdist[b].is_finite() {
                bdist[b] = 0.0;
                q.push_back(b);
            }
        }
    }
    while let Some(b) = q.pop_front() {
        let nd = bdist[b] + 1.0;
        for &prev in &rev[b] {
            if nd < bdist[prev] {
                bdist[prev] = nd;
                q.push_back(prev);
            }
        }
    }

    // Reverse BFS from normal-exit blocks `{STOP, RETURN}` (strictly excluding `REVERT`/`INVALID`).
    let mut post_bdist = vec![f32::INFINITY; blocks.len()];
    let mut pq = std::collections::VecDeque::new();
    for (bi, &(_, _, last)) in blocks.iter().enumerate() {
        if matches!(code[last], opcode::STOP | opcode::RETURN) {
            post_bdist[bi] = 0.0;
            pq.push_back(bi);
        }
    }
    while let Some(b) = pq.pop_front() {
        let nd = post_bdist[b] + 1.0;
        for &prev in &rev[b] {
            if nd < post_bdist[prev] {
                post_bdist[prev] = nd;
                pq.push_back(prev);
            }
        }
    }

    for (bi, &(s, e, _)) in blocks.iter().enumerate() {
        pc_dist[s..=e].fill(bdist[bi]);
        pc_post_dist[s..=e].fill(post_bdist[bi]);
    }
    for (jpc, taken, fall) in jumpi_info {
        let dt = taken.map_or(f32::INFINITY, |b| bdist[b]);
        let df = fall.map_or(f32::INFINITY, |b| bdist[b]);
        if (dt - df).abs() > 1e-4 || (dt.is_finite() != df.is_finite()) {
            frontier_hints[jpc] = if dt < df {
                HINT_WANT_TAKEN
            } else {
                HINT_WANT_FALLTHROUGH
            };
            pc_flags[jpc] |= FLAG_FRONTIER_JUMPI;
        }
        let pdt = taken.map_or(f32::INFINITY, |b| post_bdist[b]);
        let pdf = fall.map_or(f32::INFINITY, |b| post_bdist[b]);
        if (pdt - pdf).abs() > 1e-4 || (pdt.is_finite() != pdf.is_finite()) {
            post_frontier_hints[jpc] = if pdt < pdf {
                HINT_WANT_TAKEN
            } else {
                HINT_WANT_FALLTHROUGH
            };
            pc_flags[jpc] |= FLAG_FRONTIER_JUMPI;
        }
    }

    let block_to_pc = scan_bytecode_flags(code, &target_set, &mut pc_flags, &mut pc_to_block);
    let num_blocks = block_to_pc.len().max(1);

    FastGuidance {
        victim_code_addr,
        victim_storage_addr,
        hit_selector,
        pc_flags,
        pc_dist,
        pc_post_dist,
        ctx_dist: FxHashMap::default(),
        frontier_hints,
        post_frontier_hints,
        pc_to_block,
        block_to_pc,
        num_blocks,
        callsite_continuations: FxHashMap::default(),
    }
}

fn scan_bytecode_flags(
    code: &[u8],
    target_set: &FxHashSet<u32>,
    pc_flags: &mut [u8],
    pc_to_block: &mut [u16],
) -> Vec<u32> {
    let mut block_to_pc = Vec::new();
    let mut next_starts_block = true;
    let mut i = 0usize;
    while i < code.len() {
        let op = code[i];
        if next_starts_block || op == opcode::JUMPDEST {
            pc_flags[i] |= FLAG_JUMPDEST;
            let block_idx = block_to_pc.len().min(u16::MAX as usize - 1) as u16;
            pc_to_block[i] = block_idx;
            if block_to_pc.len() < u16::MAX as usize {
                block_to_pc.push(i as u32);
            }
            next_starts_block = false;
        }
        if target_set.contains(&(i as u32)) {
            pc_flags[i] |= FLAG_TARGET;
        }
        match op {
            opcode::LT
            | opcode::GT
            | opcode::SLT
            | opcode::SGT
            | opcode::EQ
            | opcode::ISZERO
            | opcode::TIMESTAMP
            | opcode::NUMBER => {
                pc_flags[i] |= FLAG_CMP;
            }
            opcode::SLOAD => pc_flags[i] |= FLAG_SLOAD,
            opcode::SSTORE => pc_flags[i] |= FLAG_SSTORE,
            opcode::KECCAK256 => pc_flags[i] |= FLAG_KECCAK,
            opcode::JUMPI
            | opcode::JUMP
            | opcode::STOP
            | opcode::RETURN
            | opcode::REVERT
            | opcode::INVALID
            | opcode::SELFDESTRUCT => {
                next_starts_block = true;
            }
            _ => {}
        }
        if (opcode::PUSH1..=opcode::PUSH32).contains(&op) {
            i += 1 + usize::from(op - opcode::PUSH1 + 1);
        } else {
            i += 1;
        }
    }
    block_to_pc
}
