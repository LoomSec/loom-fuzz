"""Protocol-agnostic, zero-template `.lep -> λ_EVM` Multi-Contract Data Factory.

Three complementary protocol-agnostic engines (zero hardcoded per-protocol templates):
  1. **`.lep`-Graph Algebraic Perturbations**: Operates directly on ANY `loom-graph@1`
     `ExportedGraph` (e.g. harvested real mainnet multi-contract topologies):
       - `perturb_guard_drop`: algebraically removes/relaxes a `GUARD` node + `GUARD_OF` edge
       - `perturb_callback_commutator_flip`: flips pre/post state update ordering around a
         `CALL_SITE` (`CALLBACK_SPLIT_PRE` / `CALLBACK_SPLIT_POST`), creating non-commutative
         `splice(...)` semantics on arbitrary `.lep` graphs
       - `perturb_w0_reserve_imbalance`: perturbs initial $W_0$ `SLOT_ROOT` state features
         to synthesize economic-goal tasks across arbitrary multi-contract topologies
  2. **Hindsight Experience Relabeling (HER)**: Converts arbitrary multi-contract traces
     (and their prior failed UNSAT attempts) into verified `(ExportedGraph, GoalSpec,
     UnsatCore) -> λ_EVM` direct + CEGIS-repair SFT records.
  3. **Grammar-Driven Random Multi-Contract State-Machine Synthesizer (Csmith/AlphaGeometry
     style)**: Procedurally generates random `2..6`-contract interacting EVM state machines
     with real `CALL`/`STATICCALL`/`DELEGATECALL` links, typed storage DAGs, temporal
     `warp`/`roll` guards, return-value handles (`let r = ret(...)`), and callback `splice`
     sites — compiling every contract in the bundle via `solc --bin-runtime`.
  4. **Structural Solidity Bug-Injection Mutator**: Protocol-agnostic source-level mutator
     (`drop_guard`, `flip_cei`, `drop_modifier`, `relax_comparison`) for mutating open-source
     Solidity contracts without per-protocol templates.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .grammar import SkeletonProgram, parse_skeleton, validate_against_graph
from .schema import (
    AbiParamSchema,
    EdgeKind,
    ExportedContract,
    ExportedEdge,
    ExportedEntry,
    ExportedGraph,
    ExportedNode,
    GoalSpec,
    NodeKind,
    UnsatCore,
    UnsatGuard,
)

# =========================================================================
# Compact zero-dependency Keccak-256 (Ethereum / EVM selector computation)
# =========================================================================

_RC = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_ROT = (
    (0, 36, 3, 41, 18), (1, 44, 10, 45, 2), (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56), (27, 20, 39, 8, 14),
)
_M64 = (1 << 64) - 1


def _rol64(v: int, s: int) -> int:
    return ((v << s) | (v >> (64 - s))) & _M64


def keccak256(data: bytes) -> bytes:
    rate = 136
    padded = bytearray(data)
    padded.append(0x01)
    while len(padded) % rate != 0:
        padded.append(0x00)
    padded[-1] |= 0x80
    st = [0] * 25
    for off in range(0, len(padded), rate):
        block = padded[off : off + rate]
        for i in range(rate // 8):
            st[i] ^= int.from_bytes(block[8 * i : 8 * (i + 1)], "little")
        for rc in _RC:
            c = [st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20] for x in range(5)]
            d = [c[(x - 1) % 5] ^ _rol64(c[(x + 1) % 5], 1) for x in range(5)]
            for x in range(5):
                for y in range(5):
                    st[x + 5 * y] ^= d[x]
            b = [0] * 25
            for x in range(5):
                for y in range(5):
                    b[y + 5 * ((2 * x + 3 * y) % 5)] = _rol64(st[x + 5 * y], _ROT[x][y])
            for x in range(5):
                for y in range(5):
                    st[x + 5 * y] = b[x + 5 * y] ^ ((~b[((x + 1) % 5) + 5 * y]) & b[((x + 2) % 5) + 5 * y])
            st[0] ^= rc
    out = bytearray()
    for i in range(4):
        out.extend(st[i].to_bytes(8, "little"))
    return bytes(out)


def selector_hex(signature: str) -> str:
    return "0x" + keccak256(signature.encode("utf-8"))[:4].hex()


# =========================================================================
# 1. Protocol-Agnostic `.lep`-Graph Algebraic Perturbations
# =========================================================================


@dataclass(frozen=True)
class PerturbationResult:
    """Result of applying a protocol-agnostic algebraic perturbation to an `ExportedGraph`."""

    perturbation: str  # "guard_drop" | "callback_commutator_flip" | "w0_reserve_imbalance"
    graph: ExportedGraph
    goal: GoalSpec
    metadata: dict[str, Any]


def perturb_guard_drop(graph: ExportedGraph, seed: int = 0) -> PerturbationResult | None:
    """Drops one `GUARD` node + `GUARD_OF` edge from ANY `ExportedGraph` (protocol-agnostic)."""
    guards = [n for n in graph.nodes if n.kind == NodeKind.GUARD]
    if not guards:
        return None
    rng = random.Random(seed)
    target = rng.choice(guards)

    new_graph = copy.deepcopy(graph)
    new_graph.nodes = [n for n in new_graph.nodes if n.id != target.id]
    new_graph.edges = [e for e in new_graph.edges if e.src != target.id and e.dst != target.id]

    # Relax the corresponding guard clause in compact_lep_ir if present.
    for c in new_graph.contracts:
        if c.id == target.contract:
            for ent in c.entries:
                if target.selector is None or ent.selector == target.selector:
                    if ent.compact_lep_ir and "guard " in ent.compact_lep_ir:
                        ent.compact_lep_ir = re.sub(r"guard\s+[^;]+;\s*", "", ent.compact_lep_ir, count=1)

    goal = GoalSpec(
        kind="loom_hit",
        contract=target.contract,
        selector=target.selector,
        target_pcs=[target.pc] if target.pc is not None else None,
        family="guard_drop",
    )
    return PerturbationResult(
        perturbation="guard_drop",
        graph=new_graph,
        goal=goal,
        metadata={
            "dropped_guard_node_id": target.id,
            "dropped_guard_id": target.guard_id,
            "contract": target.contract,
            "selector": target.selector,
            "pc": target.pc,
        },
    )


def perturb_callback_commutator_flip(graph: ExportedGraph, seed: int = 0) -> PerturbationResult | None:
    """Flips state-update / callback ordering around a `CALL_SITE` on ANY `ExportedGraph`.

    Converts a pre-call `RAW_WRITE` (CEI-safe) into a post-call `CALLBACK_SPLIT_POST`
    edge (or synthesizes a `CALLBACK_SPLIT_PRE` -> `CALL_SITE` -> `CALLBACK_SPLIT_POST`
    motif around an existing call site), creating non-commutative `splice(...)` targets
    without any protocol-specific assumptions.
    """
    call_sites = [n for n in graph.nodes if n.kind == NodeKind.CALL_SITE]
    if not call_sites:
        return None
    rng = random.Random(seed)
    cs = rng.choice(call_sites)

    new_graph = copy.deepcopy(graph)
    node_by_id = {n.id: n for n in new_graph.nodes}

    # Find entry owning this call site (same contract & selector, or incoming edge).
    owner_entry = next(
        (
            n
            for n in new_graph.nodes
            if n.kind == NodeKind.ENTRY and n.contract == cs.contract and n.selector == cs.selector
        ),
        None,
    )
    slot_nodes = [n for n in new_graph.nodes if n.kind == NodeKind.SLOT_ROOT and n.contract == cs.contract]
    if not slot_nodes:
        slot_nodes = [n for n in new_graph.nodes if n.kind == NodeKind.SLOT_ROOT]
    if not slot_nodes:
        return None
    target_slot = rng.choice(slot_nodes)

    # Flip any existing pre-call RAW_WRITE(owner_entry -> target_slot) into post-call CALLBACK_SPLIT_POST.
    flipped_edges: list[ExportedEdge] = []
    has_pre = False
    has_post = False
    for e in new_graph.edges:
        if owner_entry is not None and e.src == owner_entry.id and e.dst == target_slot.id and e.kind == EdgeKind.RAW_WRITE:
            flipped_edges.append(ExportedEdge(src=cs.id, dst=target_slot.id, kind=EdgeKind.CALLBACK_SPLIT_POST))
            has_post = True
        elif e.src == cs.id and e.dst == target_slot.id and e.kind == EdgeKind.CALLBACK_SPLIT_PRE:
            flipped_edges.append(ExportedEdge(src=cs.id, dst=target_slot.id, kind=EdgeKind.CALLBACK_SPLIT_POST))
            has_post = True
        else:
            if owner_entry is not None and e.src == owner_entry.id and e.dst == cs.id and e.kind == EdgeKind.CALLBACK_SPLIT_PRE:
                has_pre = True
            if e.src == cs.id and e.dst == target_slot.id and e.kind == EdgeKind.CALLBACK_SPLIT_POST:
                has_post = True
            flipped_edges.append(e)

    if owner_entry is not None and not has_pre:
        flipped_edges.append(ExportedEdge(src=owner_entry.id, dst=cs.id, kind=EdgeKind.CALLBACK_SPLIT_PRE))
    if not has_post:
        flipped_edges.append(ExportedEdge(src=cs.id, dst=target_slot.id, kind=EdgeKind.CALLBACK_SPLIT_POST))
    new_graph.edges = flipped_edges

    # Annotate compact_lep_ir to reflect post-call state update ordering.
    for c in new_graph.contracts:
        if c.id == cs.contract:
            for ent in c.entries:
                if cs.selector is None or ent.selector == cs.selector:
                    if ent.compact_lep_ir:
                        ent.compact_lep_ir = ent.compact_lep_ir + " /* commutator_flip: post_call_sstore */"

    goal = GoalSpec(kind="econ", min_profit_wei="1000000000000000")
    return PerturbationResult(
        perturbation="callback_commutator_flip",
        graph=new_graph,
        goal=goal,
        metadata={
            "call_site_node_id": cs.id,
            "call_site_idx": cs.call_site or 0,
            "slot_node_id": target_slot.id,
            "contract": cs.contract,
            "selector": cs.selector,
            "owner_entry_id": owner_entry.id if owner_entry else None,
            "total_nodes": len(node_by_id),
        },
    )


def perturb_w0_reserve_imbalance(
    graph: ExportedGraph,
    seed: int = 0,
    min_profit_wei: str = "1000000000000000",
) -> PerturbationResult | None:
    """Perturbs initial $W_0$ numeric slot weights on `SLOT_ROOT` nodes of ANY `ExportedGraph`."""
    slot_nodes = [n for n in graph.nodes if n.kind == NodeKind.SLOT_ROOT]
    if not slot_nodes:
        return None
    rng = random.Random(seed)
    chosen = rng.sample(slot_nodes, k=min(len(slot_nodes), rng.randint(1, 2)))
    chosen_ids = {n.id for n in chosen}
    scale_factor = rng.choice([0.1, 0.25, 4.0, 10.0, 100.0])

    new_graph = copy.deepcopy(graph)
    perturbed_slots: list[dict[str, Any]] = []
    for n in new_graph.nodes:
        if n.id in chosen_ids:
            feats = list(n.features)
            while len(feats) < 16:
                feats.append(0.0)
            # Perturb initial W_0 magnitude channels cleanly in log-scale without breaking feature length.
            feats[0] = float(feats[0]) + (1.0 if scale_factor > 1.0 else -1.0)
            feats[1] = float(scale_factor)
            n.features = feats[:16]
            perturbed_slots.append({"node_id": n.id, "contract": n.contract, "slot_key": n.slot_key, "scale": scale_factor})

    goal = GoalSpec(kind="econ", min_profit_wei=min_profit_wei)
    return PerturbationResult(
        perturbation="w0_reserve_imbalance",
        graph=new_graph,
        goal=goal,
        metadata={"perturbed_slots": perturbed_slots, "scale_factor": scale_factor},
    )


def apply_lep_perturbations(graph: ExportedGraph, seed: int = 0) -> list[PerturbationResult]:
    """Applies all applicable protocol-agnostic algebraic perturbations to an `ExportedGraph`."""
    out: list[PerturbationResult] = []
    for offset, fn in enumerate(
        (perturb_guard_drop, perturb_callback_commutator_flip, perturb_w0_reserve_imbalance)
    ):
        res = fn(graph, seed=seed + offset * 31)
        if res is not None:
            out.append(res)
    return out


# =========================================================================
# 2. Hindsight Experience Relabeling (HER) for Multi-Contract Traces
# =========================================================================


def hindsight_relabel_trace(
    trace_id: str,
    graph: ExportedGraph,
    executed_skeleton: str | SkeletonProgram,
    *,
    achieved_econ_delta_wei: int = 0,
    achieved_contract: int | None = None,
    achieved_selector: str | None = None,
    achieved_pcs: Sequence[int] = (),
    achieved_family: str = "hindsight_reach",
    prior_unsat_cores: Sequence[UnsatCore] = (),
) -> list[dict[str, Any]]:
    """Hindsight Experience Relabeling (HER) converting any multi-contract trace into SFT/repair records.

    Even when a rollout missed its original objective, if it achieved positive economic delta
    OR reached a non-trivial `(contract, selector, pc)` state across the multi-contract graph,
    HER relabels that achieved outcome as a valid `GoalSpec` and emits:
      - A direct `(ExportedGraph, relabeled_goal, unsat_history=[]) -> λ_EVM` record
      - One CEGIS-repair record per prior `UnsatCore` in `prior_unsat_cores`
    """
    prog = parse_skeleton(executed_skeleton) if isinstance(executed_skeleton, str) else executed_skeleton
    errs = validate_against_graph(prog, graph)
    if errs:
        raise ValueError(f"cannot HER-relabel invalid skeleton for graph: {errs}")

    if achieved_econ_delta_wei > 0:
        # Anchor min_profit_wei strictly below achieved delta (e.g. 50% floor, >= 1 wei).
        floor = max(1, achieved_econ_delta_wei // 2)
        relabeled_goal = GoalSpec(kind="econ", min_profit_wei=str(floor))
    elif achieved_contract is not None and achieved_pcs:
        relabeled_goal = GoalSpec(
            kind="loom_hit",
            contract=achieved_contract,
            selector=achieved_selector,
            target_pcs=list(achieved_pcs),
            family=achieved_family,
        )
    else:
        return []

    goal_dict = relabeled_goal.model_dump(exclude_none=True)
    graph_dict = graph.model_dump(by_alias=True)
    canon_src = prog.to_source()
    wire_sk = prog.to_json_dict(goal=goal_dict)

    records: list[dict[str, Any]] = [
        {
            "id": f"{trace_id}_her_direct",
            "source": "her",
            "kind": "direct",
            "num_contracts": len(graph.contracts),
            "graph": graph_dict,
            "goal": goal_dict,
            "unsat_history": [],
            "target_source": canon_src,
            "target_skeleton": wire_sk,
        }
    ]
    for idx, core in enumerate(prior_unsat_cores):
        records.append(
            {
                "id": f"{trace_id}_her_repair_{idx}",
                "source": "her",
                "kind": "cegis_repair",
                "num_contracts": len(graph.contracts),
                "graph": graph_dict,
                "goal": goal_dict,
                "unsat_history": [core.model_dump()],
                "target_source": canon_src,
                "target_skeleton": wire_sk,
            }
        )
    return records


# =========================================================================
# 3. Structural Solidity Bug-Injection Mutator (Protocol-Agnostic)
# =========================================================================


MUTATION_KINDS = ("drop_guard", "flip_cei", "drop_modifier", "relax_comparison")


def mutate_solidity_source(source: str, mutation_kind: str, seed: int = 0) -> tuple[str, bool]:
    """Protocol-agnostic structural mutator for Solidity source code.

    Returns `(mutated_source, changed)` without assuming any protocol names or templates.
    """
    rng = random.Random(seed)

    if mutation_kind == "drop_guard":
        matches = list(re.finditer(r"^\s*require\s*\([^;]+;\s*$", source, flags=re.MULTILINE))
        if not matches:
            return source, False
        m = rng.choice(matches)
        mutated = source[: m.start()] + "        // [mutated: guard dropped]" + source[m.end() :]
        return mutated, True

    if mutation_kind == "flip_cei":
        # Reorder a state assignment line directly before a `.call` so state updates AFTER external call.
        pattern = re.compile(
            r"^(?P<indent>[ \t]+)(?P<assign>[A-Za-z_][A-Za-z0-9_\[\]\.]*\s*(?:\+=|-=|=)\s*[^;]+;\n)"
            r"(?P<call>[ \t]+\(bool\s+[A-Za-z_][A-Za-z0-9_]*\s*,\s*(?:bytes\s+memory\s+[A-Za-z0-9_]*)?\)\s*=\s*[^;]+\.call[^;]+;\n"
            r"(?:[ \t]+require\([^;]+;\n)?)",
            flags=re.MULTILINE,
        )
        matches = list(pattern.finditer(source))
        if not matches:
            return source, False
        m = rng.choice(matches)
        reordered = m.group("call") + m.group("indent") + m.group("assign")
        return source[: m.start()] + reordered + source[m.end() :], True

    if mutation_kind == "drop_modifier":
        # Strip custom access/reentrancy modifier tokens between visibility and `{` / `returns`.
        pattern = re.compile(
            r"(function\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s+(?:external|public)(?:\s+payable)?)\s+"
            r"(?P<mod>(?!returns\b|view\b|pure\b|virtual\b|override\b)[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)"
        )
        matches = list(pattern.finditer(source))
        if not matches:
            return source, False
        m = rng.choice(matches)
        return source[: m.start()] + m.group(1) + source[m.end() :], True

    if mutation_kind == "relax_comparison":
        matches = list(re.finditer(r"(require\s*\([^;\n]*?)(>=|==)([^;\n]*?;)", source))
        if not matches:
            return source, False
        m = rng.choice(matches)
        op = m.group(2)
        new_op = "<=" if op == ">=" else "!="
        repl = m.group(1) + new_op + m.group(3)
        return source[: m.start()] + repl + source[m.end() :], True

    raise ValueError(f"unknown mutation_kind {mutation_kind!r}; expected one of {MUTATION_KINDS}")


# =========================================================================
# 4. Grammar-Driven Random Multi-Contract State-Machine Synthesizer
#    (Csmith / AlphaGeometry style — 2..6 contracts, zero protocol templates)
# =========================================================================

# Backward-compatible export name representing random structural mechanism families.
ARCHETYPES = (
    "dag_raw_chain",
    "dag_callback_splice",
    "dag_cross_staticcall_splice",
    "dag_cross_call_ret_chain",
    "dag_delegatecall_gate",
    "dag_temporal_warp_roll",
    "dag_econ_multi_hop",
)


@dataclass(frozen=True)
class SyntheticSample:
    sample_id: str
    archetype: str
    solidity_source: str
    contract_name: str  # primary root contract name (c0)
    contract_names: tuple[str, ...]  # all contracts c0..c{k-1} in the multi-contract bundle
    graph: ExportedGraph
    goal: GoalSpec
    ground_truth_skeleton: str
    repair_wrong_skeleton: str
    repair_unsat_core: UnsatCore


def _rand_ident(rng: random.Random, prefix: str) -> str:
    return f"{prefix}_{rng.randint(100, 999)}"


def _slot_padding(rng: random.Random) -> str:
    pad_n = rng.randint(0, 3)
    return "\n".join(f"    uint256 private _pad_{i};" for i in range(pad_n))


def generate_random_multicontract_system(
    seed: int,
    min_contracts: int = 2,
    max_contracts: int = 6,
    mechanism_hint: str | None = None,
) -> SyntheticSample:
    """Grammar-driven Csmith/AlphaGeometry-style multi-contract state-machine synthesizer.

    Procedurally generates a random interacting system of `k in [min_contracts, max_contracts]`
    contracts linked by real `CALL`, `STATICCALL`, and `DELEGATECALL` edges, compiling cleanly
    under `solc >=0.8.19` with zero hardcoded protocol templates.
    """
    if min_contracts < 2 or max_contracts < min_contracts or max_contracts > 8:
        raise ValueError("expected 2 <= min_contracts <= max_contracts <= 8")

    rng = random.Random(seed)
    k = rng.randint(min_contracts, max_contracts)
    mech = mechanism_hint if mechanism_hint in ARCHETYPES else rng.choice(ARCHETYPES)
    tag = f"{mech}_k{k}_s{seed}"

    # Sample randomized contract names, addresses, codehashes, and storage paddings.
    cnames = tuple(f"StateNode_{seed}_C{i}" for i in range(k))
    addrs = [f"0x{rng.getrandbits(160):040x}" for _ in range(k)]
    hashes = [f"0x{(seed * 997 + i + 1):064x}" for i in range(k)]
    roles = ["victim"] + [rng.choice(["callee", "peer", "module", "router", "registry"]) for _ in range(k - 1)]

    # Randomly sample orthogonal state-machine features (combinatorial diversity!).
    use_warp = mech == "dag_temporal_warp_roll" or rng.random() < 0.35
    use_roll = mech == "dag_temporal_warp_roll" or rng.random() < 0.30
    use_ret_ticket = mech == "dag_cross_call_ret_chain" or rng.random() < 0.45
    use_splice = mech in ("dag_callback_splice", "dag_cross_staticcall_splice") or rng.random() < 0.35
    use_delegate = mech == "dag_delegatecall_gate" or (k >= 3 and rng.random() < 0.25)
    use_econ_goal = mech in ("dag_callback_splice", "dag_cross_staticcall_splice", "dag_econ_multi_hop")

    delay_secs = rng.choice([30, 120, 600, 3600])
    delay_blks = rng.choice([1, 5, 12, 32])
    threshold = rng.choice([10, 50, 100, 500])

    # Randomized function identifiers per contract (prevents memorizing function names!).
    fn_set = [_rand_ident(rng, "step") for _ in range(k)]
    fn_view = [_rand_ident(rng, "read") for _ in range(k)]
    fn_hook = [_rand_ident(rng, "hook") for _ in range(k)]
    fn_sink = _rand_ident(rng, "commit")

    # Build multi-contract Solidity source (c{k-1} -> ... -> c0 so every type is declared before use).
    sol_parts: list[str] = [
        "// SPDX-License-Identifier: MIT",
        "pragma solidity ^0.8.19;",
        "",
    ]

    # Track exported contracts, nodes, and edges dynamically as we construct the DAG.
    exported_contracts: list[ExportedContract] = []
    nodes: list[ExportedNode] = []
    edges: list[ExportedEdge] = []
    next_node_id = 0

    def add_node(**kwargs: Any) -> int:
        nonlocal next_node_id
        nid = next_node_id
        next_node_id += 1
        nodes.append(ExportedNode(id=nid, **kwargs))
        return nid

    contract_node_ids = [add_node(kind=NodeKind.CONTRACT, contract=i) for i in range(k)]
    slot_node_ids: dict[int, int] = {}
    entry_node_ids: dict[tuple[int, str], int] = {}
    callsite_node_ids: dict[tuple[int, str], int] = {}
    guard_node_ids: dict[tuple[int, str], int] = {}

    entries_by_contract: list[list[ExportedEntry]] = [[] for _ in range(k)]

    # Auxiliary contracts c1 .. c{k-1}: each is a stateful node with real cross-contract CALL / STATICCALL.
    for i in range(k - 1, 0, -1):
        pad = _slot_padding(rng)
        has_next_peer = i + 1 < k
        peer_field = f"    {cnames[i + 1]} public peer;\n" if has_next_peer else ""
        peer_ctor = f"constructor(address p) {{ peer = {cnames[i + 1]}(p); }}" if has_next_peer else ""
        peer_static_expr = f"peer.{fn_view[i + 1]}(who)" if has_next_peer else "0"
        peer_call_stmt = f"        peer.{fn_set[i + 1]}(who, amt);\n" if has_next_peer else ""

        s_step = selector_hex(f"{fn_set[i]}(address,uint256)")
        s_read = selector_hex(f"{fn_view[i]}(address)")
        s_hook = selector_hex(f"{fn_hook[i]}(uint256)")

        # Decide whether this contract exposes a callback-bearing CALL_SITE (non-commutative post-update).
        is_callback_host = (i == 1) and use_splice
        hook_fn_src = ""
        if is_callback_host:
            hook_fn_src = f"""
    function {fn_hook[i]}(uint256 delta) external {{
        require(delta > 0 && delta <= metric, "bad delta");
        uint256 prev = metric;
        (bool ok, ) = msg.sender.call(abi.encode(delta, prev));
        require(ok, "cb fail");
        unchecked {{ metric = prev - delta; }}
    }}"""
        sol_parts.append(
            f"""contract {cnames[i]} {{
{pad}
{peer_field}    mapping(address => uint256) public stateMap;
    uint256 public metric = {threshold * 10};
    uint256 public readyAt;
    uint256 public readyBlock;
    {peer_ctor}
    function {fn_set[i]}(address who, uint256 amt) external returns (uint256 ticket) {{
        require(who != address(0) && amt > 0, "bad input");
{peer_call_stmt}        stateMap[who] += amt;
        metric += amt;
        readyAt = block.timestamp + {delay_secs};
        readyBlock = block.number + {delay_blks};
        ticket = stateMap[who] ^ {threshold};
    }}
    function {fn_view[i]}(address who) external view returns (uint256) {{
        return stateMap[who] + {peer_static_expr};
    }}{hook_fn_src}
}}
"""
        )

        # Graph nodes & edges for contract i.
        slot_nid = add_node(kind=NodeKind.SLOT_ROOT, contract=i, pc=0x60 + i * 0x10, slot_key=f"0x{i:064x}")
        slot_node_ids[i] = slot_nid

        e_step_nid = add_node(kind=NodeKind.ENTRY, contract=i, selector=s_step, pc=0x80)
        e_read_nid = add_node(kind=NodeKind.ENTRY, contract=i, selector=s_read, pc=0x140)
        entry_node_ids[(i, s_step)] = e_step_nid
        entry_node_ids[(i, s_read)] = e_read_nid

        edges.append(ExportedEdge(src=contract_node_ids[i], dst=e_step_nid, kind=EdgeKind.CONTAINS))
        edges.append(ExportedEdge(src=contract_node_ids[i], dst=e_read_nid, kind=EdgeKind.CONTAINS))
        edges.append(ExportedEdge(src=e_step_nid, dst=slot_nid, kind=EdgeKind.RAW_WRITE))
        edges.append(ExportedEdge(src=e_read_nid, dst=slot_nid, kind=EdgeKind.RAW_READ))
        if has_next_peer:
            edges.append(ExportedEdge(src=e_step_nid, dst=contract_node_ids[i + 1], kind=EdgeKind.INTER_CONTRACT_CALL))
            edges.append(ExportedEdge(src=e_read_nid, dst=contract_node_ids[i + 1], kind=EdgeKind.INTER_CONTRACT_CALL))

        entries_by_contract[i].append(
            ExportedEntry(
                selector=s_step,
                signature=f"{fn_set[i]}(address,uint256)",
                params=[AbiParamSchema(name="who", ty="address"), AbiParamSchema(name="amt", ty="uint256")],
                compact_lep_ir=(
                    f"fn {s_step}(who:address,amt:uint256) {{ guard who!=0 && amt>0; "
                    f"sstore(map(s{i},who), sload+amt); ret(sload^{threshold}) }}"
                ),
            )
        )
        entries_by_contract[i].append(
            ExportedEntry(
                selector=s_read,
                signature=f"{fn_view[i]}(address)",
                params=[AbiParamSchema(name="who", ty="address")],
                compact_lep_ir=f"fn {s_read}(who:address) {{ ret(sload(map(s{i},who))) }}",
            )
        )

        if is_callback_host:
            e_hook_nid = add_node(kind=NodeKind.ENTRY, contract=i, selector=s_hook, pc=0x220)
            cs_nid = add_node(kind=NodeKind.CALL_SITE, contract=i, selector=s_hook, pc=0x260, call_site=0)
            entry_node_ids[(i, s_hook)] = e_hook_nid
            callsite_node_ids[(i, s_hook)] = cs_nid
            edges.append(ExportedEdge(src=contract_node_ids[i], dst=e_hook_nid, kind=EdgeKind.CONTAINS))
            edges.append(ExportedEdge(src=e_hook_nid, dst=cs_nid, kind=EdgeKind.CALLBACK_SPLIT_PRE))
            edges.append(ExportedEdge(src=cs_nid, dst=slot_nid, kind=EdgeKind.CALLBACK_SPLIT_POST))
            entries_by_contract[i].append(
                ExportedEntry(
                    selector=s_hook,
                    signature=f"{fn_hook[i]}(uint256)",
                    params=[AbiParamSchema(name="delta", ty="uint256")],
                    compact_lep_ir=(
                        f"fn {s_hook}(delta:uint256) {{ guard delta>0; call@0(caller,delta); "
                        f"sstore(metric, sload(metric)-delta) }}"
                    ),
                )
            )

    # Root contract c0: links to c1 (STATICCALL + CALL) and optionally c2 (DELEGATECALL / multi-hop).
    pad0 = _slot_padding(rng)
    c0_fields = [f"    {cnames[1]} public dep1;"]
    c0_ctor_params = ["address d1"]
    c0_ctor_body = ["        dep1 = " + cnames[1] + "(d1);"]
    if k >= 3:
        c0_fields.append(f"    {cnames[2]} public dep2;")
        c0_ctor_params.append("address d2")
        c0_ctor_body.append("        dep2 = " + cnames[2] + "(d2);")

    extra_guards_sol: list[str] = []
    extra_guards_ir: list[str] = []
    if use_warp:
        extra_guards_sol.append("        require(block.timestamp >= unlockTime, \"time locked\");")
        extra_guards_ir.append("guard timestamp>=sload(unlockTime)")
    if use_roll:
        extra_guards_sol.append("        require(block.number >= unlockBlock, \"block locked\");")
        extra_guards_ir.append("guard number>=sload(unlockBlock)")
    if use_ret_ticket:
        extra_guards_sol.append(f"        require(ticket == (dep1.{fn_view[1]}(msg.sender) ^ {threshold}), \"bad ticket\");")
        extra_guards_ir.append(f"guard ticket==(staticcall(c1.{fn_view[1]})^{threshold})")

    delegate_block = ""
    if use_delegate:
        delegate_block = """
        if (target != address(0) && payload.length > 0) {
            (bool dok, ) = target.delegatecall(payload);
            require(dok, "dcall fail");
        }"""
    else:
        delegate_block = """
        if (target != address(0)) {
            (bool cok, ) = target.call(payload);
            require(cok, "call fail");
        }"""

    c2_static_check = f"        require(dep2.{fn_view[2]}(msg.sender) >= 0, \"dep2\");\n" if k >= 3 else ""

    s_c0_arm = selector_hex(f"{fn_set[0]}(address)")
    s_c0_sink = selector_hex(f"{fn_sink}(uint256,address,bytes)")

    sol_parts.append(
        f"""contract {cnames[0]} {{
{pad0}
{chr(10).join(c0_fields)}
    mapping(address => bool) public armed;
    uint256 public unlockTime;
    uint256 public unlockBlock;
    address public controller;
    constructor({", ".join(c0_ctor_params)}) {{
{chr(10).join(c0_ctor_body)}
    }}
    function {fn_set[0]}(address who) external {{
        require(who != address(0), "zero");
        armed[who] = true;
        controller = who;
        unlockTime = block.timestamp + {delay_secs};
        unlockBlock = block.number + {delay_blks};
    }}
    function {fn_sink}(uint256 ticket, address target, bytes calldata payload) external {{
        require(armed[msg.sender], "not armed");
        require(dep1.{fn_view[1]}(msg.sender) > 0, "dep1 zero");
{c2_static_check}{chr(10).join(extra_guards_sol)}
        {delegate_block}
    }}
}}
"""
    )

    slot0_nid = add_node(kind=NodeKind.SLOT_ROOT, contract=0, pc=0x50, slot_key="0x" + "0" * 64)
    slot_node_ids[0] = slot0_nid
    e_c0_arm = add_node(kind=NodeKind.ENTRY, contract=0, selector=s_c0_arm, pc=0x70)
    e_c0_sink = add_node(kind=NodeKind.ENTRY, contract=0, selector=s_c0_sink, pc=0x160)
    g_c0_id = f"c0_{s_c0_sink}_pc190_0"
    g_c0_nid = add_node(kind=NodeKind.GUARD, contract=0, selector=s_c0_sink, pc=0x190, guard_id=g_c0_id)
    cs_c0_nid = add_node(kind=NodeKind.CALL_SITE, contract=0, selector=s_c0_sink, pc=0x210, call_site=0)

    entry_node_ids[(0, s_c0_arm)] = e_c0_arm
    entry_node_ids[(0, s_c0_sink)] = e_c0_sink
    guard_node_ids[(0, s_c0_sink)] = g_c0_nid
    callsite_node_ids[(0, s_c0_sink)] = cs_c0_nid

    edges.extend(
        [
            ExportedEdge(src=contract_node_ids[0], dst=e_c0_arm, kind=EdgeKind.CONTAINS),
            ExportedEdge(src=contract_node_ids[0], dst=e_c0_sink, kind=EdgeKind.CONTAINS),
            ExportedEdge(src=e_c0_arm, dst=slot0_nid, kind=EdgeKind.RAW_WRITE),
            ExportedEdge(src=e_c0_sink, dst=slot0_nid, kind=EdgeKind.RAW_READ),
            ExportedEdge(src=e_c0_sink, dst=contract_node_ids[1], kind=EdgeKind.INTER_CONTRACT_CALL),
            ExportedEdge(src=e_c0_sink, dst=slot_node_ids[1], kind=EdgeKind.RAW_READ),
            ExportedEdge(src=g_c0_nid, dst=e_c0_sink, kind=EdgeKind.GUARD_OF),
            ExportedEdge(src=e_c0_sink, dst=cs_c0_nid, kind=EdgeKind.CONTAINS),
        ]
    )
    if k >= 3:
        edges.append(ExportedEdge(src=e_c0_sink, dst=contract_node_ids[2], kind=EdgeKind.INTER_CONTRACT_CALL))

    entries_by_contract[0].extend(
        [
            ExportedEntry(
                selector=s_c0_arm,
                signature=f"{fn_set[0]}(address)",
                params=[AbiParamSchema(name="who", ty="address")],
                compact_lep_ir=f"fn {s_c0_arm}(who:address) {{ sstore(map(armed,who),1); sstore(unlockTime,timestamp+{delay_secs}); sstore(unlockBlock,number+{delay_blks}) }}",
            ),
            ExportedEntry(
                selector=s_c0_sink,
                signature=f"{fn_sink}(uint256,address,bytes)",
                params=[
                    AbiParamSchema(name="ticket", ty="uint256"),
                    AbiParamSchema(name="target", ty="address"),
                    AbiParamSchema(name="payload", ty="bytes"),
                ],
                compact_lep_ir=(
                    f"fn {s_c0_sink}(ticket:uint256,target:address,payload:bytes) {{ "
                    + "guard sload(map(armed,caller))!=0; guard staticcall(c1)>0; "
                    + ("; ".join(extra_guards_ir) + "; " if extra_guards_ir else "")
                    + ("delegatecall@0(target,payload) }" if use_delegate else "call@0(target,payload) }")
                ),
            ),
        ]
    )

    for i in range(k):
        exported_contracts.append(
            ExportedContract(
                id=i,
                address=addrs[i],
                codehash=hashes[i],
                role=roles[i],
                entries=entries_by_contract[i],
            )
        )

    graph = ExportedGraph(contracts=exported_contracts, nodes=nodes, edges=edges)

    # Lower the generated multi-contract dependency DAG automatically into a valid λ_EVM skeleton!
    s_c1_step = selector_hex(f"{fn_set[1]}(address,uint256)")
    s_c1_hook = selector_hex(f"{fn_hook[1]}(uint256)")
    gt_steps: list[str] = []
    # Step 0: satisfy c1 producer state (and capture ticket if needed).
    gt_steps.append(f"call(c1, {s_c1_step}, [attacker, ?x0])")
    ticket_arg = "?t0"
    if use_ret_ticket:
        gt_steps.append("let r0 = ret(0)")
        ticket_arg = "r0"
    # Step: arm root contract c0.
    gt_steps.append(f"call(c0, {s_c0_arm}, [attacker])")
    # Temporal / block-number dependencies.
    if use_warp:
        gt_steps.append("warp(?dt0)")
    if use_roll:
        gt_steps.append("roll(?db0)")
    # Final sink invocation (either nested inside c1 callback splice or direct cross-contract call).
    sink_call = f"call(c0, {s_c0_sink}, [{ticket_arg}, callback, ?p0])"
    if use_splice:
        gt_steps.append(f"splice(c1.{s_c1_hook}@0 <= [{sink_call}], args=[?x1])")
    else:
        gt_steps.append(sink_call)

    gt = ";\n".join(gt_steps)

    # Construct a realistic failing skeleton + exact Minimal UnsatCore by ablating one causal edge!
    if use_splice:
        wrong = f"call(c1, {s_c1_step}, [attacker, ?x0]);\n{sink_call}"
        reason = "missing c0 arm / non-commutative c1 callback splice before post-call metric update"
    elif use_warp or use_roll:
        wrong = f"call(c1, {s_c1_step}, [attacker, ?x0]);\ncall(c0, {s_c0_arm}, [attacker]);\n{sink_call}"
        reason = "missing warp/roll advancement required by unlockTime/unlockBlock guard"
    else:
        wrong = sink_call
        reason = "missing cross-contract producer writes on c1 and c0 before c0 sink guard"

    unsat = UnsatCore(
        skeleton_id=f"{tag}_wrong",
        guards=[
            UnsatGuard(
                step_idx=max(0, len(wrong.splitlines()) - 1),
                contract=0,
                selector=s_c0_sink,
                guard_pc=0x190,
                guard_id=g_c0_id,
                expr="sload(map(armed,caller))!=0 && staticcall(c1)>0",
                reason=reason,
            )
        ],
    )

    if use_econ_goal:
        goal = GoalSpec(kind="econ", min_profit_wei="1000000000000000")
    else:
        goal = GoalSpec(
            kind="loom_hit",
            contract=0,
            selector=s_c0_sink,
            target_pcs=[0x210],
            family="arbitrary_delegatecall" if use_delegate else "arbitrary_call",
        )

    # Strictly validate both skeletons parse and gt passes graph validation.
    gt_prog = parse_skeleton(gt)
    parse_skeleton(wrong)
    errs = validate_against_graph(gt_prog, graph)
    if errs:
        raise RuntimeError(f"internal generator error on {tag}: {errs}")

    return SyntheticSample(
        sample_id=tag,
        archetype=mech,
        solidity_source="\n".join(sol_parts),
        contract_name=cnames[0],
        contract_names=cnames,
        graph=graph,
        goal=goal,
        ground_truth_skeleton=gt,
        repair_wrong_skeleton=wrong,
        repair_unsat_core=unsat,
    )


def generate_synthetic_sample(
    archetype: str,
    seed: int,
    min_contracts: int = 2,
    max_contracts: int = 6,
) -> SyntheticSample:
    """Generates a multi-contract random state-machine sample (compat wrapper over grammar-driven DAG generator)."""
    hint = archetype if archetype in ARCHETYPES else None
    return generate_random_multicontract_system(
        seed=seed,
        min_contracts=min_contracts,
        max_contracts=max_contracts,
        mechanism_hint=hint,
    )


# =========================================================================
# 5. Real Multi-Contract `solc` Compilation & Dataset Writer
# =========================================================================


def find_solc_binary() -> str | None:
    """Locates a working Solidity >=0.8.19 compiler (`SOLC_BIN`, Foundry `svm` cache, or `PATH`)."""
    import os
    import shutil

    candidates: list[str] = []
    if os.environ.get("SOLC_BIN"):
        candidates.append(os.environ["SOLC_BIN"])
    home = Path.home()
    for base in (home / ".local" / "share" / "svm", home / ".svm", home / ".cache" / "svm"):
        if base.is_dir():
            for ver in ("0.8.19", "0.8.20", "0.8.23", "0.8.24", "0.8.26", "0.8.28", "0.8.31"):
                p = base / ver / f"solc-{ver}"
                if p.is_file():
                    candidates.append(str(p))
    which_solc = shutil.which("solc")
    if which_solc:
        candidates.append(which_solc)
    for c in candidates:
        try:
            r = subprocess.run([c, "--version"], capture_output=True, text=True, timeout=5, check=False)
            if r.returncode == 0:
                return c
        except Exception:
            continue
    return None


def compile_solidity_bundle(
    sol_source: str,
    contract_names: Sequence[str],
    solc_bin: str | None = None,
) -> dict[str, str]:
    """Compiles a multi-contract Solidity source with `solc --bin-runtime` and returns `{name: 0x...}`."""
    compiler = solc_bin or find_solc_binary()
    if not compiler:
        raise RuntimeError("no working solc >=0.8.19 binary found")
    with tempfile.TemporaryDirectory(prefix="loom-synth-solc-") as tmp:
        src_path = Path(tmp) / "bundle.sol"
        src_path.write_text(sol_source, encoding="utf-8")
        proc = subprocess.run(
            [compiler, "--bin-runtime", "--optimize", str(src_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = proc.stdout.splitlines()
        out: dict[str, str] = {}
        for idx, line in enumerate(lines):
            for cname in contract_names:
                if line.endswith(f":{cname} =======") and idx + 2 < len(lines):
                    out[cname] = "0x" + lines[idx + 2].strip()
        missing = [c for c in contract_names if c not in out or len(out[c]) <= 4]
        if missing:
            raise RuntimeError(f"solc output missing runtime bytecode for contracts: {missing}")
        return out


def compile_solidity_runtime(sol_source: str, contract_name: str, solc_bin: str | None = None) -> str:
    """Compiles a Solidity source and returns runtime bytecode for `contract_name`."""
    return compile_solidity_bundle(sol_source, [contract_name], solc_bin=solc_bin)[contract_name]


def generate_sft_dataset(
    out_jsonl: Path,
    count: int = 1000,
    seed: int = 42,
    include_repairs: bool = True,
    min_contracts: int = 2,
    max_contracts: int = 6,
    mainnet_graphs_jsonl: Path | None = None,
) -> int:
    """Generates protocol-agnostic multi-contract SFT + CEGIS UNSAT-repair JSONL records.

    Combines:
      1. Grammar-driven random multi-contract state machines (`2..6` contracts) + CEGIS repairs
      2. Optional `.lep`-graph algebraic perturbations over harvested mainnet `ExportedGraph`s
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for i in range(count):
            arch = ARCHETYPES[i % len(ARCHETYPES)]
            sample = generate_random_multicontract_system(
                seed=seed + i,
                min_contracts=min_contracts,
                max_contracts=max_contracts,
                mechanism_hint=arch,
            )
            gt_prog: SkeletonProgram = parse_skeleton(sample.ground_truth_skeleton)
            goal_dict = sample.goal.model_dump(exclude_none=True)

            rec_direct: dict[str, Any] = {
                "id": f"{sample.sample_id}_direct",
                "source": "grammar_dag",
                "archetype": sample.archetype,
                "kind": "direct",
                "num_contracts": len(sample.graph.contracts),
                "graph": sample.graph.model_dump(by_alias=True),
                "goal": goal_dict,
                "unsat_history": [],
                "target_source": gt_prog.to_source(),
                "target_skeleton": gt_prog.to_json_dict(goal=goal_dict),
            }
            fh.write(json.dumps(rec_direct) + "\n")
            written += 1

            if include_repairs:
                rec_repair: dict[str, Any] = {
                    "id": f"{sample.sample_id}_repair",
                    "source": "grammar_dag",
                    "archetype": sample.archetype,
                    "kind": "cegis_repair",
                    "num_contracts": len(sample.graph.contracts),
                    "graph": sample.graph.model_dump(by_alias=True),
                    "goal": goal_dict,
                    "unsat_history": [sample.repair_unsat_core.model_dump()],
                    "target_source": gt_prog.to_source(),
                    "target_skeleton": gt_prog.to_json_dict(goal=goal_dict),
                }
                fh.write(json.dumps(rec_repair) + "\n")
                written += 1

        # Mix protocol-agnostic `.lep` perturbations over harvested mainnet graphs if supplied.
        if mainnet_graphs_jsonl is not None and mainnet_graphs_jsonl.is_file():
            for idx, raw in enumerate(mainnet_graphs_jsonl.read_text(encoding="utf-8").splitlines()):
                line = raw.strip()
                if not line:
                    continue
                item = json.loads(line)
                base_graph = ExportedGraph.model_validate(item["graph"])
                for p_idx, pert in enumerate(apply_lep_perturbations(base_graph, seed=seed + idx * 17)):
                    # Emit perturbation task metadata for downstream CEGIS/HER self-play collection.
                    rec_pert = {
                        "id": f"mainnet_pert_{idx}_{p_idx}_{pert.perturbation}",
                        "source": "lep_perturbation",
                        "perturbation": pert.perturbation,
                        "kind": "perturbation_task",
                        "num_contracts": len(pert.graph.contracts),
                        "graph": pert.graph.model_dump(by_alias=True),
                        "goal": pert.goal.model_dump(exclude_none=True),
                        "metadata": pert.metadata,
                    }
                    fh.write(json.dumps(rec_pert) + "\n")
                    written += 1
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Generate protocol-agnostic multi-contract .lep -> λ_EVM SFT/CEGIS dataset")
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    p.add_argument("--count", type=int, default=2000, help="Number of base multi-contract state machines")
    p.add_argument("--min-contracts", type=int, default=2)
    p.add_argument("--max-contracts", type=int, default=6)
    p.add_argument("--mainnet-graphs", type=Path, default=None, help="Optional quarantined mainnet JSONL to perturb")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-repairs", action="store_true")
    args = p.parse_args()
    n = generate_sft_dataset(
        args.out,
        count=args.count,
        seed=args.seed,
        include_repairs=not args.no_repairs,
        min_contracts=args.min_contracts,
        max_contracts=args.max_contracts,
        mainnet_graphs_jsonl=args.mainnet_graphs,
    )
    print(f"Wrote {n} protocol-agnostic multi-contract records to {args.out}")


if __name__ == "__main__":
    main()
