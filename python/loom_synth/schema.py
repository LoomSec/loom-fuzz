"""Shared Pydantic v2 wire schemas for Loom-Synth v0.3 Neural CEGIS.

Matches `docs/neural-cegis.md` §7 byte-for-byte (`loom-graph@1`, `GoalSpec`,
`SkeletonProgram`, `UnsatCore`, `POST /propose`, and `loom-fuzz eval-cegis`).
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class NodeKind(str, Enum):
    CONTRACT = "Contract"
    ENTRY = "Entry"
    BRANCH = "Branch"
    SLOT_ROOT = "SlotRoot"
    GUARD = "Guard"
    CALL_SITE = "CallSite"


class EdgeKind(str, Enum):
    CONTAINS = "Contains"
    RAW_READ = "RawRead"
    RAW_WRITE = "RawWrite"
    GUARD_OF = "GuardOf"
    CALLBACK_SPLIT_PRE = "CallbackSplitPre"
    CALLBACK_SPLIT_POST = "CallbackSplitPost"
    INTER_CONTRACT_CALL = "InterContractCall"


NODE_KIND_TO_ID: dict[str, int] = {k.value: i for i, k in enumerate(NodeKind)}
EDGE_KIND_TO_ID: dict[str, int] = {k.value: i for i, k in enumerate(EdgeKind)}


class AbiParamSchema(BaseModel):
    name: str = ""
    ty: str = "uint256"


class ExportedEntry(BaseModel):
    selector: str = "fallback"
    signature: str | None = None
    payable: bool = False
    params: list[AbiParamSchema] = Field(default_factory=list)
    compact_lep_ir: str = ""
    branch_count: int = 1


class ExportedContract(BaseModel):
    id: int = 0
    address: str = "0x0000000000000000000000000000000000000000"
    codehash: str = "0x0"
    role: str = "victim"
    entries: list[ExportedEntry] = Field(default_factory=list)


class ExportedNode(BaseModel):
    id: int
    kind: NodeKind
    contract: int = 0
    selector: str | None = None
    pc: int | None = None
    guard_id: str | None = None
    call_site: int | None = None
    slot_key: str | None = None
    features: list[float] = Field(default_factory=list)


class ExportedEdge(BaseModel):
    src: int
    dst: int
    kind: EdgeKind


class ExportedGraph(BaseModel):
    """Permutation-canonical heterogeneous `.lep` graph (`loom-graph@1`, §7.1)."""

    schema_version: str = Field(default="loom-graph@1", alias="schema")
    fork_block: int | None = None
    contracts: list[ExportedContract] = Field(default_factory=list)
    nodes: list[ExportedNode] = Field(default_factory=list)
    edges: list[ExportedEdge] = Field(default_factory=list)

    model_config = {"populate_by_name": True}

    def graph_hash(self) -> str:
        """Deterministic SHA-256 digest for KV-cache prefix reuse across CEGIS rounds."""
        canonical = json.dumps(
            {
                "contracts": [(c.id, c.codehash, c.role, len(c.entries)) for c in self.contracts],
                "nodes": [
                    (n.kind.value, n.contract, n.selector, n.pc, n.guard_id, n.call_site)
                    for n in self.nodes
                ],
                "edges": [(e.src, e.dst, e.kind.value) for e in self.edges],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class GoalSpec(BaseModel):
    """Unified Neural CEGIS objective φ (§7.2): `econ` or `loom_hit`."""

    kind: Literal["econ", "loom_hit"] = "econ"
    min_profit_wei: str | None = None
    contract: int | None = None
    selector: str | None = None
    target_pcs: list[int] = Field(default_factory=list)
    family: str | None = None


class UnsatGuard(BaseModel):
    step_idx: int = 0
    contract: int = 0
    selector: str = ""
    guard_pc: int = 0
    guard_id: str = ""
    expr: str = ""
    reason: str = ""


class UnsatCore(BaseModel):
    """Minimal contradictory subset of `.lep` guards returned by the Rust QF_ABV SMT kernel (§7.3)."""

    skeleton_id: str = ""
    guards: list[UnsatGuard] = Field(default_factory=list)


class ProposeRequest(BaseModel):
    graph: ExportedGraph
    goal: GoalSpec = Field(default_factory=GoalSpec)
    unsat_history: list[UnsatCore] = Field(default_factory=list)
    batch_g: int = Field(default=8, ge=1, le=64)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, ge=16, le=2048)


class ProposeResponse(BaseModel):
    skeletons: list[dict[str, Any]]
    logprobs: list[float]
    latency_ms: float
    skeleton_sources: list[str] = Field(default_factory=list)


class EvalCegisRequest(BaseModel):
    id: str
    skeleton: dict[str, Any]
    goal: GoalSpec


class EvalCegisResult(BaseModel):
    """Result line emitted by Rust `loom-fuzz eval-cegis` (§7.4)."""

    id: str = ""
    verdict: Literal["sat_confirmed", "sat_spurious", "unsat", "invalid"]
    reward: float = 0.0
    unsat_core: UnsatCore | None = None
    econ_delta_wei: str | None = None
    poc: dict[str, Any] | None = None
    smt_ms: float = 0.0
    revm_ms: float = 0.0
