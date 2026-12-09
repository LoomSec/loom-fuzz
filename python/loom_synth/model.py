"""Loom-Synth v0.3 — .lep Heterogeneous Graphormer + Code/Reasoning LoRA Backbone.

Production presets (docs/neural-cegis.md):
  - `prod-7b-a100` (default): Qwen/Qwen2.5-Coder-7B-Instruct (BF16 on A100-80GB),
    LoRA r=64 / alpha=128, 6-layer LepGraphEncoder (d_model=512, 8 heads, 64 soft tokens),
    GRPO G=8.
  - `rtx4090-7b-fp8`: Same 7B + 6-layer d_model=512 Graphormer architecture quantized to
    FP8 weights for 24 GB RTX 4090 local inference (`--dtype fp8 --batch-g 8..16`).
  - `smoke-3b-l4`: Qwen/Qwen2.5-Coder-3B-Instruct (BF16 on L4-24GB), LoRA r=32 / alpha=64,
    4-layer LepGraphEncoder (d_model=256, 8 heads, 32 soft tokens) for ~20 CU smoke testing.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from .grammar import LambdaEvmGrammarMask, SkeletonParseError, parse_skeleton
from .schema import (
    EDGE_KIND_TO_ID,
    NODE_KIND_TO_ID,
    ExportedGraph,
    GoalSpec,
    ProposeRequest,
    ProposeResponse,
    UnsatCore,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU dev hosts without CUDA/PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


NUM_NODE_TYPES = len(NODE_KIND_TO_ID)  # 6
NUM_EDGE_TYPES = len(EDGE_KIND_TO_ID) + 1  # 0 = none, 1..=7 = EdgeKind
MAX_SPD = 8
SPD_VOCAB = MAX_SPD + 2  # 0..=8 + 9 (unreachable)
DEFAULT_NODE_FEAT_DIM = 20  # 4 structural degree/PC features + 16 bridge ExportedNode features

DEFAULT_BACKBONE_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
SMOKE_BACKBONE_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_PRESET = "prod-7b-a100"
VALID_DTYPES = ("bf16", "fp8")

PRESETS: dict[str, dict[str, Any]] = {
    "prod-7b-a100": {
        "preset": "prod-7b-a100",
        "backbone_name": DEFAULT_BACKBONE_7B,
        "graph_d_model": 512,
        "graph_heads": 8,
        "graph_layers": 6,
        "num_soft_tokens": 64,
        "node_feat_dim": DEFAULT_NODE_FEAT_DIM,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "llm_hidden_dim": 3584,
        "dtype": "bf16",
        "default_batch_g": 8,
    },
    "rtx4090-7b-fp8": {
        "preset": "rtx4090-7b-fp8",
        "backbone_name": DEFAULT_BACKBONE_7B,
        "graph_d_model": 512,
        "graph_heads": 8,
        "graph_layers": 6,
        "num_soft_tokens": 64,
        "node_feat_dim": DEFAULT_NODE_FEAT_DIM,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "llm_hidden_dim": 3584,
        "dtype": "fp8",
        "default_batch_g": 8,
    },
    "smoke-3b-l4": {
        "preset": "smoke-3b-l4",
        "backbone_name": SMOKE_BACKBONE_3B,
        "graph_d_model": 256,
        "graph_heads": 8,
        "graph_layers": 4,
        "num_soft_tokens": 32,
        "node_feat_dim": DEFAULT_NODE_FEAT_DIM,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "llm_hidden_dim": 2048,
        "dtype": "bf16",
        "default_batch_g": 8,
    },
}


@dataclass(frozen=True)
class GraphTensors:
    """Dense permutation-equivariant representation of an `ExportedGraph` + UNSAT history."""

    node_types: np.ndarray  # [N] int64
    node_feats: np.ndarray  # [N, F] float32
    unsat_flags: np.ndarray  # [N, 1] float32
    edge_types: np.ndarray  # [N, N] int64 (0 = no edge, 1..=7 = EdgeKind + 1)
    shortest_path: np.ndarray  # [N, N] int64 (0..=8, 9 = unreachable)
    node_ids: tuple[int, ...]


def featurize_exported_graph(
    graph: ExportedGraph,
    unsat_history: list[UnsatCore] | None = None,
    feat_dim: int = DEFAULT_NODE_FEAT_DIM,
) -> GraphTensors:
    """Converts an `ExportedGraph` and CEGIS UNSAT-core history into Graphormer tensors.

    Every feature depends solely on local node attributes, graph structure, and UNSAT
    participation — never on arbitrary list index — preserving strict permutation equivariance.
    """
    nodes = graph.nodes
    n = len(nodes)
    if n == 0:
        return GraphTensors(
            node_types=np.zeros((1,), dtype=np.int64),
            node_feats=np.zeros((1, feat_dim), dtype=np.float32),
            unsat_flags=np.zeros((1, 1), dtype=np.float32),
            edge_types=np.zeros((1, 1), dtype=np.int64),
            shortest_path=np.zeros((1, 1), dtype=np.int64),
            node_ids=(0,),
        )

    id_to_idx = {node.id: i for i, node in enumerate(nodes)}
    node_types = np.zeros((n,), dtype=np.int64)
    node_feats = np.zeros((n, feat_dim), dtype=np.float32)
    unsat_flags = np.zeros((n, 1), dtype=np.float32)
    edge_types = np.zeros((n, n), dtype=np.int64)

    # Track UNSAT core participation counts by guard_id (string) and guard_pc.
    unsat_guard_ids: dict[str, float] = {}
    unsat_guard_pcs: dict[int, float] = {}
    if unsat_history:
        total_rounds = max(len(unsat_history), 1)
        for idx_r, core in enumerate(unsat_history):
            recency_weight = (idx_r + 1) / total_rounds
            for g in core.guards:
                if g.guard_id:
                    unsat_guard_ids[g.guard_id] = unsat_guard_ids.get(g.guard_id, 0.0) + recency_weight
                if g.guard_pc:
                    unsat_guard_pcs[g.guard_pc] = unsat_guard_pcs.get(g.guard_pc, 0.0) + recency_weight

    adj: list[list[int]] = [[] for _ in range(n)]
    in_deg = np.zeros((n,), dtype=np.float32)
    out_deg = np.zeros((n,), dtype=np.float32)
    for e in graph.edges:
        u = id_to_idx.get(e.src)
        v = id_to_idx.get(e.dst)
        if u is None or v is None:
            continue
        eid = EDGE_KIND_TO_ID.get(e.kind.value, 0) + 1
        edge_types[u, v] = eid
        adj[u].append(v)
        out_deg[u] += 1.0
        in_deg[v] += 1.0

    for i, node in enumerate(nodes):
        node_types[i] = NODE_KIND_TO_ID.get(node.kind.value, 0)
        # Canonical local features: degree, log-PC, contract index indicator, plus exported numeric features.
        node_feats[i, 0] = math.log1p(in_deg[i])
        node_feats[i, 1] = math.log1p(out_deg[i])
        node_feats[i, 2] = 1.0 if node.contract == 0 else 0.0
        node_feats[i, 3] = math.log1p(float(node.pc or 0)) / 12.0
        for j, val in enumerate(node.features[: max(0, feat_dim - 4)]):
            node_feats[i, 4 + j] = float(val)

        score = 0.0
        if node.guard_id is not None and node.guard_id in unsat_guard_ids:
            score += unsat_guard_ids[node.guard_id]
        if node.pc is not None and node.pc in unsat_guard_pcs:
            score += unsat_guard_pcs[node.pc]
        unsat_flags[i, 0] = math.tanh(score)

    # Exact directed + undirected BFS shortest-path matrix (clamped to MAX_SPD).
    spd = np.full((n, n), MAX_SPD + 1, dtype=np.int64)
    undirected: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in adj[u]:
            undirected[u].append(v)
            undirected[v].append(u)
    for src in range(n):
        spd[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            d = int(spd[src, u])
            if d >= MAX_SPD:
                continue
            for v in undirected[u]:
                if spd[src, v] > d + 1:
                    spd[src, v] = d + 1
                    q.append(v)

    return GraphTensors(
        node_types=node_types,
        node_feats=node_feats,
        unsat_flags=unsat_flags,
        edge_types=edge_types,
        shortest_path=spd,
        node_ids=tuple(node.id for node in nodes),
    )


def build_cegis_prompt(
    graph: ExportedGraph,
    goal: GoalSpec,
    unsat_history: list[UnsatCore],
) -> str:
    """Formats canonical compact `.lep` algebraic IR + multi-contract ABI table + UNSAT core history."""
    goal_parts = [f"kind={goal.kind}"]
    if goal.min_profit_wei:
        goal_parts.append(f"min_profit_wei={goal.min_profit_wei}")
    if goal.contract is not None:
        goal_parts.append(f"contract=c{goal.contract}")
    if goal.selector:
        goal_parts.append(f"selector={goal.selector}")
    if goal.target_pcs:
        goal_parts.append("target_pcs=[" + ",".join(f"0x{p:x}" for p in goal.target_pcs) + "]")
    if goal.family:
        goal_parts.append(f"family={goal.family}")

    lines: list[str] = [
        "### Loom-Synth v0.3 Neural CEGIS",
        "GOAL: " + " ".join(goal_parts),
        "",
        "### CONTRACTS & DECOMPILED ABIs",
    ]
    ir_blocks: list[tuple[str, str]] = []
    for c in sorted(graph.contracts, key=lambda x: x.id):
        lines.append(f"c{c.id}: {c.address} role={c.role}")
        for ent in sorted(c.entries, key=lambda e: e.selector):
            params_s = ", ".join(p.ty for p in ent.params)
            pay_s = " payable" if ent.payable else ""
            sig_s = f" // {ent.signature}" if ent.signature else ""
            lines.append(f"  c{c.id}.{ent.selector}({params_s}){pay_s}{sig_s}")
            if ent.compact_lep_ir:
                ir_blocks.append((f"c{c.id}.{ent.selector}", ent.compact_lep_ir.strip()))

    if ir_blocks:
        lines.append("")
        lines.append("### COMPACT .lep TRANSITION OPERATORS")
        for key, ir_text in ir_blocks:
            lines.append(f"[{key}]")
            lines.append(ir_text)

    if unsat_history:
        lines.append("")
        lines.append("### PRIOR SMT MINIMAL UNSAT CORES (AVOID THESE CONTRADICTIONS)")
        for core in unsat_history[-6:]:
            guards_s = "; ".join(
                f"step{g.step_idx}:c{g.contract}.{g.selector}@0x{g.guard_pc:x}({g.expr} — {g.reason})"
                for g in core.guards
            )
            lines.append(f"- {core.skeleton_id or 'prior'}: UNSAT({guards_s})")

    lines.append("")
    lines.append("### OUTPUT λ_EVM SKELETON (ONLY VALID λ_EVM STATEMENTS):")
    return "\n".join(lines) + "\n"


def numpy_graphormer_encode(
    tensors: GraphTensors,
    d_model: int = 64,
    num_heads: int = 4,
    num_soft_tokens: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Pure-NumPy mathematical mirror of `LepGraphEncoder` (1-layer Graphormer + query pooling).

    Used to mathematically verify permutation equivariance in `pytest` even when PyTorch
    is not installed on a CPU-only CI/dev host.
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(d_model)
    type_emb = rng.standard_normal((NUM_NODE_TYPES, d_model)).astype(np.float32) * scale
    w_feat = rng.standard_normal((tensors.node_feats.shape[1], d_model)).astype(np.float32) * scale
    w_unsat = rng.standard_normal((1, d_model)).astype(np.float32) * scale
    edge_bias = rng.standard_normal((NUM_EDGE_TYPES, num_heads)).astype(np.float32) * 0.1
    spd_bias = rng.standard_normal((SPD_VOCAB, num_heads)).astype(np.float32) * 0.1

    wq = rng.standard_normal((d_model, d_model)).astype(np.float32) * scale
    wk = rng.standard_normal((d_model, d_model)).astype(np.float32) * scale
    wv = rng.standard_normal((d_model, d_model)).astype(np.float32) * scale
    wo = rng.standard_normal((d_model, d_model)).astype(np.float32) * scale
    queries = rng.standard_normal((num_soft_tokens, d_model)).astype(np.float32) * scale

    h = type_emb[tensors.node_types] + tensors.node_feats @ w_feat + tensors.unsat_flags @ w_unsat
    n = h.shape[0]
    dh = d_model // num_heads

    q = (h @ wq).reshape(n, num_heads, dh).transpose(1, 0, 2)
    k = (h @ wk).reshape(n, num_heads, dh).transpose(1, 0, 2)
    v = (h @ wv).reshape(n, num_heads, dh).transpose(1, 0, 2)

    attn_logits = (q @ k.transpose(0, 2, 1)) / math.sqrt(dh)
    b_edge = edge_bias[tensors.edge_types].transpose(2, 0, 1)  # [H, N, N]
    b_spd = spd_bias[tensors.shortest_path].transpose(2, 0, 1)  # [H, N, N]
    logits = attn_logits + b_edge + b_spd
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    ctx = (probs @ v).transpose(1, 0, 2).reshape(n, d_model)
    h = h + ctx @ wo

    # Permutation-invariant learned-query cross-attention pooling -> [M, d_model].
    pool_logits = (queries @ h.T) / math.sqrt(d_model)
    pool_logits = pool_logits - pool_logits.max(axis=-1, keepdims=True)
    pool_probs = np.exp(pool_logits)
    pool_probs = pool_probs / pool_probs.sum(axis=-1, keepdims=True)
    return (pool_probs @ h).astype(np.float32)


def require_torch() -> None:
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch is required for Loom-Synth GPU inference/training. "
            "Install dependencies via `pip install -r python/loom_synth/requirements.txt` on a CUDA GPU host."
        )


def require_cuda(allow_cpu_for_tests: bool = False) -> Any:
    require_torch()
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu_for_tests:
        return torch.device("cpu")
    raise RuntimeError(
        "Loom-Synth v0.3 is GPU-only and requires a CUDA device (A100/L4/RTX 4090). "
        "No CUDA GPU detected (`torch.cuda.is_available() == False`)."
    )


@dataclass
class LoomSynthConfig:
    """Architecture & precision configuration (defaults to production 7B A100-80GB BF16)."""

    preset: str = DEFAULT_PRESET
    backbone_name: str = DEFAULT_BACKBONE_7B
    graph_d_model: int = 512
    graph_heads: int = 8
    graph_layers: int = 6
    num_soft_tokens: int = 64
    node_feat_dim: int = DEFAULT_NODE_FEAT_DIM
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    llm_hidden_dim: int = 3584  # overwritten dynamically from HF backbone.config.hidden_size
    dtype: str = "bf16"  # "bf16" (A100-80GB / L4 / RTX 4090) | "fp8" (RTX 4090 24GB fast inference)
    default_batch_g: int = 8

    def __post_init__(self) -> None:
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"unsupported dtype {self.dtype!r}; expected one of {VALID_DTYPES}")
        if self.graph_d_model % self.graph_heads != 0:
            raise ValueError(
                f"graph_d_model ({self.graph_d_model}) must be divisible by graph_heads ({self.graph_heads})"
            )
        if self.default_batch_g < 1 or self.default_batch_g > 32:
            raise ValueError(f"default_batch_g ({self.default_batch_g}) must be in [1, 32]")

    @classmethod
    def from_preset(cls, preset: str = DEFAULT_PRESET, **overrides: Any) -> LoomSynthConfig:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; expected one of {tuple(PRESETS)}")
        merged = dict(PRESETS[preset])
        for key, value in overrides.items():
            if value is not None:
                merged[key] = value
        return cls(**merged)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LoomSynthConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)


if HAS_TORCH:

    class SwiGLU(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
            super().__init__()
            self.w_gate = nn.Linear(in_dim, hidden_dim, bias=False)
            self.w_up = nn.Linear(in_dim, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, out_dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    class HeterogeneousGraphormerLayer(nn.Module):
        def __init__(self, d_model: int, num_heads: int, dropout: float = 0.05) -> None:
            super().__init__()
            assert d_model % num_heads == 0
            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            self.norm1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.dropout = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = SwiGLU(d_model, d_model * 4, d_model)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            # x: [B, N, D], attn_bias: [B, H, N, N]
            b, n, d = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, N, Dh]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + attn_bias
            weights = self.dropout(F.softmax(scores, dim=-1))
            out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(b, n, d)
            x = x + self.dropout(self.proj(out))
            x = x + self.dropout(self.ffn(self.norm2(x)))
            return x

    class LepGraphEncoder(nn.Module):
        """Permutation-equivariant Heterogeneous `.lep` Graphormer + SwiGLU soft-token projector."""

        def __init__(self, cfg: LoomSynthConfig) -> None:
            super().__init__()
            self.cfg = cfg
            d = cfg.graph_d_model
            self.node_type_emb = nn.Embedding(NUM_NODE_TYPES, d)
            self.node_feat_proj = nn.Linear(cfg.node_feat_dim, d)
            self.unsat_proj = nn.Linear(1, d)
            self.edge_type_bias = nn.Embedding(NUM_EDGE_TYPES, cfg.graph_heads)
            self.spd_bias = nn.Embedding(SPD_VOCAB, cfg.graph_heads)
            self.layers = nn.ModuleList(
                [HeterogeneousGraphormerLayer(d, cfg.graph_heads) for _ in range(cfg.graph_layers)]
            )
            self.final_norm = nn.LayerNorm(d)
            # Learned permutation-invariant cross-attention queries -> M structural soft-tokens.
            self.pool_queries = nn.Parameter(torch.randn(1, cfg.num_soft_tokens, d) * (d**-0.5))
            self.pool_attn = nn.MultiheadAttention(d, cfg.graph_heads, batch_first=True)
            self.soft_token_proj = SwiGLU(d, max(d * 2, cfg.llm_hidden_dim), cfg.llm_hidden_dim)

        def forward(
            self,
            node_types: torch.Tensor,
            node_feats: torch.Tensor,
            unsat_flags: torch.Tensor,
            edge_types: torch.Tensor,
            shortest_path: torch.Tensor,
        ) -> torch.Tensor:
            """Returns `[B, M, llm_hidden_dim]` structural soft-tokens."""
            h = (
                self.node_type_emb(node_types)
                + self.node_feat_proj(node_feats)
                + self.unsat_proj(unsat_flags)
            )
            # Edge & shortest-path structural biases: [B, N, N, H] -> [B, H, N, N].
            bias = self.edge_type_bias(edge_types) + self.spd_bias(shortest_path)
            bias = bias.permute(0, 3, 1, 2).contiguous()
            for layer in self.layers:
                h = layer(h, bias)
            h = self.final_norm(h)
            q = self.pool_queries.expand(h.size(0), -1, -1)
            pooled, _ = self.pool_attn(q, h, h, need_weights=False)
            return self.soft_token_proj(pooled)

        def encode_exported(self, graph: ExportedGraph, unsat_history: list[UnsatCore]) -> torch.Tensor:
            t = featurize_exported_graph(graph, unsat_history, feat_dim=self.cfg.node_feat_dim)
            device = self.pool_queries.device
            dtype = self.pool_queries.dtype
            return self.forward(
                torch.from_numpy(t.node_types).unsqueeze(0).to(device),
                torch.from_numpy(t.node_feats).unsqueeze(0).to(device=device, dtype=dtype),
                torch.from_numpy(t.unsat_flags).unsqueeze(0).to(device=device, dtype=dtype),
                torch.from_numpy(t.edge_types).unsqueeze(0).to(device),
                torch.from_numpy(t.shortest_path).unsqueeze(0).to(device),
            )

        def save_weights(self, path: Path) -> None:
            from safetensors.torch import save_file

            save_file(self.state_dict(), str(path))

        def load_weights(self, path: Path, device: Any) -> None:
            from safetensors.torch import load_file

            state = load_file(str(path), device=str(device))
            self.load_state_dict(state)

    def _apply_rtx4090_fp8_quantization(backbone: nn.Module) -> nn.Module:
        """Applies FP8 weight-only quantization (Ada Lovelace / RTX 4090) via torchao."""
        try:
            from torchao.quantization import float8_weight_only, quantize_

            quantize_(backbone, float8_weight_only())
            return backbone
        except ImportError as exc:
            raise RuntimeError(
                "FP8 RTX 4090 inference requires `torchao>=0.5.0` (`pip install torchao`). "
                "Alternatively launch with `--dtype bf16`."
            ) from exc

    class LoomSynthModel(nn.Module):
        """Unified GPU `.lep` Graph-Sequence Policy π_θ (Graphormer + 7B/3B LoRA Backbone)."""

        def __init__(
            self,
            cfg: LoomSynthConfig,
            checkpoint_dir: Path | None = None,
            allow_cpu_for_tests: bool = False,
            dtype_mode: str | None = None,
            for_inference: bool = False,
            gradient_checkpointing: bool = False,
        ) -> None:
            super().__init__()
            self.device = require_cuda(allow_cpu_for_tests=allow_cpu_for_tests)
            self.dtype_mode = dtype_mode or cfg.dtype
            if self.dtype_mode not in VALID_DTYPES:
                raise ValueError(f"unsupported dtype_mode {self.dtype_mode!r}; expected one of {VALID_DTYPES}")
            # Graph encoder and activations stay in BF16 on CUDA for exact structural attention.
            self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.cfg = cfg

            from peft import LoraConfig, PeftModel, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name, trust_remote_code=True)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            merged_dir = checkpoint_dir / "merged_backbone" if checkpoint_dir is not None else None
            backbone_src = str(merged_dir) if (merged_dir is not None and merged_dir.is_dir()) else cfg.backbone_name

            base = AutoModelForCausalLM.from_pretrained(
                backbone_src,
                torch_dtype=self.dtype,
                trust_remote_code=True,
            ).to(self.device)
            cfg.llm_hidden_dim = int(base.config.hidden_size)

            if merged_dir is not None and merged_dir.is_dir():
                self.backbone = base
            elif checkpoint_dir is not None and (checkpoint_dir / "lora_adapter").is_dir():
                peft_model = PeftModel.from_pretrained(base, str(checkpoint_dir / "lora_adapter"))
                if for_inference and self.dtype_mode == "fp8":
                    # Merge LoRA into base linear layers before FP8 weight-only quantization on RTX 4090.
                    self.backbone = peft_model.merge_and_unload()
                else:
                    self.backbone = peft_model
            else:
                lora_cfg = LoraConfig(
                    r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.backbone = get_peft_model(base, lora_cfg)

            if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()

            if self.dtype_mode == "fp8":
                if not for_inference:
                    raise RuntimeError("dtype='fp8' is for RTX 4090 inference; train with dtype='bf16'.")
                self.backbone = _apply_rtx4090_fp8_quantization(self.backbone)

            self.graph_encoder = LepGraphEncoder(cfg).to(device=self.device, dtype=self.dtype)
            if checkpoint_dir is not None and (checkpoint_dir / "graph_encoder.safetensors").is_file():
                self.graph_encoder.load_weights(checkpoint_dir / "graph_encoder.safetensors", self.device)

            # LRU cache of base soft-tokens for KV-prefix reuse across CEGIS rounds.
            self._prefix_cache: dict[str, torch.Tensor] = {}

        def save_checkpoint(self, out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            self.cfg.save(out_dir / "config.json")
            self.graph_encoder.save_weights(out_dir / "graph_encoder.safetensors")
            self.backbone.save_pretrained(str(out_dir / "lora_adapter"))

        def export_merged_checkpoint(self, out_dir: Path, target_dtype: str = "fp8") -> Path:
            """Merges LoRA weights into backbone for fast single-GPU RTX 4090 deployment."""
            out_dir.mkdir(parents=True, exist_ok=True)
            export_cfg = LoomSynthConfig(**asdict(self.cfg))
            export_cfg.dtype = target_dtype
            export_cfg.save(out_dir / "config.json")
            self.graph_encoder.save_weights(out_dir / "graph_encoder.safetensors")
            if hasattr(self.backbone, "merge_and_unload"):
                merged = self.backbone.merge_and_unload()
                merged.save_pretrained(str(out_dir / "merged_backbone"), safe_serialization=True)
            else:
                self.backbone.save_pretrained(str(out_dir / "merged_backbone"), safe_serialization=True)
            self.tokenizer.save_pretrained(str(out_dir / "merged_backbone"))
            return out_dir

        @torch.no_grad()
        def propose_batch(self, req: ProposeRequest) -> ProposeResponse:
            t0 = time.perf_counter()
            g_hash = req.graph.graph_hash()
            if not req.unsat_history and g_hash in self._prefix_cache:
                soft_tokens = self._prefix_cache[g_hash]
            else:
                soft_tokens = self.graph_encoder.encode_exported(req.graph, req.unsat_history)
                if not req.unsat_history:
                    if len(self._prefix_cache) >= 64:
                        self._prefix_cache.pop(next(iter(self._prefix_cache)))
                    self._prefix_cache[g_hash] = soft_tokens

            prompt = build_cegis_prompt(req.graph, req.goal, req.unsat_history)
            enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            text_embeds = self.backbone.get_input_embeddings()(enc.input_ids)
            prefix_embeds = torch.cat([soft_tokens, text_embeds], dim=1)
            prefix_mask = torch.ones(
                (1, prefix_embeds.size(1)), dtype=torch.long, device=self.device
            )

            # Expand to batch_g parallel rollouts on GPU.
            g = req.batch_g
            batched_embeds = prefix_embeds.expand(g, -1, -1).contiguous()
            batched_mask = prefix_mask.expand(g, -1).contiguous()

            grammar_mask = LambdaEvmGrammarMask(
                self.tokenizer,
                eos_token_id=self.tokenizer.eos_token_id,
                prompt_len=0,
            )

            gen = self.backbone.generate(
                inputs_embeds=batched_embeds,
                attention_mask=batched_mask,
                max_new_tokens=req.max_new_tokens,
                do_sample=req.temperature > 0.0,
                temperature=max(req.temperature, 1e-4),
                top_p=req.top_p,
                logits_processor=[grammar_mask],
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

            # Compute exact per-sequence logprobs & parse valid λ_EVM skeletons.
            seq_ids = gen.sequences
            step_scores = gen.scores
            skeletons: list[dict[str, Any]] = []
            sources: list[str] = []
            logprobs: list[float] = []
            seen: set[str] = set()

            goal_dict = req.goal.model_dump(exclude_none=True)
            for i in range(g):
                text = self.tokenizer.decode(seq_ids[i], skip_special_tokens=True).strip()
                lp = 0.0
                for step_t, sc in enumerate(step_scores):
                    if step_t >= seq_ids.size(1):
                        break
                    tok_id = int(seq_ids[i, step_t].item())
                    lp += float(F.log_softmax(sc[i], dim=-1)[tok_id].item())
                try:
                    prog = parse_skeleton(text)
                    canon = prog.to_source()
                    if canon not in seen:
                        seen.add(canon)
                        skeletons.append(prog.to_json_dict(goal=goal_dict))
                        sources.append(canon)
                        logprobs.append(lp)
                except SkeletonParseError:
                    continue

            return ProposeResponse(
                skeletons=skeletons,
                skeleton_sources=sources,
                logprobs=logprobs,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
else:

    class LepGraphEncoder:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            require_torch()

    class LoomSynthModel:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            require_torch()
