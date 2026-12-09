"""FastAPI / Uvicorn GPU inference server (`loom-synth-serve`) for Loom-Synth v0.3.

Optimized for local RTX 4090 (24 GB, `--dtype fp8|bf16 --batch-g 8..16`) and A100/L4 GPUs.
Exposes:
  - `GET /health`: device, precision (`bf16`|`fp8`), preset, batch capacity, and KV-prefix cache stats.
  - `POST /propose`: batched grammar-masked λ_EVM skeleton proposal for Rust `crates/cegis`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Protocol

try:
    from fastapi import FastAPI, HTTPException

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - CPU harvester hosts without FastAPI
    HAS_FASTAPI = False
    FastAPI = Any  # type: ignore[misc,assignment]
    HTTPException = RuntimeError  # type: ignore[misc,assignment]

from .grammar import SkeletonParseError, SkeletonProgram, parse_skeleton
from .model import (
    DEFAULT_PRESET,
    HAS_TORCH,
    PRESETS,
    VALID_DTYPES,
    LoomSynthConfig,
    LoomSynthModel,
)
from .schema import ProposeRequest, ProposeResponse


class SkeletonProposer(Protocol):
    """Abstract proposer interface (real CUDA `LoomSynthModel` in production; injectable in tests)."""

    model_name: str
    device_name: str
    dtype_mode: str
    default_batch_g: int

    def propose_batch(self, req: ProposeRequest) -> ProposeResponse: ...

    def cache_size(self) -> int: ...


class GpuProposerAdapter:
    """Thin wrapper around `LoomSynthModel` enforcing CUDA execution & strict λ_EVM output."""

    def __init__(self, model: LoomSynthModel, default_batch_g: int = 8) -> None:
        self.model = model
        self.model_name = model.cfg.backbone_name
        self.device_name = str(model.device)
        self.dtype_mode = model.dtype_mode
        self.default_batch_g = default_batch_g

    def propose_batch(self, req: ProposeRequest) -> ProposeResponse:
        return self.model.propose_batch(req)

    def cache_size(self) -> int:
        return len(self.model._prefix_cache)


def resolve_server_config(
    preset: str = DEFAULT_PRESET,
    checkpoint: Path | None = None,
    backbone: str | None = None,
    dtype: str | None = None,
    batch_g: int = 8,
) -> LoomSynthConfig:
    """Builds validated server config from checkpoint or preset + CLI overrides (CPU-testable)."""
    if batch_g < 1 or batch_g > 32:
        raise ValueError(f"--batch-g ({batch_g}) must be in [1, 32] (recommended 8..16 on RTX 4090)")
    if dtype is not None and dtype not in VALID_DTYPES:
        raise ValueError(f"--dtype ({dtype!r}) must be one of {VALID_DTYPES}")

    if checkpoint is not None and (checkpoint / "config.json").is_file():
        cfg = LoomSynthConfig.load(checkpoint / "config.json")
        if backbone is not None:
            cfg.backbone_name = backbone
        if dtype is not None:
            cfg.dtype = dtype
        cfg.default_batch_g = batch_g
        return cfg

    return LoomSynthConfig.from_preset(
        preset,
        backbone_name=backbone,
        dtype=dtype,
        default_batch_g=batch_g,
    )


def create_app(proposer: SkeletonProposer, max_batch_g: int = 16) -> FastAPI:
    if not HAS_FASTAPI:
        raise RuntimeError("FastAPI is required to create the HTTP app")
    app = FastAPI(
        title="Loom-Synth v0.3 GPU Neural CEGIS Server",
        version="0.3.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.3.0",
            "device": proposer.device_name,
            "model_name": proposer.model_name,
            "dtype": getattr(proposer, "dtype_mode", "bf16"),
            "default_batch_g": getattr(proposer, "default_batch_g", 8),
            "max_batch_g": max_batch_g,
            "torch_available": HAS_TORCH,
            "graph_cache_entries": proposer.cache_size(),
        }

    @app.post("/propose", response_model=ProposeResponse)
    def propose(req: ProposeRequest) -> ProposeResponse:
        t0 = time.perf_counter()
        eff_batch_g = min(max(1, req.batch_g), max_batch_g)
        eff_req = req if eff_batch_g == req.batch_g else req.model_copy(update={"batch_g": eff_batch_g})
        try:
            resp = proposer.propose_batch(eff_req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"GPU proposal failed: {exc}") from exc

        # Strictly verify every returned skeleton conforms to λ_EVM grammar before returning.
        valid_skeletons: list[dict[str, Any]] = []
        valid_sources: list[str] = []
        valid_lps: list[float] = []
        goal_dict = req.goal.model_dump(exclude_none=True)
        srcs = resp.skeleton_sources or [""] * len(resp.skeletons)
        for sk, src, lp in zip(resp.skeletons, srcs, resp.logprobs):
            try:
                parsed = parse_skeleton(src) if src else SkeletonProgram.from_json_dict(sk)
                valid_skeletons.append(parsed.to_json_dict(goal=goal_dict))
                valid_sources.append(parsed.to_source())
                valid_lps.append(float(lp))
            except SkeletonParseError:
                continue

        return ProposeResponse(
            skeletons=valid_skeletons,
            logprobs=valid_lps,
            latency_ms=resp.latency_ms if resp.latency_ms > 0 else (time.perf_counter() - t0) * 1000.0,
            skeleton_sources=valid_sources,
        )

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Loom-Synth v0.3 GPU Neural CEGIS inference server")
    parser.add_argument(
        "--preset",
        type=str,
        choices=tuple(PRESETS),
        default=DEFAULT_PRESET,
        help="Model architecture preset (default: prod-7b-a100; use rtx4090-7b-fp8 or smoke-3b-l4)",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to saved loom-synth checkpoint dir")
    parser.add_argument("--backbone", type=str, default=None, help="Optional HF backbone override")
    parser.add_argument(
        "--dtype",
        type=str,
        choices=VALID_DTYPES,
        default=None,
        help="GPU weight precision: bf16 (default on A100/L4) or fp8 (RTX 4090 24GB fast inference)",
    )
    parser.add_argument(
        "--batch-g",
        type=int,
        default=8,
        help="Default/target parallel GPU rollout batch size G (8..16 recommended on RTX 4090)",
    )
    parser.add_argument("--max-batch-g", type=int, default=16, help="Hard upper cap on batch_g per request")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = resolve_server_config(
        preset=args.preset,
        checkpoint=args.checkpoint,
        backbone=args.backbone,
        dtype=args.dtype,
        batch_g=args.batch_g,
    )
    model = LoomSynthModel(
        cfg,
        checkpoint_dir=args.checkpoint,
        allow_cpu_for_tests=False,
        dtype_mode=cfg.dtype,
        for_inference=True,
    )
    app = create_app(GpuProposerAdapter(model, default_batch_g=cfg.default_batch_g), max_batch_g=args.max_batch_g)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
