"""Stage 1 BF16 / LoRA SFT trainer jointly optimizing LepGraphEncoder + LLM LoRA.

Default production preset (`prod-7b-a100`):
  - Backbone: `Qwen/Qwen2.5-Coder-7B-Instruct` (BF16, A100-80GB)
  - LoRA: `r=64, alpha=128`
  - Graphormer: 6-layer `LepGraphEncoder`, `d_model=512`, `num_soft_tokens=64`
Smoke preset (`--preset smoke-3b-l4`):
  - Backbone: `Qwen/Qwen2.5-Coder-3B-Instruct` (BF16, L4-24GB)
  - LoRA: `r=32, alpha=64`
  - Graphormer: 4-layer `LepGraphEncoder`, `d_model=256`, `num_soft_tokens=32`

Masks prompt tokens (`-100`) so cross-entropy loss is applied strictly over target λ_EVM tokens.
Saves `graph_encoder.safetensors`, `lora_adapter/`, and `config.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .model import (
    DEFAULT_PRESET,
    HAS_TORCH,
    PRESETS,
    LoomSynthConfig,
    LoomSynthModel,
    build_cegis_prompt,
    require_cuda,
)
from .schema import ExportedGraph, GoalSpec, UnsatCore


def load_sft_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            records.append(json.loads(line))
    return records


def find_latest_checkpoint(out_dir: Path) -> Path | None:
    """Returns the highest-step `ckpt-<N>` directory inside `out_dir`, if any."""
    if not out_dir.is_dir():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        if p.is_dir() and p.name.startswith("ckpt-"):
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def resolve_sft_config(
    preset: str = DEFAULT_PRESET,
    resume_from: Path | None = None,
    backbone: str | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    graph_layers: int | None = None,
    graph_d_model: int | None = None,
    num_soft_tokens: int | None = None,
) -> LoomSynthConfig:
    """Resolves `LoomSynthConfig` from resume checkpoint or preset + CLI overrides."""
    if resume_from is not None and (resume_from / "config.json").is_file():
        return LoomSynthConfig.load(resume_from / "config.json")
    eff_alpha = lora_alpha if lora_alpha is not None else (lora_r * 2 if lora_r is not None else None)
    return LoomSynthConfig.from_preset(
        preset,
        backbone_name=backbone,
        lora_r=lora_r,
        lora_alpha=eff_alpha,
        graph_layers=graph_layers,
        graph_d_model=graph_d_model,
        num_soft_tokens=num_soft_tokens,
        dtype="bf16",
    )


def train_sft(
    dataset_path: Path,
    out_dir: Path,
    preset: str = DEFAULT_PRESET,
    backbone: str | None = None,
    resume_from: Path | None = None,
    auto_resume: bool = False,
    epochs: int = 2,
    grad_accum: int = 16,
    lr_lora: float = 2e-5,
    lr_graph: float = 1e-4,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    graph_layers: int | None = None,
    graph_d_model: int | None = None,
    num_soft_tokens: int | None = None,
    gradient_checkpointing: bool = True,
    save_every: int = 250,
    max_steps: int = 0,
) -> Path:
    """Runs Stage 1 BF16 SFT on a CUDA GPU and saves final checkpoint into `out_dir`."""
    device = require_cuda(allow_cpu_for_tests=False)
    assert HAS_TORCH
    import torch

    records = load_sft_records(dataset_path)
    if not records:
        raise ValueError(f"empty SFT dataset: {dataset_path}")

    if resume_from is None and auto_resume:
        resume_from = find_latest_checkpoint(out_dir)

    cfg = resolve_sft_config(
        preset=preset,
        resume_from=resume_from,
        backbone=backbone,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        graph_layers=graph_layers,
        graph_d_model=graph_d_model,
        num_soft_tokens=num_soft_tokens,
    )

    model = LoomSynthModel(
        cfg,
        checkpoint_dir=resume_from,
        allow_cpu_for_tests=False,
        dtype_mode="bf16",
        for_inference=False,
        gradient_checkpointing=gradient_checkpointing,
    )
    model.train()

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.graph_encoder.parameters()), "lr": lr_graph, "weight_decay": 0.01},
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": lr_lora,
                "weight_decay": 0.01,
            },
        ]
    )

    total_opt_steps = max(1, (len(records) * epochs) // max(1, grad_accum))
    if max_steps > 0:
        total_opt_steps = min(total_opt_steps, max_steps)

    def lr_lambda(step: int) -> float:
        warmup = max(1, int(0.05 * total_opt_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_opt_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "sft_metrics.jsonl"

    global_step = 0
    if resume_from is not None and resume_from.name.startswith("ckpt-"):
        try:
            global_step = int(resume_from.name.split("-", 1)[1])
        except ValueError:
            global_step = 0

    accum_loss = 0.0
    micro = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        for rec in records:
            graph = ExportedGraph.model_validate(rec["graph"])
            goal = GoalSpec.model_validate(rec["goal"])
            unsat_hist = [UnsatCore.model_validate(u) for u in rec.get("unsat_history", [])]

            prompt = build_cegis_prompt(graph, goal, unsat_hist)
            target = rec["target_source"].strip() + (model.tokenizer.eos_token or "")

            p_ids = model.tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids.to(device)
            t_ids = model.tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            full_ids = torch.cat([p_ids, t_ids], dim=1)

            soft_tokens = model.graph_encoder.encode_exported(graph, unsat_hist)  # [1, M, D]
            text_embeds = model.backbone.get_input_embeddings()(full_ids)
            inputs_embeds = torch.cat([soft_tokens, text_embeds], dim=1)

            m = soft_tokens.size(1)
            ignore_prefix = torch.full((1, m + p_ids.size(1)), -100, dtype=torch.long, device=device)
            labels = torch.cat([ignore_prefix, t_ids], dim=1)
            attn_mask = torch.ones((1, inputs_embeds.size(1)), dtype=torch.long, device=device)

            out = model.backbone(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
            loss = out.loss / float(grad_accum)
            loss.backward()
            accum_loss += float(loss.item())
            micro += 1

            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                metric = {
                    "step": global_step,
                    "epoch": epoch,
                    "preset": cfg.preset,
                    "backbone": cfg.backbone_name,
                    "loss": round(accum_loss, 5),
                    "lr_lora": scheduler.get_last_lr()[1],
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(metric) + "\n")
                if global_step % 20 == 0 or global_step == 1:
                    print(f"[SFT {cfg.preset} step={global_step}/{total_opt_steps}] loss={accum_loss:.4f}")
                accum_loss = 0.0

                if save_every > 0 and global_step % save_every == 0:
                    model.save_checkpoint(out_dir / f"ckpt-{global_step}")
                if max_steps > 0 and global_step >= max_steps:
                    break
        if max_steps > 0 and global_step >= max_steps:
            break

    model.save_checkpoint(out_dir)
    print(f"[SFT DONE] saved checkpoint ({cfg.preset}, {cfg.backbone_name}) to {out_dir}")
    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 BF16/LoRA SFT for Loom-Synth v0.3")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--preset",
        type=str,
        choices=tuple(PRESETS),
        default=DEFAULT_PRESET,
        help="Production 7B A100-80GB default (prod-7b-a100) or L4 3B smoke preset (smoke-3b-l4)",
    )
    p.add_argument("--backbone", type=str, default=None, help="Optional HF backbone override")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--auto-resume", action="store_true", help="Resume from latest ckpt-* in --out if present")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr-lora", type=float, default=2e-5)
    p.add_argument("--lr-graph", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--graph-layers", type=int, default=None)
    p.add_argument("--graph-d-model", type=int, default=None)
    p.add_argument("--soft-tokens", type=int, default=None)
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--max-steps", type=int, default=0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    train_sft(
        dataset_path=args.dataset,
        out_dir=args.out,
        preset=args.preset,
        backbone=args.backbone,
        resume_from=args.resume,
        auto_resume=args.auto_resume,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        lr_lora=args.lr_lora,
        lr_graph=args.lr_graph,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        graph_layers=args.graph_layers,
        graph_d_model=args.graph_d_model,
        num_soft_tokens=args.soft_tokens,
        gradient_checkpointing=not args.no_grad_ckpt,
        save_every=args.save_every,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
