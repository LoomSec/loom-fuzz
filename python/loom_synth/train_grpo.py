"""Stage 2 Pure Binary GRPO (RLVR) trainer backed by Rust `loom-fuzz eval-cegis`.

Production defaults (`prod-7b-a100`):
  - 7B BF16 policy + frozen SFT reference on A100-80GB, `G=8` rollouts per multi-contract task
  - Smoke preset (`--preset smoke-3b-l4`) supported seamlessly via SFT checkpoint `config.json`
  - Automatic checkpoint resume (`--auto-resume`) for multi-session Colab A100 runs

Reward semantics (docs/neural-cegis.md §6.2):
  R(σ_i) = 1.0  iff  verdict == "sat_confirmed"  (SMT SAT + revm + oracle confirmed)
  R(σ_i) = 0.0  otherwise ("unsat" | "sat_spurious" | "invalid")

Group-relative advantage:
  A_i = (r_i - mean(r)) / (std(r) + eps)  if std(r) > 1e-8 else 0.0
Zero variance groups (e.g. true false-positive contracts where all G rollouts are UNSAT)
yield strictly zero gradient and never pollute the policy weights.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Sequence

from .grammar import SkeletonParseError, parse_skeleton
from .model import (
    DEFAULT_PRESET,
    HAS_TORCH,
    PRESETS,
    LoomSynthConfig,
    LoomSynthModel,
    build_cegis_prompt,
    require_cuda,
)
from .schema import EvalCegisRequest, EvalCegisResult, ExportedGraph, GoalSpec, ProposeRequest
from .train_sft import find_latest_checkpoint


def compute_grpo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Computes exact GRPO group-relative advantages with strict zero-variance suppression."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / float(n)
    var = sum((r - mean) ** 2 for r in rewards) / float(n)
    std = math.sqrt(var)
    if std < 1e-8:
        # Strict zero gradient on all-zero (false positive) or all-one groups.
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


def build_eval_cegis_command(
    loom_fuzz_bin: Path,
    item: dict[str, Any],
    *,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
    default_rpc_url: str | None = None,
    manifest_base_dir: Path | None = None,
) -> list[str]:
    """Builds Rust `loom-fuzz eval-cegis` CLI command supporting both offline-cached and live-RPC GRPO.

    Never requires `item["rpc_url"]`: when `fork_block` is present, always emits
    `--fork --fork-block <blk>` plus `--fork-cache-dir` / `--lep-cache-dir` so Colab GRPO
    runs 100% offline from Machine A's `block_<N>.json` disk cache!
    """
    eval_cmd = [str(loom_fuzz_bin), "eval-cegis"]
    has_manifest = False
    if item.get("manifest_path"):
        mp = Path(str(item["manifest_path"]))
        if not mp.is_absolute() and not mp.is_file() and manifest_base_dir is not None:
            candidate = manifest_base_dir / mp
            if candidate.is_file() or not mp.exists():
                mp = candidate
        eval_cmd += ["--manifest", str(mp)]
        has_manifest = True
    elif item.get("lep_path"):
        eval_cmd += ["--shard", str(item["lep_path"])]
    if item.get("address") and not has_manifest:
        eval_cmd += ["--contract-addr", str(item["address"])]

    fork_block = item.get("fork_block")
    eff_rpc = item.get("rpc_url") or default_rpc_url
    eff_fork_cache = fork_cache_dir or (Path(item["fork_cache_dir"]) if item.get("fork_cache_dir") else None)
    eff_lep_cache = lep_cache_dir or (Path(item["lep_cache_dir"]) if item.get("lep_cache_dir") else None)

    if fork_block is not None:
        eval_cmd += ["--fork", "--fork-block", str(fork_block)]
        if eff_rpc:
            eval_cmd += ["--fork-url", str(eff_rpc)]
    if eff_fork_cache is not None:
        eval_cmd += ["--fork-cache-dir", str(eff_fork_cache)]
    if eff_lep_cache is not None:
        eval_cmd += ["--lep-cache-dir", str(eff_lep_cache)]
    return eval_cmd


def evaluate_cegis_batch(
    eval_cmd: list[str],
    requests: list[EvalCegisRequest],
    timeout_secs: int = 120,
) -> list[EvalCegisResult]:
    """Invokes Rust `loom-fuzz eval-cegis` over JSONL stdin -> stdout and parses exact verdicts."""
    if not requests:
        return []
    stdin_payload = "\n".join(r.model_dump_json(exclude_none=True) for r in requests) + "\n"
    proc = subprocess.run(
        eval_cmd,
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
    by_id: dict[str, EvalCegisResult] = {}
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            res = EvalCegisResult.model_validate_json(s)
            by_id[res.id] = res
        except Exception:
            continue

    ordered: list[EvalCegisResult] = []
    for req in requests:
        if req.id in by_id:
            res = by_id[req.id]
            # Enforce pure binary reward contract even if caller omits reward field.
            res.reward = 1.0 if res.verdict == "sat_confirmed" else 0.0
            ordered.append(res)
        else:
            ordered.append(EvalCegisResult(id=req.id, verdict="invalid", reward=0.0))
    return ordered


def train_grpo(
    corpus_jsonl: Path,
    sft_checkpoint: Path,
    out_dir: Path,
    loom_fuzz_bin: Path,
    preset: str = DEFAULT_PRESET,
    resume_from: Path | None = None,
    auto_resume: bool = False,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
    rpc_url: str | None = None,
    group_size: int = 8,
    epochs: int = 1,
    lr_lora: float = 5e-6,
    lr_graph: float = 2e-5,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    temperature: float = 0.8,
    gradient_checkpointing: bool = True,
    save_every: int = 50,
    max_steps: int = 0,
) -> Path:
    """Runs Stage 2 pure binary GRPO (RLVR) on a CUDA GPU against Rust `loom-fuzz eval-cegis`."""
    device = require_cuda(allow_cpu_for_tests=False)
    assert HAS_TORCH
    import torch
    import torch.nn.functional as F

    tasks = [json.loads(l) for l in corpus_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not tasks:
        raise ValueError(f"empty GRPO task corpus: {corpus_jsonl}")

    if resume_from is None and auto_resume:
        resume_from = find_latest_checkpoint(out_dir)

    cfg_path = sft_checkpoint / "config.json"
    cfg = LoomSynthConfig.load(cfg_path) if cfg_path.is_file() else LoomSynthConfig.from_preset(preset)
    policy_ckpt = resume_from if resume_from is not None else sft_checkpoint

    policy = LoomSynthModel(
        cfg,
        checkpoint_dir=policy_ckpt,
        allow_cpu_for_tests=False,
        dtype_mode="bf16",
        for_inference=False,
        gradient_checkpointing=gradient_checkpointing,
    )
    ref_policy = LoomSynthModel(
        cfg,
        checkpoint_dir=sft_checkpoint,
        allow_cpu_for_tests=False,
        dtype_mode="bf16",
        for_inference=True,
    )
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(policy.graph_encoder.parameters()), "lr": lr_graph, "weight_decay": 0.01},
            {
                "params": [p for p in policy.backbone.parameters() if p.requires_grad],
                "lr": lr_lora,
                "weight_decay": 0.01,
            },
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "grpo_metrics.jsonl"
    step = 0
    if resume_from is not None and resume_from.name.startswith("ckpt-"):
        try:
            step = int(resume_from.name.split("-", 1)[1])
        except ValueError:
            step = 0

    for epoch in range(epochs):
        for item in tasks:
            graph = ExportedGraph.model_validate(item["graph"])
            goal = GoalSpec.model_validate(item["goal"])

            policy.eval()
            prop = policy.propose_batch(
                ProposeRequest(
                    graph=graph,
                    goal=goal,
                    unsat_history=[],
                    batch_g=group_size,
                    temperature=temperature,
                )
            )
            if not prop.skeletons:
                continue

            eval_cmd = build_eval_cegis_command(
                loom_fuzz_bin,
                item,
                fork_cache_dir=fork_cache_dir,
                lep_cache_dir=lep_cache_dir,
                default_rpc_url=rpc_url,
                manifest_base_dir=corpus_jsonl.parent,
            )
            reqs = [
                EvalCegisRequest(id=f"s{i}", skeleton=sk, goal=goal)
                for i, sk in enumerate(prop.skeletons)
            ]
            results = evaluate_cegis_batch(eval_cmd, reqs)
            rewards = [r.reward for r in results]
            advantages = compute_grpo_advantages(rewards)

            # Skip zero-variance groups cleanly (zero gradient on all-UNSAT FPs or solved-all groups).
            if all(a == 0.0 for a in advantages):
                step += 1
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "step": step,
                                "epoch": epoch,
                                "preset": cfg.preset,
                                "num_contracts": len(graph.contracts),
                                "mean_reward": sum(rewards) / len(rewards),
                                "skipped_zero_var": True,
                            }
                        )
                        + "\n"
                    )
                if max_steps > 0 and step >= max_steps:
                    break
                continue

            # Policy gradient step over group rollouts with PPO clipping + KL to reference SFT policy.
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            prompt = build_cegis_prompt(graph, goal, [])
            p_ids = policy.tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids.to(device)
            total_loss = torch.tensor(0.0, device=device)

            for sk_src, old_lp, adv in zip(prop.skeleton_sources, prop.logprobs, advantages):
                if adv == 0.0:
                    continue
                try:
                    parse_skeleton(sk_src)
                except SkeletonParseError:
                    continue

                t_ids = policy.tokenizer(
                    sk_src + (policy.tokenizer.eos_token or ""),
                    add_special_tokens=False,
                    return_tensors="pt",
                ).input_ids.to(device)
                full_ids = torch.cat([p_ids, t_ids], dim=1)

                soft_tok = policy.graph_encoder.encode_exported(graph, [])
                emb = torch.cat([soft_tok, policy.backbone.get_input_embeddings()(full_ids)], dim=1)
                logits = policy.backbone(inputs_embeds=emb).logits
                shift_start = soft_tok.size(1) + p_ids.size(1) - 1
                target_logits = logits[:, shift_start : shift_start + t_ids.size(1), :]
                logp_toks = F.log_softmax(target_logits, dim=-1)
                new_lp = logp_toks.gather(-1, t_ids.unsqueeze(-1)).squeeze(-1).sum()

                with torch.no_grad():
                    ref_soft = ref_policy.graph_encoder.encode_exported(graph, [])
                    ref_emb = torch.cat([ref_soft, ref_policy.backbone.get_input_embeddings()(full_ids)], dim=1)
                    ref_logits = ref_policy.backbone(inputs_embeds=ref_emb).logits
                    ref_target = ref_logits[:, shift_start : shift_start + t_ids.size(1), :]
                    ref_lp = F.log_softmax(ref_target, dim=-1).gather(-1, t_ids.unsqueeze(-1)).squeeze(-1).sum()

                ratio = torch.exp(new_lp - torch.tensor(old_lp, device=device, dtype=new_lp.dtype))
                adv_t = torch.tensor(adv, device=device, dtype=new_lp.dtype)
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                surrogate = torch.minimum(ratio * adv_t, clipped)
                kl = new_lp - ref_lp
                total_loss = total_loss + (-surrogate + kl_beta * kl) / float(len(advantages))

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            step += 1

            rec = {
                "step": step,
                "epoch": epoch,
                "preset": cfg.preset,
                "num_contracts": len(graph.contracts),
                "loss": round(float(total_loss.item()), 5),
                "mean_reward": round(sum(rewards) / len(rewards), 4),
                "confirmed_in_group": sum(1 for r in rewards if r > 0.5),
            }
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(f"[GRPO {cfg.preset} step={step}] loss={rec['loss']:.4f} mean_r={rec['mean_reward']:.2f}")

            if save_every > 0 and step % save_every == 0:
                policy.save_checkpoint(out_dir / f"ckpt-{step}")
            if max_steps > 0 and step >= max_steps:
                break
        if max_steps > 0 and step >= max_steps:
            break

    policy.save_checkpoint(out_dir)
    print(f"[GRPO DONE] saved RLVR checkpoint ({cfg.preset}) to {out_dir}")
    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 Pure Binary GRPO (RLVR) trainer for Loom-Synth v0.3")
    p.add_argument("--corpus", type=Path, required=True, help="Quarantined multi-contract mainnet tasks JSONL")
    p.add_argument("--sft-ckpt", type=Path, required=True, help="Stage 1 SFT checkpoint directory")
    p.add_argument("--out", type=Path, required=True, help="Output GRPO checkpoint directory")
    p.add_argument("--loom-fuzz-bin", type=Path, default=Path("target/release/loom-fuzz"))
    p.add_argument("--preset", type=str, choices=tuple(PRESETS), default=DEFAULT_PRESET)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--auto-resume", action="store_true", help="Resume from latest ckpt-* in --out if present")
    p.add_argument("--fork-cache-dir", type=Path, default=None, help="Offline block_<N>.json fork cache directory")
    p.add_argument("--lep-cache-dir", type=Path, default=None, help="Codehash .lep cache directory")
    p.add_argument("--rpc-url", type=str, default=None, help="Optional live RPC URL override (not needed offline)")
    p.add_argument("--group-size", type=int, default=8, help="GRPO group rollout count G (default: 8)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr-lora", type=float, default=5e-6)
    p.add_argument("--lr-graph", type=float, default=2e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    train_grpo(
        corpus_jsonl=args.corpus,
        sft_checkpoint=args.sft_ckpt,
        out_dir=args.out,
        loom_fuzz_bin=args.loom_fuzz_bin,
        preset=args.preset,
        resume_from=args.resume,
        auto_resume=args.auto_resume,
        fork_cache_dir=args.fork_cache_dir,
        lep_cache_dir=args.lep_cache_dir,
        rpc_url=args.rpc_url,
        group_size=args.group_size,
        epochs=args.epochs,
        lr_lora=args.lr_lora,
        lr_graph=args.lr_graph,
        kl_beta=args.kl_beta,
        temperature=args.temperature,
        gradient_checkpointing=not args.no_grad_ckpt,
        save_every=args.save_every,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
