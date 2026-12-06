#!/usr/bin/env python3
"""Resumable batch groundtruth evaluation harness for loom-fuzz over DeFiHackLabs.

Runs `loom-fuzz run` (direct `.lep` shard or multi-contract `deployment.json` manifest
on live forked blocks with persistent disk caching), automatically verifies every
confirmed PoC with `loom-fuzz replay` and optionally `loom-fuzz exploit --fork`
(`forge test`), checkpoints every case to JSONL (`--resume` safe), and writes
per-family + per-case JSON and Markdown summary reports.

Zero third-party dependencies (Python >= 3.10 stdlib only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIN = DEFAULT_REPO / "target" / "release" / "loom-fuzz"
DEFAULT_ENV = DEFAULT_REPO / ".env"
DEFAULT_MANIFEST = Path("/tmp/loom-gt/eth_groundtruth.json")
DEFAULT_RESPONDER = "0x000000000000000000000000000000000000C0DE:responder-sender"


def load_env_file(path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in env:
                env[k] = v
    no_proxy = env.get("NO_PROXY") or env.get("no_proxy") or ""
    parts = [p.strip() for p in no_proxy.split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in parts:
            parts.append(host)
    merged = ",".join(parts)
    env["NO_PROXY"] = merged
    env["no_proxy"] = merged
    return env


def rpc_url_for_chain(chain: str, env: dict[str, str], override: str | None) -> str | None:
    if override:
        return override
    c = chain.lower()
    if c in ("mainnet", "eth", "ethereum"):
        return env.get("BLOCKMACHINE_RPC_URL")
    if c in ("polygon", "matic"):
        return env.get("BLOCKMACHINE_RPC_URL_POLYGON")
    return env.get(f"BLOCKMACHINE_RPC_URL_{c.upper()}")


def parse_existing_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "case_name" in rec:
                done[rec["case_name"]] = rec
        except json.JSONDecodeError:
            continue
    return done


def build_run_cmd(
    binary: Path,
    case: dict[str, Any],
    case_out: Path,
    case_cache: Path,
    rpc_url: str,
    api_key: str | None,
    args: argparse.Namespace,
) -> list[str]:
    cmd = [str(binary), "run"]

    manifest_path = case.get("manifest_path")
    num_contracts = int(case.get("num_contracts") or 1)
    if num_contracts > 1 and manifest_path and Path(manifest_path).is_file():
        cmd += ["--manifest", str(manifest_path)]
    else:
        shard_path = case.get("victim_lep_path") or case.get("lep_path")
        cmd += ["--shard", str(shard_path)]

    if case.get("address"):
        cmd += ["--contract-addr", str(case["address"])]

    family = case.get("family") or "all"
    cmd += ["--family", str(family)]

    if not args.all_selectors and case.get("selector"):
        cmd += ["--selector", str(case["selector"])]

    cmd += [
        "--fork-url",
        rpc_url,
        "--fork-block",
        str(case["fork_block"]),
        "--fork-cache-dir",
        str(case_cache),
        "--max-runs",
        str(args.max_runs),
        "--time-budget",
        str(args.time_budget),
        "--total-time-budget",
        str(args.total_time_budget),
        "--slice-ms",
        str(args.slice_ms),
        "--max-steps",
        str(args.max_steps),
        "--jobs",
        str(args.jobs),
        "--seed",
        str(args.seed),
        "--out",
        str(case_out),
    ]
    if api_key:
        cmd += ["--fork-api-key", api_key]
    if args.max_hits > 0:
        cmd += ["--max-hits", str(args.max_hits)]
    for dep in args.deploy:
        cmd += ["--deploy", dep]
    return cmd


def extract_shard_for_replay(case: dict[str, Any]) -> str:
    return str(case.get("lep_path") or case.get("victim_lep_path") or "")


def verify_target_args(case: dict[str, Any]) -> list[str]:
    manifest_path = case.get("manifest_path")
    num_contracts = int(case.get("num_contracts") or 1)
    if num_contracts > 1 and manifest_path and Path(manifest_path).is_file():
        return ["--manifest", str(manifest_path)]
    return ["--shard", extract_shard_for_replay(case)]


def run_subprocess(
    cmd: list[str],
    env: dict[str, str],
    timeout: int,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return -9, out, f"TIMEOUT after {timeout}s\n{err}", time.monotonic() - t0


def evaluate_case(
    case: dict[str, Any],
    binary: Path,
    out_root: Path,
    cache_root: Path,
    env: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    name = case["case_name"]
    chain = case.get("chain", "mainnet")
    family = case.get("family", "unknown")
    fork_block = case.get("fork_block")

    rpc_url = rpc_url_for_chain(chain, env, args.rpc_url)
    api_key = env.get("BLOCKMACHINE_API_KEY") or None

    base_record: dict[str, Any] = {
        "case_name": name,
        "chain": chain,
        "fork_block": fork_block,
        "address": case.get("address"),
        "selector": case.get("selector"),
        "family": family,
        "rule": case.get("rule"),
        "num_contracts": case.get("num_contracts", 1),
        "status": "error",
        "hits_total": 0,
        "confirmed_hits": 0,
        "unreachable_hits": 0,
        "inconclusive_hits": 0,
        "confirmed": False,
        "total_runs": 0,
        "exec_per_sec": 0.0,
        "coverage_pct": 0.0,
        "wall_secs": 0.0,
        "replay_checked": 0,
        "replay_passed": 0,
        "exploit_checked": 0,
        "exploit_passed": 0,
        "error": None,
        "poc_files": [],
    }

    if not rpc_url:
        base_record["status"] = "skipped_no_rpc"
        base_record["error"] = f"no RPC configured for chain {chain!r}"
        return base_record

    if not fork_block:
        base_record["status"] = "skipped_no_block"
        base_record["error"] = "missing fork_block"
        return base_record

    case_out = out_root / "cases" / name
    case_cache = cache_root / name
    case_out.mkdir(parents=True, exist_ok=True)
    case_cache.mkdir(parents=True, exist_ok=True)

    cmd = build_run_cmd(binary, case, case_out, case_cache, rpc_url, api_key, args)

    rc, stdout, stderr, elapsed = -1, "", "", 0.0
    for attempt in range(args.retries + 1):
        rc, stdout, stderr, elapsed = run_subprocess(cmd, env, args.case_timeout)
        combined = f"{stdout}\n{stderr}"
        is_rate_limit = ("-32029" in combined) or ("429" in combined and "rate" in combined.lower())
        if rc == 0 or not is_rate_limit or attempt == args.retries:
            break
        backoff = min(30, 5 * (attempt + 1))
        time.sleep(backoff)

    base_record["wall_secs"] = round(elapsed, 3)
    (case_out / "run.stdout.log").write_text(stdout, encoding="utf-8")
    (case_out / "run.stderr.log").write_text(stderr, encoding="utf-8")

    report_path = case_out / "report.json"
    if not report_path.is_file():
        base_record["status"] = "timeout" if rc == -9 else "error"
        tail = (stderr or stdout).strip().splitlines()[-5:]
        base_record["error"] = f"exit={rc}: " + " | ".join(tail)
        return base_record

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        base_record["status"] = "error"
        base_record["error"] = f"corrupt report.json: {exc}"
        return base_record

    counts = report.get("counts") or {}
    confirmed = int(counts.get("confirmed", 0))
    unreachable = int(counts.get("unreachable", 0))
    inconclusive = int(counts.get("inconclusive", 0))
    throughput = report.get("throughput") or {}
    cov = report.get("coverage") or {}

    base_record["hits_total"] = confirmed + unreachable + inconclusive
    base_record["confirmed_hits"] = confirmed
    base_record["unreachable_hits"] = unreachable
    base_record["inconclusive_hits"] = inconclusive
    base_record["confirmed"] = confirmed > 0
    base_record["total_runs"] = int(throughput.get("total_runs", 0))
    base_record["exec_per_sec"] = round(float(throughput.get("execs_per_sec", 0.0)), 1)
    base_record["coverage_pct"] = round(float(cov.get("percent", 0.0)), 2)
    base_record["status"] = (
        "confirmed"
        if confirmed > 0
        else ("zero_hits" if base_record["hits_total"] == 0 else "unconfirmed")
    )

    poc_files = sorted(case_out.glob("poc-*.json"))
    base_record["poc_files"] = [str(p) for p in poc_files]

    verify_args = verify_target_args(case)

    # Verify deterministic replay on confirmed PoCs (first N per case).
    if args.verify_replay and poc_files:
        for poc_path in poc_files[: args.max_verify_pocs]:
            rcmd = [
                str(binary),
                "replay",
                str(poc_path),
                *verify_args,
                "--fork-url",
                rpc_url,
                "--fork-block",
                str(fork_block),
            ]
            if api_key:
                rcmd += ["--fork-api-key", api_key]
            r_rc, r_out, r_err, _ = run_subprocess(rcmd, env, 90)
            base_record["replay_checked"] += 1
            if r_rc == 0:
                base_record["replay_passed"] += 1
            else:
                (case_out / f"replay-{poc_path.stem}.log").write_text(
                    f"rc={r_rc}\n{r_out}\n{r_err}", encoding="utf-8"
                )

    # Verify Foundry fork PoC compilation + `forge test` on first confirmed PoC.
    if args.verify_exploit and poc_files:
        poc_path = poc_files[0]
        exp_dir = case_out / f"exploit-{poc_path.stem}"
        ecmd = [
            str(binary),
            "exploit",
            str(poc_path),
            *verify_args,
            "--out",
            str(exp_dir),
            "--fork",
        ]
        e_rc, e_out, e_err, _ = run_subprocess(ecmd, env, 120)
        base_record["exploit_checked"] += 1
        if e_rc == 0:
            base_record["exploit_passed"] += 1
        else:
            (case_out / f"exploit-{poc_path.stem}.log").write_text(
                f"rc={e_rc}\n{e_out}\n{e_err}", encoding="utf-8"
            )

    return base_record


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_chain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_family[r["family"]].append(r)
        by_chain[r["chain"]].append(r)

    def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        evaluated = [r for r in rows if not r["status"].startswith("skipped")]
        confirmed = [r for r in evaluated if r["confirmed"]]
        errors = [r for r in evaluated if r["status"] in ("error", "timeout")]
        zero_hits = [r for r in evaluated if r["status"] == "zero_hits"]
        walls = [r["wall_secs"] for r in evaluated if r["wall_secs"] > 0]
        execs = [r["exec_per_sec"] for r in evaluated if r["exec_per_sec"] > 0]
        r_chk = sum(r["replay_checked"] for r in evaluated)
        r_ok = sum(r["replay_passed"] for r in evaluated)
        e_chk = sum(r["exploit_checked"] for r in evaluated)
        e_ok = sum(r["exploit_passed"] for r in evaluated)
        return {
            "total": len(rows),
            "evaluated": len(evaluated),
            "confirmed": len(confirmed),
            "recall_pct": round((len(confirmed) / len(evaluated) * 100.0), 2) if evaluated else 0.0,
            "confirmed_hits": sum(r["confirmed_hits"] for r in evaluated),
            "zero_hits": len(zero_hits),
            "errors": len(errors),
            "replay_checked": r_chk,
            "replay_passed": r_ok,
            "exploit_checked": e_chk,
            "exploit_passed": e_ok,
            "total_wall_secs": round(sum(walls), 2),
            "median_wall_secs": round(statistics.median(walls), 2) if walls else 0.0,
            "median_exec_per_sec": round(statistics.median(execs), 1) if execs else 0.0,
        }

    return {
        "overall": agg(records),
        "by_chain": {k: agg(v) for k, v in sorted(by_chain.items())},
        "by_family": {
            k: agg(v)
            for k, v in sorted(by_family.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        },
        "cases": sorted(records, key=lambda r: r["case_name"]),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    ov = summary["overall"]
    lines = [
        "# DeFiHackLabs Groundtruth Evaluation Summary",
        "",
        "## Overall",
        "",
        f"- **Evaluated**: `{ov['evaluated']} / {ov['total']}`",
        f"- **Confirmed**: **`{ov['confirmed']} / {ov['evaluated']} ({ov['recall_pct']}%)`** (`{ov['confirmed_hits']}` total confirmed hits)",
        f"- **Zero-hit / Error**: `{ov['zero_hits']}` zero-hit · `{ov['errors']}` error/timeout",
        f"- **Replay Parity**: `{ov['replay_passed']} / {ov['replay_checked']}`",
        f"- **Forge Fork PoC**: `{ov['exploit_passed']} / {ov['exploit_checked']}`",
        f"- **Timing / Throughput**: total `{ov['total_wall_secs']}s` · median `{ov['median_wall_secs']}s/case` · median `{ov['median_exec_per_sec']:,.1f} exec/s`",
        "",
        "## By Vulnerability Family",
        "",
        "| Family | Evaluated | Confirmed | Recall | Replay | Forge Fork | Median Wall | Median `exec/s` |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for fam, s in summary["by_family"].items():
        lines.append(
            f"| `{fam}` | {s['evaluated']} | **{s['confirmed']}** | {s['recall_pct']}% | "
            f"{s['replay_passed']}/{s['replay_checked']} | {s['exploit_passed']}/{s['exploit_checked']} | "
            f"{s['median_wall_secs']}s | {s['median_exec_per_sec']:,.1f} |"
        )

    lines += [
        "",
        "## By Chain",
        "",
        "| Chain | Evaluated | Confirmed | Recall | Replay | Forge Fork | Median Wall | Median `exec/s` |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for ch, s in summary["by_chain"].items():
        lines.append(
            f"| `{ch}` | {s['evaluated']} | **{s['confirmed']}** | {s['recall_pct']}% | "
            f"{s['replay_passed']}/{s['replay_checked']} | {s['exploit_passed']}/{s['exploit_checked']} | "
            f"{s['median_wall_secs']}s | {s['median_exec_per_sec']:,.1f} |"
        )

    lines += [
        "",
        "## Per-Case Results",
        "",
        "| Case | Chain | Block | Family | Status | Confirmed/Total | Wall | `exec/s` | Cov | Replay | Forge |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in summary["cases"]:
        lines.append(
            f"| `{r['case_name']}` | {r['chain']} | {r['fork_block']} | `{r['family']}` | "
            f"`{r['status']}` | {r['confirmed_hits']}/{r['hits_total']} | {r['wall_secs']}s | "
            f"{r['exec_per_sec']:,.1f} | {r['coverage_pct']}% | "
            f"{r['replay_passed']}/{r['replay_checked']} | {r['exploit_passed']}/{r['exploit_checked']} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable DeFiHackLabs groundtruth evaluator for loom-fuzz")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Groundtruth JSON manifest")
    p.add_argument(
        "--loom-fuzz-bin",
        "--bin",
        dest="bin",
        type=Path,
        default=DEFAULT_BIN,
        help="Path to loom-fuzz binary",
    )
    p.add_argument("--env-file", type=Path, default=DEFAULT_ENV, help=".env file with RPC credentials")
    p.add_argument("--rpc-url", type=str, default=None, help="Explicit RPC URL override")
    p.add_argument(
        "--out-dir",
        "--out",
        dest="out",
        type=Path,
        default=Path("/tmp/loom-gt-run"),
        help="Output directory",
    )
    p.add_argument(
        "--fork-cache-dir",
        "--cache-dir",
        dest="cache_dir",
        type=Path,
        default=Path("/tmp/loom-gt-cache"),
        help="Persistent fork cache directory",
    )
    p.add_argument(
        "--families",
        "--family",
        dest="family",
        action="append",
        default=[],
        help="Filter to specific family (repeatable or comma-separated)",
    )
    p.add_argument("--case", type=str, default=None, help="Regex filter on case_name")
    p.add_argument("--offset", type=int, default=0, help="Skip first N filtered cases")
    p.add_argument("--limit", type=int, default=0, help="Evaluate at most N cases (0 = all)")
    p.add_argument("--max-runs", type=int, default=20000, help="Max fuzz runs per hit")
    p.add_argument("--time-budget", type=int, default=15, help="Per-hit time budget in seconds")
    p.add_argument("--max-steps", type=int, default=2, help="Max transaction sequence length")
    p.add_argument("--max-hits", type=int, default=5, help="Max hits per case (0 = unlimited)")
    p.add_argument("--jobs", type=int, default=4, help="Worker threads per loom-fuzz run")
    p.add_argument("--workers", type=int, default=1, help="Concurrent cases (keep 1-2 for RPC CU limits)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    p.add_argument(
        "--total-time-budget",
        type=int,
        default=35,
        help="Global UCB1 interleaved bandit budget per case in seconds (passed as --total-time-budget; 0 = legacy per-hit budget)",
    )
    p.add_argument(
        "--slice-ms",
        type=int,
        default=500,
        help="Per-slice quantum in ms for UCB1 multi-target scheduling (passed as --slice-ms)",
    )
    p.add_argument(
        "--case-timeout",
        type=int,
        default=0,
        help="Hard wall-clock timeout per case in seconds (0 = auto: total_time_budget + 45)",
    )
    p.add_argument("--retries", type=int, default=2, help="Retries on RPC -32029 rate-limit")
    p.add_argument("--all-selectors", action="store_true", help="Do not pass --selector from manifest")
    p.add_argument("--deploy", action="append", default=None, help="Override --deploy specs (default responder-sender)")
    p.add_argument("--no-default-deploy", action="store_true", help="Do not inject default responder-sender")
    p.add_argument("--verify-replay", dest="verify_replay", action="store_true", help="Verify confirmed PoCs with loom-fuzz replay (default)")
    p.add_argument("--no-verify-replay", dest="verify_replay", action="store_false", help="Skip loom-fuzz replay")
    p.add_argument("--verify-exploit", action="store_true", help="Run loom-fuzz exploit --fork (forge test)")
    p.add_argument("--max-verify-pocs", type=int, default=2, help="Max confirmed PoCs to replay per case")
    p.add_argument("--resume", action="store_true", help="Skip cases already recorded in results.jsonl")
    p.add_argument("--retry-errors", action="store_true", help="With --resume, re-run error/timeout cases")
    p.add_argument("--dry-run", action="store_true", help="Validate manifest, shards, RPC routing, and CLI commands without executing")
    p.set_defaults(verify_replay=True)
    args = p.parse_args()
    if args.deploy is None:
        args.deploy = [] if args.no_default_deploy else [DEFAULT_RESPONDER]
    if args.case_timeout <= 0:
        if args.total_time_budget > 0:
            args.case_timeout = args.total_time_budget + 45
        else:
            hits_mult = args.max_hits if args.max_hits > 0 else 6
            args.case_timeout = max(args.time_budget + 30, args.time_budget * hits_mult + 45)
    # Expand comma-separated families.
    expanded_fams: list[str] = []
    for item in args.family:
        for part in item.split(","):
            part = part.strip()
            if part:
                expanded_fams.append(part)
    args.family = expanded_fams
    return args


def dry_run_validate(
    cases: list[dict[str, Any]],
    env: dict[str, str],
    args: argparse.Namespace,
) -> int:
    missing_shards: list[str] = []
    missing_manifests: list[str] = []
    missing_blocks: list[str] = []
    missing_rpcs: list[str] = []
    by_chain: dict[str, int] = defaultdict(int)
    by_family: dict[str, int] = defaultdict(int)
    multi_count = 0

    for c in cases:
        name = c["case_name"]
        chain = c.get("chain", "mainnet")
        family = c.get("family", "unknown")
        by_chain[chain] += 1
        by_family[family] += 1
        if not c.get("fork_block"):
            missing_blocks.append(name)
        rpc = rpc_url_for_chain(chain, env, args.rpc_url)
        if not rpc:
            missing_rpcs.append(f"{name} ({chain})")
        shard = c.get("victim_lep_path") or c.get("lep_path")
        if not shard or not Path(shard).is_file():
            missing_shards.append(f"{name}: {shard}")
        if int(c.get("num_contracts") or 1) > 1:
            multi_count += 1
            mp = c.get("manifest_path")
            if not mp or not Path(mp).is_file():
                missing_manifests.append(f"{name}: {mp}")
        # Validate command construction.
        build_run_cmd(
            args.bin,
            c,
            args.out / "cases" / name,
            args.cache_dir / name,
            rpc or "https://rpc.invalid",
            env.get("BLOCKMACHINE_API_KEY"),
            args,
        )

    print(
        f"[dry-run] manifest={args.manifest} cases={len(cases)} multi_contract={multi_count} "
        f"chains={dict(sorted(by_chain.items()))} families={len(by_family)}"
    )
    print(
        f"[dry-run] missing_shards={len(missing_shards)} missing_manifests={len(missing_manifests)} "
        f"missing_blocks={len(missing_blocks)} missing_rpcs={len(missing_rpcs)}"
    )
    if cases:
        sample = cases[0]
        sample_rpc = rpc_url_for_chain(sample.get("chain", "mainnet"), env, args.rpc_url) or "<none>"
        sample_cmd = build_run_cmd(
            args.bin,
            sample,
            args.out / "cases" / sample["case_name"],
            args.cache_dir / sample["case_name"],
            sample_rpc,
            "<REDACTED>" if env.get("BLOCKMACHINE_API_KEY") else None,
            args,
        )
        print(f"[dry-run] sample cmd: {' '.join(sample_cmd)}")

    if missing_shards or missing_manifests or missing_blocks or missing_rpcs:
        for label, items in [
            ("missing_shards", missing_shards),
            ("missing_manifests", missing_manifests),
            ("missing_blocks", missing_blocks),
            ("missing_rpcs", missing_rpcs),
        ]:
            if items:
                print(f"  {label}: {items[:5]}", file=sys.stderr)
        return 1
    print("[dry-run] OK: all cases validated cleanly.")
    return 0


def main() -> int:
    args = parse_args()
    if not args.bin.is_file():
        print(f"error: loom-fuzz binary not found at {args.bin}", file=sys.stderr)
        return 2
    if not args.manifest.is_file():
        print(f"error: manifest not found at {args.manifest}", file=sys.stderr)
        return 2

    env = load_env_file(args.env_file)
    all_cases: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))

    # Apply filters.
    filtered = all_cases
    if args.family:
        fams = {f.lower() for f in args.family}
        filtered = [c for c in filtered if str(c.get("family", "")).lower() in fams]
    if args.case:
        rx = re.compile(args.case, re.IGNORECASE)
        filtered = [c for c in filtered if rx.search(str(c.get("case_name", "")))]
    if args.offset > 0:
        filtered = filtered[args.offset :]
    if args.limit > 0:
        filtered = filtered[: args.limit]

    if args.dry_run:
        return dry_run_validate(filtered, env, args)

    args.out.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out / "results.jsonl"

    existing = parse_existing_jsonl(jsonl_path) if args.resume else {}
    todo: list[dict[str, Any]] = []
    for c in filtered:
        prev = existing.get(c["case_name"])
        if prev is not None:
            if args.retry_errors and prev.get("status") in ("error", "timeout"):
                todo.append(c)
            continue
        todo.append(c)

    print(
        f"[eval_groundtruth] manifest={args.manifest} selected={len(filtered)} "
        f"resumed={len(filtered) - len(todo)} todo={len(todo)} workers={args.workers} jobs={args.jobs}",
        flush=True,
    )

    records_by_name: dict[str, dict[str, Any]] = {
        c["case_name"]: existing[c["case_name"]]
        for c in filtered
        if c["case_name"] in existing and c not in todo
    }

    mode = "a" if args.resume and jsonl_path.is_file() else "w"
    with jsonl_path.open(mode, encoding="utf-8") as jf:
        if args.workers <= 1:
            for idx, case in enumerate(todo, 1):
                rec = evaluate_case(case, args.bin, args.out, args.cache_dir, env, args)
                records_by_name[rec["case_name"]] = rec
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                print(
                    f"[{idx}/{len(todo)}] {rec['case_name']} ({rec['family']}): "
                    f"{rec['status']} {rec['confirmed_hits']}/{rec['hits_total']} "
                    f"({rec['wall_secs']}s, {rec['exec_per_sec']:,.0f}/s, "
                    f"replay={rec['replay_passed']}/{rec['replay_checked']}, "
                    f"forge={rec['exploit_passed']}/{rec['exploit_checked']})",
                    flush=True,
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(evaluate_case, c, args.bin, args.out, args.cache_dir, env, args): c
                    for c in todo
                }
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    records_by_name[rec["case_name"]] = rec
                    jf.write(json.dumps(rec) + "\n")
                    jf.flush()
                    print(
                        f"[{idx}/{len(todo)}] {rec['case_name']} ({rec['family']}): "
                        f"{rec['status']} {rec['confirmed_hits']}/{rec['hits_total']} "
                        f"({rec['wall_secs']}s, {rec['exec_per_sec']:,.0f}/s, "
                        f"replay={rec['replay_passed']}/{rec['replay_checked']}, "
                        f"forge={rec['exploit_passed']}/{rec['exploit_checked']})",
                        flush=True,
                    )

    ordered = [records_by_name[c["case_name"]] for c in filtered if c["case_name"] in records_by_name]
    summary = summarize(ordered)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(summary)
    (args.out / "SUMMARY.md").write_text(md, encoding="utf-8")

    ov = summary["overall"]
    print(
        f"\n[DONE] confirmed={ov['confirmed']}/{ov['evaluated']} ({ov['recall_pct']}%) "
        f"replay={ov['replay_passed']}/{ov['replay_checked']} "
        f"forge={ov['exploit_passed']}/{ov['exploit_checked']} "
        f"summary={args.out / 'SUMMARY.md'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
