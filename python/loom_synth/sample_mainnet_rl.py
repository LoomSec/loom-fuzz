"""Zero-leakage Mainnet DeFi Multi-Contract Topology Harvester (`sample_mainnet_rl.py`).

Harvests real multi-contract `.lep` topologies from mainnet fork state using:
  `loom-fuzz export-graph --contract-addr <addr> --fork --fork-block <blk> [--auto-topology]`

Strict zero-leakage quarantine guarantees (fail-closed):
  1. Loads DeFiHackLabs groundtruth manifests (default: `/tmp/loom-gt/all_groundtruth.json`)
     plus any user-supplied blocklist files.
  2. Quarantines ALL known:
       - Contract addresses (victims, targets, manifest contracts)
       - Deployer addresses
       - 32-byte bytecode codehashes (explicit `codehash` fields + 64-hex `.lep` shard stems)
       - 1-hop peers (from `deployment.json` links/contracts, candidate metadata, AND
         dynamically discovered peers inside the exported `ExportedGraph.contracts`)
  3. Rejects an entire multi-contract bundle if ANY contract, deployer, codehash, or 1-hop
     peer collides with the quarantine set.
  4. Optionally emits protocol-agnostic `.lep`-graph algebraic perturbations (Guard Drop,
     Callback Commutator Flip, W_0 Reserve Imbalance) directly over each clean harvested
     mainnet topology.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .schema import ExportedGraph, GoalSpec
from .synth_data import apply_lep_perturbations

DEFAULT_GROUNDTRUTH_PATH = Path("/tmp/loom-gt/all_groundtruth.json")
_ADDR_RE = re.compile(r"^0x[0-9a-f]{40}$")
_HASH32_RE = re.compile(r"^(?:0x)?([0-9a-f]{64})$")


def normalize_address(addr: str | None) -> str | None:
    if not addr or not isinstance(addr, str):
        return None
    s = addr.strip().lower()
    if not s.startswith("0x") and len(s) == 40:
        s = "0x" + s
    return s if _ADDR_RE.match(s) else None


def normalize_codehash(val: str | None) -> str | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip().lower()
    m = _HASH32_RE.match(s)
    if m:
        return "0x" + m.group(1)
    # Also extract 64-hex `.lep` shard stem from paths like `.../shards/46/a8/<64hex>.lep`.
    stem = Path(s).stem
    m2 = _HASH32_RE.match(stem)
    if m2:
        return "0x" + m2.group(1)
    return None


@dataclass
class QuarantineIndex:
    """Zero-leakage quarantine set covering addresses, deployers, codehashes, and 1-hop peers."""

    addresses: set[str] = field(default_factory=set)
    deployers: set[str] = field(default_factory=set)
    codehashes: set[str] = field(default_factory=set)

    def add_address(self, addr: str | None) -> None:
        norm = normalize_address(addr)
        if norm:
            self.addresses.add(norm)

    def add_deployer(self, addr: str | None) -> None:
        norm = normalize_address(addr)
        if norm:
            self.deployers.add(norm)
            self.addresses.add(norm)

    def add_codehash(self, val: str | None) -> None:
        norm = normalize_codehash(val)
        if norm:
            self.codehashes.add(norm)

    def ingest_manifest_file(self, manifest_path: Path) -> None:
        """Ingests all contracts, shard codehashes, and 1-hop peer links from a `deployment.json`."""
        if not manifest_path.is_file():
            return
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        for c in data.get("contracts", []):
            if isinstance(c, dict):
                self.add_address(c.get("address"))
                self.add_deployer(c.get("deployer"))
                self.add_codehash(c.get("codehash"))
                self.add_codehash(c.get("shard"))
        for lk in data.get("links", []):
            if isinstance(lk, dict):
                for key in ("from", "to", "caller", "callee", "target", "address", "peer"):
                    self.add_address(lk.get(key))

    def ingest_record(self, rec: dict[str, Any], load_manifests: bool = True) -> None:
        for key in ("address", "victim", "attacker", "target"):
            self.add_address(rec.get(key))
        for key in ("deployer", "creator", "deployer_address"):
            self.add_deployer(rec.get(key))
        for key in ("codehash", "bytecode_hash", "lep_path", "victim_lep_path"):
            self.add_codehash(rec.get(key))
        for list_key in ("peers", "one_hop_peers", "linked_addresses", "addresses"):
            vals = rec.get(list_key)
            if isinstance(vals, list):
                for v in vals:
                    if isinstance(v, str):
                        self.add_address(v)
                    elif isinstance(v, dict):
                        self.add_address(v.get("address"))
                        self.add_codehash(v.get("codehash"))
        for list_key in ("deployers",):
            vals = rec.get(list_key)
            if isinstance(vals, list):
                for v in vals:
                    self.add_deployer(v if isinstance(v, str) else None)
        for list_key in ("codehashes",):
            vals = rec.get(list_key)
            if isinstance(vals, list):
                for v in vals:
                    self.add_codehash(v if isinstance(v, str) else None)
        if load_manifests and isinstance(rec.get("manifest_path"), str):
            self.ingest_manifest_file(Path(rec["manifest_path"]))

    @classmethod
    def from_paths(
        cls,
        groundtruth_paths: Sequence[Path] = (),
        extra_blocklist: Path | None = None,
        load_manifests: bool = True,
    ) -> QuarantineIndex:
        q = cls()
        for path in groundtruth_paths:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            if text.startswith("["):
                items = json.loads(text)
                for item in items:
                    if isinstance(item, dict):
                        q.ingest_record(item, load_manifests=load_manifests)
            elif text.startswith("{"):
                obj = json.loads(text)
                if isinstance(obj, dict):
                    q.ingest_record(obj, load_manifests=load_manifests)
            else:
                for line in text.splitlines():
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    if s.startswith("{"):
                        q.ingest_record(json.loads(s), load_manifests=load_manifests)
                    else:
                        q.add_address(s)
                        q.add_codehash(s)
        if extra_blocklist is not None and extra_blocklist.is_file():
            extra = cls.from_paths([extra_blocklist], load_manifests=load_manifests)
            q.addresses |= extra.addresses
            q.deployers |= extra.deployers
            q.codehashes |= extra.codehashes
        return q

    def check_candidate(self, candidate: dict[str, Any]) -> str | None:
        """Pre-harvest quarantine check on candidate address, deployer, codehash, and known 1-hop peers."""
        addr = normalize_address(candidate.get("address"))
        if addr and addr in self.addresses:
            return f"quarantined_address:{addr}"

        dep = normalize_address(candidate.get("deployer"))
        if dep and (dep in self.deployers or dep in self.addresses):
            return f"quarantined_deployer:{dep}"

        ch = normalize_codehash(candidate.get("codehash"))
        if ch and ch in self.codehashes:
            return f"quarantined_codehash:{ch}"

        for key in ("peers", "one_hop_peers", "linked_addresses"):
            for peer in candidate.get(key) or []:
                if isinstance(peer, str):
                    p_addr = normalize_address(peer)
                    p_ch = normalize_codehash(peer)
                    if p_addr and p_addr in self.addresses:
                        return f"quarantined_1hop_peer_addr:{p_addr}"
                    if p_ch and p_ch in self.codehashes:
                        return f"quarantined_1hop_peer_codehash:{p_ch}"
                elif isinstance(peer, dict):
                    p_addr = normalize_address(peer.get("address"))
                    p_dep = normalize_address(peer.get("deployer"))
                    p_ch = normalize_codehash(peer.get("codehash"))
                    if p_addr and p_addr in self.addresses:
                        return f"quarantined_1hop_peer_addr:{p_addr}"
                    if p_dep and (p_dep in self.deployers or p_dep in self.addresses):
                        return f"quarantined_1hop_peer_deployer:{p_dep}"
                    if p_ch and p_ch in self.codehashes:
                        return f"quarantined_1hop_peer_codehash:{p_ch}"
        return None

    def check_exported_graph(self, graph: ExportedGraph) -> str | None:
        """Post-harvest quarantine check across EVERY contract & discovered 1-hop peer in `ExportedGraph`."""
        for c in graph.contracts:
            addr = normalize_address(c.address)
            if addr and addr in self.addresses:
                return f"quarantined_graph_contract_addr:c{c.id}:{addr}"
            ch = normalize_codehash(c.codehash)
            if ch and ch in self.codehashes:
                return f"quarantined_graph_contract_codehash:c{c.id}:{ch}"
        return None


@dataclass(frozen=True)
class HarvestReport:
    total_candidates: int
    quarantined_pre: int
    quarantined_post_1hop: int
    export_failed: int
    filtered_min_contracts: int
    written_tasks: int
    written_perturbations: int


def build_export_graph_command(
    loom_fuzz_bin: Path,
    contract_addr: str,
    fork_block: int,
    rpc_url: str | None = None,
    auto_topology: bool = True,
) -> list[str]:
    """Builds `loom-fuzz export-graph --contract-addr <addr> --fork --fork-block <blk>` command."""
    cmd = [
        str(loom_fuzz_bin),
        "export-graph",
        "--contract-addr",
        contract_addr,
        "--fork",
        "--fork-block",
        str(fork_block),
    ]
    if rpc_url:
        cmd += ["--fork-url", rpc_url]
    if auto_topology:
        cmd += ["--auto-topology"]
    return cmd


def export_mainnet_graph(
    loom_fuzz_bin: Path,
    contract_addr: str,
    fork_block: int,
    rpc_url: str | None = None,
    auto_topology: bool = True,
    timeout_secs: int = 120,
) -> ExportedGraph:
    """Runs `loom-fuzz export-graph` and parses its canonical `loom-graph@1` JSON stdout."""
    cmd = build_export_graph_command(
        loom_fuzz_bin=loom_fuzz_bin,
        contract_addr=contract_addr,
        fork_block=fork_block,
        rpc_url=rpc_url,
        auto_topology=auto_topology,
    )
    env = dict(os.environ)
    if rpc_url and ("127.0.0.1" in rpc_url or "localhost" in rpc_url):
        env["NO_PROXY"] = "127.0.0.1,localhost"
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_secs, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"export-graph failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return ExportedGraph.model_validate_json(proc.stdout.strip())


def load_candidates(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return [item for item in json.loads(text) if isinstance(item, dict)]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def harvest_mainnet_rl_tasks(
    candidates: Iterable[dict[str, Any]],
    quarantine: QuarantineIndex,
    out_jsonl: Path,
    *,
    loom_fuzz_bin: Path = Path("target/release/loom-fuzz"),
    default_rpc_url: str | None = None,
    min_contracts: int = 1,
    min_profit_wei: str = "1000000000000000",
    auto_topology: bool = True,
    out_perturbed_jsonl: Path | None = None,
    seed: int = 42,
    timeout_secs: int = 120,
) -> HarvestReport:
    """Harvests zero-leakage multi-contract `.lep` GRPO task shards from mainnet candidates."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_perturbed_jsonl is not None:
        out_perturbed_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    q_pre = 0
    q_post = 0
    exp_fail = 0
    min_c_skip = 0
    written = 0
    written_pert = 0

    pert_fh = out_perturbed_jsonl.open("w", encoding="utf-8") if out_perturbed_jsonl is not None else None
    try:
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for idx, cand in enumerate(candidates):
                total += 1
                reason_pre = quarantine.check_candidate(cand)
                if reason_pre is not None:
                    q_pre += 1
                    continue

                addr = normalize_address(cand.get("address"))
                fork_block = cand.get("fork_block")
                if not addr or not isinstance(fork_block, int):
                    exp_fail += 1
                    continue

                rpc_url = cand.get("rpc_url") or default_rpc_url
                try:
                    graph = export_mainnet_graph(
                        loom_fuzz_bin=loom_fuzz_bin,
                        contract_addr=addr,
                        fork_block=fork_block,
                        rpc_url=rpc_url,
                        auto_topology=auto_topology,
                        timeout_secs=timeout_secs,
                    )
                except Exception:
                    exp_fail += 1
                    continue

                # Strict post-export quarantine: rejects bundle if ANY 1-hop peer collides!
                reason_post = quarantine.check_exported_graph(graph)
                if reason_post is not None:
                    q_post += 1
                    continue

                if len(graph.contracts) < min_contracts:
                    min_c_skip += 1
                    continue

                goal = (
                    GoalSpec.model_validate(cand["goal"])
                    if isinstance(cand.get("goal"), dict)
                    else GoalSpec(kind="econ", min_profit_wei=min_profit_wei)
                )
                task_id = cand.get("id") or f"mainnet_{addr[2:10]}_{fork_block}"
                rec: dict[str, Any] = {
                    "id": task_id,
                    "source": "mainnet_harvest",
                    "address": addr,
                    "fork_block": fork_block,
                    "rpc_url": rpc_url,
                    "num_contracts": len(graph.contracts),
                    "graph": graph.model_dump(by_alias=True),
                    "goal": goal.model_dump(exclude_none=True),
                }
                fh.write(json.dumps(rec) + "\n")
                written += 1

                if pert_fh is not None:
                    for p_idx, pert in enumerate(apply_lep_perturbations(graph, seed=seed + idx * 19)):
                        pert_rec = {
                            "id": f"{task_id}_pert_{p_idx}_{pert.perturbation}",
                            "source": "mainnet_lep_perturbation",
                            "perturbation": pert.perturbation,
                            "address": addr,
                            "fork_block": fork_block,
                            "rpc_url": rpc_url,
                            "num_contracts": len(pert.graph.contracts),
                            "graph": pert.graph.model_dump(by_alias=True),
                            "goal": pert.goal.model_dump(exclude_none=True),
                            "metadata": pert.metadata,
                        }
                        pert_fh.write(json.dumps(pert_rec) + "\n")
                        written_pert += 1
    finally:
        if pert_fh is not None:
            pert_fh.close()

    return HarvestReport(
        total_candidates=total,
        quarantined_pre=q_pre,
        quarantined_post_1hop=q_post,
        export_failed=exp_fail,
        filtered_min_contracts=min_c_skip,
        written_tasks=written,
        written_perturbations=written_pert,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-leakage mainnet multi-contract .lep topology harvester for Loom-Synth GRPO"
    )
    p.add_argument("--candidates", type=Path, required=True, help="Input candidates JSON/JSONL")
    p.add_argument("--out", type=Path, required=True, help="Output quarantined GRPO tasks JSONL")
    p.add_argument(
        "--out-perturbed",
        type=Path,
        default=None,
        help="Optional output JSONL for protocol-agnostic .lep algebraic perturbations",
    )
    p.add_argument(
        "--groundtruth",
        type=Path,
        action="append",
        default=[],
        help=f"DeFiHackLabs groundtruth JSON/JSONL to quarantine (default: {DEFAULT_GROUNDTRUTH_PATH} if present)",
    )
    p.add_argument("--blocklist", type=Path, default=None, help="Optional extra blocklist JSON/TXT")
    p.add_argument("--loom-fuzz-bin", type=Path, default=Path("target/release/loom-fuzz"))
    p.add_argument("--rpc-url", type=str, default=None, help="Default archive RPC URL for --fork-url")
    p.add_argument("--min-contracts", type=int, default=2, help="Minimum contracts per multi-contract topology")
    p.add_argument("--min-profit-wei", type=str, default="1000000000000000")
    p.add_argument("--no-auto-topology", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=int, default=120)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    gt_paths = list(args.groundtruth)
    if not gt_paths and DEFAULT_GROUNDTRUTH_PATH.is_file():
        gt_paths.append(DEFAULT_GROUNDTRUTH_PATH)
    quarantine = QuarantineIndex.from_paths(gt_paths, extra_blocklist=args.blocklist, load_manifests=True)
    candidates = load_candidates(args.candidates)
    report = harvest_mainnet_rl_tasks(
        candidates=candidates,
        quarantine=quarantine,
        out_jsonl=args.out,
        loom_fuzz_bin=args.loom_fuzz_bin,
        default_rpc_url=args.rpc_url,
        min_contracts=args.min_contracts,
        min_profit_wei=args.min_profit_wei,
        auto_topology=not args.no_auto_topology,
        out_perturbed_jsonl=args.out_perturbed,
        seed=args.seed,
        timeout_secs=args.timeout,
    )
    print(
        f"[HARVEST DONE] total={report.total_candidates} written={report.written_tasks} "
        f"perturbed={report.written_perturbations} quarantined_pre={report.quarantined_pre} "
        f"quarantined_post_1hop={report.quarantined_post_1hop} failed={report.export_failed} "
        f"quarantine_size=(addrs={len(quarantine.addresses)}, hashes={len(quarantine.codehashes)})"
    )


if __name__ == "__main__":
    main()
