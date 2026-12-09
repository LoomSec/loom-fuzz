#!/usr/bin/env python3
"""Standalone zero-dependency Two-Pillar Archive Node Harvester for Loom-Fuzz v0.4.

Implements the `loom-dataset-v0.4` Compact Representation-Independent Two-Pillar Specification
over `loom-evm v0.21.0` Forward Region-MemorySSA `.lep` binary shards (zero `v0.3` inline
`ExportedGraph` text-IR bloat, zero `sft_train.jsonl`/`grpo_tasks.jsonl` LLM prompt records).

Designed to run directly on an internal Ethereum Archive Node server using ONLY Python 3
standard library (zero `pip install` required!), while also importing cleanly as
`loom_synth.harvest_archive`.

Capabilities:
  1. `--probe`: Fast RPC capability & latency check (`>= 15s` timeout, `Transfer`-filtered
     `eth_getLogs`) reporting `chain_id`, `latest_block`, and `geth` vs `parity` tracer support.
  2. **Pillar 1 (`pillar1_trajectories.jsonl`, `~1.5 KB/row`)**:
     - Scans archive blocks snapped strictly to pre-state `fork_block = B - 1`.
     - Enforces Strict Zero-Altcoin-Spend conservation (`net_delta[T] >= 0` across every touched
       ERC-20 token, zero net ETH+WETH principal spent, strictly positive net-of-gas gain).
     - Enforces `0%` DeFiHackLabs address & runtime `codehash` (`keccak256`) quarantine.
     - Enforces deterministic `topology_key = sha256(sorted_unique_target_codehashes ||
       sorted_4byte_selector_multiset)` deduplication (`--max-per-topology`, default `3`),
       persisted across restarts/eras in `checkpoint.json`.
     - Persists raw bytecodes to `code_cache/<codehash>.hex`, precompiles `loom-evm v0.21.0`
       shards to `lep_cache/<codehash>.lep` (skipped in `O(1)` once present), verifies `gt`
       via `loom-fuzz eval-cegis`, and writes compact `loom-dataset-v0.4` Pillar-1 records.
  3. **Pillar 2 (`pillar2_clusters.jsonl`, `~1.0 KB/row`, ZERO Z3 / SMT solve at harvest time)**:
     - Samples multi-contract protocol clusters (`>= 3` distinct non-precompile, non-EOA
       contracts with non-empty bytecode at `fork_block = B - 1` holding `>= --min-cluster-tvl-eth-equiv`
       [default `5.0` ETH or canonical blue-chip ERC-20 equivalent]).
     - Strictly enforces `0%` DeFiHackLabs address & `codehash` quarantine and `topology_key`
       deduplication (default `2` per cluster topology).
     - Populates `code_cache/<codehash>.hex`, `fork_cache/block_<B-1>.json` (pinned prestate
       accounts/balances/codes + storage slots read during the trace), `lep_cache/<codehash>.lep`
       (`loom-evm v0.21.0`), and `manifests/<cluster_id>.json` with **zero Z3 invocations**.
  4. **`phase0_1k` Migration Mode (`--migrate-phase0 <src_dir> --out-dir <dst_dir>`)**:
     - Migrates existing verified `phase0_1k` manifests + `code_cache` + `fork_cache` into
       compact `v0.4` `pillar1_trajectories.jsonl`, re-keys `code_cache/<codehash>.hex`,
       symlinks/copies `fork_cache/block_<B-1>.json`, batch-compiles `loom-evm v0.21.0`
       `lep_cache/<codehash>.lep` shards, enforces `0` quarantine leaks, and rebuilds
       `checkpoint.json` with `topology_counts`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# =========================================================================
# Constants, Schema Tags & Canonical Ethereum Addresses
# =========================================================================

SCHEMA_VERSION = "loom-dataset-v0.4"
CHECKPOINT_SCHEMA = "loom-harvest-checkpoint-v0.4"
BUNDLE_FORMAT = "loom-dataset-bundle-v0.4"
LEP_VERSION = "0.21.0"

DEFAULT_MAX_PER_TOPOLOGY_P1 = 3
DEFAULT_MAX_PER_TOPOLOGY_P2 = 2
DEFAULT_MIN_CLUSTER_CONTRACTS = 3
DEFAULT_MIN_CLUSTER_TVL_ETH_EQUIV = 5.0
DEFAULT_MIN_P1_COMPLEXITY = "complex"

DEFAULT_ATTACKER_ADDR = "0x3333333333333333333333333333333333333333"
DEFAULT_CALLBACK_ADDR = "0x000000000000000000000000000000000000ca11"

TRANSFER_TOPIC0 = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ERC1155_SINGLE_TOPIC0 = "0xc3d58168c5ae7397731d063d5bbf3d657854427343f4c083240f7aacaa2d0f62"
ERC1155_BATCH_TOPIC0 = "0x4a39dc06d4c0dbc64b70af90fd698a233a518aa5d07e595d983b8c0526c8f7fb"

WETH_MAINNET = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
USDC_MAINNET = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
USDT_MAINNET = "0xdac17f958d2ee523a2206206994597c13d831ec7"
DAI_MAINNET = "0x6b175474e89094c44da98b954eedeac495271d0f"
WBTC_MAINNET = "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599"

TRACKED_ERC20_TOKENS: dict[str, tuple[str, int]] = {
    WETH_MAINNET: ("WETH", 18),
    USDC_MAINNET: ("USDC", 6),
    USDT_MAINNET: ("USDT", 6),
    DAI_MAINNET: ("DAI", 18),
    WBTC_MAINNET: ("WBTC", 8),
}

# Conservative ETH-equivalent conversion rates for Pillar-2 cluster TVL estimation.
BLUECHIP_ETH_EQUIV_RATES: dict[str, tuple[int, float]] = {
    WETH_MAINNET: (18, 1.0),
    WBTC_MAINNET: (8, 15.0),
    USDC_MAINNET: (6, 1.0 / 2500.0),
    USDT_MAINNET: (6, 1.0 / 2500.0),
    DAI_MAINNET: (18, 1.0 / 2500.0),
}

# EIP-1967 proxy storage slots probed when fallback fork_cache hydration runs without prestateTracer.
EIP1967_IMPL_SLOT_HEX = "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc"
EIP1967_BEACON_SLOT_HEX = "0xa3f0ad74e5423aebfd80d3ef4346578335a9a72aeaee59ff6cb3582b35133d50"

_ADDR_RE = re.compile(r"^0x[0-9a-f]{40}$")
_HASH32_RE = re.compile(r"^(?:0x)?([0-9a-f]{64})$")
_PRECOMPILES = {f"0x{i:040x}" for i in range(0, 11)}
ECRECOVER_PRECOMPILE = "0x0000000000000000000000000000000000000001"

SEL_APPROVE = "0x095ea7b3"
SEL_TRANSFER = "0xa9059cbb"
SEL_TRANSFER_FROM = "0x23b872dd"
SEL_BALANCE_OF = "0x70a08231"
SEL_WETH_DEPOSIT = "0xd0e30db0"
SEL_WETH_WITHDRAW = "0x2e1a7d4d"
MAX_APPROVE_UINT = str((1 << 255) - 1)


# =========================================================================
# Zero-Dependency Pure-Python Ethereum Keccak-256 & Topology Key
# =========================================================================

_KECCAK_RC: tuple[int, ...] = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)
_KECCAK_ROT: tuple[tuple[int, ...], ...] = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)
_MASK64 = (1 << 64) - 1


def _rol64(x: int, n: int) -> int:
    return ((x << n) | (x >> (64 - n))) & _MASK64 if n else x


def _keccak256_pure(data: bytes) -> bytes:
    """Computes Ethereum pre-FIPS Keccak-256 (0x01 sponge padding) using pure Python stdlib."""
    rate = 136  # 1088-bit rate for 256-bit Keccak
    state = [0] * 25
    padded = bytearray(data)
    padded.append(0x01)
    rem = len(padded) % rate
    if rem:
        padded.extend(b"\x00" * (rate - rem))
    padded[-1] ^= 0x80

    for off in range(0, len(padded), rate):
        for i in range(17):
            state[i] ^= int.from_bytes(padded[off + i * 8 : off + (i + 1) * 8], "little")
        for rc in _KECCAK_RC:
            c0 = state[0] ^ state[5] ^ state[10] ^ state[15] ^ state[20]
            c1 = state[1] ^ state[6] ^ state[11] ^ state[16] ^ state[21]
            c2 = state[2] ^ state[7] ^ state[12] ^ state[17] ^ state[22]
            c3 = state[3] ^ state[8] ^ state[13] ^ state[18] ^ state[23]
            c4 = state[4] ^ state[9] ^ state[14] ^ state[19] ^ state[24]
            d0 = c4 ^ _rol64(c1, 1)
            d1 = c0 ^ _rol64(c2, 1)
            d2 = c1 ^ _rol64(c3, 1)
            d3 = c2 ^ _rol64(c4, 1)
            d4 = c3 ^ _rol64(c0, 1)
            for y5 in (0, 5, 10, 15, 20):
                state[y5] ^= d0
                state[y5 + 1] ^= d1
                state[y5 + 2] ^= d2
                state[y5 + 3] ^= d3
                state[y5 + 4] ^= d4
            b = [0] * 25
            for x in range(5):
                rot_x = _KECCAK_ROT[x]
                for y in range(5):
                    b[y + 5 * ((2 * x + 3 * y) % 5)] = _rol64(state[x + 5 * y], rot_x[y])
            for base in (0, 5, 10, 15, 20):
                b0, b1, b2, b3, b4 = b[base], b[base + 1], b[base + 2], b[base + 3], b[base + 4]
                state[base] = b0 ^ ((~b1 & _MASK64) & b2)
                state[base + 1] = b1 ^ ((~b2 & _MASK64) & b3)
                state[base + 2] = b2 ^ ((~b3 & _MASK64) & b4)
                state[base + 3] = b3 ^ ((~b4 & _MASK64) & b0)
                state[base + 4] = b4 ^ ((~b0 & _MASK64) & b1)
            state[0] ^= rc

    return b"".join(state[i].to_bytes(8, "little") for i in range(4))


def _resolve_fast_keccak256() -> Any:
    """Selects an optional C-accelerated Ethereum Keccak-256 backend if installed, else pure Python stdlib."""
    for mod_name in ("Crypto.Hash.keccak", "Cryptodome.Hash.keccak"):
        try:
            mod = __import__(mod_name, fromlist=["new"])
            probe = mod.new(digest_bits=256, data=b"loom").digest()
            if probe == _keccak256_pure(b"loom"):
                return lambda data, _m=mod: _m.new(digest_bits=256, data=data).digest()
        except Exception:
            continue
    try:
        from eth_hash.auto import keccak as _eth_keccak  # type: ignore[import-not-found]

        if _eth_keccak(b"loom") == _keccak256_pure(b"loom"):
            return _eth_keccak
    except Exception:
        pass
    return _keccak256_pure


_FAST_KECCAK256 = _resolve_fast_keccak256()


def keccak256(data: bytes) -> bytes:
    """Computes Ethereum pre-FIPS Keccak-256 (C-accelerated when available, pure-Python stdlib fallback)."""
    return _FAST_KECCAK256(bytes(data))


def keccak256_hex(data: bytes) -> str:
    """Returns `0x`-prefixed lowercase 64-hex Ethereum Keccak-256 digest."""
    return "0x" + keccak256(data).hex()


def _norm_addr(addr: str | None) -> str | None:
    if not addr or not isinstance(addr, str):
        return None
    s = addr.strip().lower()
    if not s.startswith("0x") and len(s) == 40:
        s = "0x" + s
    return s if _ADDR_RE.match(s) else None


def _norm_codehash(val: str | None) -> str | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip().lower()
    m = _HASH32_RE.match(s)
    if m:
        return "0x" + m.group(1)
    stem = Path(s).stem
    if stem.endswith(".icfg"):
        stem = stem[:-5]
    m2 = _HASH32_RE.match(stem)
    if m2:
        return "0x" + m2.group(1)
    return None


def _hex_to_int(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s or s == "0x":
        return 0
    return int(s, 16) if s.startswith(("0x", "0X")) else int(s)


def _selector_from_input(data: str | None) -> str | None:
    if not data or not isinstance(data, str):
        return None
    s = data.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    if len(s) >= 10 and all(c in "0123456789abcdef" for c in s[2:10]):
        return s[:10]
    return None


def era_tag_for_block(block_number: int) -> str:
    """Returns canonical million-block era tag (e.g. `13M`, `16M`, `19M`, `21M`, `22M`)."""
    return f"{max(0, int(block_number)) // 1_000_000}M"


def collect_step_selectors(steps: Sequence[dict[str, Any]]) -> list[str]:
    """Collects the ordered multiset of 4-byte selectors across recursive `Step`/`Splice` trees."""
    sels: list[str] = []

    def walk(items: Sequence[dict[str, Any]]) -> None:
        for st in items:
            if not isinstance(st, dict):
                continue
            sel = _selector_from_input(st.get("selector") or st.get("calldata_hex"))
            if sel:
                sels.append(sel)
            body = st.get("body")
            if isinstance(body, list):
                walk(body)

    walk(steps)
    return sels


def compute_topology_key(
    codehashes: Iterable[str],
    selectors: Iterable[str] = (),
) -> str:
    """Deterministic `topology_key = 0x || sha256(sorted_unique_target_codehashes || sorted_4byte_selector_multiset)`."""
    uniq_codehashes = sorted({c for c in (_norm_codehash(ch) for ch in codehashes) if c})
    sorted_selectors = sorted(s for s in (_selector_from_input(sel) for sel in selectors) if s)
    canonical = (",".join(uniq_codehashes) + "||" + ",".join(sorted_selectors)).encode("utf-8")
    return "0x" + hashlib.sha256(canonical).hexdigest()


# =========================================================================
# Quarantine Bridge (reuses `sample_mainnet_rl.QuarantineIndex` when present,
# with byte-identical stdlib fallback for bare Archive Node servers)
# =========================================================================


class _StandaloneQuarantineIndex:
    """Zero-dependency stdlib mirror of `sample_mainnet_rl.QuarantineIndex`."""

    def __init__(self) -> None:
        self.addresses: set[str] = set()
        self.deployers: set[str] = set()
        self.codehashes: set[str] = set()

    def add_address(self, addr: str | None) -> None:
        n = _norm_addr(addr)
        if n:
            self.addresses.add(n)

    def add_deployer(self, addr: str | None) -> None:
        n = _norm_addr(addr)
        if n:
            self.deployers.add(n)
            self.addresses.add(n)

    def add_codehash(self, val: str | None) -> None:
        n = _norm_codehash(val)
        if n:
            self.codehashes.add(n)

    def ingest_manifest_file(self, manifest_path: Path) -> None:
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
        for v in rec.get("deployers") or []:
            if isinstance(v, str):
                self.add_deployer(v)
        for v in rec.get("codehashes") or []:
            if isinstance(v, str):
                self.add_codehash(v)
        if load_manifests and isinstance(rec.get("manifest_path"), str):
            self.ingest_manifest_file(Path(rec["manifest_path"]))

    @classmethod
    def from_paths(
        cls,
        groundtruth_paths: Sequence[Path] = (),
        extra_blocklist: Path | None = None,
        load_manifests: bool = True,
    ) -> _StandaloneQuarantineIndex:
        q = cls()
        for path in groundtruth_paths:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            if text.startswith("["):
                for item in json.loads(text):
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
        addr = _norm_addr(candidate.get("address"))
        if addr and addr in self.addresses:
            return f"quarantined_address:{addr}"
        dep = _norm_addr(candidate.get("deployer"))
        if dep and (dep in self.deployers or dep in self.addresses):
            return f"quarantined_deployer:{dep}"
        ch = _norm_codehash(candidate.get("codehash"))
        if ch and ch in self.codehashes:
            return f"quarantined_codehash:{ch}"
        for key in ("peers", "one_hop_peers", "linked_addresses"):
            for peer in candidate.get(key) or []:
                if isinstance(peer, str):
                    p_addr = _norm_addr(peer)
                    p_ch = _norm_codehash(peer)
                    if p_addr and p_addr in self.addresses:
                        return f"quarantined_1hop_peer_addr:{p_addr}"
                    if p_ch and p_ch in self.codehashes:
                        return f"quarantined_1hop_peer_codehash:{p_ch}"
        return None


try:
    from .sample_mainnet_rl import QuarantineIndex as _PkgQuarantineIndex  # type: ignore[import-not-found]
except Exception:
    _PkgQuarantineIndex = None  # type: ignore[assignment]

QuarantineIndex: Any = _PkgQuarantineIndex if _PkgQuarantineIndex is not None else _StandaloneQuarantineIndex


def check_contracts_quarantine(quarantine: Any, contracts: Sequence[dict[str, Any]]) -> str | None:
    """Checks EVERY contract `{address, codehash}` entry against `quarantine` (addresses & codehashes)."""
    q_addrs = getattr(quarantine, "addresses", set())
    q_hashes = getattr(quarantine, "codehashes", set())
    for idx, c in enumerate(contracts):
        if not isinstance(c, dict):
            continue
        cid = c.get("id", idx)
        addr = _norm_addr(c.get("address"))
        if addr and addr in q_addrs:
            return f"quarantined_contract_addr:c{cid}:{addr}"
        ch = _norm_codehash(c.get("codehash"))
        if ch and ch in q_hashes:
            return f"quarantined_contract_codehash:c{cid}:{ch}"
        reason = quarantine.check_candidate({"address": addr, "codehash": ch})
        if reason is not None:
            return reason
    return None


def check_exported_graph_dict_quarantine(quarantine: Any, graph_dict: dict[str, Any]) -> str | None:
    """Checks EVERY contract address and codehash in a temporary `loom-graph@1` dict against `quarantine`."""
    return check_contracts_quarantine(quarantine, graph_dict.get("contracts") or [])


# =========================================================================
# 1. Zero-Dependency Thread-Safe JSON-RPC Client & `--probe` Capability Check
# =========================================================================


class RpcError(RuntimeError):
    """JSON-RPC transport or node error."""


class RpcClient:
    """Minimal thread-safe stdlib JSON-RPC 2.0 client (bypasses HTTP proxy automatically for loopback)."""

    def __init__(self, rpc_url: str, api_key: str | None = None, timeout_secs: float = 30.0) -> None:
        self.rpc_url = rpc_url
        self.api_key = api_key
        self.timeout_secs = timeout_secs
        self._req_id = 0
        self._id_lock = threading.Lock()
        self._cached_chain_id: int | None = None
        self._is_loopback = any(h in rpc_url for h in ("127.0.0.1", "localhost", "[::1]"))
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if self._is_loopback
            else urllib.request.build_opener()
        )

    def call(self, method: str, params: list[Any], timeout_secs: float | None = None) -> Any:
        with self._id_lock:
            self._req_id += 1
            rid = self._req_id
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.rpc_url, data=payload, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=timeout_secs or self.timeout_secs) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RpcError(f"HTTP {exc.code} on {method}: {detail}") from exc
        except Exception as exc:
            raise RpcError(f"RPC call {method} failed: {exc}") from exc
        if "error" in body and body["error"] is not None:
            raise RpcError(f"RPC error on {method}: {body['error']}")
        return body.get("result")

    def chain_id(self) -> int:
        if self._cached_chain_id is not None:
            return self._cached_chain_id
        try:
            cid = _hex_to_int(self.call("eth_chainId", [], timeout_secs=10.0))
        except Exception:
            cid = 1
        self._cached_chain_id = cid if cid > 0 else 1
        return self._cached_chain_id


@dataclass(frozen=True)
class ProbeReport:
    rpc_url: str
    chain_id: int
    latest_block: int
    storage_at_ms: float
    get_logs_ms: float
    debug_trace_block_supported: bool
    debug_trace_block_ms: float | None
    debug_trace_block_error: str | None
    trace_block_supported: bool
    trace_block_ms: float | None
    trace_block_error: str | None
    recommended_tracer: str  # "geth" | "parity" | "none"


def probe_archive_node(
    rpc: RpcClient,
    probe_block: int | None = None,
    timeout_secs: float = 15.0,
) -> ProbeReport:
    """Probes an archive RPC node for chainId, latencies, and tracer support.

    Uses `topics: [TRANSFER_TOPIC0]` for `eth_getLogs` and a `15s` timeout so dense
    Erigon 3.x blocks respond reliably in ~45ms without false timeouts.
    """
    chain_id = _hex_to_int(rpc.call("eth_chainId", [], timeout_secs=timeout_secs))
    latest_block = _hex_to_int(rpc.call("eth_blockNumber", [], timeout_secs=timeout_secs))
    blk = probe_block if probe_block is not None else max(1, latest_block - 1)
    blk_hex = hex(blk)

    t0 = time.perf_counter()
    rpc.call("eth_getStorageAt", [WETH_MAINNET, "0x0", blk_hex], timeout_secs=timeout_secs)
    storage_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    rpc.call(
        "eth_getLogs",
        [{"fromBlock": blk_hex, "toBlock": blk_hex, "topics": [TRANSFER_TOPIC0]}],
        timeout_secs=timeout_secs,
    )
    logs_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    geth_ok = False
    geth_ms: float | None = None
    geth_err: str | None = None
    try:
        t0 = time.perf_counter()
        res = rpc.call(
            "debug_traceBlockByNumber",
            [blk_hex, {"tracer": "callTracer"}],
            timeout_secs=timeout_secs,
        )
        geth_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        geth_ok = isinstance(res, list)
    except Exception as exc:
        geth_err = str(exc)

    parity_ok = False
    parity_ms: float | None = None
    parity_err: str | None = None
    try:
        t0 = time.perf_counter()
        res = rpc.call("trace_block", [blk_hex], timeout_secs=timeout_secs)
        parity_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parity_ok = isinstance(res, list)
    except Exception as exc:
        parity_err = str(exc)

    rec = "geth" if geth_ok else ("parity" if parity_ok else "none")
    return ProbeReport(
        rpc_url=rpc.rpc_url,
        chain_id=chain_id,
        latest_block=latest_block,
        storage_at_ms=storage_ms,
        get_logs_ms=logs_ms,
        debug_trace_block_supported=geth_ok,
        debug_trace_block_ms=geth_ms,
        debug_trace_block_error=geth_err,
        trace_block_supported=parity_ok,
        trace_block_ms=parity_ms,
        trace_block_error=parity_err,
        recommended_tracer=rec,
    )


# =========================================================================
# 2. Geth `callTracer` & Parity `trace_block` Multi-Contract Call Trees
# =========================================================================


@dataclass
class CallFrame:
    call_type: str  # CALL | DELEGATECALL | STATICCALL | CALLCODE | CREATE | CREATE2
    caller: str
    callee: str
    selector: str | None
    calldata_hex: str
    value_wei: int
    reverted: bool
    children: list[CallFrame] = field(default_factory=list)
    output_hex: str = "0x"


@dataclass
class TxTrace:
    tx_hash: str
    block_number: int
    tx_sender: str
    root: CallFrame


def _parse_geth_frame(obj: dict[str, Any], parent_reverted: bool = False) -> CallFrame:
    ctype = str(obj.get("type") or "CALL").upper()
    caller = _norm_addr(obj.get("from")) or "0x" + "0" * 40
    callee = _norm_addr(obj.get("to")) or ""
    inp = str(obj.get("input") or "0x")
    out_hex = str(obj.get("output") or "0x")
    val = _hex_to_int(obj.get("value"))
    reverted = parent_reverted or bool(obj.get("error") or obj.get("revertReason"))
    children = [
        _parse_geth_frame(ch, parent_reverted=reverted)
        for ch in (obj.get("calls") or [])
        if isinstance(ch, dict)
    ]
    return CallFrame(
        call_type=ctype,
        caller=caller,
        callee=callee,
        selector=_selector_from_input(inp),
        calldata_hex=inp,
        value_wei=val,
        reverted=reverted,
        children=children,
        output_hex=out_hex,
    )


def parse_geth_call_tracer_block(block_number: int, traces: list[dict[str, Any]]) -> list[TxTrace]:
    """Parses `debug_traceBlockByNumber(..., {tracer: 'callTracer'})` into unified `TxTrace`s."""
    out: list[TxTrace] = []
    for idx, entry in enumerate(traces):
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("result"), dict):
            tx_hash = str(entry.get("txHash") or f"0x{block_number:016x}{idx:048x}")
            root_obj = entry["result"]
        elif "from" in entry:
            tx_hash = str(entry.get("txHash") or f"0x{block_number:016x}{idx:048x}")
            root_obj = entry
        else:
            continue
        root = _parse_geth_frame(root_obj)
        out.append(TxTrace(tx_hash=tx_hash.lower(), block_number=block_number, tx_sender=root.caller, root=root))
    return out


def parse_parity_trace_block(block_number: int, traces: list[dict[str, Any]]) -> list[TxTrace]:
    """Parses Erigon/Nethermind/OpenEthereum `trace_block` flat trace lists into nested `TxTrace`s."""
    by_tx: dict[str, list[dict[str, Any]]] = {}
    tx_order: list[str] = []
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        tx_hash = tr.get("transactionHash")
        if not tx_hash:
            continue
        h = str(tx_hash).lower()
        if h not in by_tx:
            by_tx[h] = []
            tx_order.append(h)
        by_tx[h].append(tr)

    out: list[TxTrace] = []
    for tx_hash in tx_order:
        items = by_tx[tx_hash]
        items.sort(key=lambda t: tuple(t.get("traceAddress") or []))
        frame_map: dict[tuple[int, ...], CallFrame] = {}
        root_frame: CallFrame | None = None
        for tr in items:
            tpath = tuple(int(x) for x in (tr.get("traceAddress") or []))
            action = tr.get("action") or {}
            ttype = str(tr.get("type") or "call").lower()
            if ttype == "create":
                ctype = "CREATE"
                caller = _norm_addr(action.get("from")) or "0x" + "0" * 40
                res = tr.get("result") or {}
                callee = _norm_addr(res.get("address")) or ""
                inp = str(action.get("init") or "0x")
                val = _hex_to_int(action.get("value"))
            elif ttype == "suicide":
                ctype = "SELFDESTRUCT"
                caller = _norm_addr(action.get("address")) or "0x" + "0" * 40
                callee = _norm_addr(action.get("refundAddress")) or ""
                inp = "0x"
                val = _hex_to_int(action.get("balance"))
            else:
                ctype = str(action.get("callType") or "CALL").upper()
                caller = _norm_addr(action.get("from")) or "0x" + "0" * 40
                callee = _norm_addr(action.get("to")) or ""
                inp = str(action.get("input") or "0x")
                val = _hex_to_int(action.get("value"))

            res_obj = tr.get("result") or {}
            out_hex = str(res_obj.get("output") or "0x") if isinstance(res_obj, dict) else "0x"

            parent = frame_map.get(tpath[:-1]) if tpath else None
            reverted = bool(tr.get("error")) or (parent.reverted if parent is not None else False)
            frame = CallFrame(
                call_type=ctype,
                caller=caller,
                callee=callee,
                selector=_selector_from_input(inp),
                calldata_hex=inp,
                value_wei=val,
                reverted=reverted,
                output_hex=out_hex,
            )
            frame_map[tpath] = frame
            if not tpath:
                root_frame = frame
            elif parent is not None:
                parent.children.append(frame)

        if root_frame is not None:
            out.append(
                TxTrace(
                    tx_hash=tx_hash,
                    block_number=block_number,
                    tx_sender=root_frame.caller,
                    root=root_frame,
                )
            )
    return out


def collect_distinct_contracts(frame: CallFrame) -> list[str]:
    """Returns ordered distinct non-precompile callee addresses invoked in the call tree."""
    seen: set[str] = set()
    ordered: list[str] = []

    def walk(f: CallFrame) -> None:
        if f.callee and f.callee not in _PRECOMPILES and f.callee not in seen:
            if (f.selector is not None) or f.children or f.call_type in ("DELEGATECALL", "STATICCALL", "CALLCODE"):
                seen.add(f.callee)
                ordered.append(f.callee)
        for ch in f.children:
            walk(ch)

    walk(frame)
    return ordered


def collect_all_touched_addresses(tx: TxTrace) -> set[str]:
    """Returns every caller & callee address appearing anywhere in the transaction call tree."""
    out: set[str] = {tx.tx_sender}

    def walk(f: CallFrame) -> None:
        if f.caller:
            out.add(f.caller)
        if f.callee:
            out.add(f.callee)
        for ch in f.children:
            walk(ch)

    walk(tx.root)
    return out


def trace_uses_ecrecover(frame: CallFrame) -> bool:
    """Returns True if any non-reverted call in `frame`'s subtree invokes precompile `0x01` (ecrecover)."""
    if frame.reverted:
        return False
    if frame.callee == ECRECOVER_PRECOMPILE:
        return True
    return any(trace_uses_ecrecover(ch) for ch in frame.children)


def _receives_reentrant_callback(frame: CallFrame, target_addr: str) -> bool:
    """Returns True if a non-reverted descendant calls back into `target_addr` which then makes an effectful call."""

    def scan(f: CallFrame) -> bool:
        if f.reverted or f.call_type == "STATICCALL":
            return False
        if f.callee == target_addr and f.caller != target_addr:
            if any(not ch.reverted and ch.call_type != "STATICCALL" for ch in f.children):
                return True
        return any(scan(ch) for ch in f.children)

    return any(scan(ch) for ch in frame.children)


def detect_attacker_coalition(tx: TxTrace) -> set[str]:
    """Computes the attacker coalition via transitive closure over linear `CALL` forwarding chains."""
    coalition: set[str] = {tx.tx_sender}
    cur = tx.root
    chain: list[str] = []
    visited: set[str] = {tx.tx_sender}

    for depth in range(5):
        callee = cur.callee
        if not callee or callee in _PRECOMPILES or callee in visited:
            break
        eff = [ch for ch in cur.children if not ch.reverted and ch.call_type != "STATICCALL"]
        has_cb = _receives_reentrant_callback(cur, callee)
        is_multi_call = len(eff) >= 2 and not all(ch.call_type == "DELEGATECALL" for ch in eff)
        if is_multi_call or has_cb:
            if depth == 0:
                coalition.add(callee)
            else:
                returns_to_sender = any(ch.callee == tx.tx_sender for ch in eff)
                non_transfer_callees = {
                    ch.callee
                    for ch in eff
                    if ch.callee and ch.callee not in _PRECOMPILES and ch.selector != SEL_TRANSFER
                }
                if has_cb or returns_to_sender or len(non_transfer_callees) >= 2:
                    coalition.update(chain)
                    coalition.add(callee)
            break
        if (
            len(eff) == 1
            and eff[0].call_type == "CALL"
            and eff[0].callee
            and eff[0].callee not in _PRECOMPILES
            and eff[0].callee != callee
        ):
            visited.add(callee)
            chain.append(callee)
            cur = eff[0]
            continue
        break

    return coalition


# =========================================================================
# 3. Strict Zero-Altcoin-Spend Value-Extraction Filter (Pillar 1)
# =========================================================================


@dataclass(frozen=True)
class ValueExtractionResult:
    distinct_contracts: tuple[str, ...]
    coalition: tuple[str, ...]
    eth_delta_wei: int
    token_deltas: dict[str, int]  # blue-chip symbol -> signed delta
    all_token_deltas: dict[str, int]  # EVERY ERC-20 address -> signed delta
    is_multi_contract_value_extracting: bool
    coinbase_bribe_wei: int = 0


def _topic_to_addr(topic: str | None) -> str | None:
    if not topic or not isinstance(topic, str):
        return None
    s = topic.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) < 40:
        return None
    return _norm_addr("0x" + s[-40:])


def analyze_tx_value_extraction(
    tx: TxTrace,
    receipt: dict[str, Any] | None = None,
    min_contracts: int = 2,
    min_profit_wei: int = 10**15,
    tracked_tokens: dict[str, tuple[str, int]] = TRACKED_ERC20_TOKENS,
    block_coinbase: str | None = None,
) -> ValueExtractionResult:
    """Strict Zero-Altcoin-Spend conservation filter for atomic value extraction.

    Applies EVM-universal `block.coinbase` (PBS builder bribe) accounting: ETH transfers
    from the attacker coalition to `block_coinbase` are treated as extracted profit retained
    by the attacker rather than spent principal, since replaying target protocol calls at
    `B - 1` omits the searcher's internal builder bribe.
    """
    contracts = tuple(collect_distinct_contracts(tx.root))
    if tx.root.reverted:
        return ValueExtractionResult(contracts, (tx.tx_sender,), 0, {}, {}, False, 0)

    coalition_set = detect_attacker_coalition(tx)
    coinbase_norm = _norm_addr(block_coinbase)
    eth_call_value_delta = 0
    coinbase_bribe_wei = 0

    def walk_eth(f: CallFrame) -> None:
        nonlocal eth_call_value_delta, coinbase_bribe_wei
        if f.reverted:
            return
        if f.value_wei > 0 and f.call_type != "DELEGATECALL":
            in_coal = f.callee in coalition_set
            out_coal = f.caller in coalition_set
            if in_coal and not out_coal:
                eth_call_value_delta += f.value_wei
            elif out_coal and not in_coal:
                if coinbase_norm is not None and f.callee == coinbase_norm:
                    # EVM-universal PBS builder bribe (`COINBASE`): retained profit, not spent principal.
                    coinbase_bribe_wei += f.value_wei
                else:
                    eth_call_value_delta -= f.value_wei
        for ch in f.children:
            walk_eth(ch)

    walk_eth(tx.root)

    gas_cost_wei = 0
    all_token_deltas: dict[str, int] = {}
    bluechip_deltas: dict[str, int] = {}
    spent_nft = False

    if receipt:
        gas_used = _hex_to_int(receipt.get("gasUsed"))
        eff_price = _hex_to_int(receipt.get("effectiveGasPrice") or receipt.get("gasPrice"))
        gas_cost_wei = gas_used * eff_price
        for lg in receipt.get("logs") or []:
            if not isinstance(lg, dict):
                continue
            token_addr = _norm_addr(lg.get("address"))
            if not token_addr:
                continue
            topics = lg.get("topics") or []
            if len(topics) < 3:
                continue
            t0 = str(topics[0]).lower()
            if t0 == TRANSFER_TOPIC0:
                src = _topic_to_addr(topics[1])
                dst = _topic_to_addr(topics[2])
                in_c = dst in coalition_set
                out_c = src in coalition_set
                if len(topics) >= 4:
                    if out_c and not in_c:
                        spent_nft = True
                    continue
                amt = _hex_to_int(lg.get("data"))
                if amt <= 0:
                    continue
                if in_c and not out_c:
                    all_token_deltas[token_addr] = all_token_deltas.get(token_addr, 0) + amt
                elif out_c and not in_c:
                    all_token_deltas[token_addr] = all_token_deltas.get(token_addr, 0) - amt
            elif t0 in (ERC1155_SINGLE_TOPIC0, ERC1155_BATCH_TOPIC0) and len(topics) >= 4:
                src = _topic_to_addr(topics[2])
                dst = _topic_to_addr(topics[3])
                if (src in coalition_set) and (dst not in coalition_set):
                    spent_nft = True

    for t_addr, delta in all_token_deltas.items():
        if t_addr in tracked_tokens and delta != 0:
            sym = tracked_tokens[t_addr][0]
            bluechip_deltas[sym] = bluechip_deltas.get(sym, 0) + delta

    eth_delta_wei = eth_call_value_delta - gas_cost_wei
    weth_delta = bluechip_deltas.get("WETH", 0)

    zero_erc20_spent = (not spent_nft) and all(delta >= 0 for delta in all_token_deltas.values())
    zero_eth_principal_spent = (eth_call_value_delta + weth_delta) >= 0

    eth_weth_net = eth_delta_wei + weth_delta
    stable_or_btc_gain = (
        (bluechip_deltas.get("USDC", 0) > 0)
        or (bluechip_deltas.get("USDT", 0) > 0)
        or (bluechip_deltas.get("DAI", 0) > min_profit_wei)
        or (bluechip_deltas.get("WBTC", 0) > 0)
    )
    has_bluechip_profit = (eth_weth_net > min_profit_wei) or (
        stable_or_btc_gain and eth_call_value_delta >= 0
    )

    qualifies = (
        (len(contracts) >= min_contracts)
        and zero_erc20_spent
        and zero_eth_principal_spent
        and has_bluechip_profit
    )
    return ValueExtractionResult(
        distinct_contracts=contracts,
        coalition=tuple(sorted(coalition_set)),
        eth_delta_wei=eth_delta_wei,
        token_deltas=bluechip_deltas,
        all_token_deltas=all_token_deltas,
        is_multi_contract_value_extracting=qualifies,
        coinbase_bribe_wei=coinbase_bribe_wei,
    )


# =========================================================================
# 4. Content-Addressed (`keccak256`) Bytecode Cache, `.lep` Compiler & Manifests
# =========================================================================


class BytecodeDiskCache:
    """Thread-safe deduplicated `eth_getCode` cache persisting `<keccak256>.hex` under `code_cache/`."""

    def __init__(self, code_cache_dir: Path) -> None:
        self.code_cache_dir = code_cache_dir
        self.code_cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._addr_block_to_entry: dict[tuple[str, int], tuple[str, str] | None] = {}
        self._bytes_hash_memo: dict[bytes, str] = {}

    def ingest_raw_bytes(self, raw_bytes: bytes) -> tuple[str, str]:
        """Saves `raw_bytes` into `code_cache/<keccak256>.hex` and returns `(codehash_0x, filename)`."""
        if not raw_bytes:
            raise ValueError("cannot ingest empty runtime bytecode")
        sha_key = hashlib.sha256(raw_bytes).digest()
        with self._lock:
            ch_no_0x = self._bytes_hash_memo.get(sha_key)
        if ch_no_0x is None:
            ch_no_0x = keccak256(raw_bytes).hex()
            with self._lock:
                self._bytes_hash_memo[sha_key] = ch_no_0x
        filename = f"{ch_no_0x}.hex"
        target = self.code_cache_dir / filename
        with self._lock:
            if not target.is_file():
                tmp = self.code_cache_dir / f".tmp_{ch_no_0x}_{threading.get_ident()}.hex"
                tmp.write_text("0x" + raw_bytes.hex(), encoding="utf-8")
                tmp.replace(target)
        return ("0x" + ch_no_0x, filename)

    def get_or_fetch_code(
        self,
        rpc: RpcClient,
        address: str,
        fork_block: int,
    ) -> tuple[str, str] | None:
        """Fetches runtime bytecode at `(address, fork_block)` and returns `(codehash_0x, '<keccak256>.hex')`."""
        key = (address.lower(), fork_block)
        with self._lock:
            if key in self._addr_block_to_entry:
                return self._addr_block_to_entry[key]

        raw_code = rpc.call("eth_getCode", [address, hex(fork_block)])
        if not raw_code or not isinstance(raw_code, str):
            code_hex = ""
        else:
            s = raw_code.strip().lower()
            code_hex = s[2:] if s.startswith("0x") else s

        if not code_hex:
            with self._lock:
                self._addr_block_to_entry[key] = None
            return None

        raw_bytes = bytes.fromhex(code_hex)
        entry = self.ingest_raw_bytes(raw_bytes)
        with self._lock:
            self._addr_block_to_entry[key] = entry
        return entry

    def get_or_fetch_code_filename(
        self,
        rpc: RpcClient,
        address: str,
        fork_block: int,
    ) -> str | None:
        res = self.get_or_fetch_code(rpc, address, fork_block)
        return res[1] if res is not None else None


def _has_callback_reentry(frame: CallFrame, coal_set: set[str]) -> bool:
    """Returns True if `frame` calls back into `coal_set`, which then re-enters a protocol contract."""

    def scan(f: CallFrame, via_cb: bool) -> bool:
        if f.reverted or f.call_type == "STATICCALL":
            return False
        if f.call_type == "DELEGATECALL" and f.caller in coal_set:
            return any(scan(ch, via_cb) for ch in f.children)
        is_cb_hop = f.callee in coal_set
        if via_cb:
            if f.caller in coal_set and f.callee and f.callee not in coal_set and f.callee not in _PRECOMPILES:
                if f.selector is not None or bool(f.children):
                    return True
            if is_cb_hop:
                return any(scan(ch, True) for ch in f.children)
            return False
        return any(scan(ch, is_cb_hop) for ch in f.children)

    return any(scan(ch, False) for ch in frame.children)


def _gather_coalition_top_calls(root: CallFrame, coal_set: set[str]) -> list[CallFrame]:
    """Collects non-reverted, non-STATICCALL top-level protocol calls initiated by `coal_set`."""
    top_calls: list[CallFrame] = []

    def gather(f: CallFrame) -> None:
        if f.reverted or f.call_type == "STATICCALL":
            return
        if f.call_type == "DELEGATECALL" and f.caller in coal_set:
            for ch in f.children:
                gather(ch)
            return
        if f.caller in coal_set and f.callee and f.callee not in coal_set and f.callee not in _PRECOMPILES:
            if f.selector is not None or bool(f.children):
                top_calls.append(f)
            return
        if f.callee in coal_set:
            for ch in f.children:
                gather(ch)

    gather(root)
    return top_calls


def _collect_trace_callback_reentries(
    frame: CallFrame,
    coal_set: set[str],
    target_filter: set[str] | None = None,
) -> list[CallFrame]:
    """Collects non-reverted, non-STATICCALL callback re-entry calls from `coal_set` to target contracts."""
    reentries: list[CallFrame] = []

    def scan(f: CallFrame, via_cb: bool) -> None:
        if f.reverted or f.call_type == "STATICCALL":
            return
        if f.call_type == "DELEGATECALL" and f.caller in coal_set:
            for ch in f.children:
                scan(ch, via_cb)
            return
        is_cb_hop = f.callee in coal_set
        if via_cb:
            if f.caller in coal_set and f.callee and f.callee not in coal_set and f.callee not in _PRECOMPILES:
                allowed = (target_filter is None) or (f.callee in target_filter)
                if allowed and (f.selector is not None or f.value_wei > 0 or bool(f.children)):
                    reentries.append(f)
                return
            if is_cb_hop:
                for ch in f.children:
                    scan(ch, True)
            return
        for ch in f.children:
            scan(ch, is_cb_hop)

    for ch in frame.children:
        scan(ch, False)
    return reentries


@dataclass(frozen=True)
class StructuralComplexity:
    """Pure call-graph structural complexity metrics (zero protocol/selector/vuln heuristics)."""

    has_splice: bool
    num_contracts: int
    num_calls: int
    call_depth: int

    @property
    def is_complex(self) -> bool:
        """Pure call-graph non-triviality gate: splice OR >= 3 target contracts OR >= 3 effectful calls."""
        return self.has_splice or (self.num_contracts >= 3) or (self.num_calls >= 3)

    def sort_key(self, extracted_value_wei: int = 0) -> tuple[bool, bool, int, int, int, int]:
        return (
            self.has_splice,
            self.num_contracts >= 3,
            self.num_contracts,
            self.num_calls,
            self.call_depth,
            int(extracted_value_wei),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_splice": bool(self.has_splice),
            "num_contracts": int(self.num_contracts),
            "num_calls": int(self.num_calls),
            "call_depth": int(self.call_depth),
        }


def extracted_value_wei_from_result(val_res: ValueExtractionResult) -> int:
    """Returns conservative ETH-equivalent extracted value in wei for pure complexity tie-breaking."""
    total_wei = max(0, val_res.eth_delta_wei + val_res.token_deltas.get("WETH", 0))
    for tok_addr, (sym, _dec) in TRACKED_ERC20_TOKENS.items():
        if sym == "WETH":
            continue
        delta = val_res.token_deltas.get(sym, 0)
        if delta > 0 and tok_addr in BLUECHIP_ETH_EQUIV_RATES:
            dec, eth_rate = BLUECHIP_ETH_EQUIV_RATES[tok_addr]
            total_wei += int((delta / float(10**dec)) * eth_rate * 1e18)
    return total_wei


def compute_call_graph_complexity(
    tx: TxTrace,
    coalition: Sequence[str],
    *,
    max_bundle_contracts: int = 12,
) -> StructuralComplexity:
    """Computes pure call-graph structural complexity for a Pillar-1 candidate (zero protocol heuristics)."""
    coal_set = set(coalition)
    top_calls = _gather_coalition_top_calls(tx.root, coal_set)
    has_splice = any(_has_callback_reentry(f, coal_set) for f in top_calls)
    contracts_with_roles, _ = extract_call_tree_topology(
        tx, coalition, max_bundle_contracts=max_bundle_contracts
    )
    num_contracts = len(contracts_with_roles)

    def count_effectful_calls(frame: CallFrame, depth: int = 0) -> int:
        if depth > 8:
            return 0
        total = 1
        for rf in _collect_trace_callback_reentries(frame, coal_set):
            total += count_effectful_calls(rf, depth + 1)
        return total

    num_calls = sum(count_effectful_calls(tf) for tf in top_calls)

    def max_depth(frame: CallFrame) -> int:
        if frame.reverted or frame.call_type == "STATICCALL":
            return 0
        if not frame.children:
            return 1
        ch_d = [max_depth(ch) for ch in frame.children]
        return 1 + (max(ch_d) if ch_d else 0)

    call_depth = max((max_depth(tf) for tf in top_calls), default=max_depth(tx.root))
    return StructuralComplexity(
        has_splice=has_splice,
        num_contracts=num_contracts,
        num_calls=num_calls,
        call_depth=call_depth,
    )


def rank_and_filter_p1_candidates(
    candidates: Sequence[tuple[TxTrace, ValueExtractionResult]],
    *,
    min_complexity: str = DEFAULT_MIN_P1_COMPLEXITY,
    top_k: int = 0,
    max_bundle_contracts: int = 12,
) -> list[tuple[TxTrace, ValueExtractionResult]]:
    """Filters and sorts per-block Pillar-1 candidates by pure call-graph complexity descending before slicing `top_k`."""
    if min_complexity not in ("any", "complex"):
        raise ValueError(f"invalid min_complexity={min_complexity!r}; expected 'any' or 'complex'")
    scored: list[tuple[tuple[bool, bool, int, int, int, int], int, tuple[TxTrace, ValueExtractionResult]]] = []
    for idx, pair in enumerate(candidates):
        tx, val_res = pair
        comp = compute_call_graph_complexity(tx, val_res.coalition, max_bundle_contracts=max_bundle_contracts)
        if min_complexity == "complex" and not comp.is_complex:
            continue
        val_wei = extracted_value_wei_from_result(val_res)
        scored.append((comp.sort_key(val_wei), -idx, pair))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ranked = [item[2] for item in scored]
    if top_k > 0:
        return ranked[:top_k]
    return ranked


def decompose_independent_cycles(
    tx: TxTrace,
    coalition: Sequence[str],
) -> list[TxTrace]:
    """Splits a batched multi-cycle bot tx into independent self-contained callback cycles."""
    coal_set = set(coalition)
    top_calls = _gather_coalition_top_calls(tx.root, coal_set)
    cb_cycles = [f for f in top_calls if _has_callback_reentry(f, coal_set)]
    if len(cb_cycles) < 2:
        return [tx]

    decomposed: list[TxTrace] = []
    for cf in cb_cycles:
        if cf.caller == tx.tx_sender:
            cycle_root = cf
        else:
            cycle_root = CallFrame(
                call_type="CALL",
                caller=tx.tx_sender,
                callee=cf.caller,
                selector="0x00000000",
                calldata_hex="0x00000000",
                value_wei=cf.value_wei,
                reverted=False,
                children=[cf],
            )
        decomposed.append(
            TxTrace(
                tx_hash=tx.tx_hash,
                block_number=tx.block_number,
                tx_sender=tx.tx_sender,
                root=cycle_root,
            )
        )
    return decomposed


def extract_call_tree_topology(
    tx: TxTrace,
    coalition: Sequence[str],
    max_bundle_contracts: int = 12,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Extracts `(contracts_with_roles, directed_links)` directly from a transaction call tree."""
    coal_set = set(coalition)
    ordered_addrs: list[str] = []
    seen: set[str] = set()
    delegate_pairs: list[tuple[str, str]] = []
    call_links: list[tuple[str, str]] = []
    proxies: set[str] = set()
    impls: set[str] = set()

    def consider(addr: str) -> None:
        if not addr or addr in _PRECOMPILES or addr == tx.tx_sender or addr in coal_set:
            return
        if addr not in seen and len(ordered_addrs) < max_bundle_contracts:
            seen.add(addr)
            ordered_addrs.append(addr)

    def walk_direct(f: CallFrame) -> None:
        if f.reverted or f.call_type == "STATICCALL":
            return
        if f.call_type == "DELEGATECALL" and f.caller in coal_set:
            for ch in f.children:
                walk_direct(ch)
            return
        if f.caller in coal_set and f.callee and f.callee not in coal_set and f.callee not in _PRECOMPILES:
            if f.selector is not None or bool(f.children):
                consider(f.callee)
                for ch in f.children:
                    if not ch.reverted and ch.call_type == "DELEGATECALL" and ch.caller == f.callee and ch.callee:
                        consider(ch.callee)
        for ch in f.children:
            walk_direct(ch)

    walk_direct(tx.root)

    def walk(f: CallFrame) -> None:
        if f.reverted:
            return
        is_contract_call = (
            bool(f.callee)
            and f.callee not in _PRECOMPILES
            and (
                (f.selector is not None)
                or bool(f.children)
                or f.call_type in ("DELEGATECALL", "STATICCALL", "CALLCODE")
            )
        )
        if f.call_type == "DELEGATECALL" and f.caller in coal_set:
            for ch in f.children:
                walk(ch)
            return
        if is_contract_call:
            consider(f.callee)
            if f.call_type == "DELEGATECALL" and f.caller and f.callee and f.caller != f.callee:
                consider(f.caller)
                delegate_pairs.append((f.caller, f.callee))
                proxies.add(f.caller)
                impls.add(f.callee)
            elif f.caller and f.callee and f.caller != f.callee:
                call_links.append((f.caller, f.callee))
        for ch in f.children:
            walk(ch)

    walk(tx.root)

    included = set(ordered_addrs)
    contracts_with_roles: list[tuple[str, str]] = []
    for idx, addr in enumerate(ordered_addrs):
        if addr in TRACKED_ERC20_TOKENS:
            role = "token"
        elif addr in proxies:
            role = "proxy"
        elif addr in impls:
            role = "impl"
        elif idx == 0:
            role = "victim"
        else:
            role = "peer"
        contracts_with_roles.append((addr, role))

    links: list[tuple[str, str]] = []
    seen_links: set[tuple[str, str]] = set()
    for src, dst in delegate_pairs + call_links:
        if src in included and dst in included and src != dst and (src, dst) not in seen_links:
            seen_links.add((src, dst))
            links.append((src, dst))

    return contracts_with_roles, links


def build_tx_deployment_manifest(
    rpc: RpcClient,
    tx: TxTrace,
    coalition: Sequence[str],
    fork_block: int,
    manifests_dir: Path,
    bytecode_cache: BytecodeDiskCache,
    sample_id: str,
    max_bundle_contracts: int = 12,
) -> tuple[Path, list[dict[str, str]]] | None:
    """Builds a portable `DeploymentManifest` JSON and structured `target_contracts` metadata list."""
    contracts_with_roles, raw_links = extract_call_tree_topology(
        tx, coalition, max_bundle_contracts=max_bundle_contracts
    )
    if not contracts_with_roles:
        return None

    manifest_contracts: list[dict[str, str]] = []
    target_contracts: list[dict[str, str]] = []
    live_addrs: set[str] = set()

    for addr, role in contracts_with_roles:
        fetched = bytecode_cache.get_or_fetch_code(rpc, addr, fork_block)
        if fetched is None:
            continue
        codehash_0x, code_file = fetched
        ch_no_0x = codehash_0x[2:]
        manifest_contracts.append(
            {
                "address": addr,
                "shard": f"../code_cache/{code_file}",
                "role": role,
            }
        )
        target_contracts.append(
            {
                "address": addr,
                "codehash": codehash_0x,
                "role": role,
                "lep_relpath": f"lep_cache/{ch_no_0x}.lep",
                "code_relpath": f"code_cache/{code_file}",
            }
        )
        live_addrs.add(addr)

    if not manifest_contracts:
        return None

    manifest_links = [
        {"from": src, "to": dst}
        for src, dst in raw_links
        if src in live_addrs and dst in live_addrs
    ]

    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / f"{sample_id}.json"
    manifest_path.write_text(
        json.dumps({"contracts": manifest_contracts, "links": manifest_links}, indent=2),
        encoding="utf-8",
    )
    return manifest_path, target_contracts


# =========================================================================
# 5. Mechanical Multi-Contract Call-Tree -> Structured `Step`/`Splice` Witness
# =========================================================================


def _render_expr(expr: dict[str, Any]) -> str:
    k = expr["kind"]
    if k == "hole":
        return f"?{expr['name']}"
    if k == "ref":
        return str(expr["name"])
    if k == "contract":
        return f"c{expr['id']}"
    if k == "role":
        return str(expr["role"])
    if k == "hex":
        return str(expr["value"])
    if k == "uint":
        return str(expr["value"])
    raise ValueError(f"unknown expr kind: {k}")


def render_skeleton_dict(skeleton: dict[str, Any]) -> str:
    """Renders a structured `Step`/`Splice` program dict to canonical human-readable trace notation."""

    def render_step(st: dict[str, Any]) -> str:
        k = st["kind"]
        if k == "call":
            args_s = ", ".join(_render_expr(a) for a in st.get("args", []))
            val = st.get("value")
            val_s = f", value={_render_expr(val)}" if val is not None else ""
            return f"call(c{st['contract']}, {st['selector']}, [{args_s}]{val_s})"
        if k == "splice":
            body_s = "; ".join(render_step(b) for b in st.get("body", []))
            args = st.get("args") or []
            args_s = ", args=[" + ", ".join(_render_expr(a) for a in args) + "]" if args else ""
            val = st.get("value")
            val_s = f", value={_render_expr(val)}" if val is not None else ""
            return f"splice(c{st['contract']}.{st['selector']}@{st['call_site']} <= [{body_s}]{args_s}{val_s})"
        if k == "let":
            src = st["source"]
            if src["kind"] == "ret":
                return f"let {st['name']} = ret({src['step']})"
            return f"let {st['name']} = log({src['step']}, {src['topic0']}, {src['word_idx']})"
        if k == "warp":
            return f"warp({_render_expr(st['delta'])})"
        if k == "roll":
            return f"roll({_render_expr(st['delta'])})"
        raise ValueError(f"unknown step kind: {k}")

    return ";\n".join(render_step(s) for s in skeleton.get("steps", []))


def abstract_call_tree_to_lambda_evm(
    root: CallFrame,
    exported_graph: dict[str, Any],
    attacker_addrs: set[str] | None = None,
    goal: dict[str, Any] | None = None,
    max_steps: int = 12,
) -> tuple[str, dict[str, Any]]:
    """Lifts a multi-contract call tree into a structured `Step`/`Splice` witness tree with concrete calldatas/values."""
    addr_to_cid: dict[str, int] = {}
    cid_to_addr: dict[int, str] = {}
    entry_arity: dict[tuple[int, str], int] = {}
    entry_param_types: dict[tuple[int, str], list[str]] = {}
    call_sites: dict[tuple[int, str], list[int]] = {}
    effectful_entries: set[tuple[int, str]] = set()
    entry_node_to_key: dict[int, tuple[int, str]] = {}

    for c in exported_graph.get("contracts", []):
        cid = int(c["id"])
        addr = _norm_addr(c.get("address"))
        if addr:
            addr_to_cid[addr] = cid
            cid_to_addr[cid] = addr
        for ent in c.get("entries", []):
            sel = str(ent["selector"]).lower()
            params = ent.get("params") or []
            entry_arity[(cid, sel)] = len(params)
            entry_param_types[(cid, sel)] = [str(p.get("ty", "")).lower() for p in params]

    for node in exported_graph.get("nodes", []):
        kind = node.get("kind")
        if kind == "Entry":
            cid = int(node["contract"])
            sel = str(node.get("selector") or "").lower()
            entry_node_to_key[int(node["id"])] = (cid, sel)
        elif kind == "CallSite":
            cid = int(node["contract"])
            sel = str(node.get("selector") or "").lower()
            cs = node.get("call_site")
            cs_id = int(cs) if cs is not None else int(node.get("pc") or 0)
            call_sites.setdefault((cid, sel), []).append(cs_id)
            effectful_entries.add((cid, sel))

    for edge in exported_graph.get("edges", []):
        if edge.get("kind") == "RawWrite":
            key = entry_node_to_key.get(int(edge.get("src", -1)))
            if key is not None:
                effectful_entries.add(key)

    proxy_impl_pairs: set[tuple[int, int]] = set()

    def _collect_delegate_pairs(f: CallFrame) -> None:
        if f.reverted:
            return
        if (
            f.call_type == "DELEGATECALL"
            and f.caller in addr_to_cid
            and f.callee in addr_to_cid
            and f.caller != f.callee
        ):
            proxy_impl_pairs.add((addr_to_cid[f.caller], addr_to_cid[f.callee]))
        for ch in f.children:
            _collect_delegate_pairs(ch)

    _collect_delegate_pairs(root)
    if proxy_impl_pairs:
        impl_sels: dict[int, list[str]] = {}
        for cid, sel in list(entry_arity.keys()):
            impl_sels.setdefault(cid, []).append(sel)
        for proxy_cid, impl_cid in proxy_impl_pairs:
            for sel in impl_sels.get(impl_cid, ()):
                if (proxy_cid, sel) not in entry_arity:
                    entry_arity[(proxy_cid, sel)] = entry_arity[(impl_cid, sel)]
                    entry_param_types[(proxy_cid, sel)] = list(entry_param_types.get((impl_cid, sel), ()))
                if (impl_cid, sel) in call_sites and (proxy_cid, sel) not in call_sites:
                    call_sites[(proxy_cid, sel)] = list(call_sites[(impl_cid, sel)])
                if (impl_cid, sel) in effectful_entries:
                    effectful_entries.add((proxy_cid, sel))

    attackers = {a for a in (attacker_addrs or set()) if a}
    hole_idx = 0
    val_idx = 0

    def next_hole() -> dict[str, Any]:
        nonlocal hole_idx
        h = {"kind": "hole", "name": f"x{hole_idx}"}
        hole_idx += 1
        return h

    def next_val_hole() -> dict[str, Any]:
        nonlocal val_idx
        h = {"kind": "hole", "name": f"v{val_idx}"}
        val_idx += 1
        return h

    def _decode_word_addr(calldata_hex: str, word_idx: int) -> str | None:
        raw = calldata_hex[2:] if calldata_hex.startswith("0x") else calldata_hex
        word = raw[8 + word_idx * 64 : 8 + (word_idx + 1) * 64].lower()
        return ("0x" + word[24:]) if len(word) == 64 else None

    def _compact_calldata(calldata_hex: str) -> str:
        s = calldata_hex.strip().lower()
        if not s.startswith("0x"):
            s = "0x" + s
        # Bound pathological multi-KB calldata blobs so every row stays compact (< 4 KB/row).
        return s if len(s) <= 1026 else s[:1026]

    def is_effectful_frame(frame: CallFrame, cid: int, sel: str) -> bool:
        if frame.call_type == "STATICCALL":
            return False
        if frame.value_wei > 0:
            return True
        if (cid, sel) in effectful_entries:
            return True
        return any(
            not ch.reverted and ch.call_type != "STATICCALL"
            for ch in frame.children
        )

    def infer_args(frame: CallFrame, cid: int, sel: str, actor_role: str) -> list[dict[str, Any]]:
        arity = entry_arity.get((cid, sel))
        ptypes = entry_param_types.get((cid, sel), [])
        if arity is None:
            raw = frame.calldata_hex[2:] if frame.calldata_hex.startswith("0x") else frame.calldata_hex
            arg_bytes = max(0, (len(raw) // 2) - 4)
            arity = min(8, arg_bytes // 32)
        args: list[dict[str, Any]] = []
        raw = frame.calldata_hex[2:] if frame.calldata_hex.startswith("0x") else frame.calldata_hex
        for i in range(arity):
            word_hex = raw[8 + i * 64 : 8 + (i + 1) * 64].lower()
            pty = ptypes[i] if i < len(ptypes) else ""
            if len(word_hex) == 64:
                low160 = "0x" + word_hex[24:]
                if low160 in addr_to_cid:
                    args.append({"kind": "contract", "id": addr_to_cid[low160]})
                    continue
                if low160 in attackers:
                    args.append({"kind": "role", "role": actor_role})
                    continue
                if word_hex in ("0" * 64, "0" * 63 + "1") and pty not in ("bytes", "string") and not pty.endswith("[]"):
                    args.append({"kind": "uint", "value": "1" if word_hex.endswith("1") else "0"})
                    continue
            args.append(next_hole())
        return args

    def collect_callback_reentries(frame: CallFrame) -> list[CallFrame]:
        reentries: list[CallFrame] = []

        def scan(f: CallFrame, via_external_cb: bool) -> None:
            if f.reverted or f.call_type == "STATICCALL":
                return
            if f.call_type == "DELEGATECALL" and f.caller in attackers:
                for ch in f.children:
                    scan(ch, via_external_cb)
                return
            in_graph = f.callee in addr_to_cid and f.selector is not None
            is_cb_hop = f.callee in attackers
            if via_external_cb:
                if in_graph and f.caller in attackers:
                    cid = addr_to_cid[f.callee]
                    sel = f.selector.lower()
                    if is_effectful_frame(f, cid, sel):
                        reentries.append(f)
                    return
                if is_cb_hop:
                    for ch in f.children:
                        scan(ch, True)
                return
            for ch in f.children:
                scan(ch, is_cb_hop)

        for ch in frame.children:
            scan(ch, False)
        return reentries

    approved_pairs: set[tuple[int, int]] = set()

    def collect_required_approvals(frame: CallFrame) -> list[tuple[int, int]]:
        needed: list[tuple[int, int]] = []

        def scan(f: CallFrame) -> None:
            if f.reverted or f.call_type == "STATICCALL":
                return
            if f.callee in attackers:
                return
            if (
                f.call_type != "DELEGATECALL"
                and f.selector == SEL_TRANSFER_FROM
                and f.callee in addr_to_cid
                and f.caller in addr_to_cid
                and f.caller not in attackers
            ):
                src = _decode_word_addr(f.calldata_hex, 0)
                if src in attackers:
                    pair = (addr_to_cid[f.callee], addr_to_cid[f.caller])
                    if pair[0] != pair[1] and pair not in approved_pairs and pair not in needed:
                        needed.append(pair)
            for ch in f.children:
                scan(ch)

        for ch in frame.children:
            scan(ch)
        return needed

    def make_approve_step(tok_cid: int, spender_cid: int) -> dict[str, Any]:
        spender_addr = cid_to_addr.get(spender_cid, "0x" + "0" * 40)
        approve_cd = (
            SEL_APPROVE
            + "0" * 24
            + spender_addr.removeprefix("0x")
            + f"{int(MAX_APPROVE_UINT):064x}"
        )
        return {
            "kind": "call",
            "contract": tok_cid,
            "target": cid_to_addr.get(tok_cid, ""),
            "selector": SEL_APPROVE,
            "args": [
                {"kind": "contract", "id": spender_cid},
                {"kind": "uint", "value": MAX_APPROVE_UINT},
            ],
            "value_wei": "0",
            "calldata_hex": approve_cd,
        }

    top_frames: list[CallFrame] = []

    def gather_top_frames(frame: CallFrame) -> None:
        if len(top_frames) >= max_steps or frame.reverted:
            return
        if frame.call_type == "DELEGATECALL" and frame.caller in attackers:
            for ch in frame.children:
                if len(top_frames) >= max_steps:
                    break
                gather_top_frames(ch)
            return
        if frame.callee in addr_to_cid and frame.selector is not None:
            cid = addr_to_cid[frame.callee]
            if is_effectful_frame(frame, cid, frame.selector.lower()):
                top_frames.append(frame)
            return
        if frame.callee in attackers:
            for ch in frame.children:
                if len(top_frames) >= max_steps:
                    break
                gather_top_frames(ch)

    gather_top_frames(root)
    canonical_role = "callback" if any(collect_callback_reentries(f) for f in top_frames) else "attacker"

    def lift_graph_frame(frame: CallFrame, depth: int = 0) -> list[dict[str, Any]]:
        if frame.reverted or frame.callee not in addr_to_cid or not frame.selector:
            return []
        cid = addr_to_cid[frame.callee]
        sel = frame.selector.lower()
        if not is_effectful_frame(frame, cid, sel):
            return []

        if sel == SEL_APPROVE:
            sp = _decode_word_addr(frame.calldata_hex, 0)
            if sp in addr_to_cid:
                approved_pairs.add((cid, addr_to_cid[sp]))

        prefix_steps: list[dict[str, Any]] = []
        for tok_cid, sp_cid in collect_required_approvals(frame):
            approved_pairs.add((tok_cid, sp_cid))
            prefix_steps.append(make_approve_step(tok_cid, sp_cid))

        reentries = collect_callback_reentries(frame) if depth < 8 else []
        args = infer_args(frame, cid, sel, actor_role=canonical_role)
        val_expr = next_val_hole() if frame.value_wei > 0 else None

        if reentries:
            body_steps: list[dict[str, Any]] = []
            for rf in reentries[:12]:
                body_steps.extend(lift_graph_frame(rf, depth=depth + 1))
            if body_steps:
                cs_list = call_sites.get((cid, sel))
                cs_id = cs_list[0] if cs_list else 0
                step: dict[str, Any] = {
                    "kind": "splice",
                    "contract": cid,
                    "target": frame.callee,
                    "selector": sel,
                    "call_site": cs_id,
                    "body": body_steps,
                    "args": args,
                    "value_wei": str(frame.value_wei),
                    "calldata_hex": _compact_calldata(frame.calldata_hex),
                }
                if val_expr is not None:
                    step["value"] = val_expr
                return prefix_steps + [step]

        step = {
            "kind": "call",
            "contract": cid,
            "target": frame.callee,
            "selector": sel,
            "args": args,
            "value_wei": str(frame.value_wei),
            "calldata_hex": _compact_calldata(frame.calldata_hex),
        }
        if val_expr is not None:
            step["value"] = val_expr
        return prefix_steps + [step]

    steps: list[dict[str, Any]] = []
    for tf in top_frames:
        if len(steps) >= max_steps:
            break
        steps.extend(lift_graph_frame(tf, depth=0))

    weth_cid = addr_to_cid.get(WETH_MAINNET)
    if weth_cid is not None and steps and len(steps) < max_steps:
        weth_received = False
        needs_weth_deposit = False

        def _scan_weth_causality(f: CallFrame) -> None:
            nonlocal weth_received, needs_weth_deposit
            if needs_weth_deposit or f.reverted or f.call_type == "STATICCALL":
                return
            if f.callee == WETH_MAINNET and f.call_type != "DELEGATECALL":
                sel = (f.selector or "").lower()
                if sel == SEL_WETH_DEPOSIT or (not sel and f.value_wei > 0):
                    if f.caller in attackers:
                        weth_received = True
                elif sel == SEL_TRANSFER:
                    dst = _decode_word_addr(f.calldata_hex, 0)
                    if f.caller not in attackers and dst in attackers:
                        weth_received = True
                    elif f.caller in attackers and dst not in attackers and not weth_received:
                        needs_weth_deposit = True
                        return
                elif sel == SEL_TRANSFER_FROM:
                    src = _decode_word_addr(f.calldata_hex, 0)
                    dst = _decode_word_addr(f.calldata_hex, 1)
                    if src not in attackers and dst in attackers:
                        weth_received = True
                    elif src in attackers and dst not in attackers and not weth_received:
                        needs_weth_deposit = True
                        return
                elif sel == SEL_WETH_WITHDRAW and f.caller in attackers:
                    if not weth_received:
                        needs_weth_deposit = True
                        return
            for ch in f.children:
                _scan_weth_causality(ch)
                if needs_weth_deposit:
                    return

        for tf in top_frames:
            _scan_weth_causality(tf)
            if needs_weth_deposit:
                break

        if needs_weth_deposit:
            steps.insert(
                0,
                {
                    "kind": "call",
                    "contract": weth_cid,
                    "target": WETH_MAINNET,
                    "selector": SEL_WETH_DEPOSIT,
                    "args": [],
                    "value": next_val_hole(),
                    "value_wei": "0",
                    "calldata_hex": SEL_WETH_DEPOSIT,
                },
            )

    goal_dict = goal or {"kind": "econ", "min_profit_wei": "1000000000000000"}
    skeleton_dict: dict[str, Any] = {"goal": goal_dict, "steps": steps}
    return render_skeleton_dict(skeleton_dict), skeleton_dict


def _decode_word_addr_raw(calldata_hex: str, word_idx: int) -> str | None:
    raw = calldata_hex[2:] if calldata_hex.startswith("0x") else calldata_hex
    word = raw[8 + word_idx * 64 : 8 + (word_idx + 1) * 64].lower()
    return ("0x" + word[24:]) if len(word) == 64 else None


def _decode_word_u256_raw(calldata_hex: str, word_idx: int) -> int:
    raw = calldata_hex[2:] if calldata_hex.startswith("0x") else calldata_hex
    word = raw[8 + word_idx * 64 : 8 + (word_idx + 1) * 64].lower()
    if len(word) != 64:
        return 0
    try:
        return int(word, 16)
    except ValueError:
        return 0


def _rewrite_coalition_calldata(calldata_hex: str, attackers: set[str], actor_addr: str) -> str:
    """Rewrites 32-byte ABI-encoded coalition addresses in concrete calldata to the canonical `revm` actor."""
    s = (calldata_hex or "0x").strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    raw = s[2:]
    if len(raw) < 8 + 64 or not attackers:
        return s
    sel = raw[:8]
    body = raw[8:]
    actor_word = "0" * 24 + actor_addr.removeprefix("0x").lower()
    full_words = len(body) // 64
    out_words: list[str] = []
    for i in range(full_words):
        w = body[i * 64 : (i + 1) * 64]
        if w[:24] == "0" * 24 and ("0x" + w[24:]) in attackers:
            out_words.append(actor_word)
        else:
            out_words.append(w)
    rem = body[full_words * 64 :]
    return "0x" + sel + "".join(out_words) + rem


def _steps_have_splice(steps: Sequence[dict[str, Any]]) -> bool:
    for st in steps:
        if not isinstance(st, dict):
            continue
        if st.get("kind") == "splice":
            return True
        body = st.get("body")
        if isinstance(body, list) and _steps_have_splice(body):
            return True
    return False


def extract_callback_returns_from_trace(
    root: CallFrame,
    attacker_addrs: set[str] | None = None,
) -> tuple[dict[str, list[str]], list[str] | None]:
    """Extracts exact trace-observed ABI return words for protocol->coalition callbacks (zero heuristics)."""
    attackers = {a for a in (attacker_addrs or set()) if a}
    if not attackers:
        return {}, None
    top_calls = _gather_coalition_top_calls(root, attackers)
    sel_returns: dict[str, list[str]] = {}
    fallback_ret: list[str] | None = None

    def _decode_ret_words(out_hex: str) -> list[str]:
        s = (out_hex or "").strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        if len(s) < 64 or len(s) % 64 != 0:
            return []
        n_words = min(len(s) // 64, 8)
        return ["0x" + s[i * 64 : (i + 1) * 64] for i in range(n_words)]

    def scan(f: CallFrame) -> None:
        nonlocal fallback_ret
        if f.reverted or f.call_type == "STATICCALL":
            return
        if f.callee in attackers and f.caller not in attackers:
            words = _decode_ret_words(f.output_hex)
            if words:
                if f.selector:
                    sel_returns[f.selector.lower()] = words
                elif fallback_ret is None:
                    fallback_ret = words
        for ch in f.children:
            scan(ch)

    for tf in top_calls:
        for ch in tf.children:
            scan(ch)

    return sel_returns, fallback_ret


def build_concrete_steps_from_trace(
    root: CallFrame,
    target_contracts: Sequence[dict[str, str]],
    attacker_addrs: set[str] | None = None,
    max_steps: int = 12,
) -> list[dict[str, Any]]:
    """Builds concrete `call`/`splice` steps directly from a call tree WITHOUT calling `export-graph`.

    Used by the zero-`.lep` `loom-fuzz concrete-check` pre-filter (~15 ms in raw `revm 42`) and
    pre-execution `topology_key` deduplication. Preserves full ABI calldata (rewriting coalition
    addresses to `DEFAULT_CALLBACK_ADDR` when spliced or `DEFAULT_ATTACKER_ADDR` otherwise),
    prepends trace-derived `approve` prefixes when `transferFrom(coalition, ...)` appears, and
    prepends exact trace-derived `WETH.deposit` when pre-existing WETH balance is spent first.
    """
    live_targets = {
        addr
        for addr in (_norm_addr(c.get("address")) for c in target_contracts)
        if addr is not None
    }
    if not live_targets:
        return []

    attackers = {a for a in (attacker_addrs or set()) if a}
    top_frames: list[CallFrame] = []

    def gather_top(frame: CallFrame) -> None:
        if len(top_frames) >= max_steps or frame.reverted or frame.call_type == "STATICCALL":
            return
        if frame.call_type == "DELEGATECALL" and frame.caller in attackers:
            for ch in frame.children:
                if len(top_frames) >= max_steps:
                    break
                gather_top(ch)
            return
        if frame.callee in live_targets and (frame.selector is not None or frame.value_wei > 0 or bool(frame.children)):
            top_frames.append(frame)
            return
        if frame.callee in attackers:
            for ch in frame.children:
                if len(top_frames) >= max_steps:
                    break
                gather_top(ch)

    gather_top(root)
    if not top_frames:
        return []

    has_any_splice = any(
        bool(_collect_trace_callback_reentries(tf, attackers, target_filter=live_targets))
        for tf in top_frames
    )
    actor_addr = DEFAULT_CALLBACK_ADDR if has_any_splice else DEFAULT_ATTACKER_ADDR
    approved_pairs: set[tuple[str, str]] = set()

    def collect_required_approvals(frame: CallFrame) -> list[tuple[str, str]]:
        needed: list[tuple[str, str]] = []

        def scan(f: CallFrame) -> None:
            if f.reverted or f.call_type == "STATICCALL":
                return
            if f.callee in attackers:
                return
            if (
                f.call_type != "DELEGATECALL"
                and f.selector == SEL_TRANSFER_FROM
                and f.callee in live_targets
                and f.caller in live_targets
                and f.caller not in attackers
            ):
                src = _decode_word_addr_raw(f.calldata_hex, 0)
                if src in attackers:
                    pair = (f.callee, f.caller)
                    if pair[0] != pair[1] and pair not in approved_pairs and pair not in needed:
                        needed.append(pair)
            for ch in f.children:
                scan(ch)

        for ch in frame.children:
            scan(ch)
        return needed

    def make_concrete_approve(tok_addr: str, spender_addr: str) -> dict[str, Any]:
        approve_cd = (
            SEL_APPROVE
            + "0" * 24
            + spender_addr.removeprefix("0x")
            + f"{int(MAX_APPROVE_UINT):064x}"
        )
        return {
            "kind": "call",
            "target": tok_addr,
            "calldata_hex": approve_cd,
            "value_wei": "0",
        }

    def lift_concrete(frame: CallFrame, depth: int = 0) -> list[dict[str, Any]]:
        if frame.reverted or frame.call_type == "STATICCALL" or frame.callee not in live_targets:
            return []
        if frame.selector is None and frame.value_wei <= 0 and not frame.children:
            return []

        sel = (frame.selector or "").lower()
        if sel == SEL_APPROVE:
            sp = _decode_word_addr_raw(frame.calldata_hex, 0)
            if sp in live_targets:
                approved_pairs.add((frame.callee, sp))

        prefix_steps: list[dict[str, Any]] = []
        for tok_addr, sp_addr in collect_required_approvals(frame):
            approved_pairs.add((tok_addr, sp_addr))
            prefix_steps.append(make_concrete_approve(tok_addr, sp_addr))

        rewritten_cd = _rewrite_coalition_calldata(frame.calldata_hex, attackers, actor_addr)
        reentries = (
            _collect_trace_callback_reentries(frame, attackers, target_filter=live_targets)
            if depth < 8
            else []
        )
        if reentries:
            body_steps: list[dict[str, Any]] = []
            for rf in reentries[:12]:
                body_steps.extend(lift_concrete(rf, depth=depth + 1))
            if body_steps:
                step: dict[str, Any] = {
                    "kind": "splice",
                    "target": frame.callee,
                    "calldata_hex": rewritten_cd,
                    "value_wei": str(frame.value_wei),
                    "body": body_steps,
                }
                return prefix_steps + [step]

        return prefix_steps + [
            {
                "kind": "call",
                "target": frame.callee,
                "calldata_hex": rewritten_cd,
                "value_wei": str(frame.value_wei),
            }
        ]

    steps: list[dict[str, Any]] = []
    for tf in top_frames:
        if len(steps) >= max_steps:
            break
        steps.extend(lift_concrete(tf, depth=0))

    # Trace-derived WETH working-capital closure: if coalition spent/withdrew WETH before receiving it,
    # wrap the exact minimum initial WETH balance needed at step 0 (zero false negatives on WETH arbs).
    if WETH_MAINNET in live_targets and steps and len(steps) < max_steps:
        weth_bal = 0
        min_weth_bal = 0

        def scan_weth(f: CallFrame) -> None:
            nonlocal weth_bal, min_weth_bal
            if f.reverted or f.call_type == "STATICCALL":
                return
            if f.callee == WETH_MAINNET and f.call_type != "DELEGATECALL":
                sel = (f.selector or "").lower()
                if sel == SEL_WETH_DEPOSIT or (not sel and f.value_wei > 0):
                    if f.caller in attackers:
                        weth_bal += f.value_wei
                elif sel == SEL_TRANSFER:
                    dst = _decode_word_addr_raw(f.calldata_hex, 0)
                    amt = _decode_word_u256_raw(f.calldata_hex, 1)
                    if f.caller not in attackers and dst in attackers:
                        weth_bal += amt
                    elif f.caller in attackers and dst not in attackers:
                        weth_bal -= amt
                elif sel == SEL_TRANSFER_FROM:
                    src = _decode_word_addr_raw(f.calldata_hex, 0)
                    dst = _decode_word_addr_raw(f.calldata_hex, 1)
                    amt = _decode_word_u256_raw(f.calldata_hex, 2)
                    if src not in attackers and dst in attackers:
                        weth_bal += amt
                    elif src in attackers and dst not in attackers:
                        weth_bal -= amt
                elif sel == SEL_WETH_WITHDRAW and f.caller in attackers:
                    weth_bal -= _decode_word_u256_raw(f.calldata_hex, 0)
                if weth_bal < min_weth_bal:
                    min_weth_bal = weth_bal
            for ch in f.children:
                scan_weth(ch)

        for tf in top_frames:
            scan_weth(tf)

        if min_weth_bal < 0:
            steps.insert(
                0,
                {
                    "kind": "call",
                    "target": WETH_MAINNET,
                    "calldata_hex": SEL_WETH_DEPOSIT,
                    "value_wei": str(-min_weth_bal),
                },
            )

    return steps


# =========================================================================
# 6. Subprocess Bridges (`loom-fuzz` `.lep` Compilation & Pillar-1 Oracle Gate)
# =========================================================================


def _subprocess_env(rpc_url: str | None, api_key: str | None, lep_cache_dir: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if not rpc_url or any(h in rpc_url for h in ("127.0.0.1", "localhost", "[::1]")):
        for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(proxy_var, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"
    if api_key:
        env["BLOCKMACHINE_API_KEY"] = api_key
    if lep_cache_dir is not None:
        env["LOOM_LEP_CACHE_DIR"] = str(lep_cache_dir)
    return env


def ensure_lep_shards_compiled(
    loom_fuzz_bin: Path,
    target_contracts: Sequence[dict[str, str]],
    code_cache_dir: Path,
    lep_cache_dir: Path,
    *,
    batch_size: int = 8,
    max_workers: int | None = None,
    timeout_secs: int = 120,
) -> int:
    """Compiles uncached `code_cache/<codehash>.hex` bytecodes into `loom-evm v0.21.0` `lep_cache/<codehash>.lep`.

    Skips in `O(1)` when every `<codehash>.lep` already exists on disk (zero subprocess overhead).
    Defaults to 1-contract manifests compiled concurrently across worker threads so each contract
    skips multi-contract `.lq` cross-products in `O(1)` (`min_contracts_required`) and never suffers
    multi-contract batch timeouts.
    """
    lep_cache_dir.mkdir(parents=True, exist_ok=True)
    missing: list[tuple[str, Path]] = []
    seen_ch: set[str] = set()

    for idx, entry in enumerate(target_contracts):
        ch_0x = _norm_codehash(entry.get("codehash"))
        if not ch_0x or ch_0x in seen_ch:
            continue
        seen_ch.add(ch_0x)
        ch_no_0x = ch_0x[2:]
        lep_file = lep_cache_dir / f"{ch_no_0x}.lep"
        if lep_file.is_file() and lep_file.stat().st_size > 0:
            continue
        hex_file = code_cache_dir / f"{ch_no_0x}.hex"
        if not hex_file.is_file():
            code_rel = entry.get("code_relpath") or ""
            alt = code_cache_dir / Path(code_rel).name
            if alt.is_file():
                hex_file = alt
            else:
                continue
        addr = _norm_addr(entry.get("address")) or f"0x{(idx + 1):040x}"
        missing.append((addr, hex_file.resolve()))

    if not missing:
        return 0

    env = _subprocess_env(None, None, lep_cache_dir)

    def _compile_batch(batch: list[tuple[str, Path]]) -> bool:
        with tempfile.TemporaryDirectory(prefix="loom_lep_batch_") as td:
            td_path = Path(td)
            mf_path = td_path / "batch_manifest.json"
            out_path = td_path / "unused_graph.json"
            mf_contracts = [
                {"address": addr, "shard": str(hpath), "role": "peer"}
                for addr, hpath in batch
            ]
            mf_path.write_text(
                json.dumps({"contracts": mf_contracts, "links": []}),
                encoding="utf-8",
            )
            cmd = [
                str(loom_fuzz_bin),
                "export-graph",
                "--manifest",
                str(mf_path),
                "--lep-cache-dir",
                str(lep_cache_dir),
                "--out",
                str(out_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_secs,
                    env=env,
                    check=False,
                )
                return proc.returncode == 0
            except subprocess.TimeoutExpired:
                return False

    def _compile_chunk(chunk: list[tuple[str, Path]]) -> int:
        cnt = 0
        if _compile_batch(chunk):
            for _, hpath in chunk:
                if (lep_cache_dir / f"{hpath.stem}.lep").is_file():
                    cnt += 1
        elif len(chunk) > 1:
            for item in chunk:
                if _compile_batch([item]) and (lep_cache_dir / f"{item[1].stem}.lep").is_file():
                    cnt += 1
        return cnt

    step = max(1, batch_size)
    chunks = [missing[start : start + step] for start in range(0, len(missing), step)]
    eff_workers = max_workers if max_workers is not None else min(len(chunks), os.cpu_count() or 8, 16)
    if eff_workers <= 1 or len(chunks) <= 1:
        return sum(_compile_chunk(ch) for ch in chunks)

    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
        return sum(pool.map(_compile_chunk, chunks))


def run_concrete_check(
    loom_fuzz_bin: Path,
    manifest_path: Path,
    fork_block: int,
    rpc_url: str,
    requests: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    fork_cache_dir: Path | None = None,
    timeout_secs: int = 30,
) -> list[dict[str, Any]]:
    """Invokes zero-`.lep` `loom-fuzz concrete-check --manifest <deployment.json> --fork --fork-block <B-1>`."""
    if not requests:
        return []
    cmd = [
        str(loom_fuzz_bin),
        "concrete-check",
        "--manifest",
        str(manifest_path),
        "--fork",
        "--fork-url",
        rpc_url,
        "--fork-block",
        str(fork_block),
    ]
    if api_key:
        cmd += ["--fork-api-key", api_key]
    if fork_cache_dir is not None:
        cmd += ["--fork-cache-dir", str(fork_cache_dir)]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        env=_subprocess_env(rpc_url, api_key, None),
        check=False,
    )
    results: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            results.append(json.loads(s))
        except Exception:
            continue
    return results


def run_export_graph(
    loom_fuzz_bin: Path,
    manifest_path: Path,
    fork_block: int,
    rpc_url: str,
    *,
    api_key: str | None = None,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
    timeout_secs: int = 120,
) -> dict[str, Any]:
    """Invokes `loom-fuzz export-graph` transiently in memory (never serialized to dataset JSONL)."""
    cmd = [
        str(loom_fuzz_bin),
        "export-graph",
        "--manifest",
        str(manifest_path),
        "--fork",
        "--fork-url",
        rpc_url,
        "--fork-block",
        str(fork_block),
    ]
    if api_key:
        cmd += ["--fork-api-key", api_key]
    if fork_cache_dir is not None:
        cmd += ["--fork-cache-dir", str(fork_cache_dir)]
    if lep_cache_dir is not None:
        cmd += ["--lep-cache-dir", str(lep_cache_dir)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        env=_subprocess_env(rpc_url, api_key, lep_cache_dir),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"export-graph failed (rc={proc.returncode}): {proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout.strip())


def run_eval_cegis(
    loom_fuzz_bin: Path,
    manifest_path: Path,
    fork_block: int,
    rpc_url: str,
    requests: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
    smt_timeout_ms: int = 5000,
    timeout_secs: int = 120,
) -> list[dict[str, Any]]:
    """Invokes `loom-fuzz eval-cegis --manifest <deployment.json> --fork --fork-block <B-1>`."""
    if not requests:
        return []
    cmd = [
        str(loom_fuzz_bin),
        "eval-cegis",
        "--manifest",
        str(manifest_path),
        "--fork",
        "--fork-url",
        rpc_url,
        "--fork-block",
        str(fork_block),
        "--smt-timeout-ms",
        str(smt_timeout_ms),
    ]
    if api_key:
        cmd += ["--fork-api-key", api_key]
    if fork_cache_dir is not None:
        cmd += ["--fork-cache-dir", str(fork_cache_dir)]
    if lep_cache_dir is not None:
        cmd += ["--lep-cache-dir", str(lep_cache_dir)]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        env=_subprocess_env(rpc_url, api_key, lep_cache_dir),
        check=False,
    )
    results: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            results.append(json.loads(s))
        except Exception:
            continue
    return results


# =========================================================================
# 7. Pillar-2 Zero-Z3 Protocol Cluster TVL & `fork_cache/block_<B-1>.json` Hydration
# =========================================================================

_FORK_CACHE_LOCKS_GUARD = threading.Lock()
_FORK_CACHE_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _get_fork_file_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _FORK_CACHE_LOCKS_GUARD:
        lk = _FORK_CACHE_FILE_LOCKS.get(resolved)
        if lk is None:
            lk = threading.Lock()
            _FORK_CACHE_FILE_LOCKS[resolved] = lk
        return lk


def estimate_cluster_tvl_eth_equiv(
    rpc: RpcClient,
    target_contracts: Sequence[dict[str, str]],
    fork_block: int,
    *,
    early_stop_eth: float | None = None,
) -> float:
    """Estimates total ETH + canonical blue-chip token reserve equivalent at `fork_block = B - 1`.

    Excludes canonical blue-chip token contracts themselves (`WETH`, `USDC`, `USDT`, `DAI`, `WBTC`)
    from counting their own global backing supply as cluster pool TVL.
    """
    blk_hex = hex(fork_block)
    holder_addrs = [
        c["address"]
        for c in target_contracts
        if c.get("address") and c["address"] not in TRACKED_ERC20_TOKENS
    ]
    if not holder_addrs:
        return 0.0

    total_eth = 0.0
    for addr in holder_addrs:
        try:
            bal_wei = _hex_to_int(rpc.call("eth_getBalance", [addr, blk_hex]))
            total_eth += bal_wei / 1e18
        except Exception:
            pass
        if early_stop_eth is not None and total_eth >= early_stop_eth:
            return round(total_eth, 6)

    for tok_addr, (decimals, eth_rate) in BLUECHIP_ETH_EQUIV_RATES.items():
        scale = float(10**decimals)
        for addr in holder_addrs:
            calldata = SEL_BALANCE_OF + "0" * 24 + addr.removeprefix("0x")
            try:
                res = rpc.call("eth_call", [{"to": tok_addr, "data": calldata}, blk_hex])
                raw_amt = _hex_to_int(res)
                if raw_amt > 0:
                    total_eth += (raw_amt / scale) * eth_rate
            except Exception:
                continue
            if early_stop_eth is not None and total_eth >= early_stop_eth:
                return round(total_eth, 6)

    return round(total_eth, 6)


def hydrate_fork_cache_for_cluster(
    rpc: RpcClient,
    tx: TxTrace,
    fork_block: int,
    target_contracts: Sequence[dict[str, str]],
    code_cache_dir: Path,
    fork_cache_dir: Path,
) -> Path:
    """Populates/merges `fork_cache/block_<B-1>.json` in exact Rust `ForkDb` `DiskCacheBlob` format.

    Pins block header (`pinned_block`, `pinned_timestamp`, `chain_id`, `basefee`), every prestate
    account & storage slot read during `tx` (`debug_traceTransaction` `prestateTracer` when
    supported), plus explicit balances, nonces, bytecodes, and proxy/low storage slots for all
    `target_contracts` at `fork_block = B - 1` — requiring ZERO Z3 / SMT solver invocations.
    """
    fork_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = fork_cache_dir / f"block_{fork_block}.json"
    blk_hex = hex(fork_block)

    pinned_timestamp = 1_700_000_000
    basefee = 20_000_000_000
    try:
        blk_obj = rpc.call("eth_getBlockByNumber", [blk_hex, False])
        if isinstance(blk_obj, dict):
            ts = _hex_to_int(blk_obj.get("timestamp"))
            if ts > 0:
                pinned_timestamp = ts
            bf = _hex_to_int(blk_obj.get("baseFeePerGas"))
            if bf > 0:
                basefee = bf
    except Exception:
        pass

    chain_id = rpc.chain_id()
    new_accounts: dict[str, dict[str, Any]] = {}
    new_storage: dict[tuple[str, str], str] = {}

    # 1. Fast trace-guided slot & account hydration via `prestateTracer` when supported by node.
    prestate_ok = False
    try:
        pre = rpc.call("debug_traceTransaction", [tx.tx_hash, {"tracer": "prestateTracer"}])
        if isinstance(pre, dict):
            prestate_ok = True
            for raw_addr, info in pre.items():
                addr = _norm_addr(raw_addr)
                if not addr or not isinstance(info, dict):
                    continue
                bal_hex = hex(_hex_to_int(info.get("balance")))
                nonce_int = _hex_to_int(info.get("nonce"))
                code_str = str(info.get("code") or "0x").strip().lower()
                if not code_str.startswith("0x"):
                    code_str = "0x" + code_str
                new_accounts[addr] = {
                    "balance": bal_hex,
                    "nonce": nonce_int,
                    "code": code_str,
                }
                slots = info.get("storage")
                if isinstance(slots, dict):
                    for sk, sv in slots.items():
                        slot_hex = hex(_hex_to_int(sk))
                        val_hex = hex(_hex_to_int(sv))
                        new_storage[(addr, slot_hex)] = val_hex
    except Exception:
        prestate_ok = False

    # 2. Guarantee every target contract in the cluster has exact B - 1 `{balance, nonce, code}`
    #    (and low/proxy storage slots when `prestateTracer` is unavailable, e.g. Parity-only nodes).
    for c in target_contracts:
        addr = _norm_addr(c.get("address"))
        if not addr:
            continue
        ch_0x = _norm_codehash(c.get("codehash"))
        code_hex = "0x"
        if ch_0x:
            hex_path = code_cache_dir / f"{ch_0x[2:]}.hex"
            if hex_path.is_file():
                code_hex = hex_path.read_text(encoding="utf-8").strip().lower()
                if not code_hex.startswith("0x"):
                    code_hex = "0x" + code_hex
        if addr not in new_accounts or new_accounts[addr].get("code", "0x") == "0x":
            bal_int = 0
            nonce_int = 1
            try:
                bal_int = _hex_to_int(rpc.call("eth_getBalance", [addr, blk_hex]))
            except Exception:
                pass
            try:
                nonce_int = _hex_to_int(rpc.call("eth_getTransactionCount", [addr, blk_hex]))
            except Exception:
                pass
            new_accounts[addr] = {
                "balance": hex(bal_int),
                "nonce": nonce_int,
                "code": code_hex,
            }
        if not prestate_ok:
            probe_slots = [hex(i) for i in range(9)] + [EIP1967_IMPL_SLOT_HEX, EIP1967_BEACON_SLOT_HEX]
            for s_hex in probe_slots:
                try:
                    v = _hex_to_int(rpc.call("eth_getStorageAt", [addr, s_hex, blk_hex]))
                    if v != 0 or s_hex in ("0x0", "0x1", "0x2"):
                        new_storage[(addr, hex(_hex_to_int(s_hex)))] = hex(v)
                except Exception:
                    continue

    # 3. Thread-safe atomic merge with any existing `fork_cache/block_<B-1>.json` on disk.
    file_lock = _get_fork_file_lock(cache_path)
    with file_lock:
        merged_accounts: dict[str, Any] = {}
        merged_storage: dict[tuple[str, str], str] = {}
        block_hashes: list[Any] = []
        log_keys: list[Any] = []
        eff_block = fork_block
        eff_ts = pinned_timestamp
        eff_cid = chain_id
        eff_basefee = basefee

        if cache_path.is_file():
            try:
                existing = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    if int(existing.get("pinned_block") or 0) > 0:
                        eff_block = int(existing["pinned_block"])
                    if int(existing.get("pinned_timestamp") or 0) > 0:
                        eff_ts = int(existing["pinned_timestamp"])
                    if int(existing.get("chain_id") or 0) > 0:
                        eff_cid = int(existing["chain_id"])
                    if int(existing.get("basefee") or 0) > 0:
                        eff_basefee = int(existing["basefee"])
                    for item in existing.get("accounts") or []:
                        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str):
                            merged_accounts[item[0].lower()] = item[1]
                    for item in existing.get("storage") or []:
                        if isinstance(item, list) and len(item) == 3 and isinstance(item[0], str):
                            merged_storage[(item[0].lower(), hex(_hex_to_int(item[1])))] = hex(_hex_to_int(item[2]))
                    block_hashes = list(existing.get("block_hashes") or [])
                    log_keys = list(existing.get("log_keys") or [])
            except Exception:
                pass

        for addr, acc in new_accounts.items():
            prev = merged_accounts.get(addr)
            if isinstance(prev, dict) and prev.get("code") not in (None, "", "0x") and acc.get("code") == "0x":
                acc = dict(acc, code=prev["code"])
            merged_accounts[addr] = acc

        for k_slot, v_val in new_storage.items():
            merged_storage[k_slot] = v_val

        blob = {
            "pinned_block": eff_block,
            "pinned_timestamp": eff_ts,
            "chain_id": eff_cid,
            "basefee": eff_basefee,
            "base_fee_per_gas": eff_basefee,
            "accounts": [[a, merged_accounts[a]] for a in sorted(merged_accounts)],
            "storage": [[a, s, merged_storage[(a, s)]] for (a, s) in sorted(merged_storage)],
            "block_hashes": block_hashes,
            "log_keys": log_keys,
        }
        tmp = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(blob), encoding="utf-8")
        tmp.replace(cache_path)

    return cache_path


def extract_pillar2_cluster_topology(
    tx: TxTrace,
    max_bundle_contracts: int = 12,
    min_cluster_contracts: int = DEFAULT_MIN_CLUSTER_CONTRACTS,
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Extracts `(coalition_excluded, contracts_with_roles, links)` for Pillar-2 cluster sampling."""
    coal = detect_attacker_coalition(tx)
    contracts, links = extract_call_tree_topology(
        tx, sorted(coal), max_bundle_contracts=max_bundle_contracts
    )
    if len(contracts) >= min_cluster_contracts:
        return sorted(coal), contracts, links
    # If depth-0 callee was a public multi-call router rather than a private bot, exclude only EOA `tx_sender`.
    contracts_eoa, links_eoa = extract_call_tree_topology(
        tx, [tx.tx_sender], max_bundle_contracts=max_bundle_contracts
    )
    return [tx.tx_sender], contracts_eoa, links_eoa


# =========================================================================
# 8. Resumable Two-Pillar Multi-Worker Harvester (`pillar1` + `pillar2`)
# =========================================================================


@dataclass
class ArchiveHarvestStats:
    schema: str = CHECKPOINT_SCHEMA
    lep_version: str = LEP_VERSION
    pillar_mode: str = "both"
    start_block: int = 0
    end_block: int = 0
    last_processed_block: int = 0
    scanned_blocks: int = 0
    candidate_txs: int = 0
    candidate_clusters: int = 0
    quarantined_pre: int = 0
    quarantined_post: int = 0
    topology_skipped: int = 0
    tvl_rejected: int = 0
    concrete_rejected: int = 0
    export_failed: int = 0
    eval_rejected: int = 0
    verified_samples: int = 0  # Pillar-1 trajectories written in corpus
    pillar2_clusters: int = 0  # Pillar-2 clusters written in corpus


def _compact_witness_steps_for_jsonl(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compacts `witness_steps` for JSONL persistence (`< 4 KB/row` even on 9-contract stacks).

    Drops redundant `"target"` (already indexed by `target_contracts[step["contract"]]["address"]`),
    omits default `"value_wei": "0"`, and trims multi-word trailing bot `bytes` calldata payloads to
    selector-only when typed `args` are present (or selector + 1 ABI word otherwise).
    """
    out: list[dict[str, Any]] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        item = dict(st)
        item.pop("target", None)
        if item.get("value_wei") in ("0", 0, None):
            item.pop("value_wei", None)
        cd = item.get("calldata_hex")
        if isinstance(cd, str):
            cap = 10 if item.get("args") else 74
            if len(cd) > cap:
                item["calldata_hex"] = cd[:cap]
        body = item.get("body")
        if isinstance(body, list):
            item["body"] = _compact_witness_steps_for_jsonl(body)
        out.append(item)
    return out


def _resolve_topology_caps(
    max_per_topology: int | None,
    max_per_topology_p2: int | None = None,
) -> tuple[int, int]:
    """Resolves `(p1_cap, p2_cap)` defaulting to `(3, 2)` when `max_per_topology` is None."""
    p1_cap = DEFAULT_MAX_PER_TOPOLOGY_P1 if max_per_topology is None else int(max_per_topology)
    if max_per_topology_p2 is not None:
        p2_cap = int(max_per_topology_p2)
    elif max_per_topology is None:
        p2_cap = DEFAULT_MAX_PER_TOPOLOGY_P2
    else:
        p2_cap = int(max_per_topology)
    return p1_cap, p2_cap


def harvest_archive_range(
    rpc: RpcClient,
    start_block: int,
    end_block: int,
    out_dir: Path,
    *,
    pillar: str = "both",
    loom_fuzz_bin: Path = Path("target/release/loom-fuzz"),
    quarantine: Any = None,
    tracer: str = "auto",
    max_samples: int = 1000,
    max_clusters: int | None = None,
    max_per_topology: int | None = None,
    max_per_topology_p2: int | None = None,
    min_contracts: int = 2,
    min_cluster_contracts: int = DEFAULT_MIN_CLUSTER_CONTRACTS,
    min_cluster_tvl_eth_equiv: float = DEFAULT_MIN_CLUSTER_TVL_ETH_EQUIV,
    max_bundle_contracts: int = 12,
    min_profit_wei: str = "1000000000000000",
    min_p1_complexity: str = DEFAULT_MIN_P1_COMPLEXITY,
    smt_timeout_ms: int = 5000,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
    workers: int = 4,
    top_k: int = 0,
    resume: bool = False,
) -> ArchiveHarvestStats:
    """Resumable two-pillar archive harvester writing compact `loom-dataset-v0.4` JSONLs."""
    if start_block < 2 or end_block < start_block:
        raise ValueError(f"invalid block range [{start_block}, {end_block}] (start_block must be >= 2)")
    if pillar not in ("1", "2", "both"):
        raise ValueError(f"invalid pillar={pillar!r}; expected '1', '2', or 'both'")
    if min_p1_complexity not in ("any", "complex"):
        raise ValueError(f"invalid min_p1_complexity={min_p1_complexity!r}; expected 'any' or 'complex'")

    want_p1 = pillar in ("1", "both")
    want_p2 = pillar in ("2", "both")
    eff_max_p1 = max_samples if want_p1 else 0
    eff_max_p2 = (max_clusters if max_clusters is not None else max_samples) if want_p2 else 0
    p1_topo_cap, p2_topo_cap = _resolve_topology_caps(max_per_topology, max_per_topology_p2)

    out_dir.mkdir(parents=True, exist_ok=True)
    eff_fork_cache = fork_cache_dir if fork_cache_dir is not None else (out_dir / "fork_cache")
    eff_lep_cache = lep_cache_dir if lep_cache_dir is not None else (out_dir / "lep_cache")
    eff_fork_cache.mkdir(parents=True, exist_ok=True)
    eff_lep_cache.mkdir(parents=True, exist_ok=True)
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    code_cache_dir = out_dir / "code_cache"
    bytecode_cache = BytecodeDiskCache(code_cache_dir)

    p1_path = out_dir / "pillar1_trajectories.jsonl"
    p2_path = out_dir / "pillar2_clusters.jsonl"
    ckpt_path = out_dir / "checkpoint.json"
    min_profit_int = int(min_profit_wei)

    q = quarantine if quarantine is not None else QuarantineIndex()

    seen_txs_p1: set[str] = set()
    seen_txs_p2: set[str] = set()
    topology_counts: dict[str, int] = {}
    range_cursors: dict[str, int] = {}
    range_counts: dict[str, dict[str, int]] = {}
    range_key = f"{start_block}_{end_block}"

    cur_start = start_block
    window_p1 = 0
    window_p2 = 0
    stats = ArchiveHarvestStats(
        pillar_mode=pillar,
        start_block=start_block,
        end_block=end_block,
        last_processed_block=start_block - 1,
    )

    if resume and ckpt_path.is_file():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        stats.scanned_blocks = int(saved.get("scanned_blocks", 0))
        stats.candidate_txs = int(saved.get("candidate_txs", 0))
        stats.candidate_clusters = int(saved.get("candidate_clusters", 0))
        stats.quarantined_pre = int(saved.get("quarantined_pre", 0))
        stats.quarantined_post = int(saved.get("quarantined_post", 0))
        stats.topology_skipped = int(saved.get("topology_skipped", 0))
        stats.tvl_rejected = int(saved.get("tvl_rejected", 0))
        stats.concrete_rejected = int(saved.get("concrete_rejected", 0))
        stats.export_failed = int(saved.get("export_failed", 0))
        stats.eval_rejected = int(saved.get("eval_rejected", 0))
        stats.verified_samples = int(saved.get("verified_samples", saved.get("pillar1_written", 0)))
        stats.pillar2_clusters = int(saved.get("pillar2_clusters", saved.get("pillar2_written", 0)))
        seen_txs_p1 = set(saved.get("seen_tx_hashes") or [])
        seen_txs_p2 = set(saved.get("seen_p2_tx_hashes") or [])
        for tk, cnt in (saved.get("topology_counts") or {}).items():
            if isinstance(tk, str) and isinstance(cnt, int) and cnt > 0:
                topology_counts[tk] = cnt
        for rk, rv in (saved.get("range_cursors") or {}).items():
            if isinstance(rk, str) and isinstance(rv, int):
                range_cursors[rk] = rv
        for rk, rc_dict in (saved.get("range_counts") or {}).items():
            if isinstance(rk, str) and isinstance(rc_dict, dict):
                range_counts[rk] = {
                    "p1": int(rc_dict.get("p1", 0)),
                    "p2": int(rc_dict.get("p2", 0)),
                }

        saved_start = int(saved.get("start_block", 0))
        saved_last = int(saved.get("last_processed_block", 0))
        if range_key in range_cursors:
            cur_start = max(start_block, range_cursors[range_key] + 1)
            stats.last_processed_block = range_cursors[range_key]
            rc = range_counts.get(range_key) or {}
            window_p1 = int(rc.get("p1", 0))
            window_p2 = int(rc.get("p2", 0))
        elif saved_start == start_block and (start_block - 1) <= saved_last <= end_block:
            cur_start = max(start_block, saved_last + 1)
            stats.last_processed_block = saved_last
            prev_end = int(saved.get("end_block", 0))
            prev_rc = range_counts.get(f"{saved_start}_{prev_end}") or {}
            window_p1 = int(prev_rc.get("p1", stats.verified_samples))
            window_p2 = int(prev_rc.get("p2", stats.pillar2_clusters))

    eff_tracer = tracer
    if eff_tracer == "auto":
        probe = probe_archive_node(rpc, probe_block=min(cur_start, end_block))
        eff_tracer = probe.recommended_tracer
        if eff_tracer == "none":
            raise RuntimeError(
                "Archive node supports neither debug_traceBlockByNumber(callTracer) nor trace_block"
            )

    io_lock = threading.Lock()

    def _window_done() -> bool:
        p1_done = (not want_p1) or (window_p1 >= eff_max_p1)
        p2_done = (not want_p2) or (window_p2 >= eff_max_p2)
        return p1_done and p2_done

    def _topology_at_cap(topo_key: str, cap: int) -> bool:
        if cap <= 0:
            return False
        with io_lock:
            return topology_counts.get(topo_key, 0) >= cap

    def save_ckpt() -> None:
        range_cursors[range_key] = stats.last_processed_block
        range_counts[range_key] = {"p1": window_p1, "p2": window_p2}
        payload = asdict(stats)
        payload["topology_counts"] = dict(sorted(topology_counts.items()))
        payload["unique_topologies"] = len(topology_counts)
        payload["range_cursors"] = dict(sorted(range_cursors.items()))
        payload["range_counts"] = dict(sorted(range_counts.items()))
        payload["seen_tx_hashes"] = sorted(seen_txs_p1)
        payload["seen_p2_tx_hashes"] = sorted(seen_txs_p2)
        tmp = ckpt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(ckpt_path)

    def process_p1_candidate(
        blk: int,
        tx: TxTrace,
        val_res: ValueExtractionResult,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Worker task for Pillar 1: cycle split -> manifest -> quarantine -> pre-topo cap -> zero-.lep `concrete-check` -> `export-graph` + `eval-cegis`."""
        fork_block = blk - 1
        base_task_id = f"archive_b{blk}_{tx.tx_hash[2:14]}"
        cycles = [c for c in decompose_independent_cycles(tx, val_res.coalition) if not trace_uses_ecrecover(c.root)]
        if not cycles:
            return ("eval_rejected", [])

        goal_dict = {"kind": "econ", "min_profit_wei": min_profit_wei}
        saw_export_failure = False
        saw_topo_skip = False
        saw_concrete_reject = False
        verified_rows: list[dict[str, Any]] = []

        for c_idx, cycle_tx in enumerate(cycles):
            task_id = base_task_id if len(cycles) == 1 else f"{base_task_id}_c{c_idx}"
            try:
                built = build_tx_deployment_manifest(
                    rpc=rpc,
                    tx=cycle_tx,
                    coalition=val_res.coalition,
                    fork_block=fork_block,
                    manifests_dir=manifests_dir,
                    bytecode_cache=bytecode_cache,
                    sample_id=task_id,
                    max_bundle_contracts=max_bundle_contracts,
                )
            except Exception:
                saw_export_failure = True
                continue
            if built is None or len(built[1]) < min_contracts:
                if built is not None:
                    built[0].unlink(missing_ok=True)
                saw_export_failure = True
                continue
            manifest_path, target_contracts = built

            # Strict Pre-Export Codehash & Address Quarantine Check!
            if check_contracts_quarantine(q, target_contracts) is not None:
                manifest_path.unlink(missing_ok=True)
                return ("quarantined_post", [])

            # Build concrete call/splice steps directly from trace WITHOUT calling `export-graph`!
            concrete_steps = build_concrete_steps_from_trace(
                cycle_tx.root,
                target_contracts,
                attacker_addrs=set(val_res.coalition),
            )
            if not concrete_steps:
                manifest_path.unlink(missing_ok=True)
                continue

            # Pre-execution `topology_key` deduplication BEFORE running `revm` or `.lep`!
            pre_topo_key = compute_topology_key(
                [c["codehash"] for c in target_contracts],
                collect_step_selectors(concrete_steps),
            )
            if _topology_at_cap(pre_topo_key, p1_topo_cap):
                manifest_path.unlink(missing_ok=True)
                saw_topo_skip = True
                continue

            # Zero-`.lep` fast concrete pre-filter (~15 ms in raw `revm 42`, ZERO `.lep` / ZERO Z3)!
            cb_returns, cb_fallback = extract_callback_returns_from_trace(
                cycle_tx.root,
                attacker_addrs=set(val_res.coalition),
            )
            cc_req: dict[str, Any] = {
                "id": task_id,
                "min_profit_wei": min_profit_wei,
                "steps": concrete_steps,
            }
            if cb_returns:
                cc_req["callback_returns"] = cb_returns
            if cb_fallback:
                cc_req["callback_fallback_return"] = cb_fallback
            try:
                cc_results = run_concrete_check(
                    loom_fuzz_bin=loom_fuzz_bin,
                    manifest_path=manifest_path,
                    fork_block=fork_block,
                    rpc_url=rpc.rpc_url,
                    requests=[cc_req],
                    api_key=rpc.api_key,
                    fork_cache_dir=eff_fork_cache,
                )
            except Exception:
                manifest_path.unlink(missing_ok=True)
                saw_concrete_reject = True
                continue

            cc_by_id = {str(r.get("id")): r for r in cc_results}
            cc_res = cc_by_id.get(task_id) or (cc_results[0] if len(cc_results) == 1 else None)
            if not (cc_res and cc_res.get("profitable") is True):
                manifest_path.unlink(missing_ok=True)
                saw_concrete_reject = True
                continue

            # ONLY when `concrete-check` confirms `profitable: true` at `B - 1`:
            # export graph transiently in memory (compiling `v0.21.0` `lep_cache/<codehash>.lep` shards).
            try:
                graph_dict = run_export_graph(
                    loom_fuzz_bin=loom_fuzz_bin,
                    manifest_path=manifest_path,
                    fork_block=fork_block,
                    rpc_url=rpc.rpc_url,
                    api_key=rpc.api_key,
                    fork_cache_dir=eff_fork_cache,
                    lep_cache_dir=eff_lep_cache,
                )
            except Exception:
                manifest_path.unlink(missing_ok=True)
                saw_export_failure = True
                continue

            if check_exported_graph_dict_quarantine(q, graph_dict) is not None:
                manifest_path.unlink(missing_ok=True)
                return ("quarantined_post", [])

            _, sk_dict = abstract_call_tree_to_lambda_evm(
                cycle_tx.root,
                graph_dict,
                attacker_addrs=set(val_res.coalition),
                goal=goal_dict,
            )
            witness_steps = sk_dict["steps"]
            if not witness_steps:
                manifest_path.unlink(missing_ok=True)
                continue

            topo_key = compute_topology_key(
                [c["codehash"] for c in target_contracts],
                collect_step_selectors(witness_steps),
            )
            if _topology_at_cap(topo_key, p1_topo_cap):
                manifest_path.unlink(missing_ok=True)
                saw_topo_skip = True
                continue

            # Ensure `.lep` shards exist (fast `O(1)` no-op when `export-graph` already populated `lep_cache/`).
            ensure_lep_shards_compiled(
                loom_fuzz_bin=loom_fuzz_bin,
                target_contracts=target_contracts,
                code_cache_dir=code_cache_dir,
                lep_cache_dir=eff_lep_cache,
            )

            try:
                eval_results = run_eval_cegis(
                    loom_fuzz_bin=loom_fuzz_bin,
                    manifest_path=manifest_path,
                    fork_block=fork_block,
                    rpc_url=rpc.rpc_url,
                    requests=[{"id": "gt", "skeleton": sk_dict, "goal": goal_dict}],
                    api_key=rpc.api_key,
                    fork_cache_dir=eff_fork_cache,
                    lep_cache_dir=eff_lep_cache,
                    smt_timeout_ms=smt_timeout_ms,
                )
            except Exception:
                manifest_path.unlink(missing_ok=True)
                continue

            by_id = {str(r.get("id")): r for r in eval_results}
            gt_res = by_id.get("gt")
            if not (gt_res and gt_res.get("verdict") == "sat_confirmed"):
                manifest_path.unlink(missing_ok=True)
                continue

            cycle_comp = compute_call_graph_complexity(
                cycle_tx,
                val_res.coalition,
                max_bundle_contracts=max_bundle_contracts,
            )
            structural_complexity = {
                "has_splice": bool(cycle_comp.has_splice or _steps_have_splice(witness_steps)),
                "num_contracts": len(target_contracts),
                "num_calls": max(1, cycle_comp.num_calls),
                "call_depth": cycle_comp.call_depth,
            }

            rec = {
                "schema": SCHEMA_VERSION,
                "pillar": 1,
                "lep_version": LEP_VERSION,
                "task_id": task_id,
                "era_tag": era_tag_for_block(blk),
                "block_number": blk,
                "fork_block": fork_block,
                "tx_hash": tx.tx_hash,
                "topology_key": topo_key,
                "structural_complexity": structural_complexity,
                "coalition": list(val_res.coalition),
                "target_contracts": target_contracts,
                "manifest_relpath": f"manifests/{manifest_path.name}",
                "fork_cache_relpath": f"fork_cache/block_{fork_block}.json",
                "witness_steps": _compact_witness_steps_for_jsonl(witness_steps),
                "net_profit_wei": str(gt_res.get("econ_delta_wei") or "0"),
            }
            verified_rows.append(rec)
            break

        if verified_rows:
            return ("verified_p1", verified_rows)
        if saw_topo_skip:
            return ("topology_skipped", [])
        if saw_export_failure:
            return ("export_failed", [])
        if saw_concrete_reject:
            return ("concrete_rejected", [])
        return ("eval_rejected", [])

    def process_p2_candidate(
        blk: int,
        tx: TxTrace,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Worker task for Pillar 2: `>= 3` non-EOA cluster -> quarantine -> topology cap -> TVL -> fork_cache + `.lep` (ZERO Z3!)."""
        fork_block = blk - 1
        cluster_id = f"cluster_b{blk}_{tx.tx_hash[2:14]}"
        coal_excl, _, _ = extract_pillar2_cluster_topology(
            tx,
            max_bundle_contracts=max_bundle_contracts,
            min_cluster_contracts=min_cluster_contracts,
        )
        try:
            built = build_tx_deployment_manifest(
                rpc=rpc,
                tx=tx,
                coalition=coal_excl,
                fork_block=fork_block,
                manifests_dir=manifests_dir,
                bytecode_cache=bytecode_cache,
                sample_id=cluster_id,
                max_bundle_contracts=max_bundle_contracts,
            )
        except Exception:
            return ("export_failed", [])
        if built is None:
            return ("export_failed", [])

        manifest_path, target_contracts = built
        if len(target_contracts) < min_cluster_contracts:
            manifest_path.unlink(missing_ok=True)
            return ("eval_rejected", [])

        # Strict 0% Address + Runtime Codehash Quarantine!
        if check_contracts_quarantine(q, target_contracts) is not None:
            manifest_path.unlink(missing_ok=True)
            return ("quarantined_post", [])

        topo_key = compute_topology_key([c["codehash"] for c in target_contracts], ())
        if _topology_at_cap(topo_key, p2_topo_cap):
            manifest_path.unlink(missing_ok=True)
            return ("topology_skipped", [])

        tvl_eth = estimate_cluster_tvl_eth_equiv(
            rpc,
            target_contracts,
            fork_block,
            early_stop_eth=max(min_cluster_tvl_eth_equiv * 2.0, 25.0),
        )
        if tvl_eth < min_cluster_tvl_eth_equiv:
            manifest_path.unlink(missing_ok=True)
            return ("tvl_rejected", [])

        # Hydrate `fork_cache/block_<B-1>.json` & compile `v0.21.0` `lep_cache/<codehash>.lep` (0 Z3!).
        try:
            hydrate_fork_cache_for_cluster(
                rpc=rpc,
                tx=tx,
                fork_block=fork_block,
                target_contracts=target_contracts,
                code_cache_dir=code_cache_dir,
                fork_cache_dir=eff_fork_cache,
            )
            ensure_lep_shards_compiled(
                loom_fuzz_bin=loom_fuzz_bin,
                target_contracts=target_contracts,
                code_cache_dir=code_cache_dir,
                lep_cache_dir=eff_lep_cache,
            )
        except Exception:
            manifest_path.unlink(missing_ok=True)
            return ("export_failed", [])

        rec = {
            "schema": SCHEMA_VERSION,
            "pillar": 2,
            "lep_version": LEP_VERSION,
            "task_id": cluster_id,
            "cluster_id": cluster_id,
            "era_tag": era_tag_for_block(blk),
            "block_number": blk,
            "fork_block": fork_block,
            "source_tx_hash": tx.tx_hash,
            "topology_key": topo_key,
            "tvl_eth_equiv": tvl_eth,
            "target_contracts": target_contracts,
            "manifest_relpath": f"manifests/{manifest_path.name}",
            "fork_cache_relpath": f"fork_cache/block_{fork_block}.json",
        }
        return ("verified_p2", [rec])

    p1_mode = "a" if (resume and p1_path.is_file()) else ("w" if want_p1 else "a")
    p2_mode = "a" if (resume and p2_path.is_file()) else ("w" if want_p2 else "a")
    eff_workers = max(1, workers)
    max_in_flight = max(eff_workers * 2, 4)

    p1_fh = p1_path.open(p1_mode, encoding="utf-8") if want_p1 else None
    p2_fh = p2_path.open(p2_mode, encoding="utf-8") if want_p2 else None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            in_flight: dict[concurrent.futures.Future[tuple[str, list[dict[str, Any]]]], int] = {}
            pending_per_block: dict[int, int] = {}
            completed_blocks: set[int] = set()
            next_ckpt_block = cur_start

            def advance_checkpoint() -> None:
                nonlocal next_ckpt_block
                advanced = False
                while next_ckpt_block in completed_blocks and pending_per_block.get(next_ckpt_block, 0) == 0:
                    completed_blocks.discard(next_ckpt_block)
                    pending_per_block.pop(next_ckpt_block, None)
                    stats.scanned_blocks += 1
                    stats.last_processed_block = next_ckpt_block
                    next_ckpt_block += 1
                    advanced = True
                if advanced:
                    save_ckpt()

            def drain_completed(wait_one: bool) -> None:
                nonlocal window_p1, window_p2
                if not in_flight:
                    return
                if wait_one:
                    done, _ = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                else:
                    done = {f for f in in_flight if f.done()}
                for fut in done:
                    blk_of_fut = in_flight.pop(fut)
                    try:
                        status, rows = fut.result()
                    except Exception:
                        status, rows = ("eval_rejected", [])
                    with io_lock:
                        if status == "export_failed":
                            stats.export_failed += 1
                        elif status == "quarantined_post":
                            stats.quarantined_post += 1
                        elif status == "topology_skipped":
                            stats.topology_skipped += 1
                        elif status == "tvl_rejected":
                            stats.tvl_rejected += 1
                        elif status == "concrete_rejected":
                            stats.concrete_rejected += 1
                        elif status == "eval_rejected":
                            stats.eval_rejected += 1
                        elif status == "verified_p1" and p1_fh is not None:
                            for rec in rows:
                                tk = rec["topology_key"]
                                if p1_topo_cap > 0 and topology_counts.get(tk, 0) >= p1_topo_cap:
                                    (out_dir / rec["manifest_relpath"]).unlink(missing_ok=True)
                                    stats.topology_skipped += 1
                                    continue
                                if window_p1 >= eff_max_p1:
                                    (out_dir / rec["manifest_relpath"]).unlink(missing_ok=True)
                                    continue
                                p1_fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                                p1_fh.flush()
                                topology_counts[tk] = topology_counts.get(tk, 0) + 1
                                stats.verified_samples += 1
                                window_p1 += 1
                        elif status == "verified_p2" and p2_fh is not None:
                            for rec in rows:
                                tk = rec["topology_key"]
                                if p2_topo_cap > 0 and topology_counts.get(tk, 0) >= p2_topo_cap:
                                    (out_dir / rec["manifest_relpath"]).unlink(missing_ok=True)
                                    stats.topology_skipped += 1
                                    continue
                                if window_p2 >= eff_max_p2:
                                    (out_dir / rec["manifest_relpath"]).unlink(missing_ok=True)
                                    continue
                                p2_fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                                p2_fh.flush()
                                topology_counts[tk] = topology_counts.get(tk, 0) + 1
                                stats.pillar2_clusters += 1
                                window_p2 += 1
                        pending_per_block[blk_of_fut] = max(0, pending_per_block.get(blk_of_fut, 1) - 1)
                        advance_checkpoint()

            def _has_replayable_cycle(tx: TxTrace, val_res: ValueExtractionResult) -> bool:
                cycles = decompose_independent_cycles(tx, val_res.coalition)
                return any(not trace_uses_ecrecover(c.root) for c in cycles)

            def submit_block_work(
                blk: int,
                p1_cands: list[tuple[TxTrace, ValueExtractionResult]],
                p2_cands: list[TxTrace],
                p1_cand_count: int,
                p2_cand_count: int,
                q_pre: int,
            ) -> None:
                filtered_p1: list[tuple[TxTrace, ValueExtractionResult]] = []
                filtered_p2: list[TxTrace] = []
                with io_lock:
                    stats.candidate_txs += p1_cand_count
                    stats.candidate_clusters += p2_cand_count
                    stats.quarantined_pre += q_pre
                    if want_p1 and window_p1 < eff_max_p1:
                        for tx, val_res in p1_cands:
                            if tx.tx_hash not in seen_txs_p1:
                                seen_txs_p1.add(tx.tx_hash)
                                filtered_p1.append((tx, val_res))
                    if want_p2 and window_p2 < eff_max_p2:
                        for tx in p2_cands:
                            if tx.tx_hash not in seen_txs_p2:
                                seen_txs_p2.add(tx.tx_hash)
                                filtered_p2.append(tx)

                pending_per_block[blk] = len(filtered_p1) + len(filtered_p2)
                completed_blocks.add(blk)

                for tx, val_res in filtered_p1:
                    while len(in_flight) >= max_in_flight:
                        drain_completed(wait_one=True)
                    if window_p1 >= eff_max_p1:
                        with io_lock:
                            pending_per_block[blk] = max(0, pending_per_block[blk] - 1)
                        continue
                    fut = pool.submit(process_p1_candidate, blk, tx, val_res)
                    in_flight[fut] = blk

                for tx in filtered_p2:
                    while len(in_flight) >= max_in_flight:
                        drain_completed(wait_one=True)
                    if window_p2 >= eff_max_p2:
                        with io_lock:
                            pending_per_block[blk] = max(0, pending_per_block[blk] - 1)
                        continue
                    fut = pool.submit(process_p2_candidate, blk, tx)
                    in_flight[fut] = blk

                with io_lock:
                    advance_checkpoint()

            def _classify_traced_txs(
                tx_traces: list[TxTrace],
                receipt_lookup: dict[str, dict[str, Any]] | None,
                local_rpc: RpcClient,
                block_coinbase: str | None = None,
            ) -> tuple[list[tuple[TxTrace, ValueExtractionResult]], list[TxTrace], int, int, int]:
                p1_cands: list[tuple[TxTrace, ValueExtractionResult]] = []
                p2_cands: list[TxTrace] = []
                seen_block_p2_sets: set[frozenset[str]] = set()
                p1_cand_count = 0
                p2_cand_count = 0
                q_pre = 0

                need_p1 = want_p1 and (window_p1 < eff_max_p1)
                need_p2 = want_p2 and (window_p2 < eff_max_p2)

                for tx in tx_traces:
                    if tx.root.reverted:
                        continue
                    prelim = collect_distinct_contracts(tx.root)
                    if len(prelim) < min(min_contracts if need_p1 else 999, min_cluster_contracts if need_p2 else 999):
                        continue

                    touched: set[str] | None = None
                    is_quarantined: bool | None = None

                    def _check_q() -> bool:
                        nonlocal touched, is_quarantined
                        if is_quarantined is None:
                            touched = collect_all_touched_addresses(tx)
                            is_quarantined = any(
                                q.check_candidate({"address": a}) is not None for a in touched
                            )
                        return is_quarantined

                    if need_p1 and len(prelim) >= min_contracts and tx.tx_hash not in seen_txs_p1:
                        passes_complexity = True
                        if min_p1_complexity == "complex":
                            coal_pre = sorted(detect_attacker_coalition(tx))
                            comp_pre = compute_call_graph_complexity(
                                tx,
                                coal_pre,
                                max_bundle_contracts=max_bundle_contracts,
                            )
                            passes_complexity = comp_pre.is_complex
                        if passes_complexity:
                            rcpt = (
                                receipt_lookup.get(tx.tx_hash)
                                if receipt_lookup is not None
                                else local_rpc.call("eth_getTransactionReceipt", [tx.tx_hash])
                            )
                            val_res = analyze_tx_value_extraction(
                                tx,
                                receipt=rcpt,
                                min_contracts=min_contracts,
                                min_profit_wei=min_profit_int,
                                block_coinbase=block_coinbase,
                            )
                            if val_res.is_multi_contract_value_extracting and _has_replayable_cycle(tx, val_res):
                                p1_cand_count += 1
                                if _check_q():
                                    q_pre += 1
                                    with io_lock:
                                        seen_txs_p1.add(tx.tx_hash)
                                    continue
                                p1_cands.append((tx, val_res))

                    if need_p2 and len(prelim) >= min_cluster_contracts and tx.tx_hash not in seen_txs_p2:
                        _, p2_contracts, _ = extract_pillar2_cluster_topology(
                            tx,
                            max_bundle_contracts=max_bundle_contracts,
                            min_cluster_contracts=min_cluster_contracts,
                        )
                        if len(p2_contracts) >= min_cluster_contracts:
                            addr_sig = frozenset(a for a, _ in p2_contracts)
                            if addr_sig not in seen_block_p2_sets:
                                seen_block_p2_sets.add(addr_sig)
                                p2_cand_count += 1
                                if _check_q():
                                    q_pre += 1
                                    with io_lock:
                                        seen_txs_p2.add(tx.tx_hash)
                                    continue
                                p2_cands.append(tx)

                if p1_cands:
                    p1_cands = rank_and_filter_p1_candidates(
                        p1_cands,
                        min_complexity=min_p1_complexity,
                        top_k=top_k,
                        max_bundle_contracts=max_bundle_contracts,
                    )

                return p1_cands, p2_cands, p1_cand_count, p2_cand_count, q_pre

            def scan_block_top_k(
                blk: int,
            ) -> tuple[int, list[tuple[TxTrace, ValueExtractionResult]], list[TxTrace], int, int, int]:
                local_rpc = RpcClient(rpc.rpc_url, api_key=rpc.api_key, timeout_secs=max(rpc.timeout_secs, 60.0))
                try:
                    blk_obj = local_rpc.call("eth_getBlockByNumber", [hex(blk), False])
                except RpcError:
                    return (blk, [], [], 0, 0, 0)
                block_coinbase = _norm_addr((blk_obj or {}).get("miner"))
                tx_hashes = (blk_obj or {}).get("transactions") or []
                traced: list[TxTrace] = []
                rcpts: dict[str, dict[str, Any]] = {}
                for tx_hash in tx_hashes[:top_k]:
                    if not isinstance(tx_hash, str):
                        continue
                    th = tx_hash.lower()
                    try:
                        rcpt = local_rpc.call("eth_getTransactionReceipt", [th])
                    except RpcError:
                        continue
                    if not isinstance(rcpt, dict) or rcpt.get("status") != "0x1" or not rcpt.get("to"):
                        continue
                    if want_p1 and not want_p2 and len(rcpt.get("logs") or []) < 2:
                        continue
                    try:
                        if eff_tracer == "geth":
                            raw_tr = local_rpc.call("debug_traceTransaction", [th, {"tracer": "callTracer"}])
                            if not isinstance(raw_tr, dict):
                                continue
                            root = _parse_geth_frame(raw_tr)
                            tx = TxTrace(tx_hash=th, block_number=blk, tx_sender=root.caller, root=root)
                        else:
                            raw_tr = local_rpc.call("trace_transaction", [th]) or []
                            parsed = parse_parity_trace_block(blk, raw_tr)
                            if not parsed:
                                continue
                            tx = parsed[0]
                    except RpcError:
                        continue
                    traced.append(tx)
                    rcpts[th] = rcpt

                p1_c, p2_c, n1, n2, qp = _classify_traced_txs(
                    traced, rcpts, local_rpc, block_coinbase=block_coinbase
                )
                return (blk, p1_c, p2_c, n1, n2, qp)

            if top_k > 0:
                scan_batch = max(eff_workers * 4, 32)
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, 16)) as scan_pool:
                    blk_cursor = cur_start
                    while blk_cursor <= end_block and not _window_done():
                        batch_end = min(end_block, blk_cursor + scan_batch - 1)
                        batch_blks = list(range(blk_cursor, batch_end + 1))
                        blk_cursor = batch_end + 1
                        for blk, p1_c, p2_c, n1, n2, qp in scan_pool.map(scan_block_top_k, batch_blks):
                            drain_completed(wait_one=False)
                            if _window_done():
                                break
                            submit_block_work(blk, p1_c, p2_c, n1, n2, qp)
            else:
                for blk in range(cur_start, end_block + 1):
                    drain_completed(wait_one=False)
                    if _window_done():
                        break
                    blk_hex = hex(blk)
                    block_coinbase: str | None = None
                    if want_p1 and window_p1 < eff_max_p1:
                        try:
                            blk_obj = rpc.call("eth_getBlockByNumber", [blk_hex, False])
                            if isinstance(blk_obj, dict):
                                block_coinbase = _norm_addr(blk_obj.get("miner"))
                        except RpcError:
                            block_coinbase = None
                    if eff_tracer == "geth":
                        raw_traces = rpc.call("debug_traceBlockByNumber", [blk_hex, {"tracer": "callTracer"}]) or []
                        tx_traces = parse_geth_call_tracer_block(blk, raw_traces)
                    elif eff_tracer == "parity":
                        raw_traces = rpc.call("trace_block", [blk_hex]) or []
                        tx_traces = parse_parity_trace_block(blk, raw_traces)
                    else:
                        raise ValueError(f"unsupported tracer: {eff_tracer!r}")

                    p1_c, p2_c, n1, n2, qp = _classify_traced_txs(
                        tx_traces, None, rpc, block_coinbase=block_coinbase
                    )
                    submit_block_work(blk, p1_c, p2_c, n1, n2, qp)

            while in_flight:
                drain_completed(wait_one=True)
    finally:
        if p1_fh is not None:
            p1_fh.close()
        if p2_fh is not None:
            p2_fh.close()

    save_ckpt()
    return stats


# =========================================================================
# 9. `phase0_1k` -> `loom-dataset-v0.4` Corpus Migration (`--migrate-phase0`)
# =========================================================================


@dataclass
class Phase0MigrationReport:
    schema: str = CHECKPOINT_SCHEMA
    lep_version: str = LEP_VERSION
    migrated_from: str = ""
    out_dir: str = ""
    total_source_direct: int = 0
    quarantined_dropped: int = 0
    missing_assets_dropped: int = 0
    unique_topologies: int = 0
    topology_skipped: int = 0
    verified_samples: int = 0
    pillar2_clusters: int = 0
    lep_compiled: int = 0
    per_era: dict[str, int] = field(default_factory=dict)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    if dst.is_file() or dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _enrich_migrated_steps(
    steps: Sequence[dict[str, Any]],
    cid_to_addr: dict[int, str],
) -> list[dict[str, Any]]:
    """Enriches migrated `target_skeleton.steps` with concrete `target` addresses & `value_wei`."""
    out: list[dict[str, Any]] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        item = dict(st)
        cid = item.get("contract")
        if isinstance(cid, int) and "target" not in item:
            item["target"] = cid_to_addr.get(cid, "")
        if item.get("value") is None and "value" in item:
            item.pop("value", None)
        if "value_wei" not in item:
            v = item.get("value")
            if isinstance(v, dict) and v.get("kind") == "uint":
                item["value_wei"] = str(v.get("value") or "0")
            else:
                item["value_wei"] = "0"
        if "calldata_hex" not in item and isinstance(item.get("selector"), str):
            item["calldata_hex"] = item["selector"].lower()
        body = item.get("body")
        if isinstance(body, list):
            item["body"] = _enrich_migrated_steps(body, cid_to_addr)
        out.append(item)
    return out


def migrate_phase0_corpus(
    src_dir: Path,
    out_dir: Path,
    *,
    loom_fuzz_bin: Path = Path("target/release/loom-fuzz"),
    quarantine: Any = None,
    max_per_topology: int = 0,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
) -> Phase0MigrationReport:
    """Migrates verified `phase0_1k` bundles into a compact `loom-dataset-v0.4` corpus + `v0.21.0` `.lep` cache."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"phase0 source directory not found: {src_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    dst_manifests = out_dir / "manifests"
    dst_code_cache = out_dir / "code_cache"
    dst_fork_cache = fork_cache_dir if fork_cache_dir is not None else (out_dir / "fork_cache")
    dst_lep_cache = lep_cache_dir if lep_cache_dir is not None else (out_dir / "lep_cache")
    for d in (dst_manifests, dst_code_cache, dst_fork_cache, dst_lep_cache):
        d.mkdir(parents=True, exist_ok=True)

    bytecode_cache = BytecodeDiskCache(dst_code_cache)
    q = quarantine if quarantine is not None else QuarantineIndex()

    fork_search_dirs = [
        d for d in (fork_cache_dir, src_dir / "fork_cache", src_dir.parent / "fork_cache") if d is not None and d.is_dir()
    ]

    # Collect raw `"kind": "direct"` records from `src_dir/sft_train.jsonl` (or shard subdirs).
    sft_files: list[Path] = []
    root_sft = src_dir / "sft_train.jsonl"
    if root_sft.is_file():
        sft_files.append(root_sft)
    else:
        sft_files.extend(sorted(src_dir.glob("*/sft_train.jsonl")))

    raw_direct: list[tuple[Path, dict[str, Any]]] = []
    seen_task_ids: set[str] = set()
    for sf in sft_files:
        base = sf.parent
        with sf.open("r", encoding="utf-8") as fh:
            for line in fh:
                # Fast O(1) substring skip avoids parsing ~400 KB `cegis_repair` lines!
                if '"direct"' not in line:
                    continue
                rec = json.loads(line)
                if rec.get("kind") != "direct":
                    continue
                raw_id = str(rec.get("id") or "")
                task_id = raw_id[:-7] if raw_id.endswith("_direct") else raw_id
                if not task_id or task_id in seen_task_ids:
                    continue
                seen_task_ids.add(task_id)
                # Drop any inline `graph` dict immediately after extracting lightweight contract roles if needed!
                rec.pop("graph", None)
                rec["_task_id"] = task_id
                raw_direct.append((base, rec))

    report = Phase0MigrationReport(
        migrated_from=str(src_dir),
        out_dir=str(out_dir),
        total_source_direct=len(raw_direct),
    )

    # Group by `era_tag` and interleave round-robin so `--max-per-topology` preserves multi-era diversity!
    by_era: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for base, rec in raw_direct:
        fblk = int(rec.get("fork_block") or 0)
        blk = int(rec.get("source_block") or (fblk + 1))
        by_era.setdefault(era_tag_for_block(blk), []).append((base, rec))

    ordered_eras = sorted(by_era.keys(), key=lambda e: int(e.rstrip("M") or "0"))
    interleaved: list[tuple[Path, dict[str, Any]]] = []
    max_len = max((len(v) for v in by_era.values()), default=0)
    for idx in range(max_len):
        for era in ordered_eras:
            bucket = by_era[era]
            if idx < len(bucket):
                interleaved.append(bucket[idx])

    hex_path_to_codehash: dict[Path, tuple[str, str]] = {}
    clean_candidates: list[dict[str, Any]] = []
    all_unique_topos: set[str] = set()

    for base, rec in interleaved:
        task_id = rec["_task_id"]
        fblk = int(rec.get("fork_block") or 0)
        blk = int(rec.get("source_block") or (fblk + 1))
        rel_mf = str(rec.get("manifest_path") or f"manifests/{task_id}.json")
        src_mf_path = base / rel_mf
        if not src_mf_path.is_file():
            alt_mf = src_dir / "manifests" / Path(rel_mf).name
            src_mf_path = alt_mf if alt_mf.is_file() else src_mf_path
        if not src_mf_path.is_file():
            report.missing_assets_dropped += 1
            continue

        try:
            mf_data = json.loads(src_mf_path.read_text(encoding="utf-8"))
        except Exception:
            report.missing_assets_dropped += 1
            continue

        mf_contracts = mf_data.get("contracts") or []
        if not mf_contracts:
            report.missing_assets_dropped += 1
            continue

        target_contracts: list[dict[str, str]] = []
        new_mf_contracts: list[dict[str, str]] = []
        cid_to_addr: dict[int, str] = {}
        missing_code = False

        for cid, c in enumerate(mf_contracts):
            addr = _norm_addr(c.get("address"))
            shard_ref = str(c.get("shard") or "")
            role = str(c.get("role") or ("victim" if cid == 0 else "peer"))
            if not addr or not shard_ref:
                missing_code = True
                break
            src_hex = (src_mf_path.parent / shard_ref).resolve()
            if not src_hex.is_file():
                alt_hex = (src_dir / "code_cache" / Path(shard_ref).name).resolve()
                src_hex = alt_hex if alt_hex.is_file() else src_hex
            if not src_hex.is_file():
                missing_code = True
                break

            cached_ch = hex_path_to_codehash.get(src_hex)
            if cached_ch is None:
                raw_hex = src_hex.read_text(encoding="utf-8").strip().lower().removeprefix("0x")
                cached_ch = bytecode_cache.ingest_raw_bytes(bytes.fromhex(raw_hex))
                hex_path_to_codehash[src_hex] = cached_ch
            ch_0x, code_file = cached_ch
            ch_no_0x = ch_0x[2:]

            cid_to_addr[cid] = addr
            target_contracts.append(
                {
                    "address": addr,
                    "codehash": ch_0x,
                    "role": role,
                    "lep_relpath": f"lep_cache/{ch_no_0x}.lep",
                    "code_relpath": f"code_cache/{code_file}",
                }
            )
            new_mf_contracts.append(
                {
                    "address": addr,
                    "shard": f"../code_cache/{code_file}",
                    "role": role,
                }
            )

        if missing_code:
            report.missing_assets_dropped += 1
            continue

        # Strict 0% Address & Runtime Codehash Quarantine Audit!
        if check_contracts_quarantine(q, target_contracts) is not None:
            report.quarantined_dropped += 1
            continue

        # Locate `fork_cache/block_<fork_block>.json`.
        fork_filename = f"block_{fblk}.json"
        src_fork_file: Path | None = None
        for fdir in fork_search_dirs:
            cand_f = fdir / fork_filename
            if cand_f.is_file():
                src_fork_file = cand_f
                break
        if src_fork_file is None:
            report.missing_assets_dropped += 1
            continue

        sk = rec.get("target_skeleton") or {}
        raw_steps = sk.get("steps") or []
        if not raw_steps:
            report.missing_assets_dropped += 1
            continue

        witness_steps = _enrich_migrated_steps(raw_steps, cid_to_addr)
        topo_key = compute_topology_key(
            [c["codehash"] for c in target_contracts],
            collect_step_selectors(witness_steps),
        )
        all_unique_topos.add(topo_key)

        clean_candidates.append(
            {
                "task_id": task_id,
                "era_tag": era_tag_for_block(blk),
                "block_number": blk,
                "fork_block": fblk,
                "tx_hash": str(rec.get("tx_hash") or "").lower(),
                "topology_key": topo_key,
                "target_contracts": target_contracts,
                "new_mf_contracts": new_mf_contracts,
                "mf_links": mf_data.get("links") or [],
                "src_fork_file": src_fork_file,
                "witness_steps": witness_steps,
                "net_profit_wei": str(rec.get("econ_delta_wei") or "0"),
            }
        )

    report.unique_topologies = len(all_unique_topos)

    topology_counts: dict[str, int] = {}
    seen_tx_hashes: set[str] = set()
    kept_contracts_for_lep: list[dict[str, str]] = []
    p1_out_path = out_dir / "pillar1_trajectories.jsonl"

    with p1_out_path.open("w", encoding="utf-8") as out_fh:
        for cand in clean_candidates:
            tk = cand["topology_key"]
            if max_per_topology > 0 and topology_counts.get(tk, 0) >= max_per_topology:
                report.topology_skipped += 1
                continue

            topology_counts[tk] = topology_counts.get(tk, 0) + 1
            task_id = cand["task_id"]
            fblk = cand["fork_block"]

            dst_mf_path = dst_manifests / f"{task_id}.json"
            dst_mf_path.write_text(
                json.dumps(
                    {"contracts": cand["new_mf_contracts"], "links": cand["mf_links"]},
                    indent=2,
                ),
                encoding="utf-8",
            )
            _link_or_copy_file(cand["src_fork_file"], dst_fork_cache / f"block_{fblk}.json")
            kept_contracts_for_lep.extend(cand["target_contracts"])

            if cand["tx_hash"]:
                seen_tx_hashes.add(cand["tx_hash"])

            era = cand["era_tag"]
            report.per_era[era] = report.per_era.get(era, 0) + 1
            report.verified_samples += 1

            row = {
                "schema": SCHEMA_VERSION,
                "pillar": 1,
                "lep_version": LEP_VERSION,
                "task_id": task_id,
                "era_tag": era,
                "block_number": cand["block_number"],
                "fork_block": fblk,
                "tx_hash": cand["tx_hash"],
                "topology_key": tk,
                "coalition": [],
                "target_contracts": cand["target_contracts"],
                "manifest_relpath": f"manifests/{dst_mf_path.name}",
                "fork_cache_relpath": f"fork_cache/block_{fblk}.json",
                "witness_steps": _compact_witness_steps_for_jsonl(cand["witness_steps"]),
                "net_profit_wei": cand["net_profit_wei"],
            }
            out_fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    # Compile all unique target contract bytecodes into `loom-evm v0.21.0` `lep_cache/<codehash>.lep` shards!
    if kept_contracts_for_lep and loom_fuzz_bin.is_file():
        ensure_lep_shards_compiled(
            loom_fuzz_bin=loom_fuzz_bin,
            target_contracts=kept_contracts_for_lep,
            code_cache_dir=dst_code_cache,
            lep_cache_dir=dst_lep_cache,
            batch_size=1,
        )

    unique_kept_chs = {c["codehash"][2:] for c in kept_contracts_for_lep}
    report.lep_compiled = sum(
        1 for ch in unique_kept_chs if (dst_lep_cache / f"{ch}.lep").is_file()
    )

    ckpt_payload = asdict(report)
    ckpt_payload["topology_counts"] = dict(sorted(topology_counts.items()))
    ckpt_payload["seen_tx_hashes"] = sorted(seen_tx_hashes)
    ckpt_payload["seen_p2_tx_hashes"] = []
    ckpt_payload["range_cursors"] = {}
    ckpt_payload["range_counts"] = {}
    ckpt_payload["start_block"] = 0
    ckpt_payload["end_block"] = 0
    ckpt_payload["last_processed_block"] = 0
    (out_dir / "checkpoint.json").write_text(
        json.dumps(ckpt_payload, indent=2),
        encoding="utf-8",
    )
    return report


# =========================================================================
# 10. Self-Contained `v0.4` Offline Transfer Bundle (`--pack-tarball`)
# =========================================================================


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_transfer_tarball(
    out_dir: Path,
    tarball_path: Path,
    include_bin: Path | None = None,
) -> Path:
    """Packs `pillar1_trajectories.jsonl`, `pillar2_clusters.jsonl`, `checkpoint.json`, caches, and optional `loom-fuzz` bin."""
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack: list[tuple[Path, str]] = []

    for name in ("pillar1_trajectories.jsonl", "pillar2_clusters.jsonl", "checkpoint.json"):
        p = out_dir / name
        if p.is_file():
            files_to_pack.append((p, name))

    for subdir_name in ("fork_cache", "lep_cache", "manifests", "code_cache"):
        subdir = out_dir / subdir_name
        if subdir.is_dir():
            for child in sorted(subdir.rglob("*")):
                if (child.is_file() or child.is_symlink()) and not child.name.endswith(".lock"):
                    resolved = child.resolve()
                    if resolved.is_file():
                        rel = child.relative_to(out_dir).as_posix()
                        files_to_pack.append((resolved, rel))

    if include_bin is not None and include_bin.is_file():
        files_to_pack.append((include_bin.resolve(), f"bin/{include_bin.name}"))

    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "schema": SCHEMA_VERSION,
        "lep_version": LEP_VERSION,
        "created_unix": int(time.time()),
        "files": {},
    }
    for src, arcname in files_to_pack:
        info: dict[str, Any] = {
            "bytes": src.stat().st_size,
            "sha256": _sha256_file(src),
        }
        if src.suffix == ".jsonl":
            with src.open("r", encoding="utf-8") as fh:
                info["records"] = sum(1 for line in fh if line.strip())
        manifest["files"][arcname] = info

    manifest_path = out_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with tarfile.open(tarball_path, "w:gz") as tar:
        tar.add(manifest_path, arcname="bundle_manifest.json")
        for src, arcname in files_to_pack:
            tar.add(src, arcname=arcname)
    return tarball_path


# =========================================================================
# 11. CLI Entrypoint
# =========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Standalone Two-Pillar Archive Node Harvester for Loom-Fuzz v0.4 (loom-dataset-v0.4)"
    )
    p.add_argument(
        "--rpc-url",
        type=str,
        default=os.environ.get("ARCHIVE_RPC_URL") or os.environ.get("BLOCKMACHINE_RPC_URL"),
        help="Archive node JSON-RPC URL (not required for --migrate-phase0 or --pack-tarball)",
    )
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key")
    p.add_argument("--probe", action="store_true", help="Probe RPC capabilities and exit")
    p.add_argument("--probe-block", type=int, default=None, help="Optional block number for --probe")
    p.add_argument("--probe-timeout", type=float, default=15.0, help="Per-RPC timeout in seconds for --probe")
    p.add_argument(
        "--pillar",
        choices=("1", "2", "both"),
        default="both",
        help="Dataset pillar(s) to harvest: 1 (verified trajectories), 2 (unlabeled >=3-contract clusters), or both",
    )
    p.add_argument("--start-block", type=int, default=None, help="First block B to scan (forks at B-1)")
    p.add_argument("--end-block", type=int, default=None, help="Last block B to scan (inclusive)")
    p.add_argument("--out-dir", type=Path, default=Path("archive_harvest_v04"), help="Output corpus directory")
    p.add_argument("--loom-fuzz-bin", type=Path, default=Path("target/release/loom-fuzz"))
    p.add_argument(
        "--quarantine-manifest",
        type=Path,
        action="append",
        default=[],
        help="DeFiHackLabs quarantine JSON / blocklist path(s) to strictly exclude (0%% address & codehash overlap)",
    )
    p.add_argument("--tracer", choices=("auto", "geth", "parity"), default="auto")
    p.add_argument("--max-samples", type=int, default=5000, help="Max Pillar-1 verified samples for this range")
    p.add_argument(
        "--max-clusters",
        type=int,
        default=None,
        help="Max Pillar-2 unlabeled protocol clusters for this range (defaults to --max-samples)",
    )
    p.add_argument(
        "--max-per-topology",
        type=int,
        default=None,
        help="Max samples per topology_key (defaults to 3 for Pillar 1, 2 for Pillar 2; 0 disables cap)",
    )
    p.add_argument(
        "--max-per-topology-p2",
        type=int,
        default=None,
        help="Optional separate Pillar-2 topology_key cap override",
    )
    p.add_argument("--min-contracts", type=int, default=2, help="Min contracts for Pillar-1 value extraction")
    p.add_argument(
        "--min-cluster-contracts",
        type=int,
        default=DEFAULT_MIN_CLUSTER_CONTRACTS,
        help="Min distinct non-EOA contracts for Pillar-2 clusters (default: 3)",
    )
    p.add_argument(
        "--min-cluster-tvl-eth-equiv",
        type=float,
        default=DEFAULT_MIN_CLUSTER_TVL_ETH_EQUIV,
        help="Min ETH-equivalent reserves at fork_block B-1 for Pillar-2 clusters (default: 5.0)",
    )
    p.add_argument("--max-bundle-contracts", type=int, default=12)
    p.add_argument("--min-profit-wei", type=str, default="1000000000000000")
    p.add_argument(
        "--min-p1-complexity",
        choices=("any", "complex"),
        default=DEFAULT_MIN_P1_COMPLEXITY,
        help="Pure call-graph structural complexity filter for Pillar 1: 'complex' requires splice OR >=3 contracts OR >=3 calls (default: complex)",
    )
    p.add_argument("--smt-timeout-ms", type=int, default=5000)
    p.add_argument("--fork-cache-dir", type=Path, default=None, help="Defaults to <out-dir>/fork_cache")
    p.add_argument("--lep-cache-dir", type=Path, default=None, help="Defaults to <out-dir>/lep_cache")
    p.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (default: 4)")
    p.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Scan only top-of-block tx indices [0..top_k) via fast receipt+trace_tx (0 = full block)",
    )
    p.add_argument("--resume", action="store_true", help="Resume / accumulate from checkpoint.json inside --out-dir")
    p.add_argument(
        "--migrate-phase0",
        type=Path,
        default=None,
        help="Migrate an existing verified phase0_1k directory into --out-dir (v0.4 compact schema + v0.21.0 .lep)",
    )
    p.add_argument(
        "--migrate-max-per-topology",
        type=int,
        default=None,
        help="Optional topology cap override for --migrate-phase0 (falls back to --max-per-topology, or 0 uncapped)",
    )
    p.add_argument("--pack-tarball", type=Path, default=None, help="Pack offline transfer .tar.gz bundle")
    p.add_argument("--include-bin", type=Path, default=None, help="Optional loom-fuzz binary to include in tarball")
    return p


def _load_quarantine_from_args(paths: Sequence[Path]) -> Any:
    q_paths = list(paths)
    default_gt = Path("/tmp/loom-gt/all_groundtruth.json")
    if not q_paths and default_gt.is_file():
        q_paths.append(default_gt)
    return QuarantineIndex.from_paths(q_paths, load_manifests=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.probe:
        if not args.rpc_url:
            raise SystemExit("--rpc-url is required for --probe")
        rpc = RpcClient(args.rpc_url, api_key=args.api_key)
        report = probe_archive_node(rpc, probe_block=args.probe_block, timeout_secs=args.probe_timeout)
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.recommended_tracer != "none" else 2

    if args.migrate_phase0 is not None:
        quarantine = _load_quarantine_from_args(args.quarantine_manifest)
        eff_mig_cap = (
            args.migrate_max_per_topology
            if args.migrate_max_per_topology is not None
            else (args.max_per_topology if args.max_per_topology is not None else 0)
        )
        mig_report = migrate_phase0_corpus(
            src_dir=args.migrate_phase0,
            out_dir=args.out_dir,
            loom_fuzz_bin=args.loom_fuzz_bin,
            quarantine=quarantine,
            max_per_topology=eff_mig_cap,
            fork_cache_dir=args.fork_cache_dir,
            lep_cache_dir=args.lep_cache_dir,
        )
        print(json.dumps(asdict(mig_report), indent=2))
        if args.pack_tarball is not None:
            packed = pack_transfer_tarball(args.out_dir, args.pack_tarball, include_bin=args.include_bin)
            print(f"[PACKED] {packed}")
        return 0

    if args.start_block is None or args.end_block is None:
        if args.pack_tarball is not None and args.out_dir.is_dir():
            packed = pack_transfer_tarball(args.out_dir, args.pack_tarball, include_bin=args.include_bin)
            print(f"[PACKED] {packed}")
            return 0
        raise SystemExit(
            "--start-block and --end-block are required unless --probe, --migrate-phase0, or --pack-tarball is used"
        )

    if not args.rpc_url:
        raise SystemExit("--rpc-url (or ARCHIVE_RPC_URL) is required for live block harvesting")

    rpc = RpcClient(args.rpc_url, api_key=args.api_key)
    quarantine = _load_quarantine_from_args(args.quarantine_manifest)

    stats = harvest_archive_range(
        rpc=rpc,
        start_block=args.start_block,
        end_block=args.end_block,
        out_dir=args.out_dir,
        pillar=args.pillar,
        loom_fuzz_bin=args.loom_fuzz_bin,
        quarantine=quarantine,
        tracer=args.tracer,
        max_samples=args.max_samples,
        max_clusters=args.max_clusters,
        max_per_topology=args.max_per_topology,
        max_per_topology_p2=args.max_per_topology_p2,
        min_contracts=args.min_contracts,
        min_cluster_contracts=args.min_cluster_contracts,
        min_cluster_tvl_eth_equiv=args.min_cluster_tvl_eth_equiv,
        max_bundle_contracts=args.max_bundle_contracts,
        min_profit_wei=args.min_profit_wei,
        min_p1_complexity=args.min_p1_complexity,
        smt_timeout_ms=args.smt_timeout_ms,
        fork_cache_dir=args.fork_cache_dir,
        lep_cache_dir=args.lep_cache_dir,
        workers=args.workers,
        top_k=args.top_k,
        resume=args.resume,
    )
    print(json.dumps(asdict(stats), indent=2))

    if args.pack_tarball is not None:
        packed = pack_transfer_tarball(args.out_dir, args.pack_tarball, include_bin=args.include_bin)
        print(f"[PACKED] {packed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
