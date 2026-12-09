#!/usr/bin/env python3
"""Standalone zero-dependency Archive Node Multi-Contract Harvester for Loom-Synth v0.3.

Designed to run directly on an internal Ethereum Archive Node server using ONLY Python 3
standard library (zero `pip install` required!), while also integrating cleanly as
`loom_synth.harvest_archive` when imported inside the `loom_synth` package.

Capabilities:
  1. `--probe`: Fast RPC capability check (`15s` timeout, `Transfer`-filtered `eth_getLogs`
     so dense Erigon blocks return in ~45ms) reporting chainId, latest block, latencies,
     and `debug_traceBlockByNumber` (`callTracer`) vs `trace_block` support.
  2. Resumable Multi-Contract Value-Extracting Harvester (`--workers N`, `--lep-cache-dir`,
     `--fork-cache-dir`, `--max-bundle-contracts`):
       - Parses Geth/Reth `debug_traceBlockByNumber(callTracer)` or Erigon/Nethermind/Parity
         `trace_block`.
       - Enforces **Strict Zero-Altcoin-Spend Conservation**: tracks net ERC-20 deltas across
         EVERY token in receipt `Transfer` logs and accepts a tx ONLY if `net_delta[T] >= 0`
         for EVERY touched ERC-20 token `T` (eliminating 100% of normal swaps / Permit2 sells)
         AND zero net ETH+WETH principal is spent AND strictly positive blue-chip numeraire
         gain (`ETH/WETH/USDC/USDT/DAI/WBTC`, net of gas) is achieved.
       - Builds a real multi-contract `DeploymentManifest` (`deployment.json`) directly from
         ALL unique protocol contracts executed in the call tree (preserving `DELEGATECALL`
         proxy->impl links, caching `eth_getCode` at `B - 1` into deduplicated `code_cache/`),
         avoiding slow `--auto-topology` RPC storms.
       - Enforces `QuarantineIndex` (DeFiHackLabs addresses, deployers, codehashes, 1-hop
         peers) both pre-export and post-`export-graph`.
       - Snaps strictly to `fork_block = B - 1`, exports `loom-graph@1` via `--manifest`,
         lifts the call tree (including callback re-entry -> `splice(...)`) into λ_EVM σ*,
         and runs a **SINGLE batched `loom-fuzz eval-cegis`** evaluating BOTH σ* and ablated
         CEGIS-repair candidates in one process (keeping ONLY `sat_confirmed` + real
         `MinimalUnsatCore` repairs).
       - Packs a self-contained offline Colab transfer bundle (`--pack-tarball`) containing
         `sft_train.jsonl`, `grpo_tasks.jsonl`, `checkpoint.json`, `fork_cache/`,
         `lep_cache/`, `manifests/`, `code_cache/`, SHA-256 `bundle_manifest.json`, and
         optional `bin/loom-fuzz`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

# =========================================================================
# Constants & Canonical Ethereum Addresses / Topics
# =========================================================================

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

_ADDR_RE = re.compile(r"^0x[0-9a-f]{40}$")
_HASH32_RE = re.compile(r"^(?:0x)?([0-9a-f]{64})$")
_PRECOMPILES = {f"0x{i:040x}" for i in range(0, 11)}
ECRECOVER_PRECOMPILE = "0x0000000000000000000000000000000000000001"

SEL_APPROVE = "0x095ea7b3"
SEL_TRANSFER = "0xa9059cbb"
SEL_TRANSFER_FROM = "0x23b872dd"
SEL_WETH_DEPOSIT = "0xd0e30db0"
SEL_WETH_WITHDRAW = "0x2e1a7d4d"
MAX_APPROVE_UINT = str((1 << 255) - 1)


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


# =========================================================================
# Quarantine Bridge (reuses `sample_mainnet_rl.QuarantineIndex` when present,
# with byte-identical stdlib fallback for zero-dep bare Archive Node servers)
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


def check_exported_graph_dict_quarantine(quarantine: Any, graph_dict: dict[str, Any]) -> str | None:
    """Checks EVERY contract address and codehash in a `loom-graph@1` dict against `quarantine`."""
    for c in graph_dict.get("contracts", []):
        if not isinstance(c, dict):
            continue
        cid = c.get("id", "?")
        addr = _norm_addr(c.get("address"))
        if addr and addr in quarantine.addresses:
            return f"quarantined_graph_contract_addr:c{cid}:{addr}"
        ch = _norm_codehash(c.get("codehash"))
        if ch and ch in quarantine.codehashes:
            return f"quarantined_graph_contract_codehash:c{cid}:{ch}"
    return None


# =========================================================================
# 1. Zero-Dependency Thread-Safe JSON-RPC Client & `--probe` Capability Check
# =========================================================================


class RpcError(RuntimeError):
    """JSON-RPC transport or node error."""


class RpcClient:
    """Minimal thread-safe stdlib JSON-RPC 2.0 client (bypasses proxy automatically for loopback)."""

    def __init__(self, rpc_url: str, api_key: str | None = None, timeout_secs: float = 30.0) -> None:
        self.rpc_url = rpc_url
        self.api_key = api_key
        self.timeout_secs = timeout_secs
        self._req_id = 0
        self._id_lock = threading.Lock()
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
    """Returns ordered distinct non-precompile contract addresses invoked in the call tree."""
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
    """Returns True if any non-reverted call in `frame`'s subtree invokes precompile `0x01` (ecrecover).

    Protocol-agnostic filter rejecting off-chain ECDSA-signed intents/RFQs/Permit2 orders
    that cannot be replayed from on-chain state at `fork_block = B - 1`.
    """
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
    """Computes the attacker coalition via transitive closure over linear `CALL` forwarding chains.

    Follows single-child `CALL` wrappers (`EOA -> BotProxy -> BotExec`, never crossing
    `DELEGATECALL`s to external implementations) until reaching a multi-call orchestrator or
    flash-swap callback receiver (`EOA -> Bot -> Pool -> Bot.callback -> [...]`).
    For multi-hop chains (`depth >= 1`), requires the terminal orchestrator to receive a
    re-entrant callback, return ETH to `tx.tx_sender`, or invoke >= 2 distinct non-transfer
    callees so public `Router -> Pool` chains are never misclassified as attacker contracts.
    """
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
# 3. Strict Zero-Altcoin-Spend Value-Extraction Filter
# =========================================================================


@dataclass(frozen=True)
class ValueExtractionResult:
    distinct_contracts: tuple[str, ...]
    coalition: tuple[str, ...]
    eth_delta_wei: int
    token_deltas: dict[str, int]  # blue-chip symbol -> signed delta
    all_token_deltas: dict[str, int]  # EVERY ERC-20 address -> signed delta
    is_multi_contract_value_extracting: bool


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
) -> ValueExtractionResult:
    """Strict Zero-Altcoin-Spend conservation filter for atomic value extraction.

    Tracks net ERC-20 balance deltas across EVERY token address in ALL `Transfer` logs:
      (a) `net_delta[token] >= 0` for EVERY touched ERC-20 token (zero pre-owned altcoin
          inventory spent — eliminates 100% of normal swaps / Permit2 sells!),
      (b) Zero net ETH+WETH principal spent (`eth_call_value_delta + weth_delta >= 0`), AND
      (c) Strictly positive blue-chip numeraire gain (`ETH`/`WETH`/`USDC`/`USDT`/`DAI`/`WBTC`,
          net of gas, above `min_profit_wei` for 18-decimal assets).
    """
    contracts = tuple(collect_distinct_contracts(tx.root))
    if tx.root.reverted:
        return ValueExtractionResult(contracts, (tx.tx_sender,), 0, {}, {}, False)

    # Coalition = EOA sender + transitive attacker wrapper/orchestrator contracts.
    coalition_set = detect_attacker_coalition(tx)

    eth_call_value_delta = 0

    def walk_eth(f: CallFrame) -> None:
        nonlocal eth_call_value_delta
        if f.reverted:
            return
        if f.value_wei > 0 and f.call_type != "DELEGATECALL":
            in_coal = f.callee in coalition_set
            out_coal = f.caller in coalition_set
            if in_coal and not out_coal:
                eth_call_value_delta += f.value_wei
            elif out_coal and not in_coal:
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
                    # ERC-721 Transfer(indexed from, indexed to, indexed tokenId)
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
                # ERC-1155 TransferSingle/TransferBatch(indexed operator, indexed from, indexed to, ...)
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

    # (a) Zero pre-owned ERC-20 / ERC-721 / ERC-1155 inventory spent across EVERY touched asset!
    zero_erc20_spent = (not spent_nft) and all(delta >= 0 for delta in all_token_deltas.values())
    # (b) Zero net ETH+WETH principal spent (prevents ETH -> USDC normal buys from passing).
    zero_eth_principal_spent = (eth_call_value_delta + weth_delta) >= 0

    # (c) Strictly positive blue-chip numeraire gain (net of gas for ETH/WETH).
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
    )


# =========================================================================
# 4. Call-Tree Multi-Contract `deployment.json` Builder & Bytecode Disk Cache
# =========================================================================


class BytecodeDiskCache:
    """Thread-safe deduplicated `eth_getCode` cache persisting `<sha256>.hex` under `code_cache/`."""

    def __init__(self, code_cache_dir: Path) -> None:
        self.code_cache_dir = code_cache_dir
        self.code_cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._addr_block_to_file: dict[tuple[str, int], str | None] = {}

    def get_or_fetch_code_filename(
        self,
        rpc: RpcClient,
        address: str,
        fork_block: int,
    ) -> str | None:
        key = (address.lower(), fork_block)
        with self._lock:
            if key in self._addr_block_to_file:
                return self._addr_block_to_file[key]

        raw_code = rpc.call("eth_getCode", [address, hex(fork_block)])
        if not raw_code or not isinstance(raw_code, str):
            code_hex = ""
        else:
            s = raw_code.strip().lower()
            code_hex = s[2:] if s.startswith("0x") else s

        if not code_hex:
            with self._lock:
                self._addr_block_to_file[key] = None
            return None

        digest = hashlib.sha256(bytes.fromhex(code_hex)).hexdigest()
        filename = f"{digest}.hex"
        target = self.code_cache_dir / filename
        with self._lock:
            if not target.is_file():
                tmp = self.code_cache_dir / f".tmp_{digest}_{threading.get_ident()}.hex"
                tmp.write_text("0x" + code_hex, encoding="utf-8")
                tmp.replace(target)
            self._addr_block_to_file[key] = filename
        return filename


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


def decompose_independent_cycles(
    tx: TxTrace,
    coalition: Sequence[str],
) -> list[TxTrace]:
    """Splits a batched multi-cycle bot tx into independent self-contained callback cycles.

    When an attacker orchestrator invokes >= 2 independent top-level callback-reentrant
    cycles (e.g. batched multi-pool arbs or RFQ Cycle 0 + pure AMM Cycle 1), emits one
    minimal `TxTrace` per cycle so each cycle gets its own compact manifest without
    contract-cap eviction or cross-cycle `ecrecover` shadowing. Single-cycle or flat
    transactions are returned unchanged as `[tx]`.
    """
    coal_set = set(coalition)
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

    gather(tx.root)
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
    """Extracts `(contracts_with_roles, directed_links)` directly from a transaction call tree.

    Excludes precompiles (`0x00..0a`) and EOA `tx_sender` (and attacker helper bot when
    non-coalition protocol contracts exist). Preserves `DELEGATECALL` proxy -> impl links
    as well as cross-contract `CALL`/`STATICCALL` edges between included contracts.
    """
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

    # Pass 1: Prioritize all direct non-STATICCALL protocol contracts invoked by the
    # attacker coalition (and their immediate DELEGATECALL implementations) so pool/router
    # targets are never evicted by internal ERC-20 `balanceOf`/`transfer` noise.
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

    # Pass 2: Collect remaining internal callees, proxies/impls, and directed call links.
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
            # Attacker bot delegating to its own private library executes in attacker storage context;
            # treat transparently so its child calls to public protocols are captured directly.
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

    # Deduplicate directed links strictly within the included contract set (DELEGATECALL links first).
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
) -> tuple[Path, list[str]] | None:
    """Builds a portable `loom-evm` `DeploymentManifest` JSON directly from the call tree."""
    contracts_with_roles, raw_links = extract_call_tree_topology(
        tx, coalition, max_bundle_contracts=max_bundle_contracts
    )
    if not contracts_with_roles:
        return None

    manifest_contracts: list[dict[str, str]] = []
    live_addrs: list[str] = []
    for addr, role in contracts_with_roles:
        code_file = bytecode_cache.get_or_fetch_code_filename(rpc, addr, fork_block)
        if not code_file:
            continue
        manifest_contracts.append(
            {
                "address": addr,
                "shard": f"../code_cache/{code_file}",
                "role": role,
            }
        )
        live_addrs.append(addr)

    if not manifest_contracts:
        return None

    live_set = set(live_addrs)
    manifest_links = [{"from": src, "to": dst} for src, dst in raw_links if src in live_set and dst in live_set]

    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / f"{sample_id}.json"
    manifest_path.write_text(
        json.dumps({"contracts": manifest_contracts, "links": manifest_links}, indent=2),
        encoding="utf-8",
    )
    return manifest_path, live_addrs


# =========================================================================
# 5. Mechanical Multi-Contract Call-Tree -> λ_EVM Skeleton Abstraction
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
    """Renders a §7.2 `SkeletonProgram` JSON dict to canonical λ_EVM source text."""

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
    """Mechanically lifts a real multi-contract call tree into a symbolic-hole λ_EVM skeleton.

    - Inherits `DELEGATECALL` implementation ABIs onto proxy contracts.
    - Uses a single canonical execution principal (`callback` when any splice is present,
      else `attacker`) directly during lifting.
    - Derives `ERC20.approve` preconditions from trace-observed `transferFrom(from in coalition)`
      and causal `WETH.deposit` preconditions when lifted steps spend WETH before receiving WETH.
    """
    addr_to_cid: dict[str, int] = {}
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

    # Proxy ABI inheritance: propagate DELEGATECALL implementation ABI entries onto their proxy cid.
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

    def is_effectful_frame(frame: CallFrame, cid: int, sel: str) -> bool:
        """Pure effect slice: filters out read-only STATICCALL / zero-write zero-call view frames."""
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
                # EVM masks `address` operands to the low 160 bits (tolerating dirty high bytes in packed calldata).
                low160 = "0x" + word_hex[24:]
                if low160 in addr_to_cid:
                    args.append({"kind": "contract", "id": addr_to_cid[low160]})
                    continue
                if low160 in attackers:
                    args.append({"kind": "role", "role": actor_role})
                    continue
                # Preserve discrete boolean/direction control words (`0` / `1`, e.g. `zeroForOne`,
                # `amount0Out = 0`) without memorizing any continuous monetary constant.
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

    # Trace-derived ERC20.approve(spender, MAX) precondition closure.
    approved_pairs: set[tuple[int, int]] = set()

    def collect_required_approvals(frame: CallFrame) -> list[tuple[int, int]]:
        needed: list[tuple[int, int]] = []

        def scan(f: CallFrame) -> None:
            if f.reverted or f.call_type == "STATICCALL":
                return
            # Do not descend into attacker callbacks (each callback step manages its own preconditions).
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
        return {
            "kind": "call",
            "contract": tok_cid,
            "selector": SEL_APPROVE,
            "args": [
                {"kind": "contract", "id": spender_cid},
                {"kind": "uint", "value": MAX_APPROVE_UINT},
            ],
        }

    # Gather top-level liftable frames first so the canonical execution principal is decided upfront.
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
        # Only traverse inside attacker-controlled frames (never lift dropped protocol internals).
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
                    "selector": sel,
                    "call_site": cs_id,
                    "body": body_steps,
                    "args": args,
                }
                if val_expr is not None:
                    step["value"] = val_expr
                return prefix_steps + [step]

        step = {
            "kind": "call",
            "contract": cid,
            "selector": sel,
            "args": args,
        }
        if val_expr is not None:
            step["value"] = val_expr
        return prefix_steps + [step]

    steps: list[dict[str, Any]] = []
    for tf in top_frames:
        if len(steps) >= max_steps:
            break
        steps.extend(lift_graph_frame(tf, depth=0))

    # Causal ETH -> WETH precondition closure: walk the trace of lifted frames in execution order
    # and prepend `WETH.deposit{value: ?v}()` iff the coalition spends/withdraws WETH before
    # receiving any WETH in the transaction.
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
                    "selector": SEL_WETH_DEPOSIT,
                    "args": [],
                    "value": next_val_hole(),
                },
            )

    goal_dict = goal or {"kind": "econ", "min_profit_wei": "1000000000000000"}
    skeleton_dict: dict[str, Any] = {"goal": goal_dict, "steps": steps}
    return render_skeleton_dict(skeleton_dict), skeleton_dict


def generate_ablated_skeletons(skeleton_dict: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Produces ablated skeletons (drop 1 step or flatten 1 splice) to mine real `MinimalUnsatCore`s."""
    steps = skeleton_dict.get("steps") or []
    goal = skeleton_dict.get("goal")
    ablated: list[tuple[str, dict[str, Any]]] = []

    for idx, st in enumerate(steps):
        if st.get("kind") == "splice":
            flat_call: dict[str, Any] = {
                "kind": "call",
                "contract": st["contract"],
                "selector": st["selector"],
                "args": list(st.get("args") or []),
            }
            if st.get("value") is not None:
                flat_call["value"] = st["value"]
            new_steps = list(steps[:idx]) + [flat_call] + list(steps[idx + 1 :])
            ablated.append((f"flatten_splice_{idx}", {"goal": goal, "steps": new_steps}))
            break

    if len(steps) >= 2:
        ablated.append(("drop_step_0", {"goal": goal, "steps": list(steps[1:])}))

    if not ablated and len(steps) == 1 and steps[0].get("kind") == "call" and steps[0].get("args"):
        st0 = json.loads(json.dumps(steps[0]))
        st0["args"][0] = {"kind": "uint", "value": "0"}
        ablated.append(("zero_arg_0", {"goal": goal, "steps": [st0]}))

    return ablated


# =========================================================================
# 6. Subprocess Bridges (`loom-fuzz export-graph` & Single-Batch `eval-cegis`)
# =========================================================================


def _subprocess_env(rpc_url: str, api_key: str | None, lep_cache_dir: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if any(h in rpc_url for h in ("127.0.0.1", "localhost", "[::1]")):
        env["NO_PROXY"] = "127.0.0.1,localhost"
    if api_key:
        env["BLOCKMACHINE_API_KEY"] = api_key
    if lep_cache_dir is not None:
        env["LOOM_LEP_CACHE_DIR"] = str(lep_cache_dir)
    return env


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
    """Invokes `loom-fuzz export-graph --manifest <deployment.json> --fork --fork-block <B-1>`."""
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
    """Invokes ONE batched `loom-fuzz eval-cegis --manifest <deployment.json> --fork --fork-block <B-1>`."""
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
# 7. Resumable Multi-Worker Harvester Loop & Full Offline Transfer Tarball
# =========================================================================


@dataclass
class ArchiveHarvestStats:
    start_block: int
    end_block: int
    last_processed_block: int
    scanned_blocks: int = 0
    candidate_txs: int = 0
    quarantined_pre: int = 0
    quarantined_post: int = 0
    export_failed: int = 0
    eval_rejected: int = 0
    verified_samples: int = 0
    repair_samples: int = 0


def harvest_archive_range(
    rpc: RpcClient,
    start_block: int,
    end_block: int,
    out_dir: Path,
    *,
    loom_fuzz_bin: Path = Path("target/release/loom-fuzz"),
    quarantine: Any = None,
    tracer: str = "auto",
    max_samples: int = 1000,
    min_contracts: int = 2,
    max_bundle_contracts: int = 12,
    min_profit_wei: str = "1000000000000000",
    smt_timeout_ms: int = 5000,
    fork_cache_dir: Path | None = None,
    lep_cache_dir: Path | None = None,
    workers: int = 4,
    top_k: int = 0,
    resume: bool = False,
) -> ArchiveHarvestStats:
    """Resumable multi-worker multi-contract archive-node harvester writing verified SFT + GRPO JSONLs."""
    if start_block < 2 or end_block < start_block:
        raise ValueError(f"invalid block range [{start_block}, {end_block}] (start_block must be >= 2)")

    out_dir.mkdir(parents=True, exist_ok=True)
    eff_fork_cache = fork_cache_dir if fork_cache_dir is not None else (out_dir / "fork_cache")
    eff_lep_cache = lep_cache_dir if lep_cache_dir is not None else (out_dir / "lep_cache")
    eff_fork_cache.mkdir(parents=True, exist_ok=True)
    eff_lep_cache.mkdir(parents=True, exist_ok=True)
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    bytecode_cache = BytecodeDiskCache(out_dir / "code_cache")

    sft_path = out_dir / "sft_train.jsonl"
    grpo_path = out_dir / "grpo_tasks.jsonl"
    ckpt_path = out_dir / "checkpoint.json"
    min_profit_int = int(min_profit_wei)

    q = quarantine if quarantine is not None else QuarantineIndex()

    seen_txs: set[str] = set()
    cur_start = start_block
    stats = ArchiveHarvestStats(
        start_block=start_block,
        end_block=end_block,
        last_processed_block=start_block - 1,
    )

    if resume and ckpt_path.is_file():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cur_start = max(start_block, int(saved.get("last_processed_block", start_block - 1)) + 1)
        stats.last_processed_block = int(saved.get("last_processed_block", start_block - 1))
        stats.scanned_blocks = int(saved.get("scanned_blocks", 0))
        stats.candidate_txs = int(saved.get("candidate_txs", 0))
        stats.quarantined_pre = int(saved.get("quarantined_pre", 0))
        stats.quarantined_post = int(saved.get("quarantined_post", 0))
        stats.export_failed = int(saved.get("export_failed", 0))
        stats.eval_rejected = int(saved.get("eval_rejected", 0))
        stats.verified_samples = int(saved.get("verified_samples", 0))
        stats.repair_samples = int(saved.get("repair_samples", 0))
        seen_txs = set(saved.get("seen_tx_hashes") or [])

    eff_tracer = tracer
    if eff_tracer == "auto":
        probe = probe_archive_node(rpc, probe_block=cur_start)
        eff_tracer = probe.recommended_tracer
        if eff_tracer == "none":
            raise RuntimeError(
                "Archive node supports neither debug_traceBlockByNumber(callTracer) nor trace_block"
            )

    io_lock = threading.Lock()

    def save_ckpt() -> None:
        payload = asdict(stats)
        payload["seen_tx_hashes"] = sorted(seen_txs)
        tmp = ckpt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(ckpt_path)

    def process_candidate(
        blk: int,
        tx: TxTrace,
        val_res: ValueExtractionResult,
    ) -> tuple[str, dict[str, Any] | None]:
        """Worker task: cycle decomposition -> manifest -> export-graph -> post-quarantine -> single batched eval-cegis."""
        fork_block = blk - 1
        base_sample_id = f"archive_b{blk}_{tx.tx_hash[2:14]}"
        cycles = [c for c in decompose_independent_cycles(tx, val_res.coalition) if not trace_uses_ecrecover(c.root)]
        if not cycles:
            return ("eval_rejected", None)

        goal_dict = {"kind": "econ", "min_profit_wei": min_profit_wei}
        saw_export_failure = False

        for c_idx, cycle_tx in enumerate(cycles):
            sample_id = base_sample_id if len(cycles) == 1 else f"{base_sample_id}_c{c_idx}"
            try:
                built = build_tx_deployment_manifest(
                    rpc=rpc,
                    tx=cycle_tx,
                    coalition=val_res.coalition,
                    fork_block=fork_block,
                    manifests_dir=manifests_dir,
                    bytecode_cache=bytecode_cache,
                    sample_id=sample_id,
                    max_bundle_contracts=max_bundle_contracts,
                )
            except Exception:
                saw_export_failure = True
                continue
            if built is None:
                saw_export_failure = True
                continue
            manifest_path, live_addrs = built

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

            # Strict Post-Export Quarantine: fail closed for the entire tx if ANY contract/1-hop peer collides.
            if check_exported_graph_dict_quarantine(q, graph_dict) is not None:
                manifest_path.unlink(missing_ok=True)
                return ("quarantined_post", None)

            sk_src, sk_dict = abstract_call_tree_to_lambda_evm(
                cycle_tx.root,
                graph_dict,
                attacker_addrs=set(val_res.coalition),
                goal=goal_dict,
            )
            if not sk_dict["steps"]:
                manifest_path.unlink(missing_ok=True)
                continue

            # SINGLE batched `loom-fuzz eval-cegis` evaluating main skeleton + all ablated repairs in 1 process.
            ablated = generate_ablated_skeletons(sk_dict)
            batch_reqs: list[dict[str, Any]] = [{"id": "gt", "skeleton": sk_dict, "goal": goal_dict}]
            for ab_name, ab_sk in ablated:
                batch_reqs.append({"id": ab_name, "skeleton": ab_sk, "goal": goal_dict})

            try:
                eval_results = run_eval_cegis(
                    loom_fuzz_bin=loom_fuzz_bin,
                    manifest_path=manifest_path,
                    fork_block=fork_block,
                    rpc_url=rpc.rpc_url,
                    requests=batch_reqs,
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

            entry_addr = live_addrs[0]
            rel_manifest = f"manifests/{manifest_path.name}"
            sft_direct = {
                "id": f"{sample_id}_direct",
                "source": "archive_verified",
                "kind": "direct",
                "tx_hash": tx.tx_hash,
                "source_block": blk,
                "fork_block": fork_block,
                "address": entry_addr,
                "manifest_path": rel_manifest,
                "num_contracts": len(graph_dict.get("contracts", [])),
                "econ_delta_wei": gt_res.get("econ_delta_wei"),
                "graph": graph_dict,
                "goal": goal_dict,
                "unsat_history": [],
                "target_source": sk_src,
                "target_skeleton": sk_dict,
            }
            grpo_rec = {
                "id": sample_id,
                "source": "archive_verified",
                "tx_hash": tx.tx_hash,
                "address": entry_addr,
                "manifest_path": rel_manifest,
                "fork_block": fork_block,
                "num_contracts": len(graph_dict.get("contracts", [])),
                "graph": graph_dict,
                "goal": goal_dict,
            }
            repairs: list[dict[str, Any]] = []
            for ab_name, _ in ablated:
                ab_res = by_id.get(ab_name)
                if ab_res and ab_res.get("verdict") == "unsat" and isinstance(ab_res.get("unsat_core"), dict):
                    repairs.append(
                        {
                            "id": f"{sample_id}_repair_{ab_name}",
                            "source": "archive_cegis_repair",
                            "kind": "cegis_repair",
                            "tx_hash": tx.tx_hash,
                            "source_block": blk,
                            "fork_block": fork_block,
                            "address": entry_addr,
                            "manifest_path": rel_manifest,
                            "num_contracts": len(graph_dict.get("contracts", [])),
                            "graph": graph_dict,
                            "goal": goal_dict,
                            "unsat_history": [ab_res["unsat_core"]],
                            "target_source": sk_src,
                            "target_skeleton": sk_dict,
                        }
                    )
            return ("verified", {"sft_direct": sft_direct, "grpo": grpo_rec, "repairs": repairs})

        return ("export_failed" if saw_export_failure else "eval_rejected", None)

    mode = "a" if (resume and sft_path.is_file()) else "w"
    eff_workers = max(1, workers)
    max_in_flight = max(eff_workers * 2, 4)

    with sft_path.open(mode, encoding="utf-8") as sft_fh, grpo_path.open(mode, encoding="utf-8") as grpo_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            # Cross-block pipelined execution: keeps all `--workers` saturated even when blocks
            # average ~1 qualifying candidate each, while advancing `last_processed_block` in order.
            in_flight: dict[concurrent.futures.Future[tuple[str, dict[str, Any] | None]], int] = {}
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
                        status, payload = fut.result()
                    except Exception:
                        status, payload = ("eval_rejected", None)
                    with io_lock:
                        if status == "export_failed":
                            stats.export_failed += 1
                        elif status == "quarantined_post":
                            stats.quarantined_post += 1
                        elif status == "eval_rejected":
                            stats.eval_rejected += 1
                        elif status == "verified" and payload is not None:
                            if stats.verified_samples < max_samples:
                                sft_fh.write(json.dumps(payload["sft_direct"]) + "\n")
                                for rep in payload["repairs"]:
                                    sft_fh.write(json.dumps(rep) + "\n")
                                sft_fh.flush()
                                grpo_fh.write(json.dumps(payload["grpo"]) + "\n")
                                grpo_fh.flush()
                                stats.verified_samples += 1
                                stats.repair_samples += len(payload["repairs"])
                        pending_per_block[blk_of_fut] = max(0, pending_per_block.get(blk_of_fut, 1) - 1)
                        advance_checkpoint()

            def _has_replayable_cycle(tx: TxTrace, val_res: ValueExtractionResult) -> bool:
                cycles = decompose_independent_cycles(tx, val_res.coalition)
                return any(not trace_uses_ecrecover(c.root) for c in cycles)

            def submit_block_candidates(
                blk: int,
                candidates_for_block: list[tuple[TxTrace, ValueExtractionResult]],
                cand_count: int,
                q_pre: int,
            ) -> None:
                filtered_cands: list[tuple[TxTrace, ValueExtractionResult]] = []
                with io_lock:
                    stats.candidate_txs += cand_count
                    stats.quarantined_pre += q_pre
                    for tx, val_res in candidates_for_block:
                        if tx.tx_hash not in seen_txs:
                            seen_txs.add(tx.tx_hash)
                            filtered_cands.append((tx, val_res))
                pending_per_block[blk] = len(filtered_cands)
                completed_blocks.add(blk)
                for tx, val_res in filtered_cands:
                    while len(in_flight) >= max_in_flight:
                        drain_completed(wait_one=True)
                    if stats.verified_samples >= max_samples:
                        pending_per_block[blk] = max(0, pending_per_block[blk] - 1)
                        continue
                    fut = pool.submit(process_candidate, blk, tx, val_res)
                    in_flight[fut] = blk
                with io_lock:
                    advance_checkpoint()

            def scan_block_top_k(blk: int) -> tuple[int, list[tuple[TxTrace, ValueExtractionResult]], int, int]:
                """Exact B-1 causality fast scanner: inspects only top-of-block txs `0..top_k`
                using `eth_getBlockByNumber` + `eth_getTransactionReceipt` + on-demand
                `debug_traceTransaction` (200x faster than full-block tracing)."""
                local_rpc = RpcClient(rpc.rpc_url, api_key=rpc.api_key, timeout_secs=max(rpc.timeout_secs, 60.0))
                try:
                    blk_obj = local_rpc.call("eth_getBlockByNumber", [hex(blk), False])
                except RpcError:
                    return (blk, [], 0, 0)
                tx_hashes = (blk_obj or {}).get("transactions") or []
                cands: list[tuple[TxTrace, ValueExtractionResult]] = []
                cand_count = 0
                q_pre = 0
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
                    if len(rcpt.get("logs") or []) < 2:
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
                    if tx.root.reverted or len(collect_distinct_contracts(tx.root)) < min_contracts:
                        continue
                    val_res = analyze_tx_value_extraction(
                        tx,
                        receipt=rcpt,
                        min_contracts=min_contracts,
                        min_profit_wei=min_profit_int,
                    )
                    if not val_res.is_multi_contract_value_extracting or not _has_replayable_cycle(tx, val_res):
                        continue
                    cand_count += 1
                    touched = collect_all_touched_addresses(tx)
                    if any(q.check_candidate({"address": a}) is not None for a in touched):
                        q_pre += 1
                        continue
                    cands.append((tx, val_res))
                return (blk, cands, cand_count, q_pre)

            if top_k > 0:
                scan_batch = max(eff_workers * 4, 32)
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, 16)) as scan_pool:
                    blk_cursor = cur_start
                    while blk_cursor <= end_block and stats.verified_samples < max_samples:
                        batch_end = min(end_block, blk_cursor + scan_batch - 1)
                        batch_blks = list(range(blk_cursor, batch_end + 1))
                        blk_cursor = batch_end + 1
                        for blk, candidates_for_block, cand_count, q_pre in scan_pool.map(scan_block_top_k, batch_blks):
                            drain_completed(wait_one=False)
                            if stats.verified_samples >= max_samples:
                                break
                            submit_block_candidates(blk, candidates_for_block, cand_count, q_pre)
            else:
                for blk in range(cur_start, end_block + 1):
                    drain_completed(wait_one=False)
                    if stats.verified_samples >= max_samples:
                        break
                    blk_hex = hex(blk)
                    if eff_tracer == "geth":
                        raw_traces = rpc.call("debug_traceBlockByNumber", [blk_hex, {"tracer": "callTracer"}]) or []
                        tx_traces = parse_geth_call_tracer_block(blk, raw_traces)
                    elif eff_tracer == "parity":
                        raw_traces = rpc.call("trace_block", [blk_hex]) or []
                        tx_traces = parse_parity_trace_block(blk, raw_traces)
                    else:
                        raise ValueError(f"unsupported tracer: {eff_tracer!r}")

                    candidates_for_block: list[tuple[TxTrace, ValueExtractionResult]] = []
                    cand_count = 0
                    q_pre = 0
                    for tx in tx_traces:
                        if tx.tx_hash in seen_txs:
                            continue
                        prelim_contracts = collect_distinct_contracts(tx.root)
                        if len(prelim_contracts) < min_contracts or tx.root.reverted:
                            continue
                        receipt = rpc.call("eth_getTransactionReceipt", [tx.tx_hash])
                        val_res = analyze_tx_value_extraction(
                            tx,
                            receipt=receipt,
                            min_contracts=min_contracts,
                            min_profit_wei=min_profit_int,
                        )
                        if not val_res.is_multi_contract_value_extracting or not _has_replayable_cycle(tx, val_res):
                            continue
                        cand_count += 1
                        touched = collect_all_touched_addresses(tx)
                        if any(q.check_candidate({"address": a}) is not None for a in touched):
                            q_pre += 1
                            with io_lock:
                                seen_txs.add(tx.tx_hash)
                            continue
                        candidates_for_block.append((tx, val_res))

                    submit_block_candidates(blk, candidates_for_block, cand_count, q_pre)

            while in_flight:
                drain_completed(wait_one=True)

    save_ckpt()
    return stats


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
    """Packs JSONLs, checkpoint, `fork_cache/`, `lep_cache/`, `manifests/`, `code_cache/` + SHA-256 manifest."""
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack: list[tuple[Path, str]] = []

    for name in ("sft_train.jsonl", "grpo_tasks.jsonl", "checkpoint.json"):
        p = out_dir / name
        if p.is_file():
            files_to_pack.append((p, name))

    for subdir_name in ("fork_cache", "lep_cache", "manifests", "code_cache"):
        subdir = out_dir / subdir_name
        if subdir.is_dir():
            for child in sorted(subdir.rglob("*")):
                if child.is_file() and not child.name.endswith(".lock"):
                    rel = child.relative_to(out_dir).as_posix()
                    files_to_pack.append((child, rel))

    if include_bin is not None and include_bin.is_file():
        files_to_pack.append((include_bin, f"bin/{include_bin.name}"))

    manifest: dict[str, Any] = {
        "format": "loom-synth-dataset-bundle@1",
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
# 8. CLI Entrypoint
# =========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Standalone Archive Node Multi-Contract Harvester for Loom-Synth v0.3"
    )
    p.add_argument("--rpc-url", type=str, required=True, help="Archive node JSON-RPC URL")
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key")
    p.add_argument("--probe", action="store_true", help="Probe RPC capabilities and exit")
    p.add_argument("--probe-block", type=int, default=None, help="Optional block number for --probe")
    p.add_argument("--probe-timeout", type=float, default=15.0, help="Per-RPC timeout in seconds for --probe")
    p.add_argument("--start-block", type=int, default=None, help="First block B to scan (forks at B-1)")
    p.add_argument("--end-block", type=int, default=None, help="Last block B to scan (inclusive)")
    p.add_argument("--out-dir", type=Path, default=Path("archive_harvest"), help="Output directory")
    p.add_argument("--loom-fuzz-bin", type=Path, default=Path("target/release/loom-fuzz"))
    p.add_argument(
        "--quarantine-manifest",
        type=Path,
        action="append",
        default=[],
        help="DeFiHackLabs groundtruth JSON / blocklist path(s) to strictly quarantine",
    )
    p.add_argument("--tracer", choices=("auto", "geth", "parity"), default="auto")
    p.add_argument("--max-samples", type=int, default=5000)
    p.add_argument("--min-contracts", type=int, default=2)
    p.add_argument("--max-bundle-contracts", type=int, default=12)
    p.add_argument("--min-profit-wei", type=str, default="1000000000000000")
    p.add_argument("--smt-timeout-ms", type=int, default=5000)
    p.add_argument("--fork-cache-dir", type=Path, default=None, help="Defaults to <out-dir>/fork_cache")
    p.add_argument("--lep-cache-dir", type=Path, default=None, help="Defaults to <out-dir>/lep_cache")
    p.add_argument("--workers", type=int, default=4, help="Concurrent transaction worker threads (default: 4)")
    p.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Scan only top-of-block tx indices [0..top_k) via fast receipt+trace_tx (1 = exact W_{B-1} causality; 0 = full block)",
    )
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint.json inside --out-dir")
    p.add_argument("--pack-tarball", type=Path, default=None, help="Pack offline transfer .tar.gz bundle")
    p.add_argument("--include-bin", type=Path, default=None, help="Optional loom-fuzz binary to include in tarball")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rpc = RpcClient(args.rpc_url, api_key=args.api_key)

    if args.probe:
        report = probe_archive_node(rpc, probe_block=args.probe_block, timeout_secs=args.probe_timeout)
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.recommended_tracer != "none" else 2

    if args.start_block is None or args.end_block is None:
        if args.pack_tarball is not None and args.out_dir.is_dir():
            packed = pack_transfer_tarball(args.out_dir, args.pack_tarball, include_bin=args.include_bin)
            print(f"[PACKED] {packed}")
            return 0
        raise SystemExit(
            "--start-block and --end-block are required unless --probe (or --pack-tarball on existing --out-dir) is used"
        )

    q_paths = list(args.quarantine_manifest)
    default_gt = Path("/tmp/loom-gt/all_groundtruth.json")
    if not q_paths and default_gt.is_file():
        q_paths.append(default_gt)
    quarantine = QuarantineIndex.from_paths(q_paths, load_manifests=True)

    stats = harvest_archive_range(
        rpc=rpc,
        start_block=args.start_block,
        end_block=args.end_block,
        out_dir=args.out_dir,
        loom_fuzz_bin=args.loom_fuzz_bin,
        quarantine=quarantine,
        tracer=args.tracer,
        max_samples=args.max_samples,
        min_contracts=args.min_contracts,
        max_bundle_contracts=args.max_bundle_contracts,
        min_profit_wei=args.min_profit_wei,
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
