#!/usr/bin/env python3
"""Standalone zero-dependency Archive Node Multi-Contract Harvester for Loom-Synth v0.3.

Designed to run directly on an internal Ethereum Archive Node server using ONLY Python 3
standard library (zero `pip install` required!), while also integrating cleanly as
`loom_synth.harvest_archive` when imported inside the `loom_synth` package.

Capabilities:
  1. `--probe`: <5s RPC capability check (chainId, latest block, `eth_getStorageAt` /
     `eth_getLogs` latency, `debug_traceBlockByNumber` callTracer vs `trace_block`).
  2. Resumable block-range value-extracting multi-contract harvester:
       - Scans blocks via Geth/Reth `debug_traceBlockByNumber(callTracer)` or
         Erigon/Nethermind/Parity `trace_block` (auto-detected or `--tracer`).
       - Filters multi-contract (`>= 2` distinct contracts) transactions with net positive
         ETH / WETH / USDC / USDT / DAI / WBTC gain (call-tree ETH deltas + receipt ERC-20
         `Transfer` logs).
       - Enforces `QuarantineIndex` (DeFiHackLabs addresses, deployers, codehashes, 1-hop
         peers) both pre-export and post-`export-graph --auto-topology`.
       - Snaps strictly to `fork_block = B - 1`, runs `loom-fuzz export-graph --auto-topology`,
         mechanically abstracts the real multi-contract call tree (lifting callback re-entry
         into `splice(...)`) into a symbolic-hole λ_EVM skeleton σ*, verifies EVERY sample
         through `loom-fuzz eval-cegis --fork --fork-block <B-1>` (keeping ONLY `sat_confirmed`),
         and generates paired CEGIS repair records by ablating 1 step/splice and capturing
         the real `MinimalUnsatCore` from `eval-cegis`.
       - Streams resumable `sft_train.jsonl`, `grpo_tasks.jsonl`, `checkpoint.json` and
         supports `--pack-tarball <bundle.tar.gz>` for offline transfer to Google Drive / Colab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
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
WETH_MAINNET = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"

TRACKED_ERC20_TOKENS: dict[str, tuple[str, int]] = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": ("WETH", 18),
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": ("USDC", 6),
    "0xdac17f958d2ee523a2206206994597c13d831ec7": ("USDT", 6),
    "0x6b175474e89094c44da98b954eedeac495271d0f": ("DAI", 18),
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": ("WBTC", 8),
}

_ADDR_RE = re.compile(r"^0x[0-9a-f]{40}$")
_HASH32_RE = re.compile(r"^(?:0x)?([0-9a-f]{64})$")
_PRECOMPILES = {f"0x{i:040x}" for i in range(0, 11)}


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
# 1. Zero-Dependency JSON-RPC Client & `--probe` Capability Check
# =========================================================================


class RpcError(RuntimeError):
    """JSON-RPC transport or node error."""


class RpcClient:
    """Minimal stdlib JSON-RPC 2.0 client (bypasses proxy automatically for loopback)."""

    def __init__(self, rpc_url: str, api_key: str | None = None, timeout_secs: float = 30.0) -> None:
        self.rpc_url = rpc_url
        self.api_key = api_key
        self.timeout_secs = timeout_secs
        self._req_id = 0
        self._is_loopback = any(h in rpc_url for h in ("127.0.0.1", "localhost", "[::1]"))
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if self._is_loopback
            else urllib.request.build_opener()
        )

    def call(self, method: str, params: list[Any], timeout_secs: float | None = None) -> Any:
        self._req_id += 1
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params}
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


def probe_archive_node(rpc: RpcClient, probe_block: int | None = None) -> ProbeReport:
    """Probes an archive RPC node in <5s for chainId, latencies, and tracer support."""
    chain_id = _hex_to_int(rpc.call("eth_chainId", [], timeout_secs=5.0))
    latest_block = _hex_to_int(rpc.call("eth_blockNumber", [], timeout_secs=5.0))
    blk = probe_block if probe_block is not None else max(1, latest_block - 1)
    blk_hex = hex(blk)

    t0 = time.perf_counter()
    rpc.call("eth_getStorageAt", [WETH_MAINNET, "0x0", blk_hex], timeout_secs=5.0)
    storage_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    rpc.call("eth_getLogs", [{"fromBlock": blk_hex, "toBlock": blk_hex}], timeout_secs=5.0)
    logs_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    geth_ok = False
    geth_ms: float | None = None
    geth_err: str | None = None
    try:
        t0 = time.perf_counter()
        res = rpc.call(
            "debug_traceBlockByNumber",
            [blk_hex, {"tracer": "callTracer"}],
            timeout_secs=5.0,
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
        res = rpc.call("trace_block", [blk_hex], timeout_secs=5.0)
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
            continue  # block reward / uncle reward trace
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
            # Count callee as a contract when called with calldata or having child calls.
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


# =========================================================================
# 3. Value-Extraction Filter (ETH Call Deltas + Receipt ERC-20 Transfers)
# =========================================================================


@dataclass(frozen=True)
class ValueExtractionResult:
    distinct_contracts: tuple[str, ...]
    coalition: tuple[str, ...]
    eth_delta_wei: int
    token_deltas: dict[str, int]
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
    tracked_tokens: dict[str, tuple[str, int]] = TRACKED_ERC20_TOKENS,
) -> ValueExtractionResult:
    """Computes net ETH + major ERC-20 deltas for the tx sender / entry-contract coalition."""
    contracts = tuple(collect_distinct_contracts(tx.root))
    if tx.root.reverted:
        return ValueExtractionResult(contracts, (tx.tx_sender,), 0, {}, False)

    # Coalition = EOA sender (and top-level attacker contract if sender is calling its own helper).
    coalition_set: set[str] = {tx.tx_sender}
    if tx.root.callee and tx.root.callee not in _PRECOMPILES and len(tx.root.children) >= 2:
        # Include attacker helper contract when it orchestrates >=2 internal protocol calls.
        coalition_set.add(tx.root.callee)

    eth_delta = 0

    def walk_eth(f: CallFrame) -> None:
        nonlocal eth_delta
        if f.reverted:
            return
        if f.value_wei > 0 and f.call_type != "DELEGATECALL":
            in_coal = f.callee in coalition_set
            out_coal = f.caller in coalition_set
            if in_coal and not out_coal:
                eth_delta += f.value_wei
            elif out_coal and not in_coal:
                eth_delta -= f.value_wei
        for ch in f.children:
            walk_eth(ch)

    walk_eth(tx.root)

    token_deltas: dict[str, int] = {}
    if receipt:
        gas_used = _hex_to_int(receipt.get("gasUsed"))
        eff_price = _hex_to_int(receipt.get("effectiveGasPrice") or receipt.get("gasPrice"))
        eth_delta -= gas_used * eff_price
        for lg in receipt.get("logs") or []:
            if not isinstance(lg, dict):
                continue
            token_addr = _norm_addr(lg.get("address"))
            if not token_addr or token_addr not in tracked_tokens:
                continue
            topics = lg.get("topics") or []
            if len(topics) < 3 or str(topics[0]).lower() != TRANSFER_TOPIC0:
                continue
            src = _topic_to_addr(topics[1])
            dst = _topic_to_addr(topics[2])
            amt = _hex_to_int(lg.get("data"))
            if amt <= 0:
                continue
            sym = tracked_tokens[token_addr][0]
            in_c = dst in coalition_set
            out_c = src in coalition_set
            if in_c and not out_c:
                token_deltas[sym] = token_deltas.get(sym, 0) + amt
            elif out_c and not in_c:
                token_deltas[sym] = token_deltas.get(sym, 0) - amt

    net_positive = (eth_delta > 0) or any(delta > 0 for delta in token_deltas.values())
    qualifies = (len(contracts) >= min_contracts) and net_positive
    return ValueExtractionResult(
        distinct_contracts=contracts,
        coalition=tuple(sorted(coalition_set)),
        eth_delta_wei=eth_delta,
        token_deltas=token_deltas,
        is_multi_contract_value_extracting=qualifies,
    )


# =========================================================================
# 4. Mechanical Multi-Contract Call-Tree -> λ_EVM Skeleton Abstraction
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
    max_steps: int = 8,
) -> tuple[str, dict[str, Any]]:
    """Mechanically lifts a real multi-contract call tree into a symbolic-hole λ_EVM skeleton.

    Detects callback / re-entrant subcalls (e.g. victim/pool invokes attacker callback which
    re-enters victim or another protocol contract) and lifts them cleanly into `splice(...)`.
    """
    addr_to_cid: dict[str, int] = {}
    entry_arity: dict[tuple[int, str], int] = {}
    entry_payable: dict[tuple[int, str], bool] = {}
    call_sites: dict[tuple[int, str], list[int]] = {}

    for c in exported_graph.get("contracts", []):
        cid = int(c["id"])
        addr = _norm_addr(c.get("address"))
        if addr:
            addr_to_cid[addr] = cid
        for ent in c.get("entries", []):
            sel = str(ent["selector"]).lower()
            entry_arity[(cid, sel)] = len(ent.get("params") or [])
            entry_payable[(cid, sel)] = bool(ent.get("payable", False))

    for node in exported_graph.get("nodes", []):
        if node.get("kind") == "CallSite":
            cid = int(node["contract"])
            sel = str(node.get("selector") or "").lower()
            cs = node.get("call_site")
            cs_id = int(cs) if cs is not None else int(node.get("pc") or 0)
            call_sites.setdefault((cid, sel), []).append(cs_id)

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

    def infer_args(frame: CallFrame, cid: int, sel: str) -> list[dict[str, Any]]:
        arity = entry_arity.get((cid, sel))
        if arity is None:
            raw = frame.calldata_hex[2:] if frame.calldata_hex.startswith("0x") else frame.calldata_hex
            arg_bytes = max(0, (len(raw) // 2) - 4)
            arity = min(8, arg_bytes // 32)
        args: list[dict[str, Any]] = []
        raw = frame.calldata_hex[2:] if frame.calldata_hex.startswith("0x") else frame.calldata_hex
        for i in range(arity):
            word_hex = raw[8 + i * 64 : 8 + (i + 1) * 64].lower()
            if len(word_hex) == 64 and word_hex[:24] == "0" * 24:
                maybe_addr = "0x" + word_hex[24:]
                if maybe_addr in addr_to_cid:
                    args.append({"kind": "contract", "id": addr_to_cid[maybe_addr]})
                    continue
                if maybe_addr in attackers:
                    args.append({"kind": "role", "role": "callback"})
                    continue
            args.append(next_hole())
        return args

    def collect_callback_reentries(frame: CallFrame) -> list[CallFrame]:
        """Finds nested graph-contract calls invoked from a callback / attacker frame inside `frame`."""
        reentries: list[CallFrame] = []

        def scan(f: CallFrame, via_external_cb: bool) -> None:
            if f.reverted:
                return
            in_graph = f.callee in addr_to_cid and f.selector is not None
            is_cb_hop = (f.callee in attackers) or (f.callee not in addr_to_cid and f.callee not in _PRECOMPILES)
            if via_external_cb and in_graph:
                reentries.append(f)
                return
            for ch in f.children:
                scan(ch, via_external_cb or is_cb_hop)

        for ch in frame.children:
            scan(ch, False)
        return reentries

    def lift_graph_frame(frame: CallFrame, depth: int = 0) -> dict[str, Any] | None:
        if frame.reverted or frame.callee not in addr_to_cid or not frame.selector:
            return None
        cid = addr_to_cid[frame.callee]
        sel = frame.selector.lower()
        args = infer_args(frame, cid, sel)
        val_expr = next_val_hole() if (frame.value_wei > 0 or entry_payable.get((cid, sel), False) and frame.value_wei > 0) else None

        # Detect nested re-entrant callback calls and lift to `splice(...)`!
        reentries = collect_callback_reentries(frame) if depth < 2 else []
        if reentries:
            body_steps: list[dict[str, Any]] = []
            for rf in reentries[:3]:
                lifted = lift_graph_frame(rf, depth=depth + 1)
                if lifted is not None:
                    body_steps.append(lifted)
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
                return step

        step = {
            "kind": "call",
            "contract": cid,
            "selector": sel,
            "args": args,
        }
        if val_expr is not None:
            step["value"] = val_expr
        return step

    steps: list[dict[str, Any]] = []

    def gather_top_level(frame: CallFrame) -> None:
        if len(steps) >= max_steps or frame.reverted:
            return
        if frame.callee in addr_to_cid and frame.selector is not None:
            lifted = lift_graph_frame(frame, depth=0)
            if lifted is not None:
                steps.append(lifted)
            return
        # Attacker orchestrator / router contract frame: lift each child call into graph contracts in order.
        for ch in frame.children:
            if len(steps) >= max_steps:
                break
            gather_top_level(ch)

    gather_top_level(root)
    goal_dict = goal or {"kind": "econ", "min_profit_wei": "1000000000000000"}
    skeleton_dict: dict[str, Any] = {"goal": goal_dict, "steps": steps}
    return render_skeleton_dict(skeleton_dict), skeleton_dict


def generate_ablated_skeletons(skeleton_dict: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Produces ablated skeletons (drop 1 step or flatten 1 splice) to mine real `MinimalUnsatCore`s."""
    steps = skeleton_dict.get("steps") or []
    goal = skeleton_dict.get("goal")
    ablated: list[tuple[str, dict[str, Any]]] = []

    # 1. If any step is a `splice`, flatten it to a plain `call` (drops callback re-entry).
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
            sk = {"goal": goal, "steps": new_steps}
            ablated.append((f"flatten_splice_{idx}", sk))
            break

    # 2. If multi-step (>=2), drop the first setup step (tests causal producer/consumer repair).
    if len(steps) >= 2:
        sk = {"goal": goal, "steps": list(steps[1:])}
        ablated.append(("drop_step_0", sk))

    # 3. Fallback for 1-step plain call: replace first hole argument with literal 0.
    if not ablated and len(steps) == 1 and steps[0].get("kind") == "call" and steps[0].get("args"):
        st0 = json.loads(json.dumps(steps[0]))
        st0["args"][0] = {"kind": "uint", "value": "0"}
        ablated.append(("zero_arg_0", {"goal": goal, "steps": [st0]}))

    return ablated


# =========================================================================
# 5. Subprocess Bridges (`loom-fuzz export-graph` & `loom-fuzz eval-cegis`)
# =========================================================================


def _subprocess_env(rpc_url: str, api_key: str | None) -> dict[str, str]:
    env = dict(os.environ)
    if any(h in rpc_url for h in ("127.0.0.1", "localhost", "[::1]")):
        env["NO_PROXY"] = "127.0.0.1,localhost"
    if api_key:
        env["BLOCKMACHINE_API_KEY"] = api_key
    return env


def run_export_graph(
    loom_fuzz_bin: Path,
    contract_addr: str,
    fork_block: int,
    rpc_url: str,
    *,
    api_key: str | None = None,
    fork_cache_dir: Path | None = None,
    timeout_secs: int = 120,
) -> dict[str, Any]:
    """Invokes `loom-fuzz export-graph --contract-addr <addr> --fork --fork-block <B-1> --auto-topology`."""
    cmd = [
        str(loom_fuzz_bin),
        "export-graph",
        "--contract-addr",
        contract_addr,
        "--fork",
        "--fork-url",
        rpc_url,
        "--fork-block",
        str(fork_block),
        "--auto-topology",
    ]
    if api_key:
        cmd += ["--fork-api-key", api_key]
    if fork_cache_dir is not None:
        cmd += ["--fork-cache-dir", str(fork_cache_dir)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        env=_subprocess_env(rpc_url, api_key),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"export-graph failed (rc={proc.returncode}): {proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout.strip())


def run_eval_cegis(
    loom_fuzz_bin: Path,
    contract_addr: str,
    fork_block: int,
    rpc_url: str,
    requests: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    fork_cache_dir: Path | None = None,
    smt_timeout_ms: int = 5000,
    timeout_secs: int = 120,
) -> list[dict[str, Any]]:
    """Invokes `loom-fuzz eval-cegis --fork --fork-block <B-1> --auto-topology` over JSONL stdin/stdout."""
    if not requests:
        return []
    cmd = [
        str(loom_fuzz_bin),
        "eval-cegis",
        "--contract-addr",
        contract_addr,
        "--fork",
        "--fork-url",
        rpc_url,
        "--fork-block",
        str(fork_block),
        "--auto-topology",
        "--smt-timeout-ms",
        str(smt_timeout_ms),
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
        env=_subprocess_env(rpc_url, api_key),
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
# 6. Resumable Harvester Loop & Offline Transfer Tarball Packer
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


def _pick_entry_contract(tx: TxTrace, contracts: Sequence[str], coalition: Sequence[str]) -> str | None:
    coal_set = set(coalition)
    # Prefer the first non-coalition protocol contract invoked inside the tx.
    for addr in contracts:
        if addr not in coal_set:
            return addr
    return contracts[0] if contracts else None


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
    min_profit_wei: str = "1000000000000000",
    smt_timeout_ms: int = 5000,
    fork_cache_dir: Path | None = None,
    resume: bool = False,
) -> ArchiveHarvestStats:
    """Resumable multi-contract archive-node harvester writing verified SFT + GRPO JSONLs."""
    if start_block < 2 or end_block < start_block:
        raise ValueError(f"invalid block range [{start_block}, {end_block}] (start_block must be >= 2)")

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_train.jsonl"
    grpo_path = out_dir / "grpo_tasks.jsonl"
    ckpt_path = out_dir / "checkpoint.json"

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

    def save_ckpt() -> None:
        payload = asdict(stats)
        payload["seen_tx_hashes"] = sorted(seen_txs)
        ckpt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    mode = "a" if (resume and sft_path.is_file()) else "w"
    with sft_path.open(mode, encoding="utf-8") as sft_fh, grpo_path.open(mode, encoding="utf-8") as grpo_fh:
        for blk in range(cur_start, end_block + 1):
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

            for tx in tx_traces:
                if stats.verified_samples >= max_samples:
                    break
                if tx.tx_hash in seen_txs:
                    continue
                # Quick cheap pre-filter before fetching receipt: must touch >= min_contracts contracts.
                prelim_contracts = collect_distinct_contracts(tx.root)
                if len(prelim_contracts) < min_contracts or tx.root.reverted:
                    continue

                receipt = rpc.call("eth_getTransactionReceipt", [tx.tx_hash])
                val_res = analyze_tx_value_extraction(tx, receipt=receipt, min_contracts=min_contracts)
                if not val_res.is_multi_contract_value_extracting:
                    continue

                stats.candidate_txs += 1
                seen_txs.add(tx.tx_hash)

                # Strict Pre-Export Quarantine: check EVERY address touched in the tx call tree.
                touched = collect_all_touched_addresses(tx)
                if any(q.check_candidate({"address": a}) is not None for a in touched):
                    stats.quarantined_pre += 1
                    continue

                entry_addr = _pick_entry_contract(tx, val_res.distinct_contracts, val_res.coalition)
                if not entry_addr:
                    continue

                # Strict temporal snap: ALWAYS fork at block B - 1 (exact pre-tx state!).
                fork_block = blk - 1
                try:
                    graph_dict = run_export_graph(
                        loom_fuzz_bin=loom_fuzz_bin,
                        contract_addr=entry_addr,
                        fork_block=fork_block,
                        rpc_url=rpc.rpc_url,
                        api_key=rpc.api_key,
                        fork_cache_dir=fork_cache_dir,
                    )
                except Exception:
                    stats.export_failed += 1
                    continue

                # Strict Post-Export Quarantine: reject entire multi-contract bundle if ANY 1-hop peer collides.
                if check_exported_graph_dict_quarantine(q, graph_dict) is not None:
                    stats.quarantined_post += 1
                    continue

                goal_dict = {"kind": "econ", "min_profit_wei": min_profit_wei}
                sk_src, sk_dict = abstract_call_tree_to_lambda_evm(
                    tx.root,
                    graph_dict,
                    attacker_addrs=set(val_res.coalition),
                    goal=goal_dict,
                )
                if not sk_dict["steps"]:
                    stats.eval_rejected += 1
                    continue

                # Verify primary skeleton via `loom-fuzz eval-cegis --fork --fork-block <B-1>`!
                eval_res_list = run_eval_cegis(
                    loom_fuzz_bin=loom_fuzz_bin,
                    contract_addr=entry_addr,
                    fork_block=fork_block,
                    rpc_url=rpc.rpc_url,
                    requests=[{"id": "gt", "skeleton": sk_dict, "goal": goal_dict}],
                    api_key=rpc.api_key,
                    fork_cache_dir=fork_cache_dir,
                    smt_timeout_ms=smt_timeout_ms,
                )
                if not eval_res_list or eval_res_list[0].get("verdict") != "sat_confirmed":
                    stats.eval_rejected += 1
                    continue

                confirmed = eval_res_list[0]
                sample_id = f"archive_b{blk}_{tx.tx_hash[2:14]}"

                # 1. Write direct verified SFT record.
                sft_rec = {
                    "id": f"{sample_id}_direct",
                    "source": "archive_verified",
                    "kind": "direct",
                    "tx_hash": tx.tx_hash,
                    "source_block": blk,
                    "fork_block": fork_block,
                    "address": entry_addr,
                    "num_contracts": len(graph_dict.get("contracts", [])),
                    "econ_delta_wei": confirmed.get("econ_delta_wei"),
                    "graph": graph_dict,
                    "goal": goal_dict,
                    "unsat_history": [],
                    "target_source": sk_src,
                    "target_skeleton": sk_dict,
                }
                sft_fh.write(json.dumps(sft_rec) + "\n")
                sft_fh.flush()

                # 2. Write GRPO RLVR task record.
                grpo_rec = {
                    "id": sample_id,
                    "source": "archive_verified",
                    "tx_hash": tx.tx_hash,
                    "address": entry_addr,
                    "fork_block": fork_block,
                    "num_contracts": len(graph_dict.get("contracts", [])),
                    "graph": graph_dict,
                    "goal": goal_dict,
                }
                grpo_fh.write(json.dumps(grpo_rec) + "\n")
                grpo_fh.flush()
                stats.verified_samples += 1

                # 3. Generate paired CEGIS repair trajectories by ablating 1 step/splice & mining real MinimalUnsatCore!
                ablated = generate_ablated_skeletons(sk_dict)
                if ablated:
                    ab_reqs = [{"id": name, "skeleton": ab_sk, "goal": goal_dict} for name, ab_sk in ablated]
                    ab_results = run_eval_cegis(
                        loom_fuzz_bin=loom_fuzz_bin,
                        contract_addr=entry_addr,
                        fork_block=fork_block,
                        rpc_url=rpc.rpc_url,
                        requests=ab_reqs,
                        api_key=rpc.api_key,
                        fork_cache_dir=fork_cache_dir,
                        smt_timeout_ms=smt_timeout_ms,
                    )
                    for ab_res in ab_results:
                        core = ab_res.get("unsat_core")
                        if ab_res.get("verdict") == "unsat" and isinstance(core, dict):
                            repair_rec = {
                                "id": f"{sample_id}_repair_{ab_res.get('id', 'ab')}",
                                "source": "archive_cegis_repair",
                                "kind": "cegis_repair",
                                "tx_hash": tx.tx_hash,
                                "source_block": blk,
                                "fork_block": fork_block,
                                "address": entry_addr,
                                "num_contracts": len(graph_dict.get("contracts", [])),
                                "graph": graph_dict,
                                "goal": goal_dict,
                                "unsat_history": [core],
                                "target_source": sk_src,
                                "target_skeleton": sk_dict,
                            }
                            sft_fh.write(json.dumps(repair_rec) + "\n")
                            sft_fh.flush()
                            stats.repair_samples += 1

            stats.scanned_blocks += 1
            stats.last_processed_block = blk
            save_ckpt()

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
    """Packs harvested JSONLs, checkpoint, SHA-256 manifest, and optional `loom-fuzz` binary into a `.tar.gz`."""
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack: list[tuple[Path, str]] = []
    for name in ("sft_train.jsonl", "grpo_tasks.jsonl", "checkpoint.json"):
        p = out_dir / name
        if p.is_file():
            files_to_pack.append((p, name))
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
# 7. CLI Entrypoint
# =========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Standalone Archive Node Multi-Contract Harvester for Loom-Synth v0.3"
    )
    p.add_argument("--rpc-url", type=str, required=True, help="Archive node JSON-RPC URL")
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key")
    p.add_argument("--probe", action="store_true", help="Probe RPC capabilities in <5s and exit")
    p.add_argument("--probe-block", type=int, default=None, help="Optional block number for --probe")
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
    p.add_argument("--min-profit-wei", type=str, default="1000000000000000")
    p.add_argument("--smt-timeout-ms", type=int, default=5000)
    p.add_argument("--fork-cache-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint.json inside --out-dir")
    p.add_argument("--pack-tarball", type=Path, default=None, help="Pack offline transfer .tar.gz bundle")
    p.add_argument("--include-bin", type=Path, default=None, help="Optional loom-fuzz binary to include in tarball")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rpc = RpcClient(args.rpc_url, api_key=args.api_key)

    if args.probe:
        report = probe_archive_node(rpc, probe_block=args.probe_block)
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.recommended_tracer != "none" else 2

    if args.start_block is None or args.end_block is None:
        if args.pack_tarball is not None and args.out_dir.is_dir():
            packed = pack_transfer_tarball(args.out_dir, args.pack_tarball, include_bin=args.include_bin)
            print(f"[PACKED] {packed}")
            return 0
        raise SystemExit("--start-block and --end-block are required unless --probe (or --pack-tarball on existing --out-dir) is used")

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
        min_profit_wei=args.min_profit_wei,
        smt_timeout_ms=args.smt_timeout_ms,
        fork_cache_dir=args.fork_cache_dir,
        resume=args.resume,
    )
    print(json.dumps(asdict(stats), indent=2))

    if args.pack_tarball is not None:
        packed = pack_transfer_tarball(args.out_dir, args.pack_tarball, include_bin=args.include_bin)
        print(f"[PACKED] {packed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
