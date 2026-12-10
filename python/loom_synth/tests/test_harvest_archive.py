"""Unit & integration tests for Two-Pillar v0.4 Archive Harvester (`harvest_archive.py`)."""

from __future__ import annotations

import hashlib
import http.server
import inspect
import json
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Callable

_PY_ROOT = str(Path(__file__).resolve().parents[2])
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from loom_synth.harvest_archive import (
    CHECKPOINT_SCHEMA,
    DEFAULT_ATTACKER_ADDR,
    DEFAULT_CALLBACK_ADDR,
    ECRECOVER_PRECOMPILE,
    LEP_VERSION,
    MAX_APPROVE_UINT,
    SCHEMA_VERSION,
    SEL_APPROVE,
    SEL_BALANCE_OF,
    SEL_TRANSFER,
    SEL_TRANSFER_FROM,
    SEL_WETH_DEPOSIT,
    SEL_WETH_WITHDRAW,
    TRANSFER_TOPIC0,
    USDC_MAINNET,
    WETH_MAINNET,
    CallFrame,
    RpcClient,
    StructuralComplexity,
    TxTrace,
    abstract_call_tree_to_lambda_evm,
    analyze_tx_value_extraction,
    build_concrete_steps_from_trace,
    collect_step_selectors,
    compute_call_graph_complexity,
    compute_topology_key,
    decompose_independent_cycles,
    detect_attacker_coalition,
    ensure_lep_shards_compiled,
    extract_call_tree_topology,
    harvest_archive_range,
    keccak256_hex,
    migrate_phase0_corpus,
    pack_transfer_tarball,
    parse_geth_call_tracer_block,
    parse_parity_trace_block,
    probe_archive_node,
    rank_and_filter_p1_candidates,
    trace_uses_ecrecover,
)
from loom_synth.sample_mainnet_rl import QuarantineIndex


class _MockEntry:
    def __init__(self, selector: str, name: str, params: list[dict[str, Any]]) -> None:
        self.selector = selector
        self.name = name
        self.params = params

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector": self.selector,
            "name": self.name,
            "params": self.params,
            "payable": False,
            "compact_lep_ir": f"fn {self.name}()",
        }


class _MockContract:
    def __init__(self, cid: int, address: str, codehash: str, entries: list[_MockEntry]) -> None:
        self.id = cid
        self.address = address
        self.codehash = codehash
        self.entries = entries

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "address": self.address,
            "codehash": self.codehash,
            "role": "victim" if self.id == 0 else "peer",
            "entries": [e.to_dict() for e in self.entries],
        }


class _MockGraph:
    def __init__(self, contracts: list[_MockContract]) -> None:
        self.contracts = contracts

    def model_dump(self, **_: Any) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        nid = 0
        for c in self.contracts:
            slot_nid = nid
            nodes.append({"id": slot_nid, "kind": "SlotRoot", "contract": c.id})
            nid += 1
            for e_idx, e in enumerate(c.entries):
                entry_nid = nid
                nodes.append(
                    {
                        "id": entry_nid,
                        "kind": "Entry",
                        "contract": c.id,
                        "selector": e.selector,
                    }
                )
                edges.append({"src": entry_nid, "dst": slot_nid, "kind": "RawWrite"})
                nid += 1
                if e_idx == 2:
                    nodes.append(
                        {
                            "id": nid,
                            "kind": "CallSite",
                            "contract": c.id,
                            "selector": e.selector,
                            "call_site": 0,
                        }
                    )
                    nid += 1
        return {
            "schema": "loom-graph@1",
            "contracts": [c.to_dict() for c in self.contracts],
            "nodes": nodes,
            "edges": edges,
        }


class _MockSample:
    def __init__(self, graph: _MockGraph) -> None:
        self.graph = graph


def generate_random_multicontract_system(
    *,
    seed: int = 0,
    min_contracts: int = 2,
    max_contracts: int = 3,
    mechanism_hint: str | None = None,
) -> _MockSample:
    """Lightweight deterministic mock multi-contract graph fixture (zero LLM/synth_data dependency)."""
    del mechanism_hint
    n = max(min_contracts, min(max_contracts, 3))
    contracts: list[_MockContract] = []
    for idx in range(n):
        addr = f"0x{(seed * 17 + idx + 1) & 0xffffffff:08x}" + f"{idx + 1:032x}"
        ch = "0x" + hashlib.sha256(f"{seed}:{idx}".encode("utf-8")).hexdigest()
        entries = [
            _MockEntry(
                f"0x{(0x10000000 + idx * 0x100 + 1):08x}",
                f"fn_{idx}_0",
                [{"name": "a0", "ty": "address"}, {"name": "a1", "ty": "uint256"}],
            ),
            _MockEntry(
                f"0x{(0x10000000 + idx * 0x100 + 2):08x}",
                f"fn_{idx}_1",
                [{"name": "a0", "ty": "uint256"}, {"name": "a1", "ty": "address"}, {"name": "a2", "ty": "uint256"}],
            ),
            _MockEntry(
                f"0x{(0x10000000 + idx * 0x100 + 3):08x}",
                f"fn_{idx}_2",
                [{"name": "a0", "ty": "uint256"}],
            ),
        ]
        contracts.append(_MockContract(idx, addr, ch, entries))
    return _MockSample(_MockGraph(contracts))


class _MockRpcServer:
    """Thread-backed loopback HTTP JSON-RPC server for deterministic offline tests."""

    def __init__(self, handler_fn: Callable[[str, list[Any], dict[str, str]], Any]) -> None:
        self.handler_fn = handler_fn
        self.received_auth_headers: list[str] = []
        self.calls: list[tuple[str, list[Any]]] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                auth = self.headers.get("Authorization", "")
                outer.received_auth_headers.append(auth)
                outer.calls.append((body["method"], body.get("params", [])))
                try:
                    res = outer.handler_fn(body["method"], body.get("params", []), dict(self.headers))
                    resp = {"jsonrpc": "2.0", "id": body.get("id", 1), "result": res}
                except ValueError as err:
                    resp = {"jsonrpc": "2.0", "id": body.get("id", 1), "error": {"code": -32601, "message": str(err)}}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockRpcServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _pad_topic_addr(addr: str) -> str:
    return "0x" + "0" * 24 + addr.lower().replace("0x", "")


def _pad_word_addr(addr: str) -> str:
    return "0" * 24 + addr.lower().replace("0x", "")


def _pad_word_u256(val: int) -> str:
    return f"{val:064x}"


def _write_mock_loom_fuzz_bin(
    mock_bin: Path,
    invocations_log: Path,
    clean_graph: dict[str, Any],
    poison_addr: str | None = None,
    poison_graph: dict[str, Any] | None = None,
    concrete_reject_substrings: Sequence[str] = (),
) -> Path:
    """Writes an executable mock `loom-fuzz` binary supporting `concrete-check`, `export-graph`, and `eval-cegis`."""
    reject_list = list(concrete_reject_substrings)
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, pathlib, sys
sys.path.insert(0, {_PY_ROOT!r})
from loom_synth.harvest_archive import keccak256

sub = sys.argv[1]
assert "--manifest" in sys.argv, f"missing --manifest: {{sys.argv}}"
assert "--auto-topology" not in sys.argv, f"unexpected --auto-topology: {{sys.argv}}"

mf_path = pathlib.Path(sys.argv[sys.argv.index("--manifest") + 1])
mf = json.loads(mf_path.read_text(encoding="utf-8"))
fblk = int(sys.argv[sys.argv.index("--fork-block") + 1]) if "--fork-block" in sys.argv else 0

if "--fork-cache-dir" in sys.argv and fblk > 0:
    fcache = pathlib.Path(sys.argv[sys.argv.index("--fork-cache-dir") + 1])
    fcache.mkdir(parents=True, exist_ok=True)
    fc_file = fcache / f"block_{{fblk}}.json"
    if not fc_file.is_file():
        fc_file.write_text(json.dumps({{"pinned_block": fblk, "accounts": [], "storage": []}}), encoding="utf-8")

if sub == "concrete-check":
    assert "--lep-cache-dir" not in sys.argv, f"concrete-check must never touch .lep cache: {{sys.argv}}"
    reqs = [json.loads(line) for line in sys.stdin if line.strip()]
    reject_subs = {reject_list!r}
    with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"sub": sub, "fblk": fblk, "ids": [r["id"] for r in reqs], "steps": [r["steps"] for r in reqs]}}) + "\\n")
    for req in reqs:
        rid = str(req["id"])
        is_rej = any(s in rid for s in reject_subs)
        out = {{
            "id": rid,
            "profitable": not is_rej,
            "econ_delta_wei": "0" if is_rej else "2000000000000000000",
            "revm_ms": 12.5,
            "reverted": is_rej,
        }}
        print(json.dumps(out))
    sys.exit(0)

assert "--lep-cache-dir" in sys.argv, f"missing --lep-cache-dir: {{sys.argv}}"
lcache = pathlib.Path(sys.argv[sys.argv.index("--lep-cache-dir") + 1])
lcache.mkdir(parents=True, exist_ok=True)

for c in mf["contracts"]:
    shard_ref = c["shard"]
    hp = pathlib.Path(shard_ref)
    if not hp.is_absolute():
        hp = (mf_path.parent / shard_ref).resolve()
    raw = bytes.fromhex(hp.read_text(encoding="utf-8").strip().removeprefix("0x"))
    ch = keccak256(raw).hex()
    (lcache / f"{{ch}}.lep").write_bytes(b"LEPV0210" + raw[:16])

addrs = [c["address"].lower() for c in mf["contracts"]]
if sub == "export-graph":
    with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"sub": sub, "fblk": fblk, "num_contracts": len(addrs), "links": mf.get("links", [])}}) + "\\n")
    out_obj = {poison_graph!r} if ({poison_addr!r} and {poison_addr!r} in addrs) else {clean_graph!r}
    if "--out" in sys.argv:
        out_p = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
        out_p.write_text(json.dumps(out_obj), encoding="utf-8")
    else:
        print(json.dumps(out_obj))
elif sub == "eval-cegis":
    reqs = [json.loads(line) for line in sys.stdin if line.strip()]
    with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"sub": sub, "fblk": fblk, "batch_len": len(reqs), "ids": [r["id"] for r in reqs]}}) + "\\n")
    for req in reqs:
        out = {{
            "id": req["id"],
            "verdict": "sat_confirmed",
            "reward": 1.0,
            "unsat_core": None,
            "econ_delta_wei": "2000000000000000000",
            "poc": None,
            "smt_ms": 9.4,
            "revm_ms": 0.6,
        }}
        print(json.dumps(out))
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)
    return mock_bin


# =========================================================================
# 1. `--probe` Capability Detection (Transfer Filter, >=15s Timeout, Standalone)
# =========================================================================


def test_probe_uses_transfer_topic_filter_15s_timeout_and_runs_standalone_cli() -> None:
    sig = inspect.signature(probe_archive_node)
    assert sig.parameters["timeout_secs"].default >= 15.0

    def geth_rpc(method: str, _params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "eth_chainId":
            return "0x1"
        if method == "eth_blockNumber":
            return hex(20_000_000)
        if method == "eth_getStorageAt":
            return "0x" + "0" * 64
        if method == "eth_getLogs":
            return []
        if method == "debug_traceBlockByNumber":
            return []
        if method == "trace_block":
            raise ValueError("method trace_block not supported")
        raise ValueError(f"unexpected {method}")

    with _MockRpcServer(geth_rpc) as srv:
        report = probe_archive_node(RpcClient(srv.url, api_key="secret-token"))
        assert report.chain_id == 1
        assert report.latest_block == 20_000_000
        assert report.debug_trace_block_supported is True
        assert report.trace_block_supported is False
        assert report.recommended_tracer == "geth"
        assert all(h == "Bearer secret-token" for h in srv.received_auth_headers)

        get_logs_calls = [p for m, p in srv.calls if m == "eth_getLogs"]
        assert len(get_logs_calls) == 1
        assert get_logs_calls[0][0]["topics"] == [TRANSFER_TOPIC0]

        script = Path(__file__).resolve().parent.parent / "harvest_archive.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--rpc-url", srv.url, "--api-key", "secret-token", "--probe"],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_json = json.loads(proc.stdout)
        assert cli_json["recommended_tracer"] == "geth"
        assert cli_json["chain_id"] == 1

    def parity_rpc(method: str, _params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "eth_chainId":
            return "0x1"
        if method == "eth_blockNumber":
            return hex(19_500_000)
        if method in ("eth_getStorageAt", "eth_getLogs"):
            return "0x" + "0" * 64 if method == "eth_getStorageAt" else []
        if method == "debug_traceBlockByNumber":
            raise ValueError("debug namespace disabled")
        if method == "trace_block":
            return []
        raise ValueError(f"unexpected {method}")

    with _MockRpcServer(parity_rpc) as srv:
        report = probe_archive_node(RpcClient(srv.url))
        assert report.debug_trace_block_supported is False
        assert report.trace_block_supported is True
        assert report.recommended_tracer == "parity"


# =========================================================================
# 2. Pure-Python Keccak-256 & Deterministic `topology_key` Algebra
# =========================================================================


def test_keccak256_and_deterministic_topology_key_invariants() -> None:
    # Canonical Ethereum empty runtime bytecode hash (`EXTCODEHASH` of empty account).
    assert keccak256_hex(b"") == "0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert keccak256_hex(b"hello") == "0x1c8aff950685c2ed4bc3174f3472287b56d9517b9c948127319a09a7a36deac8"

    ch_a = "0x" + "aa" * 32
    ch_b = "bb" * 32  # unprefixed -> normalized identically
    # Set-invariance on target codehashes (duplicates collapsed, order ignored)
    # and multiset-invariance on 4-byte selectors (order ignored, multiplicity preserved!).
    k1 = compute_topology_key([ch_b, ch_a, ch_a], ["0x022c0d9f", "0x128acb08", "0x022c0d9f"])
    k2 = compute_topology_key([ch_a, "0x" + ch_b], ["0x022c0d9f", "0x022c0d9f", "0x128ACB08"])
    k_diff_multiset = compute_topology_key([ch_a, ch_b], ["0x022c0d9f", "0x128acb08"])
    k_p2_cluster = compute_topology_key([ch_a, ch_b], ())

    assert k1 == k2
    assert k1.startswith("0x") and len(k1) == 66
    assert k1 != k_diff_multiset
    assert k1 != k_p2_cluster


# =========================================================================
# 3. Strict Zero-Altcoin-Spend Conservation Filter (Rejects PEPE->WETH & ETH->USDC)
# =========================================================================


def test_value_extraction_rejects_pepe_to_weth_and_eth_to_usdc_swaps() -> None:
    user = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    router = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    pool = "0xcccccccccccccccccccccccccccccccccccccccc"
    pepe = "0x6982508145454ce325ddbe47a25d4ec3d2311933"

    pepe_swap_tx = TxTrace(
        tx_hash="0x" + "01" * 32,
        block_number=18_500_000,
        tx_sender=user,
        root=CallFrame(
            call_type="CALL",
            caller=user,
            callee=router,
            selector="0x3593564c",
            calldata_hex="0x3593564c",
            value_wei=0,
            reverted=False,
            children=[
                CallFrame("CALL", router, pool, "0x022c0d9f", "0x022c0d9f", 0, False),
                CallFrame("CALL", router, WETH_MAINNET, "0x2e1a7d4d", "0x2e1a7d4d", 0, False),
            ],
        ),
    )
    pepe_receipt = {
        "gasUsed": hex(150_000),
        "effectiveGasPrice": hex(20 * 10**9),
        "logs": [
            {
                "address": pepe,
                "topics": [TRANSFER_TOPIC0, _pad_topic_addr(user), _pad_topic_addr(pool)],
                "data": hex(1_000_000 * 10**18),
            },
            {
                "address": WETH_MAINNET,
                "topics": [TRANSFER_TOPIC0, _pad_topic_addr(pool), _pad_topic_addr(user)],
                "data": hex(10**18),
            },
        ],
    }
    res_pepe = analyze_tx_value_extraction(pepe_swap_tx, receipt=pepe_receipt)
    assert res_pepe.all_token_deltas[pepe] < 0
    assert res_pepe.token_deltas["WETH"] == 10**18
    assert res_pepe.is_multi_contract_value_extracting is False

    eth_usdc_tx = TxTrace(
        tx_hash="0x" + "02" * 32,
        block_number=18_500_000,
        tx_sender=user,
        root=CallFrame(
            call_type="CALL",
            caller=user,
            callee=router,
            selector="0x7ff36ab5",
            calldata_hex="0x7ff36ab5",
            value_wei=10**18,
            reverted=False,
            children=[
                CallFrame("CALL", router, pool, "0x022c0d9f", "0x022c0d9f", 10**18, False),
            ],
        ),
    )
    usdc_receipt = {
        "gasUsed": hex(120_000),
        "effectiveGasPrice": hex(20 * 10**9),
        "logs": [
            {
                "address": USDC_MAINNET,
                "topics": [TRANSFER_TOPIC0, _pad_topic_addr(pool), _pad_topic_addr(user)],
                "data": hex(3000 * 10**6),
            }
        ],
    }
    res_usdc = analyze_tx_value_extraction(eth_usdc_tx, receipt=usdc_receipt)
    assert res_usdc.is_multi_contract_value_extracting is False

    arb_bot = "0xdddddddddddddddddddddddddddddddddddddddd"
    pool2 = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    arb_tx = TxTrace(
        tx_hash="0x" + "03" * 32,
        block_number=18_500_000,
        tx_sender=user,
        root=CallFrame(
            call_type="CALL",
            caller=user,
            callee=arb_bot,
            selector="0xdeadbeef",
            calldata_hex="0xdeadbeef",
            value_wei=0,
            reverted=False,
            children=[
                CallFrame("CALL", arb_bot, pool, "0x022c0d9f", "0x022c0d9f", 0, False),
                CallFrame("CALL", arb_bot, pool2, "0x022c0d9f", "0x022c0d9f", 0, False),
                CallFrame("DELEGATECALL", pool2, router, "0x12345678", "0x12345678", 0, False),
            ],
        ),
    )
    arb_receipt = {
        "gasUsed": hex(200_000),
        "effectiveGasPrice": hex(20 * 10**9),
        "logs": [
            {"address": pepe, "topics": [TRANSFER_TOPIC0, _pad_topic_addr(pool), _pad_topic_addr(arb_bot)], "data": hex(500_000)},
            {"address": pepe, "topics": [TRANSFER_TOPIC0, _pad_topic_addr(arb_bot), _pad_topic_addr(pool2)], "data": hex(500_000)},
            {"address": WETH_MAINNET, "topics": [TRANSFER_TOPIC0, _pad_topic_addr(pool2), _pad_topic_addr(arb_bot)], "data": hex(5 * 10**17)},
        ],
    }
    res_arb = analyze_tx_value_extraction(arb_tx, receipt=arb_receipt)
    assert res_arb.is_multi_contract_value_extracting is True
    assert res_arb.all_token_deltas[pepe] == 0
    assert res_arb.token_deltas["WETH"] == 5 * 10**17

    contracts_roles, links = extract_call_tree_topology(arb_tx, res_arb.coalition)
    role_map = dict(contracts_roles)
    assert role_map[pool2] == "proxy"
    assert role_map[router] == "impl"
    assert (pool2, router) in links


# =========================================================================
# 4. Geth callTracer & Parity trace_block -> Structured `Step`/`Splice` Witness
# =========================================================================


def test_geth_and_parity_multicontract_callback_tree_lifts_to_valid_splice() -> None:
    sample = generate_random_multicontract_system(
        seed=4242, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice"
    )
    graph = sample.graph
    graph_dict = graph.model_dump(by_alias=True, mode="json")

    c0_addr = graph.contracts[0].address.lower()
    c1_addr = graph.contracts[1].address.lower()
    s_c0_arm = graph.contracts[0].entries[0].selector
    s_c0_sink = graph.contracts[0].entries[1].selector
    s_c1_step = graph.contracts[1].entries[0].selector
    s_c1_hook = graph.contracts[1].entries[2].selector

    eoa = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    atk_helper = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    tx_hash = "0x" + "12" * 32

    cd_c1_step = s_c1_step + _pad_word_addr(atk_helper) + _pad_word_u256(500)
    cd_c0_arm = s_c0_arm + _pad_word_addr(atk_helper)
    cd_c1_hook = s_c1_hook + _pad_word_u256(100)
    cd_c0_sink = s_c0_sink + _pad_word_u256(7) + _pad_word_addr(atk_helper) + _pad_word_u256(0x60)

    geth_raw = [
        {
            "txHash": tx_hash,
            "result": {
                "type": "CALL",
                "from": eoa,
                "to": atk_helper,
                "input": "0xdeadbeef",
                "value": "0x0",
                "calls": [
                    {"type": "CALL", "from": atk_helper, "to": c1_addr, "input": cd_c1_step, "value": "0x0"},
                    {"type": "CALL", "from": atk_helper, "to": c0_addr, "input": cd_c0_arm, "value": "0x0"},
                    {
                        "type": "CALL",
                        "from": atk_helper,
                        "to": c1_addr,
                        "input": cd_c1_hook,
                        "value": "0x0",
                        "calls": [
                            {
                                "type": "CALL",
                                "from": c1_addr,
                                "to": atk_helper,
                                "input": "0x",
                                "value": hex(2 * 10**18),
                                "calls": [
                                    {
                                        "type": "CALL",
                                        "from": atk_helper,
                                        "to": c0_addr,
                                        "input": cd_c0_sink,
                                        "value": "0x0",
                                    }
                                ],
                            }
                        ],
                    },
                ],
            },
        }
    ]

    parity_raw = [
        {"transactionHash": tx_hash, "type": "call", "traceAddress": [], "action": {"callType": "call", "from": eoa, "to": atk_helper, "input": "0xdeadbeef", "value": "0x0"}},
        {"transactionHash": tx_hash, "type": "call", "traceAddress": [0], "action": {"callType": "call", "from": atk_helper, "to": c1_addr, "input": cd_c1_step, "value": "0x0"}},
        {"transactionHash": tx_hash, "type": "call", "traceAddress": [1], "action": {"callType": "call", "from": atk_helper, "to": c0_addr, "input": cd_c0_arm, "value": "0x0"}},
        {"transactionHash": tx_hash, "type": "call", "traceAddress": [2], "action": {"callType": "call", "from": atk_helper, "to": c1_addr, "input": cd_c1_hook, "value": "0x0"}},
        {"transactionHash": tx_hash, "type": "call", "traceAddress": [2, 0], "action": {"callType": "call", "from": c1_addr, "to": atk_helper, "input": "0x", "value": hex(2 * 10**18)}},
        {"transactionHash": tx_hash, "type": "call", "traceAddress": [2, 0, 0], "action": {"callType": "call", "from": atk_helper, "to": c0_addr, "input": cd_c0_sink, "value": "0x0"}},
    ]

    receipt = {
        "gasUsed": hex(200_000),
        "effectiveGasPrice": hex(20 * 10**9),
        "logs": [
            {
                "address": WETH_MAINNET,
                "topics": [TRANSFER_TOPIC0, _pad_topic_addr(c1_addr), _pad_topic_addr(atk_helper)],
                "data": hex(5 * 10**18),
            }
        ],
    }

    geth_txs = parse_geth_call_tracer_block(19_000_001, geth_raw)
    parity_txs = parse_parity_trace_block(19_000_001, parity_raw)
    for tx in (geth_txs[0], parity_txs[0]):
        val = analyze_tx_value_extraction(tx, receipt=receipt, min_contracts=2)
        assert val.is_multi_contract_value_extracting is True
        sk_src, sk_dict = abstract_call_tree_to_lambda_evm(tx.root, graph_dict, attacker_addrs={eoa, atk_helper})
        assert "splice(" in sk_src
        # Verify recursive selector collection and concrete calldata/value enrichment on witness_steps!
        steps = sk_dict["steps"]
        assert steps[2]["kind"] == "splice"
        assert steps[2]["target"] == c1_addr
        assert steps[2]["calldata_hex"] == cd_c1_hook
        assert steps[2]["body"][0]["target"] == c0_addr
        assert steps[2]["body"][0]["calldata_hex"] == cd_c0_sink
        assert collect_step_selectors(steps) == [s_c1_step, s_c0_arm, s_c1_hook, s_c0_sink]


# =========================================================================
# 5. Compact `loom-dataset-v0.4` Pillar-1 Schema (<4 KB/row, Zero ExportedGraph),
#    `--max-per-topology` Persistence Across Resume, O(1) `.lep` Cache Skip & Tarball
# =========================================================================


def test_v04_pillar1_compact_schema_topology_cap_resume_and_o1_lep_cache(tmp_path: Path) -> None:
    sample = generate_random_multicontract_system(
        seed=9001, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice"
    )
    clean_graph = sample.graph.model_dump(by_alias=True, mode="json")

    c0_addr = sample.graph.contracts[0].address.lower()
    c1_addr = sample.graph.contracts[1].address.lower()
    c2_addr = sample.graph.contracts[2].address.lower()
    alt_c2_addr = "0x9999999999999999999999999999999999999999"
    s_c0_arm = sample.graph.contracts[0].entries[0].selector
    s_c0_sink = sample.graph.contracts[0].entries[1].selector
    s_c1_step = sample.graph.contracts[1].entries[0].selector
    s_c1_hook = sample.graph.contracts[1].entries[2].selector

    dhl_victim = "0x1111111111111111111111111111111111111111"
    dhl_1hop_peer = "0x2222222222222222222222222222222222222222"
    poison_entry = "0x3333333333333333333333333333333333333333"
    eoa = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    atk = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

    poison_graph = json.loads(json.dumps(clean_graph))
    poison_graph["contracts"][2]["address"] = dhl_1hop_peer

    gt_file = tmp_path / "dhl_gt.json"
    gt_file.write_text(json.dumps([{"address": dhl_victim, "peers": [dhl_1hop_peer]}]), encoding="utf-8")
    quarantine = QuarantineIndex.from_paths([gt_file], load_manifests=True)

    invocations_log = tmp_path / "invocations.jsonl"
    mock_bin = _write_mock_loom_fuzz_bin(
        tmp_path / "mock_loom_fuzz.py",
        invocations_log,
        clean_graph,
        poison_addr=poison_entry,
        poison_graph=poison_graph,
    )

    code_by_addr = {
        c0_addr: "0x6080604052600100",
        c1_addr: "0x6080604052600200",
        c2_addr: "0x6080604052600300",
        alt_c2_addr: "0x6080604052609900",
        poison_entry: "0x608060405260ff00",
    }

    def make_profit_tx(tx_hash: str, target0: str, target1: str, impl_target: str) -> dict[str, Any]:
        return {
            "txHash": tx_hash,
            "result": {
                "type": "CALL",
                "from": eoa,
                "to": atk,
                "input": "0x11223344",
                "value": "0x0",
                "calls": [
                    {
                        "type": "CALL",
                        "from": atk,
                        "to": target1,
                        "input": s_c1_step + _pad_word_addr(atk) + _pad_word_u256(10),
                        "value": "0x0",
                        "calls": [
                            {"type": "DELEGATECALL", "from": target1, "to": impl_target, "input": "0xaabbccdd", "value": "0x0"}
                        ],
                    },
                    {"type": "CALL", "from": atk, "to": target0, "input": s_c0_arm + _pad_word_addr(atk), "value": "0x0"},
                    {
                        "type": "CALL",
                        "from": atk,
                        "to": target1,
                        "input": s_c1_hook + _pad_word_u256(5),
                        "value": "0x0",
                        "calls": [
                            {
                                "type": "CALL",
                                "from": target1,
                                "to": atk,
                                "input": "0x",
                                "value": hex(3 * 10**18),
                                "calls": [
                                    {"type": "CALL", "from": atk, "to": target0, "input": s_c0_sink + _pad_word_u256(1) + _pad_word_addr(atk) + _pad_word_u256(0x60), "value": "0x0"}
                                ],
                            }
                        ],
                    },
                ],
            },
        }

    blocks_data: dict[int, list[dict[str, Any]]] = {
        19_000_001: [
            make_profit_tx("0x" + "aa" * 32, dhl_victim, c1_addr, c2_addr),   # blocked pre-export
            make_profit_tx("0x" + "bb" * 32, c0_addr, poison_entry, c2_addr), # blocked post-export (1-hop peer!)
            make_profit_tx("0x" + "cc" * 32, c0_addr, c1_addr, c2_addr),      # CLEAN topo A #1
        ],
        19_000_002: [
            make_profit_tx("0x" + "dd" * 32, c0_addr, c1_addr, c2_addr),      # CLEAN topo A #2 (hits cap=2!)
        ],
        19_000_003: [
            make_profit_tx("0x" + "ee" * 32, c0_addr, c1_addr, c2_addr),      # SKIPPED by topo A cap=2 across resume!
        ],
        21_000_001: [
            make_profit_tx("0x" + "f1" * 32, c0_addr, c1_addr, c2_addr),      # SKIPPED in disjoint era 21M (topo A at cap=2)!
            make_profit_tx("0x" + "f2" * 32, c0_addr, c1_addr, alt_c2_addr),  # ACCEPTED in era 21M (distinct topo B #1)!
        ],
    }

    def archive_rpc(method: str, params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "debug_traceBlockByNumber":
            return blocks_data.get(int(params[0], 16), [])
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": "0x5208", "effectiveGasPrice": "0x3b9aca00", "logs": []}
        if method == "eth_getCode":
            return code_by_addr.get(params[0].lower(), "0x608060405200")
        raise ValueError(f"unexpected {method}")

    out_dir = tmp_path / "harvest_v04_out"
    with _MockRpcServer(archive_rpc) as srv:
        rpc = RpcClient(srv.url)
        # Run 1: blocks 19_000_001..19_000_002 with max_per_topology=2
        s1 = harvest_archive_range(
            rpc,
            start_block=19_000_001,
            end_block=19_000_002,
            out_dir=out_dir,
            pillar="1",
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            max_per_topology=2,
            workers=1,
            resume=False,
        )
        assert s1.scanned_blocks == 2
        assert s1.quarantined_pre == 1
        assert s1.quarantined_post == 1
        assert s1.verified_samples == 2
        assert s1.topology_skipped == 0

        # Run 2: resume 19_000_001..19_000_003 -> block 19_000_003 has identical topo A -> MUST be skipped!
        s2 = harvest_archive_range(
            rpc,
            start_block=19_000_001,
            end_block=19_000_003,
            out_dir=out_dir,
            pillar="1",
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            max_per_topology=2,
            workers=1,
            resume=True,
        )
        assert s2.scanned_blocks == 3
        assert s2.verified_samples == 2
        assert s2.topology_skipped == 1

        # Run 3: disjoint era 21_000_001..21_000_001 with resume=True -> skips topo A clone, accepts topo B!
        s3 = harvest_archive_range(
            rpc,
            start_block=21_000_001,
            end_block=21_000_001,
            out_dir=out_dir,
            pillar="1",
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            max_per_topology=2,
            workers=1,
            resume=True,
        )
        assert s3.scanned_blocks == 4
        assert s3.verified_samples == 3
        assert s3.topology_skipped == 2

    # ZERO legacy v0.3 `sft_train.jsonl` or `grpo_tasks.jsonl` bloat!
    assert not (out_dir / "sft_train.jsonl").exists()
    assert not (out_dir / "grpo_tasks.jsonl").exists()

    raw_lines = (out_dir / "pillar1_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3

    for raw_line in raw_lines:
        # Strict compact `< 4 KB/row` & zero ExportedGraph / LLM text-IR invariant!
        assert len(raw_line.encode("utf-8")) < 4096
        rec = json.loads(raw_line)
        for banned_key in ("graph", "target_source", "target_skeleton", "unsat_history", "prompt", "completion"):
            assert banned_key not in rec
        assert rec["schema"] == SCHEMA_VERSION
        assert rec["pillar"] == 1
        assert rec["lep_version"] == LEP_VERSION
        assert rec["fork_block"] == rec["block_number"] - 1
        assert rec["era_tag"] in ("19M", "21M")
        assert rec["topology_key"].startswith("0x") and len(rec["topology_key"]) == 66
        sc = rec["structural_complexity"]
        assert sc["has_splice"] is True
        assert sc["num_contracts"] == 3
        assert sc["num_calls"] >= 4
        assert sc["call_depth"] >= 2
        assert rec["coalition"] == sorted([eoa, atk])
        assert rec["net_profit_wei"] == "2000000000000000000"
        assert (out_dir / rec["manifest_relpath"]).is_file()
        assert (out_dir / rec["fork_cache_relpath"]).is_file()
        assert len(rec["target_contracts"]) == 3
        for tc in rec["target_contracts"]:
            assert set(tc.keys()) >= {"address", "codehash", "lep_relpath", "code_relpath"}
            assert (out_dir / tc["code_relpath"]).is_file()
            assert (out_dir / tc["lep_relpath"]).is_file()
        assert any(st["kind"] == "splice" for st in rec["witness_steps"])

    # Verify checkpoint persisted `topology_counts` (`topo A == 2`, `topo B == 1`).
    ckpt = json.loads((out_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["schema"] == CHECKPOINT_SCHEMA
    assert sorted(ckpt["topology_counts"].values()) == [1, 2]

    # Verify `concrete-check`, `export-graph`, and `eval-cegis` NEVER ran for topology-capped clones!
    # (`pre_topo_key` skipped blocks 19_000_003 and 21_000_001 clone BEFORE `concrete-check`!)
    invs = [json.loads(l) for l in invocations_log.read_text(encoding="utf-8").splitlines()]
    cc_invs = [i for i in invs if i["sub"] == "concrete-check"]
    eval_invs = [i for i in invs if i["sub"] == "eval-cegis"]
    # 4 concrete-checks: 1 poison_entry (rejected post-export) + 3 verified clean (2 topology-capped clones skipped pre-revm!)
    assert len(cc_invs) == 4
    assert len(eval_invs) == 3
    assert all(i["batch_len"] == 1 and i["ids"] == ["gt"] for i in eval_invs)

    # Verify `ensure_lep_shards_compiled` skips in O(1) (0 subprocess calls) when `.lep` shards already exist!
    prev_inv_count = len(invs)
    first_rec = json.loads(raw_lines[0])
    compiled_again = ensure_lep_shards_compiled(
        loom_fuzz_bin=mock_bin,
        target_contracts=first_rec["target_contracts"],
        code_cache_dir=out_dir / "code_cache",
        lep_cache_dir=out_dir / "lep_cache",
    )
    assert compiled_again == 0
    assert len(invocations_log.read_text(encoding="utf-8").splitlines()) == prev_inv_count

    # Verify v0.4 transfer tarball packs `pillar1_trajectories.jsonl` + caches + bin!
    tar_path = tmp_path / "dataset_bundle_v04.tar.gz"
    pack_transfer_tarball(out_dir, tar_path, include_bin=mock_bin)
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
        assert "bundle_manifest.json" in names
        assert "pillar1_trajectories.jsonl" in names
        assert "sft_train.jsonl" not in names and "grpo_tasks.jsonl" not in names
        assert "fork_cache/block_19000000.json" in names
        assert any(n.startswith("lep_cache/") and n.endswith(".lep") for n in names)
        assert any(n.startswith("code_cache/") and n.endswith(".hex") for n in names)
        assert f"bin/{mock_bin.name}" in names


# =========================================================================
# 6. Pillar-2 `>= 3`-Contract Cluster Sampler: Address + Codehash Quarantine,
#    TVL Gate (`>= 5.0` ETH Equiv), Topology Dedup & Zero-Z3 Fast Path
# =========================================================================


def test_pillar2_cluster_extraction_quarantine_address_and_codehash_and_zero_z3(tmp_path: Path) -> None:
    sample = generate_random_multicontract_system(seed=77, min_contracts=3, max_contracts=3)
    clean_graph = sample.graph.model_dump(by_alias=True, mode="json")

    user = "0x1000000000000000000000000000000000000001"
    router = "0x2000000000000000000000000000000000000002"
    pool = "0x3000000000000000000000000000000000000003"
    vault = "0x4000000000000000000000000000000000000004"

    low_tvl_a = "0x5000000000000000000000000000000000000005"
    low_tvl_b = "0x5000000000000000000000000000000000000006"
    low_tvl_c = "0x5000000000000000000000000000000000000007"

    eoa_callee = "0x6000000000000000000000000000000000000008"  # empty code at B - 1!
    q_addr = "0x7000000000000000000000000000000000000009"
    clone_of_quarantined_code = "0x800000000000000000000000000000000000000a"

    quarantined_bytecode_hex = "0x608060405260deadbeef00"
    quarantined_codehash = keccak256_hex(bytes.fromhex(quarantined_bytecode_hex[2:]))

    q_file = tmp_path / "defihacklabs_quarantine.json"
    q_file.write_text(
        json.dumps({"addresses": [q_addr], "codehashes": [quarantined_codehash]}),
        encoding="utf-8",
    )
    quarantine = QuarantineIndex.from_paths([q_file])

    invocations_log = tmp_path / "p2_invocations.jsonl"
    mock_bin = _write_mock_loom_fuzz_bin(tmp_path / "mock_loom_fuzz_p2.py", invocations_log, clean_graph)

    code_map = {
        router: "0x608060405260aa00",
        pool: "0x608060405260bb00",
        vault: "0x608060405260cc00",
        low_tvl_a: "0x608060405260d100",
        low_tvl_b: "0x608060405260d200",
        low_tvl_c: "0x608060405260d300",
        eoa_callee: "0x",  # EOA -> must NOT count toward >= 3 contracts!
        q_addr: "0x608060405260ee00",
        clone_of_quarantined_code: quarantined_bytecode_hex,  # clean address, QUARANTINED codehash!
    }

    def make_3hop_tx(tx_hash: str, a: str, b: str, c: str) -> dict[str, Any]:
        return {
            "txHash": tx_hash,
            "result": {
                "type": "CALL",
                "from": user,
                "to": a,
                "input": "0x11111111",
                "value": "0x0",
                "calls": [
                    {
                        "type": "CALL",
                        "from": a,
                        "to": b,
                        "input": "0x22222222",
                        "value": "0x0",
                        "calls": [
                            {"type": "CALL", "from": b, "to": c, "input": "0x33333333", "value": "0x0"},
                        ],
                    }
                ],
            },
        }

    blocks = {
        19_100_001: [
            # 1. Only 2 live contracts (3rd callee is EOA with empty code at B-1) -> REJECTED!
            make_3hop_tx("0x" + "11" * 32, router, pool, eoa_callee),
            # 2. Quarantined address -> BLOCKED pre-export!
            make_3hop_tx("0x" + "22" * 32, router, pool, q_addr),
            # 3. Clean addresses, but 3rd contract has quarantined DeFiHackLabs codehash -> BLOCKED!
            make_3hop_tx("0x" + "33" * 32, router, pool, clone_of_quarantined_code),
            # 4. Clean 3-contract cluster, but TVL = 0.2 ETH (< 5.0 ETH min) -> REJECTED!
            make_3hop_tx("0x" + "44" * 32, low_tvl_a, low_tvl_b, low_tvl_c),
            # 5. Clean 3-contract cluster holding 20,000 USDC (~8 ETH equiv >= 5.0 ETH) -> ACCEPTED (#1)!
            make_3hop_tx("0x" + "55" * 32, router, pool, vault),
        ],
        19_100_002: [
            # 6. Same cluster topology in next block -> ACCEPTED (#2, hits default Pillar-2 cap=2)!
            make_3hop_tx("0x" + "66" * 32, router, pool, vault),
        ],
        19_100_003: [
            # 7. Same cluster topology 3rd time -> SKIPPED by default Pillar-2 topology cap=2!
            make_3hop_tx("0x" + "77" * 32, router, pool, vault),
        ],
    }

    def p2_rpc(method: str, params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "eth_chainId":
            return "0x1"
        if method == "eth_getBlockByNumber":
            bnum = int(params[0], 16)
            return {"number": hex(bnum), "timestamp": hex(1_705_000_000 + bnum), "baseFeePerGas": hex(15 * 10**9)}
        if method == "debug_traceBlockByNumber":
            return blocks.get(int(params[0], 16), [])
        if method == "eth_getCode":
            return code_map.get(params[0].lower(), "0x")
        if method == "eth_getBalance":
            addr = params[0].lower()
            if addr == low_tvl_a:
                return hex(2 * 10**17)  # 0.2 ETH (< 5.0 ETH threshold)
            return "0x0"
        if method == "eth_getTransactionCount":
            return "0x1"
        if method == "eth_call":
            call_obj = params[0]
            to_tok = call_obj["to"].lower()
            data = call_obj["data"].lower()
            # `vault` holds 20,000 USDC (= 8.0 ETH equiv at 2,500 USDC/ETH >= 5.0 ETH threshold!).
            if to_tok == USDC_MAINNET and data.startswith(SEL_BALANCE_OF) and data.endswith(vault[2:]):
                return "0x" + _pad_word_u256(20_000 * 10**6)
            return "0x" + _pad_word_u256(0)
        if method == "debug_traceTransaction":
            # Prestate tracer pinning slot 0x0 = 0x1234 on `vault`!
            return {
                router: {"balance": "0x0", "nonce": 1, "code": code_map[router], "storage": {}},
                pool: {"balance": "0x0", "nonce": 1, "code": code_map[pool], "storage": {"0x0": "0x99"}},
                vault: {"balance": "0x0", "nonce": 1, "code": code_map[vault], "storage": {"0x0": "0x1234"}},
            }
        raise ValueError(f"unexpected {method}")

    out_dir = tmp_path / "p2_out"
    with _MockRpcServer(p2_rpc) as srv:
        stats = harvest_archive_range(
            RpcClient(srv.url),
            start_block=19_100_001,
            end_block=19_100_003,
            out_dir=out_dir,
            pillar="2",
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_clusters=10,
            min_cluster_tvl_eth_equiv=5.0,
            workers=1,
        )

    assert stats.scanned_blocks == 3
    assert stats.quarantined_pre == 1     # q_addr blocked!
    assert stats.quarantined_post == 1    # quarantined_codehash blocked!
    assert stats.tvl_rejected == 1        # 0.2 ETH cluster rejected!
    assert stats.eval_rejected == 1       # 2-live-contract + 1-EOA tx rejected!
    assert stats.pillar2_clusters == 2    # capped at default Pillar-2 topology cap = 2!
    assert stats.topology_skipped == 1    # 3rd identical cluster skipped!

    # CRITICAL ZERO-Z3 INVARIANT: `eval-cegis` was NEVER invoked during Pillar-2 harvesting!
    invs = [
        json.loads(l)
        for l in invocations_log.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert all(i["sub"] != "eval-cegis" for i in invs)
    # And `.lep` compilation only ran ONCE for `{router, pool, vault}`; the 2nd snapshot hit `lep_cache/` in O(1)!
    assert len(invs) == 1

    p2_lines = (out_dir / "pillar2_clusters.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(p2_lines) == 2
    for raw_line in p2_lines:
        assert len(raw_line.encode("utf-8")) < 4096
        rec = json.loads(raw_line)
        assert rec["schema"] == SCHEMA_VERSION
        assert rec["pillar"] == 2
        assert rec["lep_version"] == LEP_VERSION
        assert "graph" not in rec and "witness_steps" not in rec
        assert rec["tvl_eth_equiv"] >= 5.0
        assert len(rec["target_contracts"]) == 3
        for tc in rec["target_contracts"]:
            assert tc["address"] not in quarantine.addresses
            assert tc["codehash"] not in quarantine.codehashes
            assert (out_dir / tc["code_relpath"]).is_file()
            assert (out_dir / tc["lep_relpath"]).is_file()
        fc_data = json.loads((out_dir / rec["fork_cache_relpath"]).read_text(encoding="utf-8"))
        assert fc_data["pinned_block"] == rec["fork_block"]
        stored_addrs = {a for a, _ in fc_data["accounts"]}
        assert {router, pool, vault} <= stored_addrs
        assert [vault, "0x0", "0x1234"] in fc_data["storage"]


# =========================================================================
# 7. `phase0_1k` Migration Mode (`--migrate-phase0` Function & Standalone CLI)
# =========================================================================


def test_migrate_phase0_corpus_enforces_quarantine_topology_cap_and_compiles_lep(tmp_path: Path) -> None:
    sample = generate_random_multicontract_system(seed=55, min_contracts=2, max_contracts=2)
    dummy_bloated_graph = sample.graph.model_dump(by_alias=True, mode="json")

    harvest_root = tmp_path / "harvest"
    src_dir = harvest_root / "phase0_1k"
    src_manifests = src_dir / "manifests"
    src_code_cache = src_dir / "code_cache"
    sibling_fork_cache = harvest_root / "fork_cache"  # mirrors real `/home/stl/loom/harvest/fork_cache` layout!
    for d in (src_manifests, src_code_cache, sibling_fork_cache):
        d.mkdir(parents=True, exist_ok=True)

    # Valid minimal EVM runtime bytecodes (`STOP`, `PUSH1 1 STOP`, `PUSH1 2 STOP`, poisoned bytecode).
    code_a = bytes.fromhex("600160005500")
    code_b = bytes.fromhex("600260005500")
    code_c = bytes.fromhex("600360005500")
    code_poison = bytes.fromhex("60ff60005500")

    def write_legacy_sha256_hex(raw: bytes) -> str:
        sha = hashlib.sha256(raw).hexdigest()
        (src_code_cache / f"{sha}.hex").write_text("0x" + raw.hex(), encoding="utf-8")
        return f"../code_cache/{sha}.hex"

    sh_a = write_legacy_sha256_hex(code_a)
    sh_b = write_legacy_sha256_hex(code_b)
    sh_c = write_legacy_sha256_hex(code_c)
    sh_poison = write_legacy_sha256_hex(code_poison)

    addr_a = "0x1111111111111111111111111111111111111111"
    addr_b = "0x2222222222222222222222222222222222222222"
    addr_c = "0x3333333333333333333333333333333333333333"
    addr_poison = "0x4444444444444444444444444444444444444444"

    sft_rows: list[dict[str, Any]] = []

    def add_phase0_bundle(task_id: str, blk: int, c_list: list[tuple[str, str, str]], sel: str) -> None:
        fblk = blk - 1
        (sibling_fork_cache / f"block_{fblk}.json").write_text(
            json.dumps({"pinned_block": fblk, "accounts": [], "storage": []}),
            encoding="utf-8",
        )
        mf = {
            "contracts": [{"address": a, "shard": sh, "role": r} for a, sh, r in c_list],
            "links": [{"from": c_list[0][0], "to": c_list[1][0]}],
        }
        (src_manifests / f"{task_id}.json").write_text(json.dumps(mf), encoding="utf-8")
        sk = {
            "goal": {"kind": "econ", "min_profit_wei": "1000000000000000"},
            "steps": [
                {"kind": "call", "contract": 0, "selector": sel, "args": [{"kind": "hole", "name": "x0"}]},
                {"kind": "call", "contract": 1, "selector": "0x2e1a7d4d", "args": [{"kind": "uint", "value": "1"}]},
            ],
        }
        sft_rows.append(
            {
                "id": f"{task_id}_direct",
                "kind": "direct",
                "tx_hash": "0x" + hashlib.sha256(task_id.encode()).hexdigest(),
                "source_block": blk,
                "fork_block": fblk,
                "manifest_path": f"manifests/{task_id}.json",
                "econ_delta_wei": "99000000000000000",
                "graph": dummy_bloated_graph,
                "target_skeleton": sk,
            }
        )
        # Also add a legacy `cegis_repair` row that MUST be ignored during v0.4 migration!
        sft_rows.append(
            {
                "id": f"{task_id}_repair_drop_step_0",
                "kind": "cegis_repair",
                "tx_hash": "0x" + hashlib.sha256(task_id.encode()).hexdigest(),
                "source_block": blk,
                "fork_block": fblk,
                "manifest_path": f"manifests/{task_id}.json",
                "graph": dummy_bloated_graph,
                "target_skeleton": sk,
            }
        )

    # 3 clones of Topology AB across 13M (x2) and 19M (x1) -> with `--max-per-topology 2`, round-robin keeps 1 from 13M + 1 from 19M!
    add_phase0_bundle("archive_b13000010_aa01", 13_000_010, [(addr_a, sh_a, "victim"), (addr_b, sh_b, "peer")], "0x022c0d9f")
    add_phase0_bundle("archive_b13000020_aa02", 13_000_020, [(addr_a, sh_a, "victim"), (addr_b, sh_b, "peer")], "0x022c0d9f")
    add_phase0_bundle("archive_b19000010_aa03", 19_000_010, [(addr_a, sh_a, "victim"), (addr_b, sh_b, "peer")], "0x022c0d9f")
    # 1 distinct Topology AC in 21M -> KEPT!
    add_phase0_bundle("archive_b21000010_bb01", 21_000_010, [(addr_a, sh_a, "victim"), (addr_c, sh_c, "peer")], "0x128acb08")
    # 1 bundle containing quarantined runtime `codehash` -> DROPPED (0 leaks)!
    add_phase0_bundle("archive_b16000010_poison", 16_000_010, [(addr_a, sh_a, "victim"), (addr_poison, sh_poison, "peer")], "0x022c0d9f")

    (src_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sft_rows) + "\n",
        encoding="utf-8",
    )

    q_file = tmp_path / "quarantine.json"
    q_file.write_text(
        json.dumps({"addresses": [], "codehashes": [keccak256_hex(code_poison)]}),
        encoding="utf-8",
    )

    real_bin = Path(__file__).resolve().parents[3] / "target" / "release" / "loom-fuzz"
    inv_log = tmp_path / "mig_inv.jsonl"
    bin_to_use = real_bin if real_bin.is_file() else _write_mock_loom_fuzz_bin(tmp_path / "mock_mig.py", inv_log, dummy_bloated_graph)

    dst_dir = harvest_root / "v04_corpus"
    script = Path(__file__).resolve().parent.parent / "harvest_archive.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--migrate-phase0",
            str(src_dir),
            "--out-dir",
            str(dst_dir),
            "--loom-fuzz-bin",
            str(bin_to_use),
            "--quarantine-manifest",
            str(q_file),
            "--max-per-topology",
            "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    mig_summary = json.loads(proc.stdout)
    assert mig_summary["total_source_direct"] == 5
    assert mig_summary["quarantined_dropped"] == 1
    assert mig_summary["unique_topologies"] == 2
    assert mig_summary["topology_skipped"] == 1
    assert mig_summary["verified_samples"] == 3
    assert mig_summary["lep_compiled"] == 3
    # Round-robin interleaving preserved 13M, 19M, AND 21M eras!
    assert mig_summary["per_era"] == {"13M": 1, "19M": 1, "21M": 1}

    p1_rows = [
        json.loads(line)
        for line in (dst_dir / "pillar1_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(p1_rows) == 3
    poison_ch = keccak256_hex(code_poison)
    for line_raw in (dst_dir / "pillar1_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        assert len(line_raw.encode("utf-8")) < 4096
    for r in p1_rows:
        assert r["schema"] == SCHEMA_VERSION and r["pillar"] == 1 and r["lep_version"] == LEP_VERSION
        assert "graph" not in r
        assert (dst_dir / r["manifest_relpath"]).is_file()
        assert (dst_dir / r["fork_cache_relpath"]).is_file()
        for tc in r["target_contracts"]:
            assert tc["codehash"] != poison_ch
            assert (dst_dir / tc["code_relpath"]).is_file()
            assert (dst_dir / tc["lep_relpath"]).is_file()


# =========================================================================
# 8. Systemic Lifter Abstractions: Transitive Coalition, ecrecover Filter,
#    Cycle Decomposition, Proxy ABI Inheritance, Trace-Derived Preconditions
# =========================================================================


def test_transitive_coalition_closure_handles_multihop_wrappers_without_false_positives() -> None:
    eoa = "0x1111111111111111111111111111111111111111"
    bot_proxy = "0x2222222222222222222222222222222222222222"
    bot_exec = "0x3333333333333333333333333333333333333333"
    victim = "0x4444444444444444444444444444444444444444"
    pool = "0x5555555555555555555555555555555555555555"
    tok_a = "0x6666666666666666666666666666666666666666"
    tok_b = "0x7777777777777777777777777777777777777777"

    tx_2hop = TxTrace(
        tx_hash="0x" + "21" * 32,
        block_number=19_018_015,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot_proxy, "0xac9650d8", "0xac9650d8", 0, False,
            children=[
                CallFrame(
                    "CALL", bot_proxy, bot_exec, "0x00000001", "0x00000001", 0, False,
                    children=[
                        CallFrame("CALL", bot_exec, victim, "0x399ae724", "0x399ae724", 0, False),
                        CallFrame("CALL", bot_exec, victim, "0x9db5dbe4", "0x9db5dbe4", 0, False),
                        CallFrame("CALL", bot_exec, eoa, None, "0x", 10**17, False),
                    ],
                )
            ],
        ),
    )
    assert detect_attacker_coalition(tx_2hop) == {eoa, bot_proxy, bot_exec}

    tx_single_flash = TxTrace(
        tx_hash="0x" + "24" * 32,
        block_number=19_009_524,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot_exec, "0x9f4d2cc9", "0x9f4d2cc9", 0, False,
            children=[
                CallFrame(
                    "CALL", bot_exec, pool, "0x128acb08", "0x128acb08", 0, False,
                    children=[
                        CallFrame(
                            "CALL", pool, bot_exec, "0xfa461e33", "0xfa461e33", 0, False,
                            children=[
                                CallFrame("CALL", bot_exec, victim, "0xa515366a", "0xa515366a", 0, False),
                            ],
                        )
                    ],
                )
            ],
        ),
    )
    assert detect_attacker_coalition(tx_single_flash) == {eoa, bot_exec}

    tx_router_pair = TxTrace(
        tx_hash="0x" + "22" * 32,
        block_number=19_018_015,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot_proxy, "0x38ed1739", "0x38ed1739", 0, False,
            children=[
                CallFrame(
                    "CALL", bot_proxy, pool, "0x022c0d9f", "0x022c0d9f", 0, False,
                    children=[
                        CallFrame("CALL", pool, tok_a, SEL_TRANSFER, SEL_TRANSFER, 0, False),
                        CallFrame("CALL", pool, tok_b, SEL_TRANSFER, SEL_TRANSFER, 0, False),
                    ],
                )
            ],
        ),
    )
    assert detect_attacker_coalition(tx_router_pair) == {eoa}

    tx_pub_proxy = TxTrace(
        tx_hash="0x" + "23" * 32,
        block_number=21_008_883,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, victim, "0xddd5e1b2", "0xddd5e1b2", 0, False,
            children=[
                CallFrame(
                    "DELEGATECALL", victim, bot_exec, "0xddd5e1b2", "0xddd5e1b2", 0, False,
                    children=[
                        CallFrame("CALL", victim, tok_a, "0x9dc29fac", "0x9dc29fac", 0, False),
                        CallFrame("CALL", victim, eoa, None, "0x", 10**18, False),
                    ],
                )
            ],
        ),
    )
    assert detect_attacker_coalition(tx_pub_proxy) == {eoa}


def test_ecrecover_prefilter_and_independent_cycle_decomposition() -> None:
    eoa = "0x1111111111111111111111111111111111111111"
    bot = "0x2222222222222222222222222222222222222222"
    pool0 = "0x3333333333333333333333333333333333333333"
    rfq = "0x4444444444444444444444444444444444444444"
    pool1 = "0x5555555555555555555555555555555555555555"
    pool2 = "0x6666666666666666666666666666666666666666"

    cycle0_rfq = CallFrame(
        "CALL", bot, pool0, "0x022c0d9f", "0x022c0d9f", 0, False,
        children=[
            CallFrame(
                "CALL", pool0, bot, "0x10d1e85c", "0x10d1e85c", 0, False,
                children=[
                    CallFrame(
                        "CALL", bot, rfq, "0xf497df75", "0xf497df75", 0, False,
                        children=[
                            CallFrame("STATICCALL", rfq, ECRECOVER_PRECOMPILE, None, "0x", 0, False),
                        ],
                    )
                ],
            )
        ],
    )
    cycle1_pure = CallFrame(
        "CALL", bot, pool1, "0x022c0d9f", "0x022c0d9f", 0, False,
        children=[
            CallFrame(
                "CALL", pool1, bot, "0x10d1e85c", "0x10d1e85c", 0, False,
                children=[
                    CallFrame("CALL", bot, pool2, "0x128acb08", "0x128acb08", 0, False),
                ],
            )
        ],
    )
    batched_tx = TxTrace(
        tx_hash="0x" + "31" * 32,
        block_number=21_001_584,
        tx_sender=eoa,
        root=CallFrame("CALL", eoa, bot, "0x01000302", "0x01000302", 0, False, children=[cycle0_rfq, cycle1_pure]),
    )
    coal = detect_attacker_coalition(batched_tx)
    assert coal == {eoa, bot}
    cycles = decompose_independent_cycles(batched_tx, sorted(coal))
    assert len(cycles) == 2
    assert trace_uses_ecrecover(cycles[0].root) is True
    assert trace_uses_ecrecover(cycles[1].root) is False
    c1_addrs = {a for a, _ in extract_call_tree_topology(cycles[1], sorted(coal))[0]}
    assert pool1 in c1_addrs and pool2 in c1_addrs
    assert pool0 not in c1_addrs and rfq not in c1_addrs


def test_proxy_abi_inheritance_and_trace_derived_approve_and_weth_closure() -> None:
    eoa = "0x1111111111111111111111111111111111111111"
    bot = "0x2222222222222222222222222222222222222222"
    pool = "0x3333333333333333333333333333333333333333"
    router = "0x4444444444444444444444444444444444444444"
    tok_proxy = "0x5555555555555555555555555555555555555555"
    tok_impl = "0x6666666666666666666666666666666666666666"

    graph_dict: dict[str, Any] = {
        "contracts": [
            {"id": 0, "address": pool, "entries": [{"selector": "0x128acb08", "params": [{"ty": "address"}, {"ty": "bool"}, {"ty": "int256"}, {"ty": "uint160"}, {"ty": "bytes"}]}]},
            {"id": 1, "address": router, "entries": [{"selector": "0xa515366a", "params": [{"ty": "address"}, {"ty": "uint256"}]}]},
            {"id": 2, "address": tok_proxy, "entries": []},
            {"id": 3, "address": tok_impl, "entries": [
                {"selector": SEL_APPROVE, "params": [{"ty": "address"}, {"ty": "uint256"}]},
                {"selector": SEL_TRANSFER, "params": [{"ty": "address"}, {"ty": "uint256"}]},
                {"selector": SEL_TRANSFER_FROM, "params": [{"ty": "address"}, {"ty": "address"}, {"ty": "uint256"}]},
            ]},
            {"id": 4, "address": WETH_MAINNET, "entries": [
                {"selector": SEL_WETH_DEPOSIT, "params": []},
                {"selector": SEL_TRANSFER, "params": [{"ty": "address"}, {"ty": "uint256"}]},
                {"selector": SEL_WETH_WITHDRAW, "params": [{"ty": "uint256"}]},
            ]},
        ],
        "nodes": [
            {"id": 1, "kind": "CallSite", "contract": 0, "selector": "0x128acb08", "call_site": 0},
            {"id": 2, "kind": "CallSite", "contract": 1, "selector": "0xa515366a", "call_site": 0},
            {"id": 3, "kind": "CallSite", "contract": 3, "selector": SEL_TRANSFER, "call_site": 0},
            {"id": 4, "kind": "CallSite", "contract": 4, "selector": SEL_TRANSFER, "call_site": 0},
            {"id": 5, "kind": "CallSite", "contract": 4, "selector": SEL_WETH_WITHDRAW, "call_site": 0},
        ],
        "edges": [],
    }

    cd_swap = "0x128acb08" + _pad_word_addr(bot) + _pad_word_u256(1) + _pad_word_u256(1000) + _pad_word_u256(9999) + _pad_word_u256(0xa0)
    cd_weth_in = SEL_TRANSFER + _pad_word_addr(bot) + _pad_word_u256(5000)
    cd_router = "0xa515366a" + _pad_word_addr(tok_proxy) + _pad_word_u256(1000)
    cd_tf = SEL_TRANSFER_FROM + _pad_word_addr(bot) + _pad_word_addr(router) + _pad_word_u256(1000)
    cd_weth_wd = SEL_WETH_WITHDRAW + _pad_word_u256(500)

    root_flash = CallFrame(
        "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 0, False,
        children=[
            CallFrame(
                "CALL", bot, pool, "0x128acb08", cd_swap, 0, False,
                children=[
                    CallFrame("CALL", pool, WETH_MAINNET, SEL_TRANSFER, cd_weth_in, 0, False),
                    CallFrame(
                        "CALL", pool, bot, "0xfa461e33", "0xfa461e33", 0, False,
                        children=[
                            CallFrame(
                                "CALL", bot, router, "0xa515366a", cd_router, 0, False,
                                children=[
                                    CallFrame(
                                        "CALL", router, tok_proxy, SEL_TRANSFER_FROM, cd_tf, 0, False,
                                        children=[
                                            CallFrame("DELEGATECALL", tok_proxy, tok_impl, SEL_TRANSFER_FROM, cd_tf, 0, False),
                                        ],
                                    )
                                ],
                            ),
                            CallFrame("CALL", bot, WETH_MAINNET, SEL_WETH_WITHDRAW, cd_weth_wd, 0, False),
                        ],
                    ),
                ],
            )
        ],
    )
    sk_src, sk_dict = abstract_call_tree_to_lambda_evm(root_flash, graph_dict, attacker_addrs={eoa, bot})
    assert SEL_WETH_DEPOSIT not in sk_src
    body = sk_dict["steps"][0]["body"]
    assert body[0]["contract"] == 2 and body[0]["selector"] == SEL_APPROVE
    assert body[0]["args"] == [{"kind": "contract", "id": 1}, {"kind": "uint", "value": MAX_APPROVE_UINT}]
    assert body[1]["contract"] == 1 and body[1]["selector"] == "0xa515366a"
    assert "attacker" not in sk_src and "callback" in sk_src

    cd_tok_tr = SEL_TRANSFER + _pad_word_addr(pool) + _pad_word_u256(777)
    cd_weth_out = SEL_TRANSFER + _pad_word_addr(pool) + _pad_word_u256(2000)
    root_cap = CallFrame(
        "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 0, False,
        children=[
            CallFrame("CALL", bot, tok_proxy, SEL_TRANSFER, cd_tok_tr, 0, False, children=[
                CallFrame("DELEGATECALL", tok_proxy, tok_impl, SEL_TRANSFER, cd_tok_tr, 0, False),
            ]),
            CallFrame("CALL", bot, router, "0xa515366a", cd_router, 0, False),
            CallFrame("CALL", bot, WETH_MAINNET, SEL_TRANSFER, cd_weth_out, 0, False),
        ],
    )
    sk_cap_src, sk_cap_dict = abstract_call_tree_to_lambda_evm(root_cap, graph_dict, attacker_addrs={eoa, bot})
    assert sk_cap_dict["steps"][0]["contract"] == 4
    assert sk_cap_dict["steps"][0]["selector"] == SEL_WETH_DEPOSIT
    assert sk_cap_dict["steps"][0]["value"]["kind"] == "hole"
    assert sk_cap_dict["steps"][1]["contract"] == 2 and len(sk_cap_dict["steps"][1]["args"]) == 2
    assert "callback" not in sk_cap_src


# =========================================================================
# 9. Systemic Speedup & Complex Capture: `block.coinbase` PBS Bribe Accounting,
#    Zero-`.lep` `concrete-check` Fast-Reject, and Pure Call-Graph Complexity
# =========================================================================


def test_coinbase_bribe_accounting_captures_pbs_arbitrage_without_false_positives() -> None:
    eoa = "0x1111111111111111111111111111111111111111"
    bot = "0x2222222222222222222222222222222222222222"
    pool1 = "0x3333333333333333333333333333333333333333"
    pool2 = "0x4444444444444444444444444444444444444444"
    pool3 = "0x5555555555555555555555555555555555555555"
    builder_coinbase = "0x95222290dd7278aa3ddd389cc1e1d165cc4bafe5"

    # Complex 3-contract arb earning 1.0 ETH and paying 99.8% (0.998 ETH) to `block.coinbase`!
    pbs_arb_tx = TxTrace(
        tx_hash="0x" + "91" * 32,
        block_number=21_500_000,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 0, False,
            children=[
                CallFrame("CALL", bot, pool1, "0x022c0d9f", "0x022c0d9f", 0, False),
                CallFrame("CALL", bot, pool2, "0x128acb08", "0x128acb08", 0, False),
                CallFrame(
                    "CALL", bot, pool3, "0x2e1a7d4d", "0x2e1a7d4d", 0, False,
                    children=[
                        CallFrame("CALL", pool3, bot, None, "0x", 10**18, False),
                    ],
                ),
                # 99.8% PBS builder bribe paid directly to `block.coinbase`!
                CallFrame("CALL", bot, builder_coinbase, None, "0x", 998 * 10**15, False),
            ],
        ),
    )
    receipt = {
        "gasUsed": hex(200_000),
        "effectiveGasPrice": hex(20 * 10**9),  # 0.004 ETH gas
        "logs": [],
    }

    # Without `block_coinbase`, the 0.998 ETH bribe is subtracted -> net = 0.002 - 0.004 = -0.002 ETH -> REJECTED!
    res_no_cb = analyze_tx_value_extraction(pbs_arb_tx, receipt=receipt, block_coinbase=None)
    assert res_no_cb.is_multi_contract_value_extracting is False
    assert res_no_cb.eth_delta_wei < 0

    # With EVM-universal `block_coinbase`, the bribe is accounted as retained profit -> ACCEPTED!
    res_with_cb = analyze_tx_value_extraction(pbs_arb_tx, receipt=receipt, block_coinbase=builder_coinbase)
    assert res_with_cb.is_multi_contract_value_extracting is True
    assert res_with_cb.coinbase_bribe_wei == 998 * 10**15
    assert res_with_cb.eth_delta_wei == 10**18 - (200_000 * 20 * 10**9)

    # Zero-false-positive invariant: a non-profitable tx that simply tips `block.coinbase` 0.5 ETH
    # WITHOUT extracting value from protocols MUST still be rejected!
    tip_only_tx = TxTrace(
        tx_hash="0x" + "92" * 32,
        block_number=21_500_000,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 5 * 10**17, False,
            children=[
                CallFrame("CALL", bot, pool1, "0x022c0d9f", "0x022c0d9f", 0, False),
                CallFrame("CALL", bot, pool2, "0x128acb08", "0x128acb08", 0, False),
                CallFrame("CALL", bot, builder_coinbase, None, "0x", 5 * 10**17, False),
            ],
        ),
    )
    res_tip_only = analyze_tx_value_extraction(tip_only_tx, receipt=receipt, block_coinbase=builder_coinbase)
    assert res_tip_only.is_multi_contract_value_extracting is False
    assert res_tip_only.coinbase_bribe_wei == 5 * 10**17
    assert res_tip_only.eth_delta_wei < 0


def test_concrete_check_fast_reject_skips_export_graph_and_eval_cegis(tmp_path: Path) -> None:
    sample = generate_random_multicontract_system(
        seed=7171, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice"
    )
    clean_graph = sample.graph.model_dump(by_alias=True, mode="json")

    c0_addr = sample.graph.contracts[0].address.lower()
    c1_addr = sample.graph.contracts[1].address.lower()
    c2_addr = sample.graph.contracts[2].address.lower()
    s_c0_arm = sample.graph.contracts[0].entries[0].selector
    s_c0_sink = sample.graph.contracts[0].entries[1].selector
    s_c1_step = sample.graph.contracts[1].entries[0].selector
    s_c1_hook = sample.graph.contracts[1].entries[2].selector

    eoa = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    atk = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    builder_coinbase = "0x95222290dd7278aa3ddd389cc1e1d165cc4bafe5"

    tx_reject_hash = "0x" + "11" * 32  # concrete-check returns profitable=False!
    tx_pass_hash = "0x" + "22" * 32    # concrete-check returns profitable=True!

    invocations_log = tmp_path / "cc_invocations.jsonl"
    mock_bin = _write_mock_loom_fuzz_bin(
        tmp_path / "mock_loom_fuzz_cc.py",
        invocations_log,
        clean_graph,
        concrete_reject_substrings=[tx_reject_hash[2:14]],
    )

    code_by_addr = {
        c0_addr: "0x6080604052600100",
        c1_addr: "0x6080604052600200",
        c2_addr: "0x6080604052600300",
    }

    def make_pbs_splice_tx(tx_hash: str) -> dict[str, Any]:
        return {
            "txHash": tx_hash,
            "result": {
                "type": "CALL",
                "from": eoa,
                "to": atk,
                "input": "0x11223344",
                "value": "0x0",
                "calls": [
                    {
                        "type": "CALL",
                        "from": atk,
                        "to": c1_addr,
                        "input": s_c1_step + _pad_word_addr(atk) + _pad_word_u256(10),
                        "value": "0x0",
                        "calls": [
                            {"type": "DELEGATECALL", "from": c1_addr, "to": c2_addr, "input": "0xaabbccdd", "value": "0x0"}
                        ],
                    },
                    {"type": "CALL", "from": atk, "to": c0_addr, "input": s_c0_arm + _pad_word_addr(atk), "value": "0x0"},
                    {
                        "type": "CALL",
                        "from": atk,
                        "to": c1_addr,
                        "input": s_c1_hook + _pad_word_u256(5),
                        "value": "0x0",
                        "calls": [
                            {
                                "type": "CALL",
                                "from": c1_addr,
                                "to": atk,
                                "input": "0x",
                                "value": hex(2 * 10**18),
                                "calls": [
                                    {"type": "CALL", "from": atk, "to": c0_addr, "input": s_c0_sink + _pad_word_u256(1) + _pad_word_addr(atk) + _pad_word_u256(0x60), "value": "0x0"}
                                ],
                            }
                        ],
                    },
                    # 95% profit bribed to block.coinbase!
                    {"type": "CALL", "from": atk, "to": builder_coinbase, "input": "0x", "value": hex(19 * 10**17)},
                ],
            },
        }

    blocks_data = {
        22_000_001: [make_pbs_splice_tx(tx_reject_hash), make_pbs_splice_tx(tx_pass_hash)],
    }

    def rpc_fn(method: str, params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "eth_getBlockByNumber":
            return {"number": params[0], "miner": builder_coinbase, "transactions": []}
        if method == "debug_traceBlockByNumber":
            return blocks_data.get(int(params[0], 16), [])
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": "0x5208", "effectiveGasPrice": "0x3b9aca00", "logs": []}
        if method == "eth_getCode":
            return code_by_addr.get(params[0].lower(), "0x608060405200")
        raise ValueError(f"unexpected {method}")

    out_dir = tmp_path / "cc_out"
    with _MockRpcServer(rpc_fn) as srv:
        stats = harvest_archive_range(
            RpcClient(srv.url),
            start_block=22_000_001,
            end_block=22_000_001,
            out_dir=out_dir,
            pillar="1",
            loom_fuzz_bin=mock_bin,
            tracer="geth",
            max_samples=10,
            workers=1,
        )

    assert stats.concrete_rejected == 1
    assert stats.verified_samples == 1
    assert stats.eval_rejected == 0

    ckpt = json.loads((out_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["concrete_rejected"] == 1

    invs = [json.loads(l) for l in invocations_log.read_text(encoding="utf-8").splitlines() if l.strip()]
    cc_invs = [i for i in invs if i["sub"] == "concrete-check"]
    eg_invs = [i for i in invs if i["sub"] == "export-graph"]
    ev_invs = [i for i in invs if i["sub"] == "eval-cegis"]

    # Both candidates ran zero-.lep `concrete-check`, ONLY the passing one invoked `export-graph` + `eval-cegis`!
    assert len(cc_invs) == 2
    assert len(eg_invs) == 1
    assert len(ev_invs) == 1

    # Verify concrete steps rewrote coalition address `atk` -> `DEFAULT_CALLBACK_ADDR` and built recursive `splice`!
    first_steps = cc_invs[0]["steps"][0]
    assert any(st["kind"] == "splice" and st["body"] for st in first_steps)
    assert DEFAULT_CALLBACK_ADDR.removeprefix("0x") in first_steps[0]["calldata_hex"]
    assert atk.removeprefix("0x") not in first_steps[0]["calldata_hex"]

    # Rejected candidate's manifest was unlinked; only passing manifest remains!
    manifests = list((out_dir / "manifests").glob("*.json"))
    assert len(manifests) == 1
    assert tx_pass_hash[2:14] in manifests[0].name

    p1_rows = [json.loads(l) for l in (out_dir / "pillar1_trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(p1_rows) == 1
    assert p1_rows[0]["structural_complexity"]["has_splice"] is True
    assert p1_rows[0]["structural_complexity"]["num_contracts"] == 3


def test_structural_complexity_ranking_and_complex_mode_filter(tmp_path: Path) -> None:
    eoa = "0x1111111111111111111111111111111111111111"
    bot = "0x2222222222222222222222222222222222222222"
    c0 = "0x3333333333333333333333333333333333333333"
    c1 = "0x4444444444444444444444444444444444444444"
    c2 = "0x5555555555555555555555555555555555555555"

    rcpt_huge = {"gasUsed": "0x5208", "effectiveGasPrice": "0x3b9aca00", "logs": []}

    # 1. Trivial 1-call 2-contract swap (`eoa -> c0 -> c1 -> eoa`) with HUGE 100 ETH profit -> NOT complex!
    tx_trivial = TxTrace(
        tx_hash="0x" + "01" * 32,
        block_number=22_000_010,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, c0, "0x38ed1739", "0x38ed1739", 0, False,
            children=[
                CallFrame(
                    "CALL", c0, c1, "0x022c0d9f", "0x022c0d9f", 0, False,
                    children=[
                        CallFrame("CALL", c1, eoa, None, "0x", 100 * 10**18, False),
                    ],
                ),
            ],
        ),
    )
    val_trivial = analyze_tx_value_extraction(tx_trivial, receipt=rcpt_huge, min_contracts=2)
    assert val_trivial.is_multi_contract_value_extracting is True
    comp_trivial = compute_call_graph_complexity(tx_trivial, val_trivial.coalition)
    assert comp_trivial.has_splice is False
    assert comp_trivial.num_contracts == 2
    assert comp_trivial.num_calls == 1
    assert comp_trivial.is_complex is False

    # 2. 2-contract 3-effectful-call sequence (`bot -> c0, c1, c0`) -> COMPLEX (`num_calls >= 3`)!
    tx_3call = TxTrace(
        tx_hash="0x" + "02" * 32,
        block_number=22_000_010,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 0, False,
            children=[
                CallFrame("CALL", bot, c0, "0xaaaaaaaa", "0xaaaaaaaa", 0, False),
                CallFrame("CALL", bot, c1, "0xbbbbbbbb", "0xbbbbbbbb", 0, False),
                CallFrame("CALL", bot, c0, "0xcccccccc", "0xcccccccc", 0, False, children=[
                    CallFrame("CALL", c0, bot, None, "0x", 2 * 10**18, False),
                ]),
            ],
        ),
    )
    val_3call = analyze_tx_value_extraction(tx_3call, receipt=rcpt_huge, min_contracts=2)
    comp_3call = compute_call_graph_complexity(tx_3call, val_3call.coalition)
    assert comp_3call.has_splice is False
    assert comp_3call.num_contracts == 2
    assert comp_3call.num_calls == 3
    assert comp_3call.is_complex is True

    # 3. 3-contract cycle (`bot -> c0, c1, c2`) -> COMPLEX (`num_contracts >= 3`)!
    tx_3contract = TxTrace(
        tx_hash="0x" + "03" * 32,
        block_number=22_000_010,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 0, False,
            children=[
                CallFrame("CALL", bot, c0, "0x11111111", "0x11111111", 0, False),
                CallFrame("CALL", bot, c1, "0x22222222", "0x22222222", 0, False),
                CallFrame("CALL", bot, c2, "0x33333333", "0x33333333", 0, False, children=[
                    CallFrame("CALL", c2, bot, None, "0x", 1 * 10**18, False),
                ]),
            ],
        ),
    )
    val_3contract = analyze_tx_value_extraction(tx_3contract, receipt=rcpt_huge, min_contracts=2)
    comp_3contract = compute_call_graph_complexity(tx_3contract, val_3contract.coalition)
    assert comp_3contract.has_splice is False
    assert comp_3contract.num_contracts == 3
    assert comp_3contract.is_complex is True

    # 4. 2-contract callback splice (`bot -> c0 -> bot -> c1`) -> COMPLEX (`has_splice == True`) & ranks #1!
    tx_splice = TxTrace(
        tx_hash="0x" + "04" * 32,
        block_number=22_000_010,
        tx_sender=eoa,
        root=CallFrame(
            "CALL", eoa, bot, "0xdeadbeef", "0xdeadbeef", 0, False,
            children=[
                CallFrame(
                    "CALL", bot, c0, "0x128acb08", "0x128acb08", 0, False,
                    children=[
                        CallFrame(
                            "CALL", c0, bot, "0xfa461e33", "0xfa461e33", 5 * 10**17, False,
                            children=[
                                CallFrame("CALL", bot, c1, "0xa515366a", "0xa515366a", 0, False),
                            ],
                        )
                    ],
                )
            ],
        ),
    )
    val_splice = analyze_tx_value_extraction(tx_splice, receipt=rcpt_huge, min_contracts=2)
    comp_splice = compute_call_graph_complexity(tx_splice, val_splice.coalition)
    assert comp_splice.has_splice is True
    assert comp_splice.is_complex is True

    cands = [
        (tx_trivial, val_trivial),
        (tx_3call, val_3call),
        (tx_3contract, val_3contract),
        (tx_splice, val_splice),
    ]

    # In `complex` mode: trivial 1-call 2-contract swap is FILTERED OUT despite 100 ETH profit;
    # splice ranks #1, 3-contract cycle #2, 3-call 2-contract #3!
    ranked_complex = rank_and_filter_p1_candidates(cands, min_complexity="complex")
    assert [tx.tx_hash for tx, _ in ranked_complex] == [
        tx_splice.tx_hash,
        tx_3contract.tx_hash,
        tx_3call.tx_hash,
    ]
    # Slicing `top_k=1` picks callback splice!
    top1 = rank_and_filter_p1_candidates(cands, min_complexity="complex", top_k=1)
    assert [tx.tx_hash for tx, _ in top1] == [tx_splice.tx_hash]

    # In `any` mode: all 4 kept, with trivial swap ranked LAST!
    ranked_any = rank_and_filter_p1_candidates(cands, min_complexity="any")
    assert [tx.tx_hash for tx, _ in ranked_any] == [
        tx_splice.tx_hash,
        tx_3contract.tx_hash,
        tx_3call.tx_hash,
        tx_trivial.tx_hash,
    ]

    # End-to-end check: `harvest_archive_range(..., min_p1_complexity="complex")` filters trivial swap
    # BEFORE even calling `eth_getTransactionReceipt` or `concrete-check`!
    sample = generate_random_multicontract_system(seed=8080, min_contracts=2, max_contracts=2)
    clean_graph = sample.graph.model_dump(by_alias=True, mode="json")
    inv_log = tmp_path / "comp_inv.jsonl"
    mock_bin = _write_mock_loom_fuzz_bin(tmp_path / "mock_comp.py", inv_log, clean_graph)

    trivial_raw = [
        {
            "txHash": tx_trivial.tx_hash,
            "result": {
                "type": "CALL",
                "from": eoa,
                "to": c0,
                "input": "0x38ed1739",
                "value": "0x0",
                "calls": [
                    {
                        "type": "CALL",
                        "from": c0,
                        "to": c1,
                        "input": "0x022c0d9f",
                        "value": "0x0",
                        "calls": [
                            {"type": "CALL", "from": c1, "to": eoa, "input": "0x", "value": hex(100 * 10**18)},
                        ],
                    },
                ],
            },
        }
    ]
    receipt_calls: list[str] = []

    def rpc_trivial(method: str, params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "eth_getBlockByNumber":
            return {"number": params[0], "miner": "0x" + "0" * 40, "transactions": []}
        if method == "debug_traceBlockByNumber":
            return trivial_raw
        if method == "eth_getTransactionReceipt":
            receipt_calls.append(params[0])
            return rcpt_huge
        if method == "eth_getCode":
            return "0x608060405200"
        raise ValueError(f"unexpected {method}")

    with _MockRpcServer(rpc_trivial) as srv:
        stats_complex = harvest_archive_range(
            RpcClient(srv.url),
            start_block=22_000_010,
            end_block=22_000_010,
            out_dir=tmp_path / "out_complex",
            pillar="1",
            loom_fuzz_bin=mock_bin,
            tracer="geth",
            min_p1_complexity="complex",
            workers=1,
        )
    assert stats_complex.candidate_txs == 0
    assert stats_complex.verified_samples == 0
    assert receipt_calls == []
    assert not inv_log.exists()

    # Contrasted with `min_p1_complexity="any"`, which admits the trivial swap into candidate evaluation!
    with _MockRpcServer(rpc_trivial) as srv:
        stats_any = harvest_archive_range(
            RpcClient(srv.url),
            start_block=22_000_010,
            end_block=22_000_010,
            out_dir=tmp_path / "out_any",
            pillar="1",
            loom_fuzz_bin=mock_bin,
            tracer="geth",
            min_p1_complexity="any",
            workers=1,
        )
    assert stats_any.candidate_txs == 1
    assert receipt_calls == [tx_trivial.tx_hash]
    assert inv_log.exists()


class HarvestArchiveUnitSuite(unittest.TestCase):
    """Exposes module-level `test_*` functions to `python3 -m unittest discover`."""


def _bind_unittest_methods() -> None:
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        sig = inspect.signature(fn)

        def _make_method(func: object = fn, needs_tmp: bool = "tmp_path" in sig.parameters):  # type: ignore[misc]
            def _method(self: unittest.TestCase) -> None:
                if needs_tmp:
                    with tempfile.TemporaryDirectory() as td:
                        func(Path(td))  # type: ignore[operator]
                else:
                    func()  # type: ignore[operator]

            return _method

        setattr(HarvestArchiveUnitSuite, name, _make_method())


_bind_unittest_methods()
