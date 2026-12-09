"""Unit & integration tests for standalone Archive Node Harvester (`harvest_archive.py`)."""

from __future__ import annotations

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

from loom_synth.grammar import parse_skeleton, validate_against_graph
from loom_synth.harvest_archive import (
    ECRECOVER_PRECOMPILE,
    MAX_APPROVE_UINT,
    SEL_APPROVE,
    SEL_TRANSFER,
    SEL_TRANSFER_FROM,
    SEL_WETH_DEPOSIT,
    SEL_WETH_WITHDRAW,
    TRANSFER_TOPIC0,
    USDC_MAINNET,
    WETH_MAINNET,
    CallFrame,
    RpcClient,
    TxTrace,
    abstract_call_tree_to_lambda_evm,
    analyze_tx_value_extraction,
    decompose_independent_cycles,
    detect_attacker_coalition,
    extract_call_tree_topology,
    generate_ablated_skeletons,
    harvest_archive_range,
    pack_transfer_tarball,
    parse_geth_call_tracer_block,
    parse_parity_trace_block,
    probe_archive_node,
    trace_uses_ecrecover,
)
from loom_synth.sample_mainnet_rl import QuarantineIndex
from loom_synth.schema import ExportedGraph
from loom_synth.synth_data import generate_random_multicontract_system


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


# =========================================================================
# 1. `--probe` Capability Detection (Transfer Filter, >=15s Timeout, Standalone)
# =========================================================================


def test_probe_uses_transfer_topic_filter_15s_timeout_and_runs_standalone_cli() -> None:
    # Verify default timeout is >= 15.0s (prevents false timeout on dense Erigon blocks).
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

        # Verify `eth_getLogs` explicitly filters by `topics: [TRANSFER_TOPIC0]`!
        get_logs_calls = [p for m, p in srv.calls if m == "eth_getLogs"]
        assert len(get_logs_calls) == 1
        assert get_logs_calls[0][0]["topics"] == [TRANSFER_TOPIC0]

        # Verify zero-dep standalone execution directly via `python3 .../harvest_archive.py --probe`.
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
# 2. Strict Zero-Altcoin-Spend Conservation Filter (Rejects PEPE->WETH & ETH->USDC)
# =========================================================================


def test_value_extraction_rejects_pepe_to_weth_and_eth_to_usdc_swaps() -> None:
    user = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    router = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    pool = "0xcccccccccccccccccccccccccccccccccccccccc"
    pepe = "0x6982508145454ce325ddbe47a25d4ec3d2311933"

    # Case A: Normal user selling 1M PEPE for +1 WETH via Permit2/Router -> MUST BE REJECTED!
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
            # User spends 1,000,000 PEPE
            {
                "address": pepe,
                "topics": [TRANSFER_TOPIC0, _pad_topic_addr(user), _pad_topic_addr(pool)],
                "data": hex(1_000_000 * 10**18),
            },
            # User receives 1 WETH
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

    # Case B: Normal user spending 1 ETH to buy 3000 USDC -> MUST BE REJECTED!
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

    # Case C: True 3-contract atomic arb (0 altcoin spent, +0 PEPE net, +0.5 WETH net profit) -> ACCEPTED!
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
        "effectiveGasPrice": hex(20 * 10**9),  # 0.004 ETH gas
        "logs": [
            # Flash-borrowed / routed PEPE in & out -> net 0 PEPE!
            {"address": pepe, "topics": [TRANSFER_TOPIC0, _pad_topic_addr(pool), _pad_topic_addr(arb_bot)], "data": hex(500_000)},
            {"address": pepe, "topics": [TRANSFER_TOPIC0, _pad_topic_addr(arb_bot), _pad_topic_addr(pool2)], "data": hex(500_000)},
            # Net +0.5 WETH profit!
            {"address": WETH_MAINNET, "topics": [TRANSFER_TOPIC0, _pad_topic_addr(pool2), _pad_topic_addr(arb_bot)], "data": hex(5 * 10**17)},
        ],
    }
    res_arb = analyze_tx_value_extraction(arb_tx, receipt=arb_receipt)
    assert res_arb.is_multi_contract_value_extracting is True
    assert res_arb.all_token_deltas[pepe] == 0
    assert res_arb.token_deltas["WETH"] == 5 * 10**17

    # Also verify DELEGATECALL proxy -> impl link preservation in topology extraction!
    contracts_roles, links = extract_call_tree_topology(arb_tx, res_arb.coalition)
    role_map = dict(contracts_roles)
    assert role_map[pool2] == "proxy"
    assert role_map[router] == "impl"
    assert (pool2, router) in links


# =========================================================================
# 3. Geth callTracer & Parity trace_block -> λ_EVM Splice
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
        assert validate_against_graph(parse_skeleton(sk_src), ExportedGraph.model_validate(graph_dict)) == []
        ablated = {n for n, _ in generate_ablated_skeletons(sk_dict)}
        assert "flatten_splice_2" in ablated and "drop_step_0" in ablated


# =========================================================================
# 4. End-to-End Multi-Contract Manifest, Single-Batch eval-cegis,
#    Workers, Quarantine, B-1 Snap & Full Offline Tarball
# =========================================================================


def test_resumable_archive_harvest_manifest_single_batch_workers_and_tarball(tmp_path: Path) -> None:
    sample = generate_random_multicontract_system(
        seed=9001, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice"
    )
    clean_graph = sample.graph.model_dump(by_alias=True, mode="json")

    c0_addr = sample.graph.contracts[0].address.lower()
    c1_addr = sample.graph.contracts[1].address.lower()
    c2_addr = sample.graph.contracts[2].address.lower()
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

    # Mock `loom-fuzz` binary asserting `--manifest`, `--fork-cache-dir`, `--lep-cache-dir`,
    # NO `--auto-topology`, strict `fork_block == B - 1`, and SINGLE batched `eval-cegis` per tx!
    invocations_log = tmp_path / "invocations.jsonl"
    mock_bin = tmp_path / "mock_loom_fuzz.py"
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, pathlib, sys
sub = sys.argv[1]
assert "--manifest" in sys.argv, f"missing --manifest: {{sys.argv}}"
assert "--auto-topology" not in sys.argv, f"unexpected --auto-topology: {{sys.argv}}"
assert "--fork-cache-dir" in sys.argv and "--lep-cache-dir" in sys.argv
mf_path = pathlib.Path(sys.argv[sys.argv.index("--manifest") + 1])
mf = json.loads(mf_path.read_text(encoding="utf-8"))
fblk = int(sys.argv[sys.argv.index("--fork-block") + 1])
fcache = pathlib.Path(sys.argv[sys.argv.index("--fork-cache-dir") + 1])
lcache = pathlib.Path(sys.argv[sys.argv.index("--lep-cache-dir") + 1])
fcache.mkdir(parents=True, exist_ok=True)
lcache.mkdir(parents=True, exist_ok=True)
(fcache / f"block_{{fblk}}.json").write_text(json.dumps({{"pinned_block": fblk}}), encoding="utf-8")
(lcache / "deadbeef.lep").write_bytes(b"LOOMEP")

addrs = [c["address"].lower() for c in mf["contracts"]]
if sub == "export-graph":
    with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"sub": sub, "fblk": fblk, "num_contracts": len(addrs), "links": mf["links"]}}) + "\\n")
    if {poison_entry!r} in addrs:
        print(json.dumps({poison_graph!r}))
    else:
        print(json.dumps({clean_graph!r}))
elif sub == "eval-cegis":
    reqs = [json.loads(line) for line in sys.stdin if line.strip()]
    with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"sub": sub, "fblk": fblk, "batch_len": len(reqs), "ids": [r["id"] for r in reqs]}}) + "\\n")
    for req in reqs:
        if req["id"] == "gt":
            out = {{
                "id": "gt",
                "verdict": "sat_confirmed",
                "reward": 1.0,
                "unsat_core": None,
                "econ_delta_wei": "2000000000000000000",
                "poc": None,
                "smt_ms": 11.2,
                "revm_ms": 0.8,
            }}
        else:
            out = {{
                "id": req["id"],
                "verdict": "unsat",
                "reward": 0.0,
                "unsat_core": {{
                    "skeleton_id": req["id"],
                    "guards": [{{
                        "step_idx": 0,
                        "contract": 0,
                        "selector": {s_c0_sink!r},
                        "guard_pc": 400,
                        "guard_id": "c0_sink_pc190_0",
                        "expr": "armed != 0 && callback_splice",
                        "reason": "ablated step caused guard failure",
                    }}],
                }},
                "econ_delta_wei": None,
                "poc": None,
                "smt_ms": 5.5,
                "revm_ms": 0.0,
            }}
        print(json.dumps(out))
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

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
            make_profit_tx("0x" + "cc" * 32, c0_addr, c1_addr, c2_addr),      # CLEAN 3-contract w/ DELEGATECALL!
        ],
        19_000_002: [
            make_profit_tx("0x" + "dd" * 32, c0_addr, c1_addr, c2_addr),      # CLEAN on resumed run!
        ],
    }

    def archive_rpc(method: str, params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "debug_traceBlockByNumber":
            return blocks_data.get(int(params[0], 16), [])
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": "0x5208", "effectiveGasPrice": "0x3b9aca00", "logs": []}
        if method == "eth_getCode":
            return "0x608060405200"
        raise ValueError(f"unexpected {method}")

    out_dir = tmp_path / "harvest_out"
    with _MockRpcServer(archive_rpc) as srv:
        rpc = RpcClient(srv.url)
        s1 = harvest_archive_range(
            rpc,
            start_block=19_000_001,
            end_block=19_000_001,
            out_dir=out_dir,
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            workers=2,
            resume=False,
        )
        assert s1.scanned_blocks == 1
        assert s1.quarantined_pre == 1
        assert s1.quarantined_post == 1
        assert s1.verified_samples == 1
        assert s1.repair_samples == 2

        s2 = harvest_archive_range(
            rpc,
            start_block=19_000_001,
            end_block=19_000_002,
            out_dir=out_dir,
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            workers=2,
            resume=True,
        )
        assert s2.scanned_blocks == 2
        assert s2.verified_samples == 2
        assert s2.repair_samples == 4

    # Verify SINGLE batched `eval-cegis` invocation per verified tx (2 verified txs => exactly 2 eval-cegis calls, each batch_len == 3)!
    invs = [json.loads(l) for l in invocations_log.read_text(encoding="utf-8").splitlines()]
    eval_invs = [i for i in invs if i["sub"] == "eval-cegis"]
    export_invs = [i for i in invs if i["sub"] == "export-graph"]
    assert len(eval_invs) == 2
    assert all(i["batch_len"] == 3 and i["ids"][0] == "gt" for i in eval_invs)
    assert {i["fblk"] for i in eval_invs} == {19_000_000, 19_000_001}
    assert all(i["num_contracts"] == 3 and len(i["links"]) >= 1 for i in export_invs)

    # Verify portable `manifest_path` recorded in `grpo_tasks.jsonl`.
    grpo_lines = [json.loads(l) for l in (out_dir / "grpo_tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(grpo_lines) == 2
    assert all(r["manifest_path"].startswith("manifests/") for r in grpo_lines)
    assert all((out_dir / r["manifest_path"]).is_file() for r in grpo_lines)

    # Verify tarball packs JSONLs + fork_cache/ + lep_cache/ + manifests/ + code_cache/ + bin!
    tar_path = tmp_path / "dataset_bundle.tar.gz"
    pack_transfer_tarball(out_dir, tar_path, include_bin=mock_bin)
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
        assert "bundle_manifest.json" in names
        assert "sft_train.jsonl" in names and "grpo_tasks.jsonl" in names
        assert "fork_cache/block_19000000.json" in names
        assert "lep_cache/deadbeef.lep" in names
        assert any(n.startswith("manifests/") and n.endswith(".json") for n in names)
        assert any(n.startswith("code_cache/") and n.endswith(".hex") for n in names)
        assert f"bin/{mock_bin.name}" in names


# =========================================================================
# 5. Systemic Lifter Abstractions: Transitive Coalition, ecrecover Filter,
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

    # 2-hop attacker wrapper (EOA -> BotProxy -> BotExec -> [victim.init, victim.withdraw, EOA])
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

    # Single-child flash-swap bot (EOA -> Bot -> Pool -> Bot.callback -> [swap, repay]) with 0 STATICCALLs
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

    # Negative control 1: public Router -> Pair -> [TokenA.transfer, TokenB.transfer]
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

    # Negative control 2: public Proxy -> DELEGATECALL Impl -> [burn, sendETH] (must NOT cross DELEGATECALL)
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
    # Minimal per-cycle topology of Cycle 1 excludes Cycle 0's pool0 & rfq!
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

    # Graph where `tok_proxy` (c2) has NO entries of its own; its `tok_impl` (c3) has ERC20 ABI entries.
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

    # Case A: Flash-swap receives WETH first (no WETH.deposit needed!), and inside callback `router`
    # calls `tok_proxy.transferFrom(bot, router, amt)` via DELEGATECALL to `tok_impl` -> auto-inserts `c2.approve(c1, MAX)`!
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
    # No spurious WETH.deposit because pool transferred WETH to bot BEFORE WETH.withdraw!
    assert SEL_WETH_DEPOSIT not in sk_src
    # Trace-derived ERC20.approve(c1, MAX) automatically inserted inside splice body right before router call!
    body = sk_dict["steps"][0]["body"]
    assert body[0]["contract"] == 2 and body[0]["selector"] == SEL_APPROVE
    assert body[0]["args"] == [{"kind": "contract", "id": 1}, {"kind": "uint", "value": MAX_APPROVE_UINT}]
    assert body[1]["contract"] == 1 and body[1]["selector"] == "0xa515366a"
    # Single canonical principal (`callback`) used consistently.
    assert "attacker" not in sk_src and "callback" in sk_src

    # Case B: Capital-funded sequence spending WETH at step index 2 (past old `steps[:2]` cutoff!)
    # MUST causally prepend `WETH.deposit{value=?v0}()`.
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
    # Proxy ABI inheritance gave `tok_proxy.transfer` exact 2-arg layout (c0, ?x0)!
    assert sk_cap_dict["steps"][1]["contract"] == 2 and len(sk_cap_dict["steps"][1]["args"]) == 2
    assert "callback" not in sk_cap_src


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
