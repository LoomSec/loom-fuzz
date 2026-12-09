"""Unit & integration tests for standalone Archive Node Harvester (`harvest_archive.py`)."""

from __future__ import annotations

import http.server
import json
import stat
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from typing import Any, Callable

from loom_synth.grammar import parse_skeleton, validate_against_graph
from loom_synth.harvest_archive import (
    TRANSFER_TOPIC0,
    WETH_MAINNET,
    RpcClient,
    abstract_call_tree_to_lambda_evm,
    analyze_tx_value_extraction,
    generate_ablated_skeletons,
    harvest_archive_range,
    pack_transfer_tarball,
    parse_geth_call_tracer_block,
    parse_parity_trace_block,
    probe_archive_node,
)
from loom_synth.sample_mainnet_rl import QuarantineIndex
from loom_synth.schema import ExportedGraph
from loom_synth.synth_data import generate_random_multicontract_system


class _MockRpcServer:
    """Thread-backed loopback HTTP JSON-RPC server for deterministic offline tests."""

    def __init__(self, handler_fn: Callable[[str, list[Any], dict[str, str]], Any]) -> None:
        self.handler_fn = handler_fn
        self.received_auth_headers: list[str] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                auth = self.headers.get("Authorization", "")
                outer.received_auth_headers.append(auth)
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
# 1. `--probe` Capability Detection (Geth, Parity, Bearer Key, Standalone CLI)
# =========================================================================


def test_probe_detects_geth_and_parity_and_runs_standalone_cli() -> None:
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
        assert report.storage_at_ms >= 0.0 and report.get_logs_ms >= 0.0
        assert all(h == "Bearer secret-token" for h in srv.received_auth_headers)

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
# 2. Geth callTracer & Parity trace_block -> Value Filter -> λ_EVM Splice
# =========================================================================


def test_geth_and_parity_multicontract_callback_tree_lifts_to_valid_splice() -> None:
    sample = generate_random_multicontract_system(
        seed=4242, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice"
    )
    graph = sample.graph
    graph_dict = graph.model_dump(by_alias=True)

    c0_addr = graph.contracts[0].address.lower()
    c1_addr = graph.contracts[1].address.lower()
    s_c0_arm = graph.contracts[0].entries[0].selector
    s_c0_sink = graph.contracts[0].entries[1].selector
    s_c1_step = graph.contracts[1].entries[0].selector
    # Find the callback-bearing hook entry on c1 (3rd entry in dag_callback_splice).
    s_c1_hook = graph.contracts[1].entries[2].selector

    eoa = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    atk_helper = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    tx_hash = "0x" + "12" * 32

    cd_c1_step = s_c1_step + _pad_word_addr(atk_helper) + _pad_word_u256(500)
    cd_c0_arm = s_c0_arm + _pad_word_addr(atk_helper)
    cd_c1_hook = s_c1_hook + _pad_word_u256(100)
    cd_c0_sink = s_c0_sink + _pad_word_u256(7) + _pad_word_addr(atk_helper) + _pad_word_u256(0x60)

    # 2a. Geth `debug_traceBlockByNumber` (callTracer) tree with nested callback re-entry!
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

    # 2b. Identical transaction encoded as Parity/Erigon flat `trace_block` array!
    parity_raw = [
        {
            "transactionHash": tx_hash,
            "type": "call",
            "traceAddress": [],
            "action": {"callType": "call", "from": eoa, "to": atk_helper, "input": "0xdeadbeef", "value": "0x0"},
        },
        {
            "transactionHash": tx_hash,
            "type": "call",
            "traceAddress": [0],
            "action": {"callType": "call", "from": atk_helper, "to": c1_addr, "input": cd_c1_step, "value": "0x0"},
        },
        {
            "transactionHash": tx_hash,
            "type": "call",
            "traceAddress": [1],
            "action": {"callType": "call", "from": atk_helper, "to": c0_addr, "input": cd_c0_arm, "value": "0x0"},
        },
        {
            "transactionHash": tx_hash,
            "type": "call",
            "traceAddress": [2],
            "action": {"callType": "call", "from": atk_helper, "to": c1_addr, "input": cd_c1_hook, "value": "0x0"},
        },
        {
            "transactionHash": tx_hash,
            "type": "call",
            "traceAddress": [2, 0],
            "action": {
                "callType": "call",
                "from": c1_addr,
                "to": atk_helper,
                "input": "0x",
                "value": hex(2 * 10**18),
            },
        },
        {
            "transactionHash": tx_hash,
            "type": "call",
            "traceAddress": [2, 0, 0],
            "action": {"callType": "call", "from": atk_helper, "to": c0_addr, "input": cd_c0_sink, "value": "0x0"},
        },
    ]

    receipt = {
        "gasUsed": hex(200_000),
        "effectiveGasPrice": hex(20 * 10**9),  # 0.004 ETH gas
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
    assert len(geth_txs) == 1 and len(parity_txs) == 1

    for tx in (geth_txs[0], parity_txs[0]):
        val = analyze_tx_value_extraction(tx, receipt=receipt, min_contracts=2)
        assert val.is_multi_contract_value_extracting is True
        assert val.eth_delta_wei > 10**18
        assert val.token_deltas["WETH"] == 5 * 10**18

        sk_src, sk_dict = abstract_call_tree_to_lambda_evm(
            tx.root,
            graph_dict,
            attacker_addrs={eoa, atk_helper},
        )
        assert "splice(" in sk_src
        assert len(sk_dict["steps"]) == 3
        assert sk_dict["steps"][2]["kind"] == "splice"
        assert sk_dict["steps"][2]["body"][0]["kind"] == "call"
        assert sk_dict["steps"][2]["body"][0]["contract"] == 0

        # Strictly validate lifted skeleton through official λ_EVM parser & ExportedGraph validator!
        prog = parse_skeleton(sk_src)
        assert validate_against_graph(prog, ExportedGraph.model_validate(graph_dict)) == []

        # Ablation must produce both flattened splice and dropped-setup-step candidates.
        ablated = generate_ablated_skeletons(sk_dict)
        names = {n for n, _ in ablated}
        assert "flatten_splice_2" in names
        assert "drop_step_0" in names


# =========================================================================
# 3. End-to-End Resumable Harvest, Quarantine, Block B-1 Snap & Tarball
# =========================================================================


def test_resumable_archive_harvest_quarantine_repairs_and_tarball(tmp_path: Path) -> None:
    sample = generate_random_multicontract_system(
        seed=9001, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice"
    )
    clean_graph = sample.graph.model_dump(by_alias=True, mode="json")

    c0_addr = sample.graph.contracts[0].address.lower()
    c1_addr = sample.graph.contracts[1].address.lower()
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
    gt_file.write_text(
        json.dumps([{"address": dhl_victim, "peers": [dhl_1hop_peer]}]),
        encoding="utf-8",
    )
    quarantine = QuarantineIndex.from_paths([gt_file], load_manifests=True)

    # Mock `loom-fuzz` binary supporting BOTH `export-graph` and `eval-cegis` and verifying `--fork-block == B - 1`.
    fork_blocks_seen_log = tmp_path / "fork_blocks.log"
    mock_bin = tmp_path / "mock_loom_fuzz.py"
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, sys
sub = sys.argv[1]
addr = sys.argv[sys.argv.index("--contract-addr") + 1].lower()
fblk = int(sys.argv[sys.argv.index("--fork-block") + 1])
with open({str(fork_blocks_seen_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(f"{{sub}}:{{addr}}:{{fblk}}\\n")
if sub == "export-graph":
    if addr == {poison_entry!r}:
        print(json.dumps({poison_graph!r}))
    else:
        print(json.dumps({clean_graph!r}))
elif sub == "eval-cegis":
    for line in sys.stdin:
        req = json.loads(line)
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

    def make_profit_tx(tx_hash: str, target0: str, target1: str) -> dict[str, Any]:
        return {
            "txHash": tx_hash,
            "result": {
                "type": "CALL",
                "from": eoa,
                "to": atk,
                "input": "0x11223344",
                "value": "0x0",
                "calls": [
                    {"type": "CALL", "from": atk, "to": target1, "input": s_c1_step + _pad_word_addr(atk) + _pad_word_u256(10), "value": "0x0"},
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

    tx_q_pre = "0x" + "aa" * 32
    tx_q_post = "0x" + "bb" * 32
    tx_clean_1 = "0x" + "cc" * 32
    tx_clean_2 = "0x" + "dd" * 32

    blocks_data: dict[int, list[dict[str, Any]]] = {
        19_000_001: [
            make_profit_tx(tx_q_pre, dhl_victim, c1_addr),      # blocked pre-export
            make_profit_tx(tx_q_post, c0_addr, poison_entry),   # blocked post-export (1-hop peer!)
            make_profit_tx(tx_clean_1, c0_addr, c1_addr),       # CLEAN -> verified + repaired!
        ],
        19_000_002: [
            make_profit_tx(tx_clean_2, c0_addr, c1_addr),       # CLEAN on resumed run!
        ],
    }

    def archive_rpc(method: str, params: list[Any], _headers: dict[str, str]) -> Any:
        if method == "debug_traceBlockByNumber":
            blk = int(params[0], 16)
            return blocks_data.get(blk, [])
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": "0x5208", "effectiveGasPrice": "0x3b9aca00", "logs": []}
        raise ValueError(f"unexpected {method}")

    out_dir = tmp_path / "harvest_out"
    with _MockRpcServer(archive_rpc) as srv:
        rpc = RpcClient(srv.url)

        # Pass 1: scan block 19_000_001 only.
        s1 = harvest_archive_range(
            rpc,
            start_block=19_000_001,
            end_block=19_000_001,
            out_dir=out_dir,
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            resume=False,
        )
        assert s1.scanned_blocks == 1
        assert s1.quarantined_pre == 1
        assert s1.quarantined_post == 1
        assert s1.verified_samples == 1
        assert s1.repair_samples == 2  # flatten_splice + drop_step_0

        # Pass 2: resume over [19_000_001, 19_000_002] -> must skip 19_000_001 and harvest 19_000_002.
        s2 = harvest_archive_range(
            rpc,
            start_block=19_000_001,
            end_block=19_000_002,
            out_dir=out_dir,
            loom_fuzz_bin=mock_bin,
            quarantine=quarantine,
            tracer="geth",
            max_samples=10,
            resume=True,
        )
        assert s2.scanned_blocks == 2
        assert s2.last_processed_block == 19_000_002
        assert s2.verified_samples == 2
        assert s2.repair_samples == 4

    # Verify strict `fork_block == B - 1` snap across all export-graph and eval-cegis calls!
    logged = fork_blocks_seen_log.read_text(encoding="utf-8").splitlines()
    assert any(l.endswith(":19000000") for l in logged)
    assert any(l.endswith(":19000001") for l in logged)
    assert not any(l.endswith(":19000002") for l in logged)

    sft_lines = [json.loads(l) for l in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    grpo_lines = [json.loads(l) for l in (out_dir / "grpo_tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(grpo_lines) == 2
    assert sum(1 for r in sft_lines if r["kind"] == "direct") == 2
    assert sum(1 for r in sft_lines if r["kind"] == "cegis_repair") == 4
    assert all(len(r["unsat_history"]) == 1 for r in sft_lines if r["kind"] == "cegis_repair")

    # Verify offline transfer tarball packaging (JSONLs + checkpoint + SHA256 manifest + binary).
    tar_path = tmp_path / "dataset_bundle.tar.gz"
    pack_transfer_tarball(out_dir, tar_path, include_bin=mock_bin)
    assert tar_path.is_file()
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
        assert {
            "bundle_manifest.json",
            "sft_train.jsonl",
            "grpo_tasks.jsonl",
            "checkpoint.json",
            f"bin/{mock_bin.name}",
        }.issubset(names)
        mf = json.loads(tar.extractfile("bundle_manifest.json").read().decode("utf-8"))
        assert mf["format"] == "loom-synth-dataset-bundle@1"
        assert mf["files"]["sft_train.jsonl"]["records"] == 6
        assert mf["files"]["grpo_tasks.jsonl"]["records"] == 2
        assert len(mf["files"]["sft_train.jsonl"]["sha256"]) == 64
