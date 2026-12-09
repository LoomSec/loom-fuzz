"""Comprehensive unit & integration tests for Loom-Synth v0.3 (`python/loom_synth/`)."""

from __future__ import annotations

import ast
import inspect
import json
import random
import stat
import sys
import tempfile
import unittest
from pathlib import Path

_PY_ROOT = str(Path(__file__).resolve().parents[2])
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

import numpy as np

try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI_CLIENT = True
except ImportError:
    HAS_FASTAPI_CLIENT = False
    TestClient = None  # type: ignore[assignment,misc]

from loom_synth.grammar import (
    LambdaEvmGrammarMask,
    SkeletonParseError,
    SkeletonProgram,
    is_valid_lambda_evm_prefix,
    parse_skeleton,
    validate_against_graph,
)
from loom_synth.model import (
    DEFAULT_BACKBONE_7B,
    HAS_TORCH,
    SMOKE_BACKBONE_3B,
    LoomSynthConfig,
    build_cegis_prompt,
    featurize_exported_graph,
    numpy_graphormer_encode,
)
from loom_synth.sample_mainnet_rl import (
    DEFAULT_GROUNDTRUTH_PATH,
    QuarantineIndex,
    build_export_graph_command,
    harvest_mainnet_rl_tasks,
)
from loom_synth.schema import (
    EdgeKind,
    EvalCegisRequest,
    ExportedGraph,
    NodeKind,
    ProposeRequest,
    ProposeResponse,
)
from loom_synth.server import create_app, resolve_server_config
from loom_synth.synth_data import (
    ARCHETYPES,
    apply_lep_perturbations,
    compile_solidity_bundle,
    compile_solidity_runtime,
    find_solc_binary,
    generate_random_multicontract_system,
    generate_sft_dataset,
    generate_synthetic_sample,
    hindsight_relabel_trace,
    mutate_solidity_source,
    perturb_callback_commutator_flip,
    perturb_guard_drop,
    perturb_w0_reserve_imbalance,
    selector_hex,
)
from loom_synth.train_grpo import build_eval_cegis_command, compute_grpo_advantages, evaluate_cegis_batch
from loom_synth.train_sft import find_latest_checkpoint, resolve_sft_config

PKG_ROOT = Path(__file__).resolve().parent.parent


# =========================================================================
# 1. Grammar, Wire Schema (§7.2), Validation & Token Masking
# =========================================================================


def test_grammar_roundtrip_all_constructs_and_wire_schema() -> None:
    src = """
    call(c1, 0x095ea7b3, [c0, ?x0]);
    let r0 = ret(0);
    let r1 = log(0, 0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef, 1);
    splice(c0.0x43a0d066@0 <= [call(c0, 0x2e1a7d4d, [r0, ?x2])], args=[?x1], value=?v1);
    warp(?dt0);
    roll(1)
    """
    prog = parse_skeleton(src)
    assert len(prog.steps) == 6

    goal = {"kind": "econ", "min_profit_wei": "10000000000000000"}
    wire = prog.to_json_dict(goal=goal)
    assert wire["goal"] == goal
    assert wire["steps"][0]["kind"] == "call"
    assert wire["steps"][0]["args"][0] == {"kind": "contract", "id": 0}
    assert wire["steps"][0]["args"][1] == {"kind": "hole", "name": "x0"}
    assert wire["steps"][1] == {"kind": "let", "name": "r0", "source": {"kind": "ret", "step": 0}}
    assert wire["steps"][2]["source"]["kind"] == "log"
    assert wire["steps"][3]["kind"] == "splice"
    assert wire["steps"][3]["call_site"] == 0
    assert wire["steps"][3]["body"][0]["kind"] == "call"
    assert wire["steps"][4] == {"kind": "warp", "delta": {"kind": "hole", "name": "dt0"}}
    assert wire["steps"][5] == {"kind": "roll", "delta": {"kind": "uint", "value": "1"}}

    from_json = SkeletonProgram.from_json_dict(wire)
    assert from_json == prog
    reparsed = parse_skeleton(prog.to_source())
    assert reparsed == prog


def test_grammar_rejects_malformed_skeletons() -> None:
    bad_cases = [
        "",
        "call(c0, 0x1234, [])",
        "exploit(c0, 0x12345678, [])",
        "let call = ret(0)",
        "splice(c0.0x12345678 <= [])",
    ]
    for bad in bad_cases:
        try:
            parse_skeleton(bad)
        except SkeletonParseError:
            pass
        else:
            raise AssertionError(f"expected SkeletonParseError for {bad!r}")


def test_validate_against_graph_catches_arity_undefined_var_and_bad_callsite() -> None:
    sample = generate_random_multicontract_system(seed=77, min_contracts=3, max_contracts=3, mechanism_hint="dag_callback_splice")
    gt_prog = parse_skeleton(sample.ground_truth_skeleton)
    assert validate_against_graph(gt_prog, sample.graph) == []

    # Wrong arg arity + undefined let ref + nonexistent call_site 9 on c1.
    s_c1 = sample.graph.contracts[1].entries[0].selector
    bad_prog = parse_skeleton(
        f"call(c1, {s_c1}, [r_undef]);\nsplice(c1.{s_c1}@9 <= [call(c1, {s_c1}, [attacker, ?x])])"
    )
    errs = validate_against_graph(bad_prog, sample.graph)
    assert any("expected 2 args" in e for e in errs)
    assert any("undefined let variable" in e for e in errs)
    assert any("unknown call_site" in e for e in errs)


class _DummyTokenizer:
    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.eos_token_id = 0
        self.vocab_size = len(pieces)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i == self.eos_token_id:
                continue
            out.append(self.pieces[i])
        return "".join(out)


def test_token_level_grammar_mask_blocks_illegal_continuations_and_premature_eos() -> None:
    tok = _DummyTokenizer(["<eos>", "call(", "c0, 0xa9059cbb, [?x0])", "DROP TABLE;", ")))", "; warp(1)"])
    mask = LambdaEvmGrammarMask(tok, eos_token_id=0, prompt_len=0)

    allowed_empty = set(mask.allowed_token_ids(""))
    assert 1 in allowed_empty
    assert 0 not in allowed_empty
    assert 4 not in allowed_empty

    complete = "call(c0, 0xa9059cbb, [?x0])"
    allowed_done = set(mask.allowed_token_ids(complete))
    assert 0 in allowed_done
    assert 5 in allowed_done
    assert 4 not in allowed_done
    assert is_valid_lambda_evm_prefix("call(c0, 0xa9059cbb, [")
    assert not is_valid_lambda_evm_prefix("call(c0))")

    scores = np.zeros((1, tok.vocab_size), dtype=np.float32)
    input_ids = np.array([[1]], dtype=np.int64)
    masked = mask(input_ids, scores.copy())
    assert masked[0, 0] == float("-inf")
    assert masked[0, 2] == 0.0
    assert masked[0, 4] == float("-inf")


# =========================================================================
# 2. 7B-BF16 / RTX-4090-FP8 / L4-3B Presets & Checkpoint Resume
# =========================================================================


def test_production_7b_defaults_rtx4090_fp8_and_smoke_3b_presets(tmp_path: Path) -> None:
    # Default production config: Qwen2.5-Coder-7B-Instruct, BF16, LoRA r=64/alpha=128, 6-layer d=512 Graphormer.
    prod = LoomSynthConfig()
    assert prod.preset == "prod-7b-a100"
    assert prod.backbone_name == DEFAULT_BACKBONE_7B
    assert prod.lora_r == 64
    assert prod.lora_alpha == 128
    assert prod.graph_layers == 6
    assert prod.graph_d_model == 512
    assert prod.num_soft_tokens == 64
    assert prod.dtype == "bf16"
    assert prod.default_batch_g == 8

    # RTX 4090 FP8 preset + server config resolver.
    rtx = resolve_server_config(preset="rtx4090-7b-fp8", dtype="fp8", batch_g=16)
    assert rtx.backbone_name == DEFAULT_BACKBONE_7B
    assert rtx.dtype == "fp8"
    assert rtx.default_batch_g == 16
    assert rtx.graph_layers == 6 and rtx.graph_d_model == 512

    # Smoke 3B L4 preset (~20 CU phase).
    smoke = resolve_sft_config(preset="smoke-3b-l4")
    assert smoke.backbone_name == SMOKE_BACKBONE_3B
    assert smoke.lora_r == 32 and smoke.lora_alpha == 64
    assert smoke.graph_layers == 4 and smoke.graph_d_model == 256
    assert smoke.num_soft_tokens == 32

    # Save / reload round-trip and auto-resume latest checkpoint discovery.
    (tmp_path / "ckpt-50").mkdir()
    (tmp_path / "ckpt-250").mkdir()
    (tmp_path / "ckpt-100").mkdir()
    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "ckpt-250"
    prod.save(latest / "config.json")
    reloaded = LoomSynthConfig.load(latest / "config.json")
    assert reloaded == prod


# =========================================================================
# 3. Graphormer Featurization, Permutation Equivariance & UNSAT Core Injection
# =========================================================================


def test_graphormer_strict_permutation_invariance_and_unsat_sensitivity() -> None:
    sample = generate_random_multicontract_system(seed=123, min_contracts=4, max_contracts=4)
    graph = sample.graph
    assert len(graph.contracts) == 4

    rng = random.Random(999)
    shuffled_nodes = list(graph.nodes)
    rng.shuffle(shuffled_nodes)
    shuffled_edges = list(graph.edges)
    rng.shuffle(shuffled_edges)
    perm_graph = ExportedGraph(
        fork_block=graph.fork_block,
        contracts=graph.contracts,
        nodes=shuffled_nodes,
        edges=shuffled_edges,
    )

    t_orig = featurize_exported_graph(graph, [])
    t_perm = featurize_exported_graph(perm_graph, [])

    emb_orig = numpy_graphormer_encode(t_orig, d_model=64, num_heads=4, num_soft_tokens=8, seed=7)
    emb_perm = numpy_graphormer_encode(t_perm, d_model=64, num_heads=4, num_soft_tokens=8, seed=7)
    assert emb_orig.shape == (8, 64)
    np.testing.assert_allclose(emb_orig, emb_perm, atol=1e-5, rtol=1e-5)

    t_unsat = featurize_exported_graph(graph, [sample.repair_unsat_core])
    assert float(t_unsat.unsat_flags.max()) > 0.5
    emb_unsat = numpy_graphormer_encode(t_unsat, d_model=64, num_heads=4, num_soft_tokens=8, seed=7)
    assert float(np.abs(emb_unsat - emb_orig).max()) > 1e-4

    prompt = build_cegis_prompt(graph, sample.goal, [sample.repair_unsat_core])
    assert "COMPACT .lep TRANSITION OPERATORS" in prompt
    assert "PRIOR SMT MINIMAL UNSAT CORES" in prompt
    assert "c3:" in prompt  # multi-contract prompt includes all 4 contracts c0..c3


def test_torch_lep_graph_encoder_forward_and_permutation_invariance() -> None:
    if not HAS_TORCH:
        raise unittest.SkipTest("PyTorch not installed on CPU host")
    import torch
    from loom_synth.model import LepGraphEncoder

    sample = generate_random_multicontract_system(seed=55, min_contracts=3, max_contracts=3)
    cfg = LoomSynthConfig(graph_d_model=32, graph_heads=4, graph_layers=2, num_soft_tokens=8, llm_hidden_dim=64)
    enc = LepGraphEncoder(cfg).eval()
    with torch.no_grad():
        out1 = enc.encode_exported(sample.graph, [sample.repair_unsat_core])
        rev_graph = ExportedGraph(
            contracts=sample.graph.contracts,
            nodes=list(reversed(sample.graph.nodes)),
            edges=list(reversed(sample.graph.edges)),
        )
        out2 = enc.encode_exported(rev_graph, [sample.repair_unsat_core])
    assert tuple(out1.shape) == (1, 8, 64)
    assert torch.allclose(out1, out2, atol=1e-4)


# =========================================================================
# 4. Protocol-Agnostic Multi-Contract Data Factory, Perturbations, HER & solc
# =========================================================================


def test_grammar_driven_multicontract_generator_and_sft_jsonl(tmp_path: Path) -> None:
    assert selector_hex("transfer(address,uint256)") == "0xa9059cbb"
    assert selector_hex("transferFrom(address,address,uint256)") == "0x23b872dd"

    for k in (2, 3, 4, 5, 6):
        sample = generate_random_multicontract_system(seed=500 + k, min_contracts=k, max_contracts=k)
        assert len(sample.graph.contracts) == k
        assert len(sample.contract_names) == k
        assert any(e.kind == EdgeKind.INTER_CONTRACT_CALL for e in sample.graph.edges)
        prog = parse_skeleton(sample.ground_truth_skeleton)
        assert validate_against_graph(prog, sample.graph) == []
        assert len(sample.repair_unsat_core.guards) >= 1

    out_jsonl = tmp_path / "synth_sft.jsonl"
    written = generate_sft_dataset(out_jsonl, count=14, seed=42, include_repairs=True, min_contracts=2, max_contracts=6)
    assert written == 28
    lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert sum(1 for r in lines if r["kind"] == "direct") == 14
    assert sum(1 for r in lines if r["kind"] == "cegis_repair") == 14
    assert all(2 <= r["num_contracts"] <= 6 for r in lines)


def test_protocol_agnostic_lep_perturbations_her_and_structural_mutator() -> None:
    sample = generate_random_multicontract_system(
        seed=303, min_contracts=4, max_contracts=4, mechanism_hint="dag_callback_splice"
    )
    g = sample.graph

    # 1. Guard Drop perturbation removes a GUARD node + GUARD_OF edge on ANY ExportedGraph.
    gd = perturb_guard_drop(g, seed=1)
    assert gd is not None and gd.perturbation == "guard_drop"
    orig_guards = sum(1 for n in g.nodes if n.kind == NodeKind.GUARD)
    new_guards = sum(1 for n in gd.graph.nodes if n.kind == NodeKind.GUARD)
    assert new_guards == orig_guards - 1

    # 2. Callback Commutator Flip creates/preserves CALLBACK_SPLIT_PRE + CALLBACK_SPLIT_POST around a CALL_SITE.
    cf = perturb_callback_commutator_flip(g, seed=2)
    assert cf is not None and cf.perturbation == "callback_commutator_flip"
    assert any(e.kind == EdgeKind.CALLBACK_SPLIT_POST for e in cf.graph.edges)

    # 3. W_0 Reserve Imbalance perturbs SLOT_ROOT features & sets econ goal.
    wi = perturb_w0_reserve_imbalance(g, seed=3)
    assert wi is not None and wi.perturbation == "w0_reserve_imbalance"
    assert wi.goal.kind == "econ"
    assert len(wi.metadata["perturbed_slots"]) >= 1

    all_perts = apply_lep_perturbations(g, seed=10)
    assert {p.perturbation for p in all_perts} == {
        "guard_drop",
        "callback_commutator_flip",
        "w0_reserve_imbalance",
    }

    # 4. Hindsight Experience Relabeling (HER) converts multi-contract trace + prior UNSAT cores to SFT/repair records.
    her_econ = hindsight_relabel_trace(
        "trace_1",
        g,
        sample.ground_truth_skeleton,
        achieved_econ_delta_wei=4_000_000_000_000_000,
        prior_unsat_cores=[sample.repair_unsat_core],
    )
    assert len(her_econ) == 2
    assert her_econ[0]["kind"] == "direct" and her_econ[0]["goal"]["kind"] == "econ"
    assert her_econ[1]["kind"] == "cegis_repair" and len(her_econ[1]["unsat_history"]) == 1

    her_pc = hindsight_relabel_trace(
        "trace_2",
        g,
        sample.ground_truth_skeleton,
        achieved_contract=0,
        achieved_selector=g.contracts[0].entries[1].selector,
        achieved_pcs=[0x210],
    )
    assert len(her_pc) == 1 and her_pc[0]["goal"]["kind"] == "loom_hit"

    # 5. Structural Solidity bug-injection mutator (protocol-agnostic).
    sol_src = """
    contract GenericVault {
        mapping(address => uint256) public bal;
        modifier onlyAdmin() { _; }
        function act(uint256 amt) external onlyAdmin {
            require(bal[msg.sender] >= amt, "low");
            bal[msg.sender] -= amt;
            (bool ok, ) = msg.sender.call{value: amt}("");
            require(ok, "fail");
        }
    }
    """
    m_guard, ch_guard = mutate_solidity_source(sol_src, "drop_guard", seed=0)
    assert ch_guard and "[mutated: guard dropped]" in m_guard
    m_cei, ch_cei = mutate_solidity_source(sol_src, "flip_cei", seed=0)
    assert ch_cei and m_cei.index(".call{value: amt}") < m_cei.index("bal[msg.sender] -= amt;")
    m_mod, ch_mod = mutate_solidity_source(sol_src, "drop_modifier", seed=0)
    assert ch_mod and "external onlyAdmin" not in m_mod
    m_cmp, ch_cmp = mutate_solidity_source(sol_src, "relax_comparison", seed=0)
    assert ch_cmp and "<=" in m_cmp


def test_multicontract_3_and_4_contract_bundles_compile_with_real_solc() -> None:
    if find_solc_binary() is None:
        raise unittest.SkipTest("no working solc >=0.8.19 found")
    for idx, k in enumerate((3, 4)):
        arch = ARCHETYPES[idx % len(ARCHETYPES)]
        sample = generate_random_multicontract_system(seed=2026 + idx, min_contracts=k, max_contracts=k, mechanism_hint=arch)
        bytecodes = compile_solidity_bundle(sample.solidity_source, sample.contract_names)
        assert len(bytecodes) == k
        for cname, rt_hex in bytecodes.items():
            assert rt_hex.startswith("0x") and len(rt_hex) > 100, f"bad bytecode for {cname}"
    # Also verify single-contract helper on c0.
    s0 = generate_synthetic_sample("dag_delegatecall_gate", seed=3000, min_contracts=3, max_contracts=3)
    rt0 = compile_solidity_runtime(s0.solidity_source, s0.contract_name)
    assert rt0.startswith("0x") and len(rt0) > 100


# =========================================================================
# 5. Zero-Leakage Mainnet Harvester & DeFiHackLabs Quarantine Filtering
# =========================================================================


def test_quarantine_blocks_dhl_addresses_deployers_codehashes_and_1hop_peers(tmp_path: Path) -> None:
    # 1. Verify live `/tmp/loom-gt/all_groundtruth.json` ingestion if available on host.
    if DEFAULT_GROUNDTRUTH_PATH.is_file():
        live_q = QuarantineIndex.from_paths([DEFAULT_GROUNDTRUTH_PATH], load_manifests=True)
        assert "0xf91546835f756da0c10cfa0cda95b15577b84aa7" in live_q.addresses  # SpankChain
        assert "0x46a8b25053a9cf565e3032a4e9348281eda7cc5f3837a3613aea7a3dd9b9d3c2" in live_q.codehashes

    # 2. Build synthetic groundtruth + manifest with 1-hop peer & mock `loom-fuzz export-graph`.
    dhl_addr = "0x1111111111111111111111111111111111111111"
    dhl_deployer = "0x2222222222222222222222222222222222222222"
    dhl_peer = "0x3333333333333333333333333333333333333333"
    dhl_codehash = "0x" + "aa" * 32

    manifest_file = tmp_path / "deployment.json"
    manifest_file.write_text(
        json.dumps(
            {
                "contracts": [{"address": dhl_addr, "shard": f"shards/aa/{'aa' * 32}.lep", "role": "victim"}],
                "links": [{"from": dhl_addr, "to": dhl_peer}],
            }
        ),
        encoding="utf-8",
    )
    gt_file = tmp_path / "gt.json"
    gt_file.write_text(
        json.dumps([{"address": dhl_addr, "deployer": dhl_deployer, "manifest_path": str(manifest_file)}]),
        encoding="utf-8",
    )
    quarantine = QuarantineIndex.from_paths([gt_file], load_manifests=True)
    assert dhl_addr in quarantine.addresses
    assert dhl_deployer in quarantine.deployers
    assert dhl_peer in quarantine.addresses
    assert dhl_codehash in quarantine.codehashes

    # Clean 3-contract graph vs poisoned 3-contract graph (contains quarantined 1-hop peer).
    clean_sample = generate_random_multicontract_system(seed=808, min_contracts=3, max_contracts=3)
    poisoned_graph = clean_sample.graph.model_copy(deep=True)
    poisoned_graph.contracts[2].address = dhl_peer  # 1-hop peer matches DeFiHackLabs!

    clean_addr = "0x9999999999999999999999999999999999999999"
    poison_host_addr = "0x8888888888888888888888888888888888888888"

    mock_bin = tmp_path / "mock_loom_fuzz.py"
    mock_bin.write_text(
        f"""#!{sys.executable}
import json, sys
addr = sys.argv[sys.argv.index("--contract-addr") + 1].lower()
if addr == "{poison_host_addr}":
    print({poisoned_graph.model_dump_json(by_alias=True)!r})
else:
    print({clean_sample.graph.model_dump_json(by_alias=True)!r})
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    candidates = [
        {"address": dhl_addr, "fork_block": 19000000},  # blocked pre: victim addr
        {"address": "0x7777777777777777777777777777777777777777", "deployer": dhl_deployer, "fork_block": 19000000},  # blocked pre: deployer
        {"address": "0x6666666666666666666666666666666666666666", "codehash": dhl_codehash, "fork_block": 19000000},  # blocked pre: codehash
        {"address": poison_host_addr, "fork_block": 19000000},  # blocked post: 1-hop peer in exported graph!
        {"address": clean_addr, "fork_block": 19000000},  # CLEAN 3-contract topology -> written!
    ]

    cmd = build_export_graph_command(mock_bin, clean_addr, 19000000, rpc_url="http://127.0.0.1:8545")
    assert "--contract-addr" in cmd and "--fork" in cmd and "--fork-block" in cmd and "--auto-topology" in cmd

    out_tasks = tmp_path / "mainnet_rl.jsonl"
    out_pert = tmp_path / "mainnet_pert.jsonl"
    report = harvest_mainnet_rl_tasks(
        candidates=candidates,
        quarantine=quarantine,
        out_jsonl=out_tasks,
        loom_fuzz_bin=mock_bin,
        min_contracts=2,
        out_perturbed_jsonl=out_pert,
    )
    assert report.total_candidates == 5
    assert report.quarantined_pre == 3
    assert report.quarantined_post_1hop == 1
    assert report.written_tasks == 1
    assert report.written_perturbations >= 2

    tasks = [json.loads(l) for l in out_tasks.read_text(encoding="utf-8").splitlines()]
    assert len(tasks) == 1 and tasks[0]["address"] == clean_addr and tasks[0]["num_contracts"] == 3


# =========================================================================
# 6. FastAPI GPU Server Schema & Endpoint Verification
# =========================================================================


class _MockProposer:
    model_name = DEFAULT_BACKBONE_7B
    device_name = "cuda:0-rtx4090-mock"
    dtype_mode = "fp8"
    default_batch_g = 8

    def __init__(self, valid_src: str) -> None:
        self.valid_src = valid_src
        self.last_batch_g = 0

    def cache_size(self) -> int:
        return 1

    def propose_batch(self, req: ProposeRequest) -> ProposeResponse:
        self.last_batch_g = req.batch_g
        prog = parse_skeleton(self.valid_src)
        return ProposeResponse(
            skeletons=[prog.to_json_dict(goal=req.goal.model_dump(exclude_none=True)), {"invalid": True}],
            skeleton_sources=[self.valid_src, "not_valid_syntax(("],
            logprobs=[-1.25, -9.99],
            latency_ms=4.2,
        )


def test_fastapi_server_health_fp8_batch_cap_and_propose_contract() -> None:
    if not HAS_FASTAPI_CLIENT or TestClient is None:
        raise unittest.SkipTest("FastAPI TestClient not installed on CPU host")
    sample = generate_random_multicontract_system(seed=7, min_contracts=3, max_contracts=3)
    proposer = _MockProposer(sample.ground_truth_skeleton)
    app = create_app(proposer, max_batch_g=16)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["model_name"] == DEFAULT_BACKBONE_7B
    assert body["dtype"] == "fp8"
    assert body["default_batch_g"] == 8
    assert body["max_batch_g"] == 16

    req_body = {
        "graph": sample.graph.model_dump(by_alias=True),
        "goal": sample.goal.model_dump(exclude_none=True),
        "unsat_history": [sample.repair_unsat_core.model_dump()],
        "batch_g": 24,  # exceeds max_batch_g=16 -> capped cleanly
        "temperature": 0.7,
    }
    resp = client.post("/propose", json=req_body)
    assert resp.status_code == 200
    assert proposer.last_batch_g == 16
    data = resp.json()
    assert len(data["skeletons"]) == 1  # malformed skeleton filtered out
    assert data["logprobs"] == [-1.25]


# =========================================================================
# 7. GRPO Advantage Math, eval-cegis Wire Protocol & 4-Phase Colab Notebook
# =========================================================================


def test_grpo_advantages_and_zero_variance_fp_protection() -> None:
    assert compute_grpo_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_grpo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]

    adv = compute_grpo_advantages([1.0, 0.0, 0.0, 0.0])
    assert adv[0] > 1.5
    assert all(a < 0.0 for a in adv[1:])
    assert abs(sum(adv)) < 1e-5

    # Live RPC mode: includes --fork --fork-block --fork-url.
    cmd_live = build_eval_cegis_command(
        Path("target/release/loom-fuzz"),
        {"address": "0x1234", "rpc_url": "http://127.0.0.1:8545", "fork_block": 19000000},
    )
    assert cmd_live[:2] == ["target/release/loom-fuzz", "eval-cegis"]
    assert "--fork" in cmd_live and "--fork-url" in cmd_live and "--fork-block" in cmd_live

    # Offline Colab mode: NO rpc_url required! Uses --manifest + --fork + --fork-block + --fork-cache-dir + --lep-cache-dir.
    cmd_offline = build_eval_cegis_command(
        Path("/drive/bin/loom-fuzz"),
        {
            "address": "0x1234",
            "manifest_path": "manifests/sample_1.json",
            "fork_block": 18500000,
        },
        fork_cache_dir=Path("/drive/fork_cache"),
        lep_cache_dir=Path("/drive/lep_cache"),
        manifest_base_dir=Path("/drive"),
    )
    assert "--fork-url" not in cmd_offline
    assert "--contract-addr" not in cmd_offline
    assert "--manifest" in cmd_offline and "/drive/manifests/sample_1.json" in cmd_offline
    assert "--fork" in cmd_offline and "--fork-block" in cmd_offline and "18500000" in cmd_offline
    assert "--fork-cache-dir" in cmd_offline and "/drive/fork_cache" in cmd_offline
    assert "--lep-cache-dir" in cmd_offline and "/drive/lep_cache" in cmd_offline


def test_eval_cegis_jsonl_batch_protocol(tmp_path: Path) -> None:
    mock_eval = tmp_path / "mock_eval.py"
    mock_eval.write_text(
        """
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if req["id"] == "s0":
        out = {"id": "s0", "verdict": "sat_confirmed", "reward": 1.0, "unsat_core": None, "econ_delta_wei": "1000", "poc": None, "smt_ms": 5.0, "revm_ms": 1.0}
    else:
        out = {"id": req["id"], "verdict": "unsat", "reward": 0.0, "unsat_core": {"skeleton_id": req["id"], "guards": []}, "econ_delta_wei": None, "poc": None, "smt_ms": 3.0, "revm_ms": 0.0}
    print(json.dumps(out))
""",
        encoding="utf-8",
    )
    sample = generate_random_multicontract_system(seed=11, min_contracts=2, max_contracts=2)
    prog = parse_skeleton(sample.ground_truth_skeleton)
    reqs = [
        EvalCegisRequest(id="s0", skeleton=prog.to_json_dict(), goal=sample.goal),
        EvalCegisRequest(id="s1", skeleton=prog.to_json_dict(), goal=sample.goal),
    ]
    res = evaluate_cegis_batch([sys.executable, str(mock_eval)], reqs)
    assert len(res) == 2
    assert res[0].verdict == "sat_confirmed" and res[0].reward == 1.0
    assert res[1].verdict == "unsat" and res[1].reward == 0.0


def test_colab_notebook_4_phase_plan_and_all_module_syntax_valid() -> None:
    nb_path = PKG_ROOT / "colab_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 7
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "Qwen/Qwen2.5-Coder-7B-Instruct" in full_src
    assert "smoke-3b-l4" in full_src
    assert "prod-7b-a100" in full_src
    assert "--auto-resume" in full_src
    assert "--fork-cache-dir" in full_src
    assert "--lep-cache-dir" in full_src
    assert "runtime.unassign()" in full_src
    assert "--dtype fp8" in full_src

    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))


class LoomSynthUnitSuite(unittest.TestCase):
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

        setattr(LoomSynthUnitSuite, name, _make_method())


_bind_unittest_methods()
