# loom-fuzz

[![Release](https://img.shields.io/github/v/release/LoomSec/loom-fuzz)](https://github.com/LoomSec/loom-fuzz/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](Cargo.toml)

**GPU-Native Neural CEGIS** EVM vulnerability verifier and Foundry PoC synthesizer built directly over **[loom-evm](https://github.com/LoomSec/loom-evm)**'s zero-memory-closure `.lep` representation in-process.

`loom-fuzz v0.3` eliminates all multi-stage heuristic fuzzing ladders and hardcoded DeFi templates, unifying end-to-end exploit synthesis into **two mathematically orthogonal cores in one CEGIS loop**:
- **Core 1 — Exact Byte-Level Concolic Symbolic EVM inside `revm 42` (`crates/cegis`)**: executes a discrete control skeleton $\sigma \in \lambda_{\text{EVM}}$ directly on live forked state $W_0$ with a 1-to-1 shadow symbolic EVM (`concolic/{sym,inspector,solver,search}.rs`), `.lep`-ICFG-guided generational branch negation, and `QF_ABV` Z3/Yices solving (including automatic multi-word callback synthesis and grounded on-chain mapping preimages), returning either an exact concretely verified witness `sat_confirmed` (`0%` `sat_spurious` by construction) or a canonical `loom-graph@1` **`MinimalUnsatCore`** $\mathcal{U}$.
- **Core 2 — GPU Neural Skeleton Policy $\pi_\theta$ (`python/loom_synth/`)**: permutation-equivariant heterogeneous `.lep` Graphormer + SwiGLU structural soft-token projector + `Qwen2.5-Coder` 3B–7B LoRA backbone with `lambda_evm.ebnf` grammar-masked batched GPU decoding ($G = 8\text{–}16$), trained via 3-pillar zero-leakage SFT (archive-node verified traces + temporal split + synthetic scaffolding) and **pure binary GRPO (RLVR)** directly against Rust `loom-fuzz eval-cegis`.

---

## Verified v0.3.0 Core 1 Mainnet Baseline

Evaluated on **21 real Ethereum mainnet exploit contracts** via `loom-fuzz eval-cegis --fork` with **zero manual concrete constants**:

| Metric | Verified Result |
|---|---|
| Real ETH Mainnet `sat_confirmed` Upper Bound | **`18 / 21` (`85.7%`)** across 8 vulnerability families |
| Spurious SAT Rate (`sat_spurious`) | **`0 / 21` (`0.0%`)** |
| Median Z3 Solve Latency (`smt_ms`) | **`14.8 ms`** (among Z3-solved cases; `0.0 ms` overall median) |
| 1-Command Deterministic `replay` (auto-`poc.fork`) | **`16 / 16` (`100.0%`) PASS** |
| Live Foundry `forge test` (`exploit --fork` / L2) | **`11 / 13` PASS** |
| Workspace Release Tests & Clippy | **`55 / 55` Rust tests PASS**, **`0` `clippy -D warnings`** |

---

## Architecture (5-Crate Rust Workspace + GPU Policy)

| Component | Path | Responsibility |
|---|---|---|
| `loom-fuzz-bridge` | [`crates/bridge/`](crates/bridge/) | Direct in-process facade over `loom-evm` zero-memory `.lep`: closed symbolic branch operators & non-commutative `pre`/`post` callback splits (`operator.rs`); automatic on-chain protocol topology closure (`topology.rs`: EIP-1167/1967/OZ/Beacon/Diamond + storage/log/PUSH20 contracts deduplicated by `codehash`); heterogeneous `.lep` graph serializer (`graph_export.rs` → `loom-graph@1`); 0%-`SigDb` pure static bytecode ABI grammar decompiler (`abi_decompile.rs`); inter-contract call-graph closure (`callgraph.rs`); `RawDepGraph`, LoomQL detection, and `.lep` loader. |
| `loom-fuzz-cegis` | [`crates/cegis/`](crates/cegis/) | **Core 1** exact symbolic kernel (replacing legacy heuristic `crates/engine/`): $\lambda_{\text{EVM}}$ AST & validator (`calculus.rs`), 1-to-1 shadow symbolic `revm 42` concolic executor, `.lep` bidirectional ICFG generational branch negation, & `QF_ABV` Z3/Yices solver (`concolic/{sym,inspector,solver,search}.rs`, `smt.rs`), multi-word callback bytecode materializer & `ForkDb` concrete verifier (`vm/`), and GPU `/propose` CEGIS loop + `eval-cegis` batch engine (`cegis_loop.rs`). |
| `loom-fuzz-oracle` | [`crates/oracle/`](crates/oracle/) | Fail-closed three-valued verdict engine (`confirmed` / `unreachable` / `inconclusive`): primary mainnet **Economic Conservation Violation** goal $\varphi_{\text{econ}} \equiv \Delta V_{\text{net}}(W_L, W_0) > \tau$ (terminal on-chain DEX liquidation in ETH/numeraire, zero fake-token inflation), optional **23-family `loom-evm` formal witness** goal $\varphi_{\text{loom}}$, and deterministic `loom-fuzz-poc@3` artifact schemas. |
| `loom-fuzz-pocgen` | [`crates/pocgen/`](crates/pocgen/) | Zero-dependency Foundry PoC project synthesizer (`src/Attacker.sol` supporting arbitrary `splice` callback state machines & synthesized dispatch tables, `vm.warp`/`vm.roll`/`vm.etch`, `test/PoC.t.sol` / `test/Profit.t.sol`, `foundry.toml`, `run.sh`) with automatic authenticated `anvil --fork-header` proxy for `forge test --fork`. |
| `loom-fuzz-cli` | [`crates/cli/`](crates/cli/) | Unified CLI orchestrator: `run` (GPU Neural CEGIS loop), `export-graph` (`loom-graph@1` JSON), `eval-cegis` (batch JSONL Concolic + SMT + `revm` verifier powering GRPO), `replay` (1-command deterministic `revm` verification with automatic `poc.fork` inheritance), and `exploit` (Foundry PoC synthesis & `forge test`). |
| `loom-synth` *(GPU)* | [`python/loom_synth/`](python/loom_synth/) | **Core 2** GPU skeleton proposer, archive harvester & training suite: `lambda_evm.ebnf` + `grammar.py`, `model.py` (`.lep` Graphormer + SwiGLU + 3B–7B LoRA), `server.py` (`POST /propose` BF16/FP8 batched decoding + KV-cache prefix reuse), `harvest_archive.py` (resumable archive-node multi-contract block `B-1` harvester & tarball packer), `sample_mainnet_rl.py` (`QuarantineIndex`), `synth_data.py`, `train_sft.py`, `train_grpo.py`, and `colab_train.ipynb`. |

### Documentation

| Document | Scope |
|---|---|
| [`docs/neural-cegis.md`](docs/neural-cegis.md) | **`v0.3` Master Specification & Wire Contract**: complete mathematical formulation of Neural CEGIS over zero-memory `.lep`, $\lambda_{\text{EVM}}$ EBNF grammar, `revm 42` byte-level concolic execution & `MinimalUnsatCore` extraction, GPU Graphormer + GRPO (RLVR) training recipe, and canonical JSON schemas (`loom-graph@1`, `SkeletonProgram`, `GoalSpec`, `UnsatCore`, `/propose`, `eval-cegis`). |
| [`docs/training-and-data-plan.md`](docs/training-and-data-plan.md) | **3-Machine Data Harvesting, Training & Inference Runbook**: copy-pasteable operational plan for **Machine A** (Archive Node offline harvesting, 0 CU), **Machine C** (RTX 4090 Step 0 zero-shot baseline & FP8 production inference), and **Machine B** (Google Colab 2,583 CU 4-phase L4/A100 SFT + GRPO + export budget). |
| [`docs/architecture.md`](docs/architecture.md) | System overview of the 5-crate Rust workspace + GPU `loom-synth` boundary, end-to-end CEGIS pipeline, and fail-closed verification invariants. |

---

## Quick Start

### Prerequisites

- **Rust workspace**: `Cargo.toml` references sibling `../loom-evm` (`feat/zero-memory-closure`).
- **Exact SMT solver**: `z3` (recommended) or `yices-smt2` on `PATH`.
- **GPU inference / training (`v0.3`)**: CUDA GPU (L4 24GB / RTX 4090 / A100 40GB–80GB) with Python dependencies from `python/loom_synth/requirements.txt`.
- **Foundry verification (optional)**: `forge` and `anvil` on `PATH`.

```sh
# Build & verify Rust workspace
cargo build --release
cargo clippy --workspace --all-targets -- -D warnings
NO_PROXY=127.0.0.1,localhost cargo test --workspace --release

# Run GPU policy & harvester unit tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=python python3 -m pytest -v python/loom_synth/tests/
```

### Environment for Live Mainnet / Polygon Forks

```sh
export BLOCKMACHINE_RPC_URL="https://rpc-eth.blockmachine.io"
export BLOCKMACHINE_RPC_URL_POLYGON="https://rpc-polygon.blockmachine.io"
export BLOCKMACHINE_API_KEY="<optional-bearer-token>"
```

### Core Workflows (`v0.3` Neural CEGIS)

```sh
# 1. Start the GPU Neural Skeleton Policy server (RTX 4090 FP8 or A100 BF16)
PYTHONPATH=python python3 -m loom_synth.server \
  --checkpoint /path/to/loom-synth-7b-rtx4090 --dtype fp8 --batch-g 8 --port 8787

# 2. Export a closed multi-contract .lep ExportedGraph JSON (`loom-graph@1`)
loom-fuzz export-graph --contract-addr 0x... --fork --fork-block 17366979 --auto-topology --out /tmp/graph.json

# 3. Run the GPU Neural CEGIS synthesis loop (economic conservation violation or LoomQL hit)
loom-fuzz run \
  --contract-addr 0x... --fork --fork-block 17366979 --auto-topology \
  --goal econ --model-url http://127.0.0.1:8787 --batch-g 8 \
  --out /tmp/out-case

# 4. Batch exact CEGIS verification (used directly by GRPO RLVR training)
loom-fuzz eval-cegis --manifest /tmp/deployment.json --fork --fork-block 17366979 < skeletons.jsonl

# 5. 1-command deterministic replay (auto-inherits poc.fork) & Foundry PoC verification
loom-fuzz replay /tmp/out-case/poc-*.json --shard /tmp/out-case/target.lep
loom-fuzz exploit /tmp/out-case/poc-*.json --shard /tmp/out-case/target.lep --fork --out /tmp/exploit
```

---

## Historical Baseline (`v0.2.0` Prebuilt Releases)

Prebuilt multi-ISA Linux binaries (`x86-64`, `x86-64-v3` AVX2 for AMD EPYC 7713 / Zen 2–3, and `x86-64-v4` AVX-512) for the prior `v0.2.0` release are archived on the [GitHub Releases](https://github.com/LoomSec/loom-fuzz/releases/tag/v0.2.0) page (`37 / 144` ETH DeFiHackLabs confirmed, `60 / 60` 100% replay parity, `0.79s` median solve). `v0.3` Neural CEGIS supersedes the `v0.2.0` heuristic engine to push full-protocol multi-step and callback exploit conversion toward `70%–85%+`.

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
