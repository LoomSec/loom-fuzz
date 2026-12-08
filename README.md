# loom-fuzz

[![Release](https://img.shields.io/github/v/release/LoomSec/loom-fuzz)](https://github.com/LoomSec/loom-fuzz/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](Cargo.toml)

High-speed, formal program-analysis-guided EVM vulnerability fuzzer and Foundry PoC synthesizer built directly over **[loom-evm](https://github.com/LoomSec/loom-evm)** (`v0.20.0`) in-process.

`loom-fuzz` compiles static vulnerability detections from `loom-evm`'s 23 built-in LoomQL packs (`packs/detect/*.lq`) directly into a closed-loop formal verification pipeline — **static program analysis → bidirectional ICFG & hybrid algebraic/SMT-guided multi-core EVM fuzzing → fail-closed multi-family oracle → 100% deterministic `poc.json` replay → self-contained `forge test` exploit synthesis**.

---

## Architecture (5-Crate Workspace)

| Crate (`v0.2.0`) | Path | Responsibility |
|---|---|---|
| `loom-fuzz-bridge` | [`crates/bridge/`](crates/bridge/) | Direct Rust facade over `loom-evm` v0.20.0: loads raw runtime bytecode hex, pre-compiled `.lep` shards, or multi-contract `DeploymentManifest`s; runs all 23 built-in LoomQL packs in-process with lazy pre-filtered `HitFilter` analysis (`analyze_filtered`); pure static bytecode ABI grammar decompiler (`abi_decompile.rs`, **0% `SigDb` dependence**); inter-contract call-graph reachability closure (`callgraph.rs`); `ReducedProduct` (`TNum × Interval_256 × ModRange`) static UNSAT pruning & boundary seeds; fast `RawDepGraph` (`SlotRoot` read-after-write slicing); and `term::eval` concrete evaluation (`ConcreteEnv` with `unknown_reads_missing`). |
| `loom-fuzz-engine` | [`crates/engine/`](crates/engine/) | High-throughput `revm 42` (`CANCUN`) execution & search engine: persistent `BytecodeCache`, thread-local `WorkerDb` + `Arc` CoW snapshots, multi-tier `ForkDb` (L1 + L2 + disk cache, negative caching, `-32029` retry/backoff, `eth_getCode`-first fast path, cached `mine_contract_context` storage/log mining, EIP-1967/OZ/Beacon/Diamond `resolve_proxy_impl`), multi-core worker pool (`--jobs`), `(code_addr, pc)`-keyed `FastInspector` with **bidirectional ICFG Reach-then-Exit Lyapunov potential**, `TaintInspector`, `DiagnosticInspector` (recording pre-`SSTORE` `old_value`, `SLOAD` reads, touched codes, `RETURNDATA` origin taint, and failing guard operands), **universal concolic return-value stub synthesis**, exact mapping domain inversion, demand-driven UniV2/V3/approve provisioning, Stage A algebraic/Hensel/Keccak256 + Stage B coordinate descent + **Stage C incremental `QF_BV` SMT (`yices-smt2`/`z3`)**, Solidity `>=0.8` bitwidth-exact nested ABI mutator, and **interleaved multi-target UCB1 bandit scheduler** (`run_multi_target_campaign`). |
| `loom-fuzz-oracle` | [`crates/oracle/`](crates/oracle/) | Fail-closed three-valued verdict engine (`confirmed` / `unreachable` / `inconclusive`), live search-time gating (`quick_check_with`), multi-family concrete checkers across all 23 families, exact `(victim_code_addr, pc)` frame alignment, revert awareness, `STATICCALL` exclusion, non-degenerate target/payload enforcement, and deterministic `loom-fuzz-poc@2` / `loom-fuzz-report@2` artifact schemas. |
| `loom-fuzz-pocgen` | [`crates/pocgen/`](crates/pocgen/) | Automated zero-dependency Foundry PoC project synthesizer (`test/PoC.t.sol` / `test/Profit.t.sol`, `src/Attacker.sol`, `foundry.toml`, `run.sh`) across L1 witness replay, L2 ERC20/ETH impact, L3 multi-step stateful exploits, and fork-direct profit tests (with O(1)-stack memory arrays, exact `vm.prank(caller, caller)` `tx.origin` parity, and automatic authenticated `anvil --fork-header` proxy when `BLOCKMACHINE_API_KEY` is set). |
| `loom-fuzz-cli` | [`crates/cli/`](crates/cli/) | Thin CLI orchestrator (`run`, `replay`, `exploit`, `bench`) connecting `bridge` → `engine` → `oracle` → `pocgen` with lazy filtered analysis, interleaved multi-target UCB1 scheduling with live streaming `poc-*.json`, synthesized concolic stub persistence, programmable reentrancy callback auto-deployment, multi-contract `--manifest` replay/exploit, and real visited-PC coverage reporting. |

### Documentation

| Document | Scope |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | End-to-end 5-crate pipeline (`v0.2.0`), fail-closed replay contract, and evolution toward `v0.3`. |
| [`docs/detm-omns.md`](docs/detm-omns.md) | **`v0.3` Design Spec**: **DETM** (Defect-Energy Transport on Semialgebraic Guard Manifolds) + **OMNS** (Operator-Manifold Neural Solver) for multi-step, cross-contract, and reentrancy exploit synthesis over `.lep`. |
| [`docs/shard-format.md`](docs/shard-format.md) | Legacy M0 `.lst` binary shard format (retained as historical reference; `v0.2.0+` consumes `.lep` in-process via `loom-fuzz-bridge`). |

---

## Formal Program-Analysis & Mathematical Methods

1. **In-Process `loom-evm` v0.20.0 Integration & Lazy Filtered Analysis**: Zero external CLI subprocesses and zero duplicated static analysis. `FuzzAnalysis::analyze_filtered` applies selector/family filtering, `(contract, family, selector, pc)` deduplication, uncallable-helper pruning, and **inter-contract call-graph reachability closure** (`DELEGATECALL`/`CALL`/`STATICCALL`) *before* `dominating_guards`, `ReducedProduct`, and ABI recovery — cutting large-contract prep (e.g. `Conic_exp`) from `>85s` timeouts to `1.38s`.
2. **Pure Static Bytecode ABI Grammar Decompiler (0% `SigDb` Dependence)**: Structural fixed-point pass directly over `loom_evm::ep::Program::graph()` recovering nested dynamic `Tuple`, `Array`, and `Bytes` pointer structures plus exact Solidity `>=0.8` bitwidth/sign constraints (`Bool`, `Address`, `Uint(k)`, `Int(k)`, `FixedBytes(n)`) — recovering full schemas on closed-source / unindexed selectors like `Civfund` (`0x5ffe72b7`), `RuggedArt` (`0x3a2b7b98`), and `LiFi` CBridge (`0x01c0a31a`).
3. **Bidirectional ICFG Reach-then-Exit Potential**: Precomputes both prefix distance $d_{\text{pre}}(v) = d_{\text{ICFG}}(v, T)$ and suffix distance $d_{\text{post}}(v) = d_{\text{ICFG}}(v, \text{NormalExit})$ to `{STOP, RETURN}` (strictly excluding `REVERT`/`INVALID`), forming a strictly ordered two-phase Lyapunov potential:
   - Unreached: $F = 1000.0 + d_{\text{pre}} + \delta(b_{\text{pre}})$
   - Reached + reverted: $F = d_{\text{post}} + \delta(b_{\text{post}}) \in [10^{-3}, 999.999]$
   - Confirmed non-reverting witness: $F = 0.0$
4. **3-Stage Hybrid Constraint Solver Hierarchy**:
   - **Stage A**: `loom_evm::reason::ReducedProduct` static UNSAT pruning + exact $\mathbb{Z}/2^{256}\mathbb{Z}$ Hensel modular inversion + live-fork `SLOAD` concretization + `KECCAK256` mapping preimage & temporal `TIMESTAMP`/`NUMBER` solving.
   - **Stage B**: `TaintInspector`-guided discrete coordinate/secant root-finding over tainted calldata words.
   - **Stage C**: Pure-Rust SMT-LIB2 `QF_BV` encoder over persistent incremental `yices-smt2 --incremental` (fallback `z3 -in -smt2`) using `(push 1)`/`(check-sat)`/`(get-value)`/`(pop 1)` for coupled multi-variable 256-bit constraints (graceful no-op if neither solver binary is on `PATH`).
5. **Cached On-Chain Fork Context Mining & Exact Mapping Domain Inversion**: Disk-cached `ForkDb::mine_contract_context` scans storage slots `0..=16`, EIP-1967 slots, static slots, and adaptive `eth_getLogs` windows; `invert_mapping_domain` deterministically evaluates `SLOAD(victim, keccak256(k || base_slot)) != 0` against live fork storage to supply proven mapping keys (whitelisted routers, funded holders, pools) with zero random guessing.
6. **Cross-Call Return-Value Taint & Universal Concolic Stub Synthesis**: Tracks `RETURNDATA` origin `(callee, selector, word_offset)` through `RETURNDATACOPY`/`MLOAD`/bitwise ops into failing comparisons, dynamically synthesizing a dispatch stub (`concolic_stub_runtime`) with zero hardcoded function selectors and persisting it into `poc.deployments` for 100% deterministic `replay` & `forge test`.
7. **Demand-Driven Local-Fork Precondition Synthesis**: Triggered strictly on demand from reverting or degenerate-zero balance/allowance guards — computes exact closed-form constant-product Uniswap V2 inverses $\Delta_{\text{ETH}} = \lceil \frac{1000 R_{\text{WETH}} \Delta_{\text{tok}}}{997(R_{\text{tok}} - \Delta_{\text{tok}})} \rceil + 1$ (plus Uniswap V3 `exactInputSingle`, V2 `addLiquidityETH`, and `ERC20.approve`) as explicit replayable `TxStep` prefixes.
8. **Interleaved Multi-Target UCB1 Bandit Scheduler**: Schedules all $K$ unique targets of a contract in bounded time slices (`--total-time-budget`, `--slice-ms`) weighted by Lyapunov potential progress ($\Delta F_i$), streaming each confirmed `poc-*.json` immediately to disk inside `on_confirmed`.

---

## Next-Gen Architecture & Roadmap (`v0.3` — Planned Design Spec)

> **Status**: Design specification only (see [`docs/detm-omns.md`](docs/detm-omns.md)); **not yet shipped in `v0.2.0`**. All `v0.2.0` CLI flags and benchmarks below remain strictly factual for the current release.

Building directly on `loom-evm`'s closed algebraic `.lep` representation (zero-memory closure + multi-contract `topology` discovery), `v0.3` extends `loom-fuzz` from single-target directed fuzzing to **model-first neuro-symbolic multi-step, cross-contract, and reentrancy exploit synthesis** — strictly inside the existing 5-crate Rust workspace with zero Python runtime dependencies:

1. **DETM (Defect-Energy Transport on Semialgebraic Guard Manifolds)**:
   - Models every `.lep` entry as a piecewise semialgebraic state operator $\Phi_e(W, x)$ over `SlotRoot` storage manifolds $\mathcal{G}_{e,p}$, replacing sparse 0/1 rewards with a smooth, exact 256-bit **Guard Defect Energy Field** $\Delta_{\mathcal{G}}(W, x)$ coupled with both witness targets and an economic net-value objective $\Delta V_{\text{net}}(W_L, W_0)$.
   - Applies **non-commutative callback factorization** ($\Phi_e = \Phi_e^{\text{post}} \circ \Phi_e^{\text{pre}}$) at attacker-controlled external call sites, unifying multi-transaction exploits, classic reentrancy, and cross-contract **Read-Only Reentrancy** as ordinary mid-state operator splices $\Phi_{e_1}^{\text{post}} \circ \Phi_{e_2} \circ \Phi_{e_1}^{\text{pre}}(W_0)$ on the same operator semigroup.
2. **OMNS (Operator-Manifold Neural Solver)**:
   - **Semigroup-Homomorphic Latent Operators**: Constructs lightweight, `.lep`-`RawDepGraph`-masked latent operators $\mathcal{O}_{e,p}$ satisfying $\mathcal{O}_{e_2} \circ \mathcal{O}_{e_1}(\mathcal{E}(W)) \approx \mathcal{E}(\Phi_{e_2}(\Phi_{e_1}(W)))$ and split-operator compatibility $\mathcal{O}_e^{\text{post}} \circ \mathcal{O}_e^{\text{pre}} \approx \mathcal{O}_e$.
   - **Pontryagin Adjoint Pullback Control**: Backpropagates discrete adjoint co-states $\lambda_t$ through operator compositions to directly rank high-leverage setup steps and callback splice points without blind rollouts.
   - **Zero-Pretraining Online Rank-1 Calibration**: Updates each $\mathcal{O}_{e,p}$ in microseconds on CPU via Sherman-Morrison rank-1 updates from every real `revm` `StateDiff`, working from step 0 on unseen closed-source contracts (with optional offline pretrained weights for faster cold start).
   - **Exact Symbolic-Concrete Closure**: OMNS never guesses raw 256-bit calldata; it proposes operator-path skeletons closed exactly by the existing 3-stage solver (Stage A `ReducedProduct`/Hensel/Keccak256 → Stage B Taint Coordinate Descent → Stage C Incremental `QF_BV` SMT) and verified fail-closed by `revm` + `oracle` + Foundry `pocgen`.

See [`docs/detm-omns.md`](docs/detm-omns.md) for full equations, crate-level integration boundaries, and M1–M4 verification milestones.

---

## Quick Start & CLI Reference

### Prebuilt Linux Binaries (CPU ISA Matrix)

Download the archive matching your CPU from the [GitHub Releases](https://github.com/LoomSec/loom-fuzz/releases/tag/v0.2.0) page (all Linux x86_64 GNU builds require `glibc >= 2.34`, e.g. Ubuntu 22.04+ / Debian 12+ / RHEL 9+):

| Release Asset | Target CPU ISA | Recommended CPUs | Unguarded AVX-512? |
|---|---|---|---|
| `loom-fuzz-v0.2.0-x86_64-unknown-linux-gnu.tar.gz` | `x86-64` (SSE2 baseline) | Any x86_64 CPU (universal fallback) | **0** (and 0 unguarded AVX2) |
| `loom-fuzz-v0.2.0-x86_64-v3-avx2-linux-gnu.tar.gz` | `x86-64-v3` (AVX2 + BMI2 + FMA) | **AMD EPYC 7713 / Zen 2–3**, Intel Haswell–AlderLake | **0** |
| `loom-fuzz-v0.2.0-x86_64-v4-avx512-linux-gnu.tar.gz` | `x86-64-v4` (AVX-512) | AMD Zen 4/5 (EPYC Genoa/Turin, Ryzen 7000/9000), AVX-512 Xeons | AVX-512 enabled |

Verify checksums with `sha256sum -c SHA256SUMS.txt`, or rebuild all 3 ISA targets reproducibly via `bash scripts/build_release.sh v0.2.0`.

### Prerequisites & Build from Source

`Cargo.toml` references `loom-evm` v0.20.0 as a sibling repository at `../loom-evm`. Clone both repos side-by-side (`LoomSec/loom-evm` and `LoomSec/loom-fuzz`), then build and test:

```sh
cargo build --release
cargo clippy --workspace --all-targets -- -D warnings
NO_PROXY=127.0.0.1,localhost cargo test --workspace --release
```

*(Optional for Stage C SMT solving: `yices-smt2` or `z3` on `PATH`; optional for `exploit` verification: Foundry `forge` + `anvil` on `PATH`.)*

### Environment for Live Mainnet / Polygon Forks

Set RPC credentials (e.g. via `.env` at repo root, gitignored):

```sh
export BLOCKMACHINE_RPC_URL="https://rpc-eth.blockmachine.io"
export BLOCKMACHINE_RPC_URL_POLYGON="https://rpc-polygon.blockmachine.io"
export BLOCKMACHINE_API_KEY="<optional-bearer-token>"
```

When `BLOCKMACHINE_API_KEY` is non-empty, `loom-fuzz` attaches `Authorization: Bearer $BLOCKMACHINE_API_KEY` on fork RPC calls and automatically spawns a local `anvil --fork-header` proxy during `forge test` in `--fork` mode.

### Subcommands

#### 1. `loom-fuzz run` — Analyze, Fuzz & Stream PoCs

```sh
# Offline single-contract bytecode with prestate
loom-fuzz run \
  --code fixtures/trv-like/TrvLikeRouter.bin-runtime \
  --prestate fixtures/trv-like/prestate.json \
  --dict-word 0x7d --family unchecked_call \
  --max-runs 5000 --jobs 4 --out /tmp/out-trv

# Live Ethereum mainnet fork with multi-target UCB1 bandit & disk cache
loom-fuzz run \
  --code fixtures/real-world/vvisr-rewards/vvisr-rewards.bin-runtime \
  --contract-addr 0xc9f27a50f82571c1c8423a42970613b8dbda14ef \
  --deploy 0x000000000000000000000000000000000000C0DE:responder-sender \
  --family arbitrary_call \
  --fork --fork-block 13849006 --fork-cache-dir /tmp/loom-fork-cache \
  --total-time-budget 20 --slice-ms 500 --jobs 4 --out /tmp/out-vvisr

# Pre-compiled `.lep` shard or multi-contract `deployment.json` manifest on live fork
loom-fuzz run \
  --manifest /path/to/case/deployment.json \
  --contract-addr 0x... --family access_control \
  --fork --fork-block 17615693 --fork-cache-dir /tmp/loom-fork-cache \
  --total-time-budget 20 --slice-ms 500 --max-steps 2 --jobs 4 \
  --emit-poc /tmp/poc-out --out /tmp/out-case
```

Key flags:
- Inputs: `--code <hex>`, `--shard <.lep>` (repeatable), `--impl <.lep|hex>`, `--impl-addr <0x...>`, `--manifest <deployment.json>`
- Detection: `--family <name[,name]|all>`, `--all-families` (all 23 packs), `--pack <custom.lq>`, `--selector <0x12345678>`
- Harness: `--contract-addr <0x...>`, `--prestate <slots.json>`, `--deploy <addr>:<responder|responder-sender|forwarder|callback|hex-or-file>`, `--entry <0x...>`, `--dict-word <0x...>`, `--seed-calldata <0x...>[@<wei>]`
- Fork: `--fork`, `--fork-url <url>`, `--fork-block <num|latest>`, `--fork-api-key <key>`, `--fork-cache-dir <dir>`
- Budgets: `--max-runs`, `--time-budget`, `--total-time-budget`, `--slice-ms`, `--gas-per-tx`, `--max-steps`, `--jobs`, `--seed`, `--max-hits`, `--emit-poc <dir>`, `--out <dir>`

#### 2. `loom-fuzz replay` — Deterministic Witness Verification

```sh
loom-fuzz replay /tmp/out/poc-c0-2e2d2984-5c9.json --code bytecode.hex
loom-fuzz replay /tmp/out/poc-c0-7cb64759-190.json --shard contract.lep
loom-fuzz replay /tmp/out/poc-c1-deadbeef-123.json --manifest deployment.json
# exit 0 = verdict matches poc.json ("matches": true)
```

#### 3. `loom-fuzz exploit` — Foundry PoC Synthesis & `forge test`

```sh
# Offline L2/L3 Foundry PoC
loom-fuzz exploit /tmp/out/poc-*.json --code bytecode.hex --out /tmp/exploit-dir

# Live-fork Foundry PoC from `.lep` shard or multi-contract `deployment.json`
loom-fuzz exploit /tmp/out/poc-*.json --shard contract.lep --fork --out /tmp/exploit-fork
loom-fuzz exploit /tmp/out/poc-*.json --manifest deployment.json --fork --out /tmp/exploit-fork
```

#### 4. `loom-fuzz bench` — Single-Core & Multi-Core Throughput Benchmark

```sh
loom-fuzz bench --code fixtures/real-world/anyswap-v4router/AnyswapV4Router.bin-runtime --runs 50000 --jobs 1,4,8
```

#### 5. Batch Groundtruth Evaluation (`scripts/eval_groundtruth.py`)

```sh
python3 scripts/eval_groundtruth.py \
  --manifest /tmp/loom-gt/eth_groundtruth.json \
  --out-dir /tmp/loom-gt-run-eth \
  --fork-cache-dir /tmp/loom-gt-cache \
  --workers 1 --jobs 4 --total-time-budget 20 --slice-ms 500 \
  --max-runs 12000 --max-steps 2 --verify-replay --resume
```

---

## Verified Performance & Real-World Benchmarks (`v0.2.0`)

All numbers below were measured on the release binary (`target/release/loom-fuzz`) with **zero `--seed-calldata`**, **63/63 workspace release tests passing**, and **0 clippy warnings**.

### Raw EVM Execution Throughput (`loom-fuzz bench --runs 50000`)

| Fixture | Runtime Size | 1-core (`exec/s`) | 4-core (`exec/s`) | 8-core (`exec/s`) | Scaling (1→8c) |
|---|---:|---:|---:|---:|---:|
| `anyswap-v4router` | 18,508 B | 356,897 | 1,045,129 | **1,716,912** | 4.81× |
| `vvisr-rewards` | 4,067 B | 346,368 | 992,656 | **1,519,810** | 4.39× |

### Full DeFiHackLabs Live-Fork Groundtruth Sweep (144 ETH Mainnet Cases, Zero `--seed-calldata`)

Swept all **144 runnable Ethereum mainnet** `loom-evm` groundtruth cases (`--total-time-budget 20 --slice-ms 500 --max-runs 12000 --max-steps 2 --jobs 4 --verify-replay`, reusing warm fork cache):

| Metric | Wave 4 Baseline | **Wave 5 (`v0.2.0`)** | Improvement |
|---|---:|---:|---|
| **Confirmed ETH Cases** | 35 / 144 (24.3%) | **37 / 144 (25.7%)** *(**40 / 144 = 27.8%** W4∪W5 union across **10 families**)* | **+5 newly cracked** (`Conic_exp2`, `WiseLending`, `FloorProtocol`, `unverified_16d0`, `BiFi`) |
| **Confirmed Hits** | 66 | **77** | **+16.7%** |
| **`replay` Parity** | 54 / 55 (98.2%) | **60 / 60 (100.0%)** | **100% deterministic parity** |
| **Median Solve Time** | 3.75s | **0.79s** | **4.75× faster** |
| **Total 144-Case Sweep Wall Time** | 44.8 min | **15.0 min** | **2.98× faster** |
| **Avg Fork Throughput** | 948 exec/s | **4,012 exec/s** | **4.23× higher** |
| **ETH Timeouts / Errors / `-32029`** | 10 / 1 / 0 | **1 / 0 / 0** | **−90% timeouts, 0 errors** |

### Representative Historical Mainnet Fork Confirmations (Zero `--seed-calldata`)

| Target (Mainnet Fork Block) | Family | Confirmed | Wall Time | `replay` | `exploit` (`forge test`) |
|---|---|---:|---:|---|---|
| `anyswap-v4router` (`26151585`) | `arbitrary_call` | **10 / 28** | **7.67s** | PASS | PASS (`--fork`, 298ms) |
| `vvisr-rewards` (`13849006`) | `arbitrary_call` | **3 / 7** | **5.78s** *(vs 106s legacy = 18.3× faster)* | PASS | PASS (`--fork`, 303ms) |
| `socket-route` (`19021453`) | `arbitrary_call` | **6 / 10** | **2.46s** | PASS | PASS (L2 ERC20 drain, 341µs) |
| `lifi-diamond` (`14420686`) | `arbitrary_call` | **1 / 5** (`0xc2c134df@0xeef`, 59.5% cov) | **3.18s** | PASS | — |
| `2023-07_Conic_exp2` (`17740954`) | `reentrancy` | **2 / 4** *(was 85s timeout)* | **19.50s** | PASS | PASS (`--fork`, 6.50s) |
| `2023-10_WiseLending_exp` | `nominal_accounting` | **5 / 5** | **4.74s** | PASS | — |
| `2026-10_BiFi_exp` (`26210254`) | `stale_oracle` | **5 / 5** | **2.68s** | PASS | PASS (`--fork`, 2.27s) |
| `2023-05_NOON_exp` (`17366979`) | `access_control` | **2 / 2** | **1.40s** | PASS | — |
| `2024-05_GFOX_exp` (`19835924`) | `access_control` | **1 / 1** (1 run) | **0.35s** | PASS | PASS (`--fork`, 384ms) |
| `2023-12_FloorProtocol_exp` | `arbitrary_call` | **1 / 1** | **0.41s** | PASS | — |
| `2024-09_unverified_16d0` | `arbitrary_call` | **1 / 1** | **2.57s** | PASS | PASS (`--fork`, 358ms) |

---

## License

Dual-licensed under **MIT OR Apache-2.0**.
