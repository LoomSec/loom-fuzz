# Indigenous `.lep` Stateful RL Fuzzer (`loom-fuzz v0.4`) — 2-Machine Data Harvesting & Training Plan

This document is the **self-contained, agent-executable data harvesting, training, and blind evaluation runbook** for **`loom-fuzz v0.4`**, the single-process indigenous `.lep`-born stateful RL fuzzer built over **`loom-evm v0.21.0`** Forward Region-MemorySSA shards.

For the formal mathematical specification and single-binary Rust architecture, see:
- [`docs/design.md`](design.md) — Master Mathematical & System Specification (`loom-fuzz v0.4` over `loom-evm v0.21.0`)
- [`docs/architecture.md`](architecture.md) — End-to-End Single-Process Pipeline & Module Architecture

---

## Quick Index for Executing Agents

`loom-fuzz v0.4` operates across **two** local/internal servers (**0 Google Colab Compute Units required**):

| Machine | Hardware & Network Role | Jump To | Primary Inputs | Required Outputs & Pass/Fail Gate |
|---|---|---|---|---|
| **Machine A** | **Internal Archive Node Server** *(Linux x86_64, EPYC 7713, internal `ARCHIVE_RPC_URL`, 0 GPU required)* | [§3. Machine A Pre-Harvest Gate & Execution Runbook](#3-machine-a-archive-node-server--pre-harvest-gate--execution-runbook) | Sibling `loom-evm v0.21.0` (`5fa1e964`+) + `loom-fuzz`, `z3`, local archive RPC, `defihacklabs_quarantine*.json`, reusable `phase0_1k` caches | `dataset_bundle_v04.tar.gz` containing compact `~1.5 KB/row` `pillar1_trajectories.jsonl` (15k–25k deduplicated bundles), `pillar2_clusters.jsonl` (2k–5k unlabeled protocol clusters), `phase0_1k_v04.jsonl`, `manifests/`, `code_cache/`, `v0.21.0` `lep_cache/`, `fork_cache/`, and `bin/loom-fuzz`. Gate: `loom-evm >= v0.21.0`, `0` quarantine address/codehash leaks, `100%` air-gapped offline replay. |
| **Machine C** | **Internal Single RTX 4090 (24 GB) Server** *(All training, closed-loop self-play, and blind exploit evaluation — 0 Colab CU)* | [§4. Machine C Single RTX 4090 Training & Evaluation Runbook](#4-machine-c-single-rtx-4090-24-gb-server--training--evaluation-runbook) | `dataset_bundle_v04.tar.gz` unpacked onto local NVMe SSD, `z3`, Foundry (`forge`) for final PoC reproduction | Stage C.0 Day-0 parameter-free baseline (`\ell_{\theta_0} \equiv 0`), Stage C.1 Pillar-1 warm-started `~1.5M` `.lep` Hypergraph MPNN checkpoint, Stage C.2 online Gumbel-PUCT + Depth-`>= 2` Causal-Cone HER checkpoint, and Stage C.3 blind quarantined evaluation + Foundry PoC report (`0%` `sat_spurious`). |

> **Air-Gap Rule**: Machine C never requires live archive RPC access during training or self-play. Every Pillar-1 trajectory and Pillar-2 protocol cluster executes 100% offline in-process against pinned `fork_cache/block_<B-1>.json` state snapshots and precompiled `loom-evm v0.21.0` `lep_cache/<codehash>.lep` shards transferred via `dataset_bundle_v04.tar.gz`.

---

## 0. Why 2-Machine Single RTX 4090 Replaces 3-Machine Colab A100 Training (`v0.3 -> v0.4` Purge Ledger)

In the superseded `v0.3` design, training required a third cloud hop (**Machine B: 2,583 Google Colab A100/L4 Compute Units** across ~99 hours of 4-phase 7B Qwen LoRA + soft-token projector SFT and open-loop stateless GRPO), synthetic Solidity grammar scaffolding (`synth_data.py`), and `1.1 MB/row` inline `ExportedGraph` text-IR JSONL dumps served over HTTP `POST /propose`. **All of those components are permanently eliminated in `v0.4`.**

### First-Principles Mathematical & Systems Root Cause

1. **`.lep` Already Closed Intra-Contract Symbolic Semantics**: `loom-evm v0.21.0` precompiles raw EVM bytecode once into closed Forward Region-MemorySSA `.lep` shards (`Region`, `MemoryChain`/`StorageChain`, `ApplyProjection`, `ReducedProduct = TNum × Interval × DstClosure × ScopedZone(DBM)`, 5-element `RoundingDir`, WPDS `ROBDD`, `lq::world::{reentrant_feasible, torn_return}`, `lq::cross` $\theta_{\text{call}}$, `ep::eval`). Neural parameters never need to learn Solidity lexical tokens, EBNF text syntax, or 256-bit bitvector algebra.
2. **4,600x Parameter Collapse (`7B` Text LLM -> `~1.5M` Quotiented `.lep` Hypergraph MPNN)**: Conditioning directly on the live Static/Dynamic Quotiented `.lep` Effect Hypergraph $\mathcal{H}_{\text{lep}}(s)$ (`RegionMorphism`, `SlotFamily`, `CallSite`, and `FrontierGuard` nodes — 50–300 typed nodes per multi-contract bundle) replaces autoregressive token generation with an in-process **~1.5M-parameter Relational Message-Passing Pointer-Value Network**:
   $$f_\theta\big(\mathcal{H}_{\text{lep}}(s), g\big) \mapsto \big(\ell_\theta(a \mid s, g),\; V_\theta(s, g) \in (0, 1)\big)$$
   over typed in-memory arena actions (`Step`, `Splice`, `CommitTx`). Model weights occupy **`< 6 MB`** in BF16/FP32, and full batched replay + hypergraph message passing uses **`< 2 GB` VRAM** on a single 24 GB RTX 4090.
3. **5,000x Step-Latency Collapse (`350–900 ms` HTTP IPC -> `< 50 µs – 0.15 ms` In-Process Rust FFI)**: Static `.lep` topology embeddings $E_{\text{static}}$ compile once per bundle load; per-transition dynamic inference updates only dirty `(ContractId, SlotFamily)` nodes, live `ROBDD` cofactor bits, `div_sign_regime` + Pareto ratio deltas, suspended $\Phi^{\text{post}}$ callback continuations, and active `UnsatCore` markers in sub-millisecond Rust FFI. This matches the `< 20 µs` Tier-0 `ReducedProduct` + raw `revm 42` execution engine instead of starving it behind an HTTP Python server.
4. **Closed-Loop Stateful Search Replaces Open-Loop Stateless Rejection Sampling**: Stateless open-loop trajectory sampling discards intermediate EVM worlds ($W_t$, intra-tx `JournaledState` $J_{t,i}$, and callback splices $(J_p, \Phi^{\text{post}})$), collapsing multi-step search to zero-gradient noise (`std(R) = 0`). Running closed-loop **Gumbel-PUCT (`N = 16–32`)** + **Depth-`>= 2` Cross-Morphism Causal-Cone HER** directly inside the persistent CoW `revm` state tree turns every deep guard unlock on unlabeled mainnet clusters into an exact binary learning signal (`z in {0, 1}`) on a single RTX 4090.

### Legacy `v0.3` Purge Summary (Historical Audit Only)

| Eliminated `v0.3` Component | Failure Mode | `v0.4` Replacement |
|---|---|---|
| **Machine B (2,583-CU Colab A100 4-Phase 7B Qwen + LoRA + Soft-Token SFT/GRPO)** | Lexical priors fail on unverified bytecode; 12h Colab disconnects; 350–900 ms/step HTTP `/propose` bottleneck | **Machine C single local RTX 4090 (24 GB, 0 Colab CU)** training the in-process `~1.5M` `.lep` Quotiented Hypergraph MPNN |
| **Open-Loop Stateless GRPO/MRPO & Magic Reward Weights** | Discards intermediate states (`TSTORE`, flash-loan frames); scalar shaping constants invite reward farming | **Closed-loop Gumbel-PUCT (`N=16–32`) + Depth-`>= 2` Causal-Cone HER** trained purely with `BCE + KL` (`z in {0, 1}`, zero magic weights) |
| **`synth_data.py` Toy Synthetic Scaffolding** | Synthetic grammar templates distort real mainnet proxy/storage/callback distributions | **100% real Ethereum mainnet bytecode & `B - 1` states** across Pillar 1 (verified trajectories) + Pillar 2 (unlabeled high-TVL protocol clusters) |
| **`1.1 MB/row` Inline `ExportedGraph` Text-IR JSONL Bloat** | Embeds redundant 200+ KB JSON graph dumps in every JSONL line (`977 MB` for 893 bundles; `22+ GB` at 20k scale) | **Compact `~1.5 KB/row` representation-independent JSONL** referencing shared `manifests/`, `code_cache/`, `lep_cache/` (`v0.21.0`), and `fork_cache/` (`~30 MB` for 20k tasks) |

---

## 1. Current Harvested Asset Audit (`phase0_1k` Already Collected & Reusable)

Read-only audit of `/home/stl/loom/harvest/` confirms that a multi-era Ethereum mainnet seed corpus (`phase0_1k`, schema `loom-harvest-checkpoint-merged@1`) has already been harvested, quarantine-verified, and replay-tested on Machine A:

### Verified `phase0_1k` Inventory (`/home/stl/loom/harvest/`)

| Audit Dimension | Verified Metric on Disk |
|---|---|
| **Scanned Mainnet Footprint** | `297,098` blocks scanned across 4 eras (`5,757` candidate value-extraction txs; `893` unique `B - 1` fork blocks; `698` unique runtime codehashes in `phase0_1k`) |
| **Verified Multi-Contract Value-Extraction Bundles** | **`893` verified bundles** (`13M`: **737**, `16M`: **47**, `19M`: **54**, `21M`: **55**) |
| **Callback & Protocol Complexity** | **`401 / 893` (`44.9%` ~ `45%`) callback `splice` bundles** (`13M`: 288, `16M`: 20, `19M`: 45, `21M`: 48); **`266 / 893` (`29.8%` ~ `30%`) Uniswap V3 callback/pool bundles** (`13M`: 206, `16M`: 12, `19M`: 27, `21M`: 21) |
| **Quarantine Zero-Leakage Audit** | **`0` quarantine leaks** (`295` pre-filtered + `248` post-filtered candidates rejected) against `defihacklabs_quarantine_2024_2026.json` (**149** addresses, **129** victim/logic runtime codehashes; full `defihacklabs_quarantine.json` tracks **605** addresses, **578** codehashes) |
| **Air-Gapped Offline Replay Gate** | **`8 / 8` (`100%`)** stratified multi-era bundles deterministically replayed completely offline from `fork_cache/` with zero RPC calls |
| **Packed Archive Artifact** | `/home/stl/loom/harvest/dataset_bundle.tar.gz` (**215 MB** compressed) |

### Exact Asset Classification: Reusable Physical Caches vs. Discarded `v0.3` Bloat

The physical blockchain artifacts inside `/home/stl/loom/harvest/` are **100% representation-independent** and immediately reusable as the **Stage C.0 Day-0 validation & seed corpus**, while legacy text-IR JSONL files are discarded:

1. **100% Reusable Physical Assets (Retained)**:
   - `phase0_1k/manifests/*.json` (`1,065` multi-contract manifests, `4.4 MB`): Pure `{address, shard: "../code_cache/<sha256>.hex", role}` topology descriptors.
   - `phase0_1k/code_cache/*.hex` (`3,901` content-addressed runtime bytecodes, `107 MB`): Raw EVM hex bytecodes ready to be compiled directly into `loom-evm v0.21.0` `.lep` shards offline (`0` RPC queries required).
   - `fork_cache/block_<B-1>.json` (`11,862` pinned pre-transaction block header, account balance/nonce, and storage slot snapshots, `270 MB`): Exact `revm 42` initial worlds $W_0$ at block `B - 1`.
   - Structured archive call-tree metadata (`tx_hash`, `fork_block`, target contract addresses, selectors, calldata words, ETH values, and callback cut-points): Maps deterministically onto typed `v0.4` `.lep` morphisms (`Step`, `Splice`, `CommitTx`).
2. **Obsolete `v0.3` Artifacts (Discarded)**:
   - Inline `ExportedGraph` JSON dumps and text-IR columns inside `phase0_1k/grpo_tasks.jsonl` (`313 MB`, 893 rows) and `phase0_1k/sft_train.jsonl` (`664 MB`, 1,878 rows) — **`977 MB` uncompressed (`~1.1 MB/bundle`)** of obsolete `v0.3` text-serialization bloat.
   - Existing `lep_cache/*.lep` shards compiled under `loom-evm v0.20.2` (`ffb3562d`) — purged and deterministically recompiled from `code_cache/*.hex` after upgrading sibling `loom-evm` to **`v0.21.0` (`5fa1e964`+)** (Step A.1).

---

## 2. Two-Pillar Mainnet Dataset Architecture & Quarantine Law

`loom-fuzz v0.4` trains exclusively on **real Ethereum mainnet multi-contract topologies and `B - 1` states** organized into two complementary pillars, guarded by a strict zero-overlap held-out benchmark quarantine.

| Dataset Tier | Target Scale & Block Eras | Harvest-Time Solver Cost | Primary Role in `loom-fuzz v0.4` |
|---|---|---|---|
| **Pillar 1 — Verified Mainnet Multi-Contract Value-Extraction Trajectories** | **15,000 – 25,000** `(codehash_set, selector_multiset)`-deduplicated bundles balanced across `13M–22M` | Concrete `revm` conservation replay ($\Delta\mathcal{V}_{\text{net}} - C_{\text{gas}} > 0$) | **(a)** Fast behavior-cloning warm-start of $f_\theta$ over typed `.lep` arena morphisms (`Step`/`Splice`/`CommitTx`); **(b)** Verified solvable RL environments ($W_0$ guaranteed solvable) |
| **Pillar 2 — Unlabeled Multi-Contract Protocol Cluster Gym** | **2,000 – 5,000** high-TVL protocol clusters (`>= 3` contracts via `topology.rs`) across `13M–22M` | **Zero Z3 / SMT solve at harvest time** (ultra-fast archive state + bytecode extraction) | Powers closed-loop **Gumbel-PUCT (`N=16–32`)** + **Depth-`>= 2` Cross-Morphism Causal-Cone HER** (`BCE + KL`, `z in {0, 1}`, zero magic weights) |
| **Held-Out Quarantined Benchmark (`DeFiHackLabs`)** | Blind mainnet exploit cohort (`defihacklabs_quarantine*.json`; **`0%` address & victim `codehash` overlap**) | Never touched during harvesting or training | Blind out-of-distribution exploit discovery & ablation: Day-0 parameter-free structural prior ($-d_{\mathcal{H}_{\text{lep}}}(a, g)$) vs. trained $f_\theta$ |

### Pillar 1 — Verified Mainnet Multi-Contract Value-Extraction Trajectories (`15,000–25,000` Bundles)

- **Source & Oracle Gate**: Historical Ethereum mainnet transactions snapped strictly to pre-state $W_0$ at `fork_block = B - 1`, involving `>= 2` interacting non-EOA contracts, replayed concretely in `revm 42` under the universal liquidation-anchored conservation oracle $\varphi_{\text{econ}}$:
  $$\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$$
  with strict zero-unaccounted-altcoin-spend filtering (`net_delta[token] >= 0` across every touched ERC-20 `Transfer`).
- **Topology + Selector-Multiset Deduplication Law**: As demonstrated by `phase0_1k` (`737 / 893 = 82.5%` samples landing in era `13M`), uncapped block scanning lets 2021 high-frequency AMM arbitrage bots flood the corpus with identical 2-pool swap templates. Pillar 1 enforces a canonical deduplication key:
  $$\text{topo\_sig}(\tau) = \big(\text{sort}(\{\text{codehash}(c) : c \in \mathcal{C}_\tau\}),\; \text{multiset}(\{\text{selector}(e) : e \in \tau\})\big)$$
  capping any identical `(contract_codehash_set, selector_multiset)` tuple at **`<= 3` distinct `B - 1` reserve snapshots** and enforcing balanced era quotas across `13M–15M`, `15M–17.5M`, `17.5M–20M`, and `20M–22M`.
- **Dual Training Utility**:
  1. **Behavior-Cloning Warm-Start (Stage C.1)**: Maps each verified historical call tree onto typed `.lep` arena actions (`Step(ContractId, RegionId, ChainId)`, `Splice(ContractId, CallInstanceId, \tau_{cb})`, `CommitTx`) to warm-start $\ell_\theta(a \mid s, g)$ and $V_\theta(s, g)$ in minutes on a single RTX 4090.
  2. **Solvable RL Curriculum (Stage C.2)**: Provides pinned `B - 1` environments known to admit $\varphi_{\text{econ}}$-positive trajectories when searched from scratch under Gumbel-PUCT without trace hints.

### Pillar 2 — Unlabeled Multi-Contract Protocol Cluster Gym (`2,000–5,000` High-TVL Clusters)

- **Source & Topology Closure**: Pinned `B - 1` snapshots of multi-contract protocol clusters (`>= 3` contracts closed automatically via `topology.rs` across `EIP-1167` minimal proxies, `EIP-1967` transparent/UUPS proxies, `Beacon` proxies, `EIP-2535` Diamonds, storage-slot address pointers, and bounded call-target discovery) holding non-trivial ETH or blue-chip ERC-20 reserves (`WETH`, `USDC`, `USDT`, `DAI`, `WBTC`, vault/lending pools). Deduplicated by `contract_codehash_set` (`<= 2` block snapshots per unique cluster topology).
- **Zero Harvest-Time Solver Overhead**: Extracting a Pillar-2 cluster requires **zero Z3/SMT solving and zero historical profit trace** — only `eth_getCode`, `topology.rs` closure, reserve slot/balance hydration into `fork_cache/block_<B-1>.json`, and offline `loom-evm v0.21.0` `.lep` compilation.
- **Why Unlabeled Clusters Drive Online RL**: During Stage C.2 online self-play, Gumbel-PUCT (`N = 16–32`) explores the 3-level CoW `revm` state tree $\mathcal{T}$ over Pillar-2 clusters:
  - Whenever search discovers an actual economic extraction ($\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$), it emits $(g = \varphi_{\text{econ}}, z = 1) \in \mathcal{D}_{\text{econ}}$.
  - Even on 100% secure clusters where $\Delta\mathcal{V}_{\text{net}} \le 0$, any multi-step prefix $\tau_{1..k}$ that flips a **Depth-`>= 2` Cross-Morphism Frontier Guard** $g^*$ — defined strictly as a `.lep` guard provably `UNSAT` at depth 1 from $W_0$ whose $\theta_{\text{call}}$-lifted minimal UNSAT read-cone $U(g^*)$ has at least one `(ContractId, SlotFamily)` written by $\tau_{1..k-1}$ — is relabeled in hindsight as $(g = g^*, z = 1) \in \mathcal{D}_{\text{HER}(d \ge 2)}$. This filters out 1-step `deposit -> withdraw` boilerplate while teaching long-horizon cross-contract state-unlocking credit assignment with **zero magic reward-shaping weights**.

### Held-Out Quarantined Benchmark (`DeFiHackLabs`, Strict `0%` Overlap Law)

- Every contract address **and** every victim/implementation runtime `codehash` in `defihacklabs_quarantine.json` (`605` addresses, `578` codehashes) and `defihacklabs_quarantine_2024_2026.json` (`149` addresses, `129` victim codehashes), together with any 1-hop proxy/implementation peer discovered during `topology.rs` closure, is **strictly excluded** from both Pillar 1 and Pillar 2.
- If **any** contract in a candidate Pillar-1 call tree or Pillar-2 cluster matches a quarantined address or quarantined runtime `codehash`, the **entire bundle is dropped**.
- Reserved exclusively for Stage C.0 and Stage C.3 blind out-of-distribution evaluation on Machine C.

---

## 3. Machine A (Archive Node Server) — Pre-Harvest Gate & Execution Runbook

**Executing Agent Objective**: Upgrade sibling `loom-evm` to **`v0.21.0` (`5fa1e964`+)**, recompile `phase0_1k` bytecodes into `v0.21.0` `.lep` shards, harvest balanced multi-era Pillar-1 trajectories (`15k–25k`) and Pillar-2 protocol clusters (`2k–5k`) using the compact `~1.5 KB/row` JSONL schema with proxy-bypassed local RPC, enforce `0` quarantine overlap and `100%` offline replay, and package `dataset_bundle_v04.tar.gz` for Machine C.

### Mandatory Pre-Harvest Step A.1 — Upgrade Sibling `loom-evm` to `v0.21.0` (`5fa1e964`+) & Rebuild `loom-fuzz`

> **HARD PRE-HARVEST BLOCKER**: Do **not** harvest or reuse old `lep_cache/*.lep` binaries compiled with `loom-evm v0.20.2` (`ffb3562d`). Every `.lep` shard shipped to Machine C must be compiled by **`loom-evm v0.21.0` (`5fa1e964`+)** in the Forward Region-MemorySSA binary format (`Region`, `MemoryChain`/`StorageChain`, `ApplyProjection`, `ReducedProduct`, 5-element `RoundingDir`, WPDS `ROBDD`, `lq::world`, `lq::cross`).

```bash
# 1. Verify Z3 is installed on Machine A
which z3 && z3 --version

# 2. Upgrade sibling loom-evm to v0.21.0 (5fa1e964+)
cd /home/stl/loom/loom-evm
git fetch --tags origin
git checkout v0.21.0   # or origin/main >= 5fa1e964
git log -n 1 --oneline # MUST show >= 5fa1e964 (v0.21.0 Forward Region-MemorySSA)

# 3. Build portable x86-64-v3 release binaries (loom-evm CLI + loom-fuzz v0.4)
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --locked
cd /home/stl/loom/loom-fuzz
RUSTFLAGS="-C target-cpu=x86-64-v3" CFLAGS="-march=x86-64-v3" CXXFLAGS="-march=x86-64-v3" \
  cargo build --release --locked --bin loom-fuzz

# 4. Purge stale v0.20.2 .lep cache and recompile existing phase0_1k code_cache/*.hex into v0.21.0 .lep shards
export HARVEST_ROOT="/home/stl/loom/harvest"
export LEP_CACHE_V021="$HARVEST_ROOT/lep_cache_v021"
mkdir -p "$LEP_CACHE_V021"
```

**Gate A.1 (STOP if failed)**:
- `git -C /home/stl/loom/loom-evm merge-base --is-ancestor 5fa1e964 HEAD` exits `0`.
- `cargo test --release` in `/home/stl/loom/loom-fuzz` passes with `0` warnings and loads `v0.21.0` `.lep` shards cleanly.

### Mandatory Pre-Harvest Step A.2 — Compact `~1.5 KB/row` Schema, Topology Dedup Cap, Proxy-Bypass & Pillar-2 Sampler

Before launching full-scale archive scans, enforce four mandatory harvesting invariants:

#### 1. Compact Representation-Independent JSONL Schema (`~1.5 KB/row`, Zero Inline `ExportedGraph`)

Never serialize `ExportedGraph` or text IR into JSONL rows. At `~1.5 KB/row`, **20,000 Pillar-1 trajectories fit in `~30 MB` JSONL** (compared to `22+ GB` at `v0.3`'s `1.1 MB/row`):

```json
{
  "schema": "loom-dataset-v0.4",
  "pillar": "pillar1_trajectory",
  "id": "p1_b19087269_9f3c1a2e4b10",
  "era": "19M",
  "chain_id": 1,
  "fork_block": 19087268,
  "tx_hash": "0x...",
  "manifest_path": "manifests/archive_b19087269_9f3c1a2e4b10.json",
  "fork_cache_path": "fork_cache/block_19087268.json",
  "topo_sig": {
    "codehash_set_sha256": "0x...",
    "selector_multiset_sha256": "0x...",
    "num_contracts": 5,
    "has_splice": true
  },
  "contracts": [
    {"address": "0x...", "codehash": "0x...", "lep_shard": "lep_cache/20266e62...lep", "role": "target"},
    {"address": "0x...", "codehash": "0x...", "lep_shard": "lep_cache/8b5db55f...lep", "role": "peer"}
  ],
  "oracle": {"goal": "econ", "net_gain_wei": "148291044291820000", "gas_used": 342190},
  "trajectory": [
    {"op": "step", "caller": "attacker", "target": "0x...", "selector": "0x128acb08", "value_wei": "0", "calldata_hex": "0x..."},
    {"op": "splice", "call_instance": 0, "target": "0x...", "selector": "0xa9059cbb", "value_wei": "0", "calldata_hex": "0x..."},
    {"op": "commit_tx"}
  ]
}
```

*(For `pillar2_clusters.jsonl`, `"pillar": "pillar2_cluster"` omits `"tx_hash"`, `"oracle.net_gain_wei"`, and `"trajectory"`, recording `"reserve_summary_eth_equiv"` and the `>= 3` closed `"contracts"` entries in `~0.9 KB/row`.)*

#### 2. Canonical `(codehash_set, selector_multiset)` Deduplication Cap

- **Pillar 1**: Cap identical `(codehash_set_sha256, selector_multiset_sha256)` tuples at **`<= 3`** bundles globally, and cap identical `codehash_set_sha256` tuples (ignoring selector permutations) at **`<= 8`** bundles globally so UniswapV2/V3 MEV router loops cannot monopolize any era.
- **Pillar 2**: Cap identical `codehash_set_sha256` clusters at **`<= 2`** distinct block/reserve snapshots (`>= 500,000` blocks apart).

#### 3. Mandatory Local Archive RPC Proxy-Bypass Wrapper

Host HTTP proxy environment variables frequently intercept local `127.0.0.1` / internal LAN archive RPC requests and trigger silent `502`/`504` timeouts. Prefix **every** archive RPC command with an explicit proxy-stripped environment:

```bash
alias rpc_clean='env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy NO_PROXY=127.0.0.1,localhost'
```

Verify archive tracer latency (`< 50 ms`, `"recommended_tracer"` in `{"geth", "parity"}`):

```bash
export ARCHIVE_RPC_URL="http://127.0.0.1:8545"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  NO_PROXY=127.0.0.1,localhost \
  ./target/release/loom-fuzz harvest-probe --rpc-url "$ARCHIVE_RPC_URL"
```

#### 4. Pillar-2 Protocol Cluster Sampler Configuration

- Seed candidate root addresses from multi-contract DeFi events/calls in each era window (`Swap`, `Mint`, `Deposit`, `Borrow`, `FlashLoan`, vault share hooks), run `topology.rs` proxy + storage-pointer + call-target closure, keep clusters with **`>= 3` sharded non-token/peer contracts** and **`>= 10 ETH`-equivalent** pinned reserves in `{ETH, WETH, USDC, USDT, DAI, WBTC}`, hydrate `fork_cache/block_<B-1>.json`, compile `v0.21.0` `.lep` shards, and emit `pillar2_clusters.jsonl` with **zero SMT solver invocation**.

### Step A.3 — Re-Index `phase0_1k` & Harvest Balanced Multi-Era Pillar-1 + Pillar-2 Corpora (`13M–22M`)

1. **Migrate `phase0_1k` Physical Assets to `v0.4` Compact Index (`~1.3 MB` JSONL vs. `977 MB` Legacy)**:
   Convert the 893 verified `phase0_1k` manifests + call-tree trajectories into `$HARVEST_ROOT/v04/phase0_1k_v04.jsonl` referencing shared `manifests/`, `code_cache/`, `fork_cache/`, and newly compiled `lep_cache_v021/*.lep`.
2. **Balanced 4-Era Pillar-1 Harvest (`15,000–25,000` Topology-Deduplicated Trajectories)**:
   Sweep four balanced block eras (`5,000` deduplicated cap per window = `20,000` target):
   - **Era W1 (`13,000,000 – 15,000,000`)**: Classic DeFi v2/v3, early lending/yield vaults (`target: 5,000`, `max_per_topo_sig: 3`).
   - **Era W2 (`15,000,001 – 17,500,000`)**: Post-Merge staking derivatives, concentrated liquidity hooks, algorithmic vaults (`target: 5,000`, `max_per_topo_sig: 3`).
   - **Era W3 (`17,500,001 – 20,000,000`)**: Restaking, meta-routers, Diamond/Beacon modular protocols, EIP-1153 `TSTORE` adoption (`target: 5,000`, `max_per_topo_sig: 3`).
   - **Era W4 (`20,000,001 – 22,200,000`)**: Modern hook/singleton architectures, intent/solver routers, latest Solidity `0.8.2x` / Vyper externals (`target: 5,000`, `max_per_topo_sig: 3`).

```bash
export OUT_V04="$HARVEST_ROOT/v04"
export FORK_CACHE="$HARVEST_ROOT/fork_cache"
export CODE_CACHE="$HARVEST_ROOT/code_cache_v04"
export QUARANTINE_FULL="$HARVEST_ROOT/defihacklabs_quarantine.json"
mkdir -p "$OUT_V04/manifests" "$FORK_CACHE" "$CODE_CACHE" "$LEP_CACHE_V021"

for WINDOW in \
  "13000000:15000000:5000:1000" \
  "15000001:17500000:5000:1000" \
  "17500001:20000000:5000:1000" \
  "20000001:22200000:5000:1000"; do
  IFS=":" read -r START END P1_MAX P2_MAX <<< "$WINDOW"
  TAG="${START}_${END}"

  # Pillar 1: Verified multi-contract value-extraction trajectories (~1.5 KB/row)
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY=127.0.0.1,localhost \
    ./target/release/loom-fuzz harvest-pillar1 \
      --rpc-url "$ARCHIVE_RPC_URL" \
      --start-block "$START" --end-block "$END" \
      --out "$OUT_V04/p1_${TAG}.jsonl" \
      --manifests-dir "$OUT_V04/manifests" \
      --code-cache-dir "$CODE_CACHE" \
      --lep-cache-dir "$LEP_CACHE_V021" \
      --fork-cache-dir "$FORK_CACHE" \
      --quarantine-manifest "$QUARANTINE_FULL" \
      --max-per-topo-sig 3 --max-per-codehash-set 8 \
      --max-samples "$P1_MAX" --workers 8 --resume

  # Pillar 2: Unlabeled high-TVL multi-contract protocol clusters (>= 3 contracts, 0 Z3 solve)
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY=127.0.0.1,localhost \
    ./target/release/loom-fuzz harvest-pillar2 \
      --rpc-url "$ARCHIVE_RPC_URL" \
      --start-block "$START" --end-block "$END" \
      --out "$OUT_V04/p2_${TAG}.jsonl" \
      --manifests-dir "$OUT_V04/manifests" \
      --code-cache-dir "$CODE_CACHE" \
      --lep-cache-dir "$LEP_CACHE_V021" \
      --fork-cache-dir "$FORK_CACHE" \
      --quarantine-manifest "$QUARANTINE_FULL" \
      --min-contracts 3 --min-reserve-eth 10.0 \
      --max-per-codehash-set 2 \
      --max-clusters "$P2_MAX" --workers 8 --resume
done

cat "$OUT_V04"/p1_*.jsonl > "$OUT_V04/pillar1_trajectories.jsonl"
cat "$OUT_V04"/p2_*.jsonl > "$OUT_V04/pillar2_clusters.jsonl"
ls -lh "$OUT_V04/pillar1_trajectories.jsonl" "$OUT_V04/pillar2_clusters.jsonl"
```

### Step A.4 — Strict Zero-Leakage Quarantine Audit & Air-Gapped Offline Replay Gate

Run the mandatory two-part release gate before packaging:

```bash
# 1. Zero-overlap audit across BOTH quarantine manifests (addresses + victim/peer runtime codehashes)
python3 - "$OUT_V04" "$HARVEST_ROOT/defihacklabs_quarantine.json" "$HARVEST_ROOT/defihacklabs_quarantine_2024_2026.json" <<'PY'
import glob, json, os, sys

out_dir, q_full_path, q_blind_path = sys.argv[1], sys.argv[2], sys.argv[3]
q_addrs, q_hashes = set(), set()
for p in (q_full_path, q_blind_path):
    q = json.load(open(p, encoding="utf-8"))
    q_addrs.update(a.lower() for a in q.get("addresses", []))
    q_hashes.update(h.lower().removeprefix("0x") for h in q.get("codehashes", []))

leaks = 0
rows = 0
for jf in ("phase0_1k_v04.jsonl", "pillar1_trajectories.jsonl", "pillar2_clusters.jsonl"):
    path = os.path.join(out_dir, jf)
    if not os.path.exists(path):
        continue
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows += 1
            rec = json.loads(line)
            assert "graph" not in rec, f"Inline ExportedGraph bloat forbidden in {jf}!"
            for c in rec.get("contracts", []):
                addr = c["address"].lower()
                ch = c["codehash"].lower().removeprefix("0x")
                if addr in q_addrs or ch in q_hashes:
                    leaks += 1
print(f"Audited {rows} compact v0.4 rows: quarantine_leaks={leaks}")
assert leaks == 0, f"FATAL: {leaks} quarantine leaks detected!"
PY

# 2. Stratified 100% air-gapped offline replay gate (NO --rpc-url / --fork-url allowed!)
./target/release/loom-fuzz verify-corpus \
  --pillar1 "$OUT_V04/pillar1_trajectories.jsonl" \
  --pillar2 "$OUT_V04/pillar2_clusters.jsonl" \
  --fork-cache-dir "$FORK_CACHE" \
  --lep-cache-dir "$LEP_CACHE_V021" \
  --code-cache-dir "$CODE_CACHE" \
  --sample-stratified 64 \
  --offline-only
```

**Gate A.4 (STOP if failed)**:
1. `quarantine_leaks == 0` across `phase0_1k_v04.jsonl`, `pillar1_trajectories.jsonl`, and `pillar2_clusters.jsonl`.
2. Average JSONL row size is `<= 2.5 KB/row` (`"graph"` key absent from 100% of rows).
3. `verify-corpus --offline-only` achieves **`64 / 64` (`100%`)** exact `revm 42` state hydration + Pillar-1 $\varphi_{\text{econ}}$ reproduction (`0%` `sat_spurious`, `0` network sockets opened).

### Step A.5 — Package `dataset_bundle_v04.tar.gz` for Machine C

```bash
export BUNDLE_STAGE="$HARVEST_ROOT/transfer_v04"
rm -rf "$BUNDLE_STAGE" && mkdir -p "$BUNDLE_STAGE/bin"

cp "$OUT_V04/phase0_1k_v04.jsonl"        "$BUNDLE_STAGE/"
cp "$OUT_V04/pillar1_trajectories.jsonl" "$BUNDLE_STAGE/"
cp "$OUT_V04/pillar2_clusters.jsonl"     "$BUNDLE_STAGE/"
cp ./target/release/loom-fuzz            "$BUNDLE_STAGE/bin/loom-fuzz"
cp -a "$OUT_V04/manifests"               "$BUNDLE_STAGE/manifests"
cp -a "$CODE_CACHE"                      "$BUNDLE_STAGE/code_cache"
cp -a "$LEP_CACHE_V021"                  "$BUNDLE_STAGE/lep_cache"
cp -a "$FORK_CACHE"                      "$BUNDLE_STAGE/fork_cache"

(cd "$BUNDLE_STAGE" && sha256sum *.jsonl bin/loom-fuzz > SHA256SUMS)
tar -I 'zstd -T0 -3' -cf "$HARVEST_ROOT/dataset_bundle_v04.tar.zst" -C "$BUNDLE_STAGE" . \
  || tar -czf "$HARVEST_ROOT/dataset_bundle_v04.tar.gz" -C "$BUNDLE_STAGE" .
ls -lh "$HARVEST_ROOT"/dataset_bundle_v04.tar.*
```

Transfer `dataset_bundle_v04.tar.zst` (or `.tar.gz`) directly to Machine C over LAN/SSH (`scp` / `rsync`) or offline media — **zero Google Drive / cloud staging required**.

---

## 4. Machine C (Single RTX 4090 24 GB Server) — Training & Evaluation Runbook

**Executing Agent Objective**: Unpack `dataset_bundle_v04` onto fast local NVMe storage on Machine C, establish the **Day-0 parameter-free structural baseline (`\ell_{\theta_0} \equiv 0`)**, warm-start the **~1.5M Quotiented `.lep` Hypergraph MPNN** on Pillar 1, run **closed-loop online Gumbel-PUCT + Depth-`>= 2` Causal-Cone HER** self-play across Pillar 1 + Pillar 2 on the single RTX 4090, and run blind quarantined evaluation + mechanical Foundry PoC verification.

### Machine C Resource Profile (Single NVIDIA RTX 4090, 24 GB VRAM, 0 Colab CU)

| Subsystem | Runtime Location | Memory / Latency Footprint |
|---|---|---|
| **3-Level CoW `revm 42` State Tree + `.lep` `ReducedProduct`/`ROBDD`** | Host CPU threads (Rust in-process) | `< 20 µs` Tier-0 transition; `O(1)` `JournaledState` checkpoints preserving EIP-1153 `TSTORE` & flash-loan frames |
| **Tier-1 Spine-Lazy $\theta_{\text{call}}$ `QF_BV` + Bilevel Prefix Optimizer** | Host CPU threads (Rust in-process) | Triggered on `~5%` frontier edges; `~1.2 ms` raw-`revm` dyadic/coordinate optimization over $\gamma(\Pi_{1..k})$ |
| **`~1.5M` Quotiented `.lep` Hypergraph Pointer-Value MPNN ($f_\theta$)** | RTX 4090 GPU (in-process Rust FFI, zero HTTP IPC) | `< 6 MB` weights; `< 50 µs – 0.15 ms` incremental dirty-slot forward pass; `< 2.0 GB` total VRAM during batched `BCE + KL` updates |

### Stage C.0 — Day-0 Parameter-Free Structural Baseline (`\ell_{\theta_0} \equiv 0`)

Before training any neural parameters, `loom-fuzz v0.4` initializes $\ell_{\theta_0}(a \mid s, g) \equiv 0$, running closed-loop Gumbel-PUCT (`N = 16–32`) guided purely by the **exact parameter-free shortest causal hop-distance prior** on the live `.lep` read/write hypergraph $\mathcal{H}_{\text{lep}}(s)$:

$$\log P_0(a \mid s, g) = -d_{\mathcal{H}_{\text{lep}}(s)}(a, g), \qquad \ell_{\theta_0} \equiv 0$$

combined with the 2-tier symbolic-concrete execution cascade, sound cross-contract UNSAT sibling masking, and the bilevel joint prefix continuous optimizer:

```bash
export DATA_DIR="/data/loom-v04"
mkdir -p "$DATA_DIR" /data/runs/stage_c0
tar -xf /path/to/dataset_bundle_v04.tar.zst -C "$DATA_DIR"
(cd "$DATA_DIR" && sha256sum -c SHA256SUMS)

# 1. Air-gapped sanity benchmark on reusable phase0_1k_v04 (893 verified 4-era bundles, 0 RPC)
"$DATA_DIR/bin/loom-fuzz" bench \
  --corpus "$DATA_DIR/phase0_1k_v04.jsonl" \
  --fork-cache-dir "$DATA_DIR/fork_cache" \
  --lep-cache-dir "$DATA_DIR/lep_cache" \
  --policy prior-only \
  --puct-sims 16 \
  --offline-only \
  --out /data/runs/stage_c0/phase0_1k_day0.json

# 2. Day-0 parameter-free baseline on the held-out quarantined DeFiHackLabs blind suite
"$DATA_DIR/bin/loom-fuzz" bench \
  --corpus /data/benchmarks/defihacklabs_blind_2024_2026.jsonl \
  --fork-cache-dir /data/benchmarks/blind_fork_cache \
  --lep-cache-dir /data/benchmarks/blind_lep_cache_v021 \
  --policy prior-only \
  --puct-sims 32 \
  --out /data/runs/stage_c0/blind_day0.json
```

**Gate C.0**:
- `sat_spurious == 0` (`0.0%`) across all evaluated bundles.
- Tier-0 handles `>= 90%` of tree transitions in `< 50 µs` median latency, and `blind_day0.json` records the exact parameter-free solve count and median expansions-to-conviction so every neural gain in Stages C.1–C.2 is strictly measured against $\ell_{\theta_0} \equiv 0$.

### Stage C.1 — Pillar-1 Trajectory Warm-Start of the `~1.5M` `.lep` Hypergraph MPNN (Minutes on RTX 4090)

Warm-start the residual logits $\ell_\theta(a \mid s, g)$ and value head $V_\theta(s, g) \in (0, 1)$ over `pillar1_trajectories.jsonl` (`15k–25k` topology-deduplicated mainnet trajectories):
- Precompiles static hypergraph embeddings $E_{\text{static}}$ once per unique `.lep` bundle (`RegionMorphism`, `SlotFamily`, `CallSite`, `FrontierGuard` nodes; `RoundingDir` polarities; `reentrant_feasible`/`torn_return` edges; `ReducedProduct` invariants).
- Trains $f_\theta$ on `(state s, goal g = \varphi_econ, target morphism a*, z in {0, 1})` transitions replayed directly through `revm 42` on `fork_cache/`.

```bash
nvidia-smi
mkdir -p /data/runs/stage_c1

"$DATA_DIR/bin/loom-fuzz" train-warmstart \
  --pillar1 "$DATA_DIR/pillar1_trajectories.jsonl" \
  --fork-cache-dir "$DATA_DIR/fork_cache" \
  --lep-cache-dir "$DATA_DIR/lep_cache" \
  --device cuda:0 \
  --val-split-by-codehash-set 0.10 \
  --epochs 10 \
  --batch-size 128 \
  --lr 3e-4 \
  --out /data/runs/stage_c1/mpnn_warmstart.safetensors
```

**Gate C.1 (Completes in `< 15 min` on a single RTX 4090)**:
- Held-out topology validation (`10%` disjoint `codehash_set` split) shows strictly lower policy cross-entropy and higher top-1 / top-4 target-morphism recall than the Day-0 structural prior $-d_{\mathcal{H}_{\text{lep}}(s)}(a, g)$ alone, with calibrated $V_\theta \in (0, 1)$ Brier score decreasing monotonically.

### Stage C.2 — Closed-Loop Online Gumbel-PUCT + Depth-`>= 2` Causal-Cone HER Self-Play

Launch closed-loop stateful RL across the combined **Pillar-1 (`15k–25k`) + Pillar-2 (`2k–5k`)** air-gapped `fork_cache` environments on Machine C:

1. **Parallel Rust CoW Actors**: Expand the 3-level CoW state tree $\mathcal{T}$ ($W_t$, intra-tx `JournaledState` $J_{t,i}$, callback splice $(J_p, \Phi^{\text{post}})$) quotiented by $\Sigma_{\text{lep}}(J) = (\text{ROBDD\_cofactor\_mask}(J), \text{div\_sign\_regime}(J))$ with 2-slot Pareto-extremal `Div` archives $(\arg\min r_m, \arg\max r_m)$.
2. **Gumbel-PUCT (`N = 16–32`) & Sound Cross-Contract UNSAT Masking**: Selects actions using Gumbel-Top-$k$ sequential halving over $\log P_\theta(a \mid s, g) = -d_{\mathcal{H}_{\text{lep}}(s)}(a, g) + \ell_\theta(a \mid s, g)$ and $V_\theta(s, g)$. When $(s, a)$ returns `UNSAT` whose $\theta_{\text{call}}$-lifted minimal core read-cone $U$ consists **100% of closed sharded `(ContractId, SlotFamily)` leaves** (zero existential unsharded `ReturnData`), sibling morphisms $a'$ with $\text{Writes}(a') \cap U = \emptyset$ are soundly masked at $s$ until $U$ is modified.
3. **Unsharded External Callee Input-Taint Split**: For unsharded external contracts (Vyper / custom assembly), $x$-free calls ground concretely on $J$, while $x$-tainted calls introduce existential bitvector $r_{\text{call}}$ in Tier-1 `QF_BV` and close $|C_{\text{ext}}(J, f(x)) - r^*_{\text{call}}| \to 0$ via raw-`revm` secant/zero-order refinement — ensuring zero false-UNSAT and zero spurious-SAT.
4. **Zero-Magic-Weight Loss with Depth-`>= 2` Causal-Cone HER**:
   - $\mathcal{D}_{\text{econ}}$: Trajectories achieving $\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$ yield $(g = \varphi_{\text{econ}}, z = 1)$.
   - $\mathcal{D}_{\text{HER}(d \ge 2)}$: Trajectories flipping a Depth-`>= 2` frontier guard $g^*$ (provably `UNSAT` at depth 1 from $W_0$, with $\text{Writes}(\tau_{1..k-1}) \cap U(g^*) \ne \emptyset$) are relabeled as $(g = g^*, z = 1)$, paired with failed root searches $(z = 0)$.
   - Updated continuously on `cuda:0` with **zero scalar reward-mixing constants**:
     $$\mathcal{L}(\theta) = \mathbb{E}_{(s, g, \pi_{\text{Gumbel}}, z) \sim \mathcal{D}_{\text{econ}} \cup \mathcal{D}_{\text{HER}(d \ge 2)}} \Big[ \text{BCE}\big(V_\theta(s, g), z\big) + D_{\text{KL}}\big(\pi_{\text{Gumbel}}(\cdot \mid s, g) \,\|\, \pi_\theta(\cdot \mid s, g)\big) \Big], \quad z \in \{0, 1\}.$$

```bash
mkdir -p /data/runs/stage_c2

"$DATA_DIR/bin/loom-fuzz" train-rl \
  --pillar1 "$DATA_DIR/pillar1_trajectories.jsonl" \
  --pillar2 "$DATA_DIR/pillar2_clusters.jsonl" \
  --fork-cache-dir "$DATA_DIR/fork_cache" \
  --lep-cache-dir "$DATA_DIR/lep_cache" \
  --init-weights /data/runs/stage_c1/mpnn_warmstart.safetensors \
  --device cuda:0 \
  --env-workers 16 \
  --puct-sims 32 \
  --her-min-depth 2 \
  --replay-capacity 250000 \
  --batch-size 256 \
  --lr 1e-4 \
  --save-every 1000 \
  --out /data/runs/stage_c2
```

**Gate C.2**:
- Unhinted $\varphi_{\text{econ}}$ solve rate on held-out Pillar-1 validation topologies and Depth-`>= 2` frontier guard unlock rate on held-out Pillar-2 clusters climb monotonically over Stage C.0 and Stage C.1.
- `sat_spurious == 0` throughout training (every positive $z = 1$ transition is backed by a concrete non-reverting `revm 42` checkpoint).

### Stage C.3 — Blind Quarantined Evaluation & Mechanical Foundry PoC Verification (`0%` `sat_spurious`)

Evaluate the trained checkpoint `/data/runs/stage_c2/mpnn_best.safetensors` against the held-out quarantined `DeFiHackLabs` benchmark under identical search budgets as Stage C.0, then mechanically serialize and verify every discovered exploit:

```bash
mkdir -p /data/runs/stage_c3/pocs

# 1. Blind quarantined evaluation (identical --puct-sims & budget as Stage C.0 blind_day0.json)
"$DATA_DIR/bin/loom-fuzz" bench \
  --corpus /data/benchmarks/defihacklabs_blind_2024_2026.jsonl \
  --fork-cache-dir /data/benchmarks/blind_fork_cache \
  --lep-cache-dir /data/benchmarks/blind_lep_cache_v021 \
  --weights /data/runs/stage_c2/mpnn_best.safetensors \
  --puct-sims 32 \
  --emit-pocs /data/runs/stage_c3/pocs \
  --out /data/runs/stage_c3/blind_v04_rl.json

# 2. 1-command deterministic offline replay + mechanical Foundry `forge test` verification
for POC in /data/runs/stage_c3/pocs/*/poc.json; do
  CASE_DIR="$(dirname "$POC")"
  "$DATA_DIR/bin/loom-fuzz" replay "$POC" --fork-cache-dir /data/benchmarks/blind_fork_cache
  "$DATA_DIR/bin/loom-fuzz" exploit "$POC" --out "$CASE_DIR/foundry" && (cd "$CASE_DIR/foundry" && forge test -vv)
done
```

### Final Promotion & Ablation Acceptance Criteria

A `v0.4` checkpoint is promoted to production iff **all four** gates hold simultaneously:
1. **Strict Zero Leakage**: `0` address and `0` runtime `codehash` overlap between `pillar1_trajectories.jsonl` $\cup$ `pillar2_clusters.jsonl` and `defihacklabs_quarantine*.json`.
2. **Zero Spurious Convictions**: **`0%` `sat_spurious`** — every reported conviction satisfies $\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$ in concrete non-reverting `revm 42` execution from $W_0$ to committed $W_T$.
3. **Monotonic Ablation Progression**: On the identical blind quarantined benchmark and simulation budget (`N = 32`), **Stage C.2 (Online Gumbel-PUCT + Depth-`>= 2` HER)** strictly outperforms **Stage C.1 (Pillar-1 Warm-Start)** and **Stage C.0 (Day-0 Parameter-Free Prior $\ell_{\theta_0} \equiv 0$)** in solved cases and/or median tree simulations-to-conviction.
4. **100% Mechanical PoC Reproducibility**: Every discovered blind exploit serializes directly from its committed transaction & router call trace $(W_0 \to W_T)$ — with **zero vulnerability-family templates** — and passes both deterministic `loom-fuzz replay` and standalone Foundry `forge test`.
