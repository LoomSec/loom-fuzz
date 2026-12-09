# Loom-Synth v0.3 — 3-Machine Agent-Executable Data, Training & Inference Runbook

This document is the **100% self-contained, agent-executable runbook** for harvesting verified multi-contract EVM data, running 4-phase GPU training within a **2,583.08 Colab Compute Unit (CU)** budget, and deploying **Loom-Synth v0.3** across three physically isolated machines / internal networks.

---

## Quick Index for Executing Agents

If you are an AI agent (or engineer) landing on one of the three machines, jump directly to your assigned section and enforce every precondition and pass/fail gate in order:

| Machine | Hardware & Network Role | Jump To | Primary Inputs | Required Outputs & Success Gate |
|---|---|---|---|---|
| **Machine A** | **Internal Archive Node Server** *(EPYC 7713 / Linux x86_64, 0 Colab CU, internal RPC only)* | [§1. Machine A — Archive Node Server](#1-machine-a--archive-node-server-offline-data-harvesting-0-colab-cu) | Sibling `loom-evm` + `loom-fuzz`, `z3`, internal `ARCHIVE_RPC_URL`, DeFiHackLabs quarantine manifest | `dataset_bundle.tar.gz` (`sft_train.jsonl`, `quarantined_mainnet_tasks.jsonl`, `bin/loom-fuzz`, `fork_cache/`, `lep_cache/`, `manifests/`, `code_cache/`, `checkpoint.json`) uploaded to Google Drive `MyDrive/loom-synth-v0.3/` (`<= 5 GB`) or HuggingFace Private Dataset (`> 5 GB`). Gate: `--probe` `recommended_tracer != none`, 50-sample smoke → 1,000-sample Phase 0 → 15k–25k deduplicated formal corpus, `0` quarantine leaks. |
| **Machine B** | **Google Colab** *(L4 24 GB + A100-80GB, 2,583.08 CU budget, no access to internal archive IP)* | [§2. Machine B — Google Colab](#2-machine-b--google-colab-258308-cu-4-phase-training-plan) | `dataset_bundle.tar.gz` in `MyDrive/loom-synth-v0.3/` (or HF Private Dataset), `apt install z3` | Trained & merged `loom-synth-7b-rtx4090/` FP8/BF16 checkpoint in `MyDrive/loom-synth-v0.3/`. Gate: `phase0_smoke_3b` PASS → `phase1_sft_7b` loss converges → `phase2_grpo_7b` reward rises (`0% sat_spurious`) → `phase3_export_4090` + `runtime.unassign()`. |
| **Machine C** | **Internal RTX 4090 (24 GB) Server** *(Step 0 zero-shot baseline & final production inference)* | [§3. Machine C — RTX 4090 Server](#3-machine-c--rtx-4090-24-gb-server-step-0-zero-shot-baseline--production-inference) | `loom-fuzz` release binary, `requirements.txt`, pretrained `Qwen/Qwen2.5-Coder-7B-Instruct` (Step 0) → trained `loom-synth-7b-rtx4090/` (final) | Step C.0 zero-shot 21-case baseline JSON/log **before** Phase 1; Step C.1 live `loom-synth.server` (`--dtype fp8 --batch-g 8..16`) + end-to-end `loom-fuzz run` → 1-cmd `replay` → `exploit --fork`. |

> **Air-Gap Transfer Rule**: Machine A, Machine B, and Machine C **never** need direct network connectivity to each other. All datasets, binaries, and pinned RPC disk caches (`fork_cache/`) move offline via `dataset_bundle.tar.gz` (Machine A → Google Drive / HF Private Dataset → Machine B) and `loom-synth-7b-rtx4090/` (Machine B → Google Drive → Machine C).

---

## 0. Verified v0.3.0 Core 1 Baseline (Concolic Symbolic EVM in `revm 42`)

Core 1 (`crates/cegis/src/concolic/`, exact 1-to-1 shadow symbolic execution inside `revm 42` + `.lep`-ICFG-guided generational branch negation + `QF_ABV` Z3/Yices) has been end-to-end verified on **21 real Ethereum mainnet exploit contracts** with **zero manual concrete constants**:

| Metric | Verified Result |
|---|---|
| Real ETH Mainnet Upper Bound (`eval-cegis --fork`) | **`18 / 21` (`85.7%`) `sat_confirmed`** across **8 vulnerability families** (`access_control`, `arbitrary_call`, `reentrancy`, `spot_price`, `nominal_accounting`, `reward_checkpoint_transfer`, `credential_not_bound`, `token_hook_pair_sync`) |
| Spurious SAT Rate (`sat_spurious`) | **`0 / 21` (`0.0%`)** — eliminated by construction via live `revm 42` shadow execution |
| Median Z3 Solve Time (`smt_ms`) | **`14.8 ms`** across Z3-solved cases (`0.0 ms` overall median; max `139.4 ms`) |
| 1-Command Deterministic `replay` (auto-inheriting `poc.fork`) | **`16 / 16` (`100.0%`) PASS** |
| Live Foundry `forge test` (`exploit --fork` / L2) | **`11 / 13` PASS** (`GFOX`, `NOON`, `Bancor`, `MEV_0ad8`, `SpankChain`, `vvisr-rewards`, `Yearn_ydai`, `Popsicle`, `PLN`, `anyswap-v4router`, `socket-route`) |
| Workspace Test & Lint Gate | **`58 / 58` Rust release tests PASS**, **`0` `clippy -D warnings`**, **`18 / 18` Python unit tests PASS** |

Every skeleton $\sigma \in \lambda_{\text{EVM}}$ proposed by Core 2 is graded by a **sound, sub-20ms, 0%-spurious exact Verifier** (`loom-fuzz eval-cegis`), giving Pure Binary GRPO (`R = 1.0` iff `sat_confirmed`, `0.0` otherwise) a noise-free RLVR signal.

---

## 1. Machine A — Archive Node Server (Offline Data Harvesting, 0 Colab CU)

**Executing Agent Objective**: Build a portable `loom-fuzz` binary, verify archive-node tracer support, harvest verified multi-contract block `B-1` bundles + `MinimalUnsatCore` repair pairs with zero DeFiHackLabs leakage, populate an offline `fork_cache/`, and pack a self-contained transfer bundle for Machine B (Colab).

### Preconditions (Machine A)
- Linux x86_64 server with Rust toolchain (`cargo`, `rustc`), Python 3.10+ (zero pip dependencies required for `harvest_archive.py`), and `z3` (`sudo apt-get update && sudo apt-get install -y z3`).
- Local or internal-network Ethereum Archive Node RPC URL (`ARCHIVE_RPC_URL`) supporting either `debug_traceBlockByNumber` (`callTracer`, Geth/Reth) or `trace_block` (Erigon/Nethermind/OpenEthereum).
- DeFiHackLabs quarantine JSON / address blocklist (`QUARANTINE_MANIFEST`) covering **all** 2024–2026 ETH mainnet blind test contracts (and any held-out evaluation addresses).

### Step A.0 — Clone Sibling Repos, Install Z3 & Build Portable `x86-64-v3` Binary

`loom-fuzz` depends on sibling `../loom-evm` (`Cargo.toml` path `../../../loom-evm` from `crates/*/`). Building with `RUSTFLAGS="-C target-cpu=x86-64-v3"` (AVX2 + BMI2, zero AVX-512) produces a fast release binary that runs cleanly on **both** AMD EPYC 7713 (Zen 3) and Google Colab Intel Xeon / AMD EPYC hosts:

```bash
# 1. Install Z3 SMT solver
sudo apt-get update -qq && sudo apt-get install -y -qq z3
which z3

# 2. Clone sibling repositories side by side
mkdir -p ~/LoomSec && cd ~/LoomSec
git clone git@github.com:LoomSec/loom-evm.git loom-evm
git clone git@github.com:LoomSec/loom-fuzz.git loom-fuzz
cd ~/LoomSec/loom-fuzz

# 3. Build portable x86-64-v3 release binary (fast on EPYC 7713 AND portable to Colab)
RUSTFLAGS="-C target-cpu=x86-64-v3" CFLAGS="-march=x86-64-v3" CXXFLAGS="-march=x86-64-v3" \
  cargo build --release --locked --bin loom-fuzz

# Optional: build all 3 objdump-audited ISA variants (x86-64, x86-64-v3, x86-64-v4)
# ./scripts/build_release.sh v0.3.0

./target/release/loom-fuzz --help
```

**Gate A.0**: `which z3` exits `0` and `./target/release/loom-fuzz --help` lists `run`, `export-graph`, `eval-cegis`, `replay`, `exploit`.

### Step A.1 — 5-Second Archive RPC Capability Probe (`--probe`)

Run the zero-dependency standalone harvester in `--probe` mode first:

```bash
export ARCHIVE_RPC_URL="http://127.0.0.1:8545"
# Optional if your archive node uses Bearer auth:
# export BLOCKMACHINE_API_KEY="<token>"

python3 python/loom_synth/harvest_archive.py \
  --rpc-url "$ARCHIVE_RPC_URL" \
  --probe
```

**Gate A.1 (STOP if failed)**: Inspect the JSON output and confirm:
- `"recommended_tracer"` is **`"geth"`** (`debug_traceBlockByNumber` with `callTracer`) or **`"parity"`** (`trace_block`), **NOT `"none"`**.
- `chain_id == 1` (ETH mainnet) and `eth_getStorageAt` / `eth_getLogs` latencies are healthy (`< 50ms` local).

### Step A.2 — 3-Tier Sample Progression (50 → 1,000 → 15,000–25,000 Deduplicated Topologies)

Always scale through three explicit tiers, passing **`--fork-cache-dir`** on every run so every fetched bytecode, storage slot, and block header is persisted to disk for **air-gapped offline replay on Colab**.

> **Codehash Topology Deduplication Rule**: Mainnet MEV bots and UniswapV2/V3 routers repeat identical multi-contract codehash tuples across thousands of blocks. Enforce **unique multi-contract topology deduplication** (canonical sorted `codehash` set per bundle, capping identical topologies to `<= 3` distinct state/block snapshots) before counting toward the 15k–25k target so MEV pools never flood the dataset!

#### Tier 1 — 50-Sample Smoke Gate (10–15 min)

```bash
export HARVEST_ROOT="/data/loom-harvest"
export FORK_CACHE="$HARVEST_ROOT/fork_cache"
export LEP_CACHE="$HARVEST_ROOT/lep_cache"
export QUARANTINE_MANIFEST="/path/to/defihacklabs_quarantine.json"
mkdir -p "$HARVEST_ROOT/smoke50" "$FORK_CACHE" "$LEP_CACHE"

NO_PROXY=127.0.0.1,localhost python3 python/loom_synth/harvest_archive.py \
  --rpc-url "$ARCHIVE_RPC_URL" \
  --start-block 18500000 \
  --end-block 18520000 \
  --out-dir "$HARVEST_ROOT/smoke50" \
  --loom-fuzz-bin ./target/release/loom-fuzz \
  --quarantine-manifest "$QUARANTINE_MANIFEST" \
  --fork-cache-dir "$FORK_CACHE" \
  --lep-cache-dir "$LEP_CACHE" \
  --workers 4 \
  --max-samples 50 \
  --resume
```

**Gate A.2.1**: Confirm `smoke50/checkpoint.json` shows `sat_confirmed >= 30`, `smoke50/sft_train.jsonl` contains both base skeletons and paired `MinimalUnsatCore` repair records, `smoke50/grpo_tasks.jsonl` has multi-contract (`>= 2`) bundles pinned to `fork_block = B - 1`, `fork_cache/block_*.json`, `lep_cache/*.lep`, `manifests/`, and `code_cache/` are all populated, and `0` quarantined addresses/codehashes appear.

#### Tier 2 — 1,000-Sample Multi-Year Phase 0 L4 Smoke Corpus

Sweep four distinct protocol eras (`250` samples per window = `1,000` diverse samples total) so Phase 0 on Colab L4 validates all Solidity 0.4–0.8 eras, proxies, hooks, and callbacks before touching A100 CUs:

```bash
mkdir -p "$HARVEST_ROOT/phase0_1k"

for RANGE in "13000000:13200000" "16000000:16200000" "19000000:19200000" "21000000:21200000"; do
  START="${RANGE%:*}"
  END="${RANGE#*:}"
  TAG="${START}_${END}"
  NO_PROXY=127.0.0.1,localhost python3 python/loom_synth/harvest_archive.py \
    --rpc-url "$ARCHIVE_RPC_URL" \
    --start-block "$START" \
    --end-block "$END" \
    --out-dir "$HARVEST_ROOT/phase0_1k/$TAG" \
    --loom-fuzz-bin ./target/release/loom-fuzz \
    --quarantine-manifest "$QUARANTINE_MANIFEST" \
    --fork-cache-dir "$FORK_CACHE" \
    --lep-cache-dir "$LEP_CACHE" \
    --workers 4 \
    --max-samples 250 \
    --resume
done

# Merge the 4 multi-year windows into phase0_1k/{sft_train,grpo_tasks}.jsonl + manifests/ + code_cache/
mkdir -p "$HARVEST_ROOT/phase0_1k/manifests" "$HARVEST_ROOT/phase0_1k/code_cache"
cp -n "$HARVEST_ROOT"/phase0_1k/*/manifests/*.json "$HARVEST_ROOT/phase0_1k/manifests/" 2>/dev/null || true
cp -n "$HARVEST_ROOT"/phase0_1k/*/code_cache/*.hex "$HARVEST_ROOT/phase0_1k/code_cache/" 2>/dev/null || true
cat "$HARVEST_ROOT"/phase0_1k/*/sft_train.jsonl > "$HARVEST_ROOT/phase0_1k/sft_train.jsonl"
cat "$HARVEST_ROOT"/phase0_1k/*/grpo_tasks.jsonl > "$HARVEST_ROOT/phase0_1k/grpo_tasks.jsonl"
wc -l "$HARVEST_ROOT/phase0_1k/sft_train.jsonl" "$HARVEST_ROOT/phase0_1k/grpo_tasks.jsonl"
```

**Gate A.2.2**: `>= 800` verified `grpo_tasks.jsonl` records and `>= 1,200` `sft_train.jsonl` records across all four eras, `0` quarantine leaks.

#### Tier 3 — Formal 7B A100-80GB Corpus (15,000–25,000 Unique Multi-Contract Topologies)

Build the **3-pillar zero-leakage dataset**:

| Pillar | Source & Tool | Target Volume | Role in Training |
|---|---|---:|---|
| **Pillar 1 (Primary Real Multi-Contract Corpus)** | Internal Archive Node via `harvest_archive.py` (blocks strictly snapped to `B - 1`, strict zero-altcoin-spend conservation filter `net_delta[T] >= 0` across every ERC-20 `Transfer` token, call-tree `manifests/*.json` without slow `--auto-topology`, single batched `eval-cegis` verification + paired `MinimalUnsatCore` repairs, **codehash-topology deduplicated** so MEV pools cannot dominate) | **15,000 – 25,000** unique multi-contract topologies (`>= 2` contracts, positive net ETH/WETH/USDC/USDT/DAI/WBTC gain) | Primary SFT distribution (65–70%) & primary GRPO RLVR pool |
| **Pillar 2 (Strict Temporal-Split Historical Exploits)** | **Train split**: 2018–2023 historical exploits + non-ETH chains (BSC/Arbitrum/Polygon/Optimism). **Blind test split (STRICTLY QUARANTINED)**: 2024–2026 Ethereum mainnet exploits. | **200 – 500** multi-step/callback exploit trajectories | High-signal multi-step & flash-loan/reentrancy `splice` grounding |
| **Pillar 3 (Cold-Start Grammar Scaffolding)** | `python3 -m loom_synth.synth_data` (grammar-driven multi-contract state machines + `.lep` algebraic perturbations + HER) | **5,000 – 10,000** records (**strictly capped at 15–20%** of total SFT mix) | EBNF syntax & UNSAT-repair bootstrapping without diluting real mainnet bytecode distributions |

```bash
mkdir -p "$HARVEST_ROOT/full"

# Pillar 1: Resumable full archive harvest (pre-2024 window + quarantined post-2024 windows)
NO_PROXY=127.0.0.1,localhost python3 python/loom_synth/harvest_archive.py \
  --rpc-url "$ARCHIVE_RPC_URL" \
  --start-block 13000000 \
  --end-block 18900000 \
  --out-dir "$HARVEST_ROOT/full" \
  --loom-fuzz-bin ./target/release/loom-fuzz \
  --quarantine-manifest "$QUARANTINE_MANIFEST" \
  --fork-cache-dir "$FORK_CACHE" \
  --lep-cache-dir "$LEP_CACHE" \
  --workers 4 \
  --max-samples 20000 \
  --resume

# Deduplicate by sorted multi-contract codehash topology (cap <= 3 snapshots per unique topology)
python3 - "$HARVEST_ROOT/full/grpo_tasks.jsonl" "$HARVEST_ROOT/full/grpo_tasks_dedup.jsonl" <<'PY'
import json, sys
from collections import Counter
src, dst = sys.argv[1], sys.argv[2]
counts = Counter()
kept = total = 0
with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    for line in fin:
        if not line.strip():
            continue
        total += 1
        rec = json.loads(line)
        contracts = rec.get("graph", {}).get("contracts", [])
        topo_key = tuple(sorted(str(c.get("codehash", c.get("address", ""))) for c in contracts))
        if counts[topo_key] >= 3:
            continue
        counts[topo_key] += 1
        fout.write(line)
        kept += 1
print(f"Topology dedup: kept {kept}/{total} records across {len(counts)} unique multi-contract topologies")
PY

# Pillar 3: 15-20% synthetic grammar + real .lep perturbation cold-start scaffolding
PYTHONPATH=python python3 -m loom_synth.synth_data \
  --out "$HARVEST_ROOT/full/sft_synth_pillar3.jsonl" \
  --count 4000 \
  --min-contracts 2 --max-contracts 6 \
  --mainnet-graphs "$HARVEST_ROOT/full/grpo_tasks_dedup.jsonl" \
  --seed 42

# Merge SFT pillars (keep Pillar 3 <= 20% of total lines)
cat \
  "$HARVEST_ROOT/full/sft_train.jsonl" \
  "$HARVEST_ROOT/full/sft_synth_pillar3.jsonl" \
  > "$HARVEST_ROOT/full/sft_merged.jsonl"
# Append Pillar 2 (2018-2023 + non-ETH) if prepared separately:
# cat "$HARVEST_ROOT/pillar2_train_2018_2023.jsonl" >> "$HARVEST_ROOT/full/sft_merged.jsonl"
wc -l "$HARVEST_ROOT/full/sft_merged.jsonl" "$HARVEST_ROOT/full/grpo_tasks_dedup.jsonl"
```

### Step A.3 — Pack Air-Gapped Transfer Bundle (`fork_cache/`, `lep_cache/`, `manifests/`, `code_cache/`, `bin/loom-fuzz`)

> **CRITICAL AIR-GAP RULE**: Always include `fork_cache/` (block-keyed `block_<N>.json` snapshots), `lep_cache/` (codehash-keyed `<sha>.lep` shards), `manifests/`, `code_cache/`, and the portable `x86-64-v3` `bin/loom-fuzz` binary inside the transfer bundle! Colab (Machine B) **cannot** reach your internal archive node IP during Phase 2 GRPO; `loom-fuzz eval-cegis --fork --fork-block <N> --fork-cache-dir <dir> --lep-cache-dir <dir>` runs **100% offline with NO `--fork-url`**.

```bash
export TRANSFER_DIR="$HARVEST_ROOT/transfer"
rm -rf "$TRANSFER_DIR" && mkdir -p "$TRANSFER_DIR/bin"

# Swap phase0_1k/ for full/ depending on which tier you are shipping
cp "$HARVEST_ROOT/full/sft_merged.jsonl"            "$TRANSFER_DIR/sft_train.jsonl"
cp "$HARVEST_ROOT/full/grpo_tasks_dedup.jsonl"      "$TRANSFER_DIR/grpo_tasks.jsonl"
cp "$HARVEST_ROOT/full/grpo_tasks_dedup.jsonl"      "$TRANSFER_DIR/quarantined_mainnet_tasks.jsonl"
cp "$HARVEST_ROOT/full/checkpoint.json"             "$TRANSFER_DIR/checkpoint.json"
cp ./target/release/loom-fuzz                       "$TRANSFER_DIR/bin/loom-fuzz"
cp -a "$FORK_CACHE"                                 "$TRANSFER_DIR/fork_cache"
cp -a "$LEP_CACHE"                                  "$TRANSFER_DIR/lep_cache"
cp -a "$HARVEST_ROOT/full/manifests"                "$TRANSFER_DIR/manifests"
cp -a "$HARVEST_ROOT/full/code_cache"               "$TRANSFER_DIR/code_cache"

# Pack self-contained bundle (single-dir runs can also use `harvest_archive.py --pack-tarball ... --include-bin ...`)
tar -czvf "$HARVEST_ROOT/dataset_bundle.tar.gz" -C "$TRANSFER_DIR" .
ls -lh "$HARVEST_ROOT/dataset_bundle.tar.gz"
sha256sum "$HARVEST_ROOT/dataset_bundle.tar.gz"
```

### Step A.4 — Upload Target (Choose Based on Bundle Size)

- **Bundle `<= 5 GB` (Recommended for Phase 0 `phase0_1k` & typical compressed Pillar 1)**:
  Upload `dataset_bundle.tar.gz` to **Google Drive** at exact path:
  ```
  MyDrive/loom-synth-v0.3/dataset_bundle.tar.gz
  ```
  *(Unpacked contents in Drive will be `sft_train.jsonl`, `quarantined_mainnet_tasks.jsonl`, `bin/loom-fuzz`, `fork_cache/`, `checkpoint.json`.)*
- **Bundle `> 5 GB` (Large 25k corpus + full `fork_cache/`)**:
  Upload to a **HuggingFace Private Dataset** (e.g. `LoomSec/loom-synth-v03-private`) using `huggingface-cli upload --repo-type dataset --private` so Colab downloads directly onto fast local NVMe SSD (`/content/data/`) without saturating Google Drive quota.

---

## 2. Machine B — Google Colab (2,583.08 CU 4-Phase Training Plan)

**Executing Agent Objective**: Unpack the air-gapped bundle, install `z3`, wire offline `fork_cache/` into `loom-fuzz eval-cegis`, execute **Phase 0 → Phase 1 → Phase 2 → Phase 3** in strict order (passing every gate before advancing), flush checkpoints to Google Drive, and call `runtime.unassign()` immediately after every run.

### Compute Unit Budget Allocation (Total ~1,640 CU Spent / ~943 CU Reserve)

| Phase | `PHASE` Value | Colab Runtime | Preset & Architecture | Workload | Est. Time | Est. CU |
|---|---|---|---|---|---:|---:|
| **Phase 0** *(Smoke Gate)* | `phase0_smoke_3b` | **L4 (24 GB)** | `smoke-3b-l4` (`Qwen2.5-Coder-3B-Instruct` BF16, LoRA `r=32`, 4-layer Graphormer `d=256`, `32` soft tokens) | `phase0_1k` SFT (`100` steps) + `50`-step GRPO (`G=8`) + Drive auto-resume + `eval-cegis` offline verification | ~4 h | **~20 CU** |
| **Phase 1** *(SFT)* | `phase1_sft_7b` | **A100-80GB** | `prod-7b-a100` (`Qwen2.5-Coder-7B-Instruct` BF16, LoRA `r=64, alpha=128`, 6-layer Graphormer `d=512`, `64` soft tokens) | Full 3-pillar `sft_train.jsonl` (15k–25k archive + Pillar 2 + `<=20%` Pillar 3 + `MinimalUnsatCore` repairs), 2 epochs, `grad_accum=16` | ~20 h *(2×12h)* | **~320 CU** |
| **Phase 2** *(GRPO RLVR)* | `phase2_grpo_7b` | **A100-80GB** | `prod-7b-a100` (7B BF16 policy + frozen SFT ref, `G=8`, `kl_beta=0.04`, `lr_lora=5e-6`, `lr_graph=2e-5`) | 100% verified `quarantined_mainnet_tasks.jsonl`, graded locally by `loom-fuzz eval-cegis` (`R ∈ {0, 1}`, `0% sat_spurious`) | ~65 h *(5–6×12h)* | **~1,100 CU** |
| **Phase 3** *(Ablation & Export)* | `phase3_export_4090` | **A100-80GB** | `rtx4090-7b-fp8` (`export_merged_checkpoint(..., target_dtype="fp8")`) | Checkpoint selection, LoRA merge + FP8/BF16 export to `MyDrive/loom-synth-v0.3/loom-synth-7b-rtx4090/` | ~10 h | **~200 CU** |
| **Reserve Buffer** | — | — | Hyperparameter retries, extra GRPO epoch, or error analysis | — | — | **~943 CU** |
| **Total** | | | | | **~99 h** | **~1,640 / 2,583.08 CU** |

### Step B.0 — Colab Runtime Bootstrap (Run at Start of Every Session)

Open [`python/loom_synth/colab_train.ipynb`](../python/loom_synth/colab_train.ipynb) (or execute directly in Colab cells / terminal):

```bash
# 1. Verify GPU and install Z3 SMT solver (REQUIRED for local `loom-fuzz eval-cegis`)
nvidia-smi
apt-get -qq update && apt-get -qq install -y z3
which z3

# 2. Clone repo & install Python GPU dependencies
git clone --depth 1 https://github.com/LoomSec/loom-fuzz.git /content/loom-fuzz \
  || (cd /content/loom-fuzz && git pull)
pip install -q -r /content/loom-fuzz/python/loom_synth/requirements.txt
cd /content/loom-fuzz

# 3. Unpack air-gapped dataset bundle from Google Drive (or HF Private Dataset)
export DRIVE_OUT="/content/drive/MyDrive/loom-synth-v0.3"
mkdir -p "$DRIVE_OUT" /content/work
if [ -f "$DRIVE_OUT/dataset_bundle.tar.gz" ] && [ ! -f "$DRIVE_OUT/sft_train.jsonl" ]; then
  tar -xzvf "$DRIVE_OUT/dataset_bundle.tar.gz" -C "$DRIVE_OUT/"
fi
# If grpo_tasks.jsonl was uploaded directly without alias, ensure canonical filename exists:
if [ -f "$DRIVE_OUT/grpo_tasks.jsonl" ] && [ ! -f "$DRIVE_OUT/quarantined_mainnet_tasks.jsonl" ]; then
  cp "$DRIVE_OUT/grpo_tasks.jsonl" "$DRIVE_OUT/quarantined_mainnet_tasks.jsonl"
fi

# 4. Stage loom-fuzz binary + caches onto fast local NVMe SSD
cp "$DRIVE_OUT/bin/loom-fuzz" /content/work/loom-fuzz
chmod +x /content/work/loom-fuzz
if [ -d "$DRIVE_OUT/fork_cache" ] && [ ! -d /content/work/fork_cache ]; then
  cp -a "$DRIVE_OUT/fork_cache" /content/work/fork_cache
fi
if [ -d "$DRIVE_OUT/lep_cache" ] && [ ! -d /content/work/lep_cache ]; then
  cp -a "$DRIVE_OUT/lep_cache" /content/work/lep_cache
fi
/content/work/loom-fuzz --help
```

**Gate B.0**: `z3 --version` succeeds, `/content/work/loom-fuzz --help` succeeds, and `$DRIVE_OUT/sft_train.jsonl`, `$DRIVE_OUT/quarantined_mainnet_tasks.jsonl`, `/content/work/fork_cache`, and `/content/work/lep_cache` are all present.

### Step B.1 — Phase 0 (`phase0_smoke_3b`, L4 24 GB, ~20 CU)

```bash
PYTHONPATH=python python3 -m loom_synth.train_sft \
  --dataset "$DRIVE_OUT/sft_train.jsonl" \
  --out "$DRIVE_OUT/sft-3b-smoke" \
  --preset smoke-3b-l4 --auto-resume \
  --epochs 1 --grad-accum 8 --save-every 50 --max-steps 100

PYTHONPATH=python python3 -m loom_synth.train_grpo \
  --corpus "$DRIVE_OUT/quarantined_mainnet_tasks.jsonl" \
  --sft-ckpt "$DRIVE_OUT/sft-3b-smoke" \
  --out "$DRIVE_OUT/loom-synth-3b-smoke" \
  --loom-fuzz-bin /content/work/loom-fuzz \
  --fork-cache-dir /content/work/fork_cache \
  --lep-cache-dir /content/work/lep_cache \
  --preset smoke-3b-l4 --auto-resume \
  --group-size 8 --epochs 1 --save-every 25 --max-steps 50
```

**Pass/Fail Gate before Phase 1 (DO NOT advance to A100 unless ALL pass)**:
1. `sft-3b-smoke/config.json`, `graph_encoder.safetensors`, and `lora_adapter/` saved to Drive; SFT loss decreases monotonically.
2. `train_grpo` invokes `/content/work/loom-fuzz eval-cegis --fork --fork-block <N> --fork-cache-dir ... --lep-cache-dir ...` with `0` RPC network crashes and logs non-zero `sat_confirmed` rewards (`sat_spurious == 0`).
3. Re-running with `--auto-resume` resumes cleanly from the latest `ckpt-<N>`.

### Step B.2 — Phase 1 (`phase1_sft_7b`, A100-80GB, ~320 CU)

```bash
PYTHONPATH=python python3 -m loom_synth.train_sft \
  --dataset "$DRIVE_OUT/sft_train.jsonl" \
  --out "$DRIVE_OUT/sft-7b" \
  --preset prod-7b-a100 --auto-resume \
  --epochs 2 --grad-accum 16 --lr-lora 2e-5 --lr-graph 1e-4 \
  --save-every 250
```

**Pass/Fail Gate before Phase 2**: Final `$DRIVE_OUT/sft-7b/` checkpoint saved (`graph_encoder.safetensors` + `lora_adapter/` + `config.json`), held-out validation loss converged without overfitting, and generated $\lambda_{\text{EVM}}$ skeletons pass `grammar.py` validation at `>= 99%`.

### Step B.3 — Phase 2 (`phase2_grpo_7b`, A100-80GB, ~1,100 CU across auto-resuming 12h sessions)

```bash
PYTHONPATH=python python3 -m loom_synth.train_grpo \
  --corpus "$DRIVE_OUT/quarantined_mainnet_tasks.jsonl" \
  --sft-ckpt "$DRIVE_OUT/sft-7b" \
  --out "$DRIVE_OUT/loom-synth-7b" \
  --loom-fuzz-bin /content/work/loom-fuzz \
  --fork-cache-dir /content/work/fork_cache \
  --lep-cache-dir /content/work/lep_cache \
  --preset prod-7b-a100 --auto-resume \
  --group-size 8 --epochs 1 --lr-lora 5e-6 --lr-graph 2e-5 \
  --kl-beta 0.04 --save-every 50
```

**Pass/Fail Gate before Phase 3**: Mean group `sat_confirmed` pass@8 climbs steadily above the SFT checkpoint while KL divergence remains bounded (`kl_beta=0.04`) and `sat_spurious == 0`.

### Step B.4 — Phase 3 (`phase3_export_4090`, A100-80GB, ~200 CU) & Auto-Unassign

```bash
PYTHONPATH=python python3 - <<'PY'
from pathlib import Path
from loom_synth.model import LoomSynthConfig, LoomSynthModel

src = Path("/content/drive/MyDrive/loom-synth-v0.3/loom-synth-7b")
out = Path("/content/drive/MyDrive/loom-synth-v0.3/loom-synth-7b-rtx4090")
cfg = LoomSynthConfig.load(src / "config.json")
model = LoomSynthModel(
    cfg,
    checkpoint_dir=src,
    allow_cpu_for_tests=False,
    dtype_mode="bf16",
    for_inference=True,
)
model.export_merged_checkpoint(out, target_dtype="fp8")
print("Exported merged RTX 4090 FP8 checkpoint to:", out)
PY

# Flush Google Drive and immediately release Colab GPU to prevent idle CU burn
sync
python3 -c "from google.colab import runtime; runtime.unassign()"
```

Download `MyDrive/loom-synth-v0.3/loom-synth-7b-rtx4090/` (or tar it as `loom-synth-7b-rtx4090.tar.gz`) to Machine C.

---

## 3. Machine C — RTX 4090 (24 GB) Server (Step 0 Zero-Shot Baseline & Production Inference)

**Executing Agent Objective**:
1. **Before Phase 1**: Measure the untrained `Qwen/Qwen2.5-Coder-7B-Instruct` zero-shot baseline end-to-end on the 21-case real mainnet benchmark to establish the exact pre-training score and error taxonomy.
2. **After Phase 3**: Deploy the trained `loom-synth-7b-rtx4090/` FP8 checkpoint (~8 GB VRAM, leaving ~16 GB VRAM for the 6-layer `d=512` Graphormer, KV-prefix cache, and `G=8..16` batched decoding) and verify end-to-end Neural CEGIS + Foundry PoC synthesis.

### Preconditions (Machine C)
- NVIDIA RTX 4090 (24 GB VRAM) with CUDA drivers, PyTorch CUDA, `pip install -r python/loom_synth/requirements.txt`.
- Built `target/release/loom-fuzz` binary, `z3` on `PATH`, and optional Foundry (`forge`, `anvil`) for PoC verification.
- Ethereum fork RPC env vars (`BLOCKMACHINE_RPC_URL`, optional `BLOCKMACHINE_API_KEY`, or internal archive RPC).

### Step C.0 — Zero-Shot Baseline *Before* Spending Colab A100 CUs

Terminal 1 — start the GPU policy server with the **untrained** 7B backbone:

```bash
# BF16 (~15 GB VRAM) or FP8 (~8 GB VRAM) on RTX 4090 24 GB:
PYTHONPATH=python python3 -m loom_synth.server \
  --preset prod-7b-a100 \
  --backbone Qwen/Qwen2.5-Coder-7B-Instruct \
  --dtype fp8 \
  --batch-g 8 \
  --max-batch-g 16 \
  --host 127.0.0.1 \
  --port 8787

# Health check (verify status=="ok", device=="cuda:0", dtype=="fp8")
curl -s http://127.0.0.1:8787/health | python3 -m json.tool
```

Terminal 2 — run `loom-fuzz run` against the live mainnet benchmark (example: `vvisr-rewards` @ block `13849006`):

```bash
export BLOCKMACHINE_RPC_URL="https://rpc-eth.blockmachine.io"   # or internal archive RPC
export BLOCKMACHINE_API_KEY="<optional-bearer-token>"

NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz run \
  --contract-addr 0xc9f27a50f82571c1c8423a42970613b8dbda14ef \
  --fork --fork-block 13849006 --auto-topology \
  --goal econ \
  --model-url http://127.0.0.1:8787 \
  --batch-g 8 --max-rounds 6 \
  --smt-timeout-ms 5000 \
  --out /tmp/zeroshot-vvisr
```

**Gate C.0**: Log exact Step 0 zero-shot pass rate (`solved / 21`), mean CEGIS rounds, and failure modes (missing `splice`, wrong selector, missing `warp`/`roll`) so post-SFT and post-GRPO gains are quantitatively auditable.

### Step C.1 — Production Inference with Trained `loom-synth-7b-rtx4090`

Terminal 1 — launch the trained FP8 checkpoint on RTX 4090:

```bash
PYTHONPATH=python python3 -m loom_synth.server \
  --checkpoint /data/models/loom-synth-7b-rtx4090 \
  --dtype fp8 \
  --batch-g 8 \
  --max-batch-g 16 \
  --host 127.0.0.1 \
  --port 8787
```

Terminal 2 — run end-to-end Neural CEGIS → 1-command deterministic `replay` → live Foundry `forge test`:

```bash
# 1. Neural CEGIS synthesis + PoC generation
NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz run \
  --contract-addr 0x... \
  --fork --fork-block <B-1> --auto-topology \
  --goal econ \
  --model-url http://127.0.0.1:8787 \
  --batch-g 8 --max-rounds 6 \
  --emit-poc \
  --out /tmp/out-case

# 2. 1-command deterministic replay (auto-inherits poc.fork metadata without repeating --fork flags)
NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz replay \
  /tmp/out-case/poc.json --shard /tmp/out-case/target.lep

# 3. Live Foundry fork PoC verification (`forge test`)
NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz exploit \
  /tmp/out-case/poc.json --shard /tmp/out-case/target.lep --fork --out /tmp/exploit-case
```

---

## 4. Strict Evaluation & Zero-Leakage Discipline

1. **Temporal & Structural Quarantine**: Every contract in the 2024–2026 Ethereum mainnet blind test suite (address, deployer, runtime `codehash`, and 1-hop storage/call peers) MUST remain in `--quarantine-manifest` throughout Pillar 1 harvesting and Phase 1–2 training.
2. **Exact Verifier Parity**: Only `sat_confirmed` (concolic Z3 model verified concretely in `revm 42` + fail-closed `loom-fuzz-oracle` + deterministic `loom-fuzz replay` + Foundry `forge test`) counts as a solve; `sat_spurious` is strictly `0` reward.
3. **Progression Gate**: Compare **Step C.0 (0-shot 7B)** → **Post-Phase 1 (SFT 7B)** → **Post-Phase 2 (GRPO 7B)** on the identical blind benchmark with identical `--batch-g`, `--max-rounds`, and `--smt-timeout-ms` before promoting any checkpoint to production.
