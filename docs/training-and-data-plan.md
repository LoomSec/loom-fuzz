# Loom-Synth v0.3 — 3-Machine Data Harvesting, Training & Inference Runbook

This runbook specifies the exact, reproducible, zero-leakage workflow to collect training data, run 4-phase GPU training within a **2,583.08 Colab Compute Unit (CU)** budget, and deploy **Loom-Synth v0.3** across three physically separate machines / internal networks:

1. **Machine A — Internal Archive Node Server** *(offline data harvesting, 0 Colab CU)*
2. **Machine C — Internal RTX 4090 (24 GB) Server** *(Step 0 zero-shot baseline & final production inference)*
3. **Machine B — Google Colab (`L4` + `A100-80GB`, 2,583.08 CU)** *(4-phase SFT + GRPO RLVR + FP8/BF16 export)*

All offline transfers between Machine A → Machine B (Google Drive) → Machine C use self-contained tarballs (`dataset_bundle.tar.gz`, `loom-synth-7b-rtx4090.tar.gz`) with **zero direct network connectivity required between internal servers and Colab**.

---

## 0. Verified v0.3.0 Core 1 Baseline (Concolic Symbolic EVM in `revm 42`)

Before training Core 2 ($\pi_\theta$), Core 1 (`crates/cegis/src/concolic/`, exact 1-to-1 shadow symbolic execution inside `revm 42` + `.lep`-ICFG-guided generational branch negation + `QF_ABV` Z3/Yices) has been end-to-end verified on **21 real Ethereum mainnet DeFiHackLabs / protocol-exploit contracts** with **zero manual concrete constants**:

| Metric | Verified Result |
|---|---|
| Real ETH Mainnet Upper Bound (`eval-cegis --fork`) | **`18 / 21` (`85.7%`) `sat_confirmed`** across **8 vulnerability families** (`access_control`, `arbitrary_call`, `reentrancy`, `spot_price`, `nominal_accounting`, `reward_checkpoint_transfer`, `credential_not_bound`, `token_hook_pair_sync`) |
| Spurious SAT Rate (`sat_spurious`) | **`0 / 21` (`0.0%`)** — eliminated by construction via live `revm 42` shadow execution |
| Median Z3 Solve Time (`smt_ms`) | **`14.8 ms`** across Z3-solved cases (`0.0 ms` overall median; max `139.4 ms`) |
| 1-Command Deterministic `replay` (auto-inheriting `poc.fork`) | **`16 / 16` (`100.0%`) PASS** |
| Live Foundry `forge test` (`exploit --fork` / L2) | **`11 / 13` PASS** (`GFOX`, `NOON`, `Bancor`, `MEV_0ad8`, `SpankChain`, `vvisr-rewards`, `Yearn_ydai`, `Popsicle`, `PLN`, `anyswap-v4router`, `socket-route`) |
| Workspace Test & Lint Gate | **`55 / 55` Rust release tests PASS**, **`0` `clippy -D warnings`**, all Python unit tests PASS |

> **Why this matters for training**: Every candidate skeleton $\sigma \in \lambda_{\text{EVM}}$ produced by Core 2 is graded by a **sound, sub-20ms, 0%-spurious exact Verifier** (`loom-fuzz eval-cegis`), giving Pure Binary GRPO (`R = 1.0` iff `sat_confirmed`, `0.0` otherwise) a noise-free reward signal.

---

## 1. Machine A — Archive Node Server (Offline Data Harvesting, 0 Colab CU)

Run all blockchain scanning, `.lep` topology export, `eval-cegis` ground-truth verification, and dataset packaging locally against your internal Ethereum Archive Node.

### Step A.0 — Build `loom-fuzz` (or Prepare Matching ISA Binary)

Ensure `z3` (or `yices-smt2`) is installed on `PATH`, and build the release binary targeting your server CPU (or build portable multi-ISA binaries via `scripts/build_release.sh`, e.g. `x86-64-v3` AVX2 for AMD EPYC 7713 Zen 3 and `x86-64` universal baseline for Colab):

```bash
# Option 1: Native release build on Machine A (requires sibling ../loom-evm)
cargo build --release --bin loom-fuzz
ls -lh target/release/loom-fuzz

# Option 2: Multi-ISA audited release artifacts (x86-64 baseline for Colab + x86-64-v3 AVX2 for EPYC 7713)
./scripts/build_release.sh v0.3.0
```

Verify `z3` and `loom-fuzz` work before starting any harvest:

```bash
which z3 || which yices-smt2
./target/release/loom-fuzz --help
```

### Step A.1 — 5-Second Archive RPC Capability Probe (`--probe`)

Check chain ID, latest block, `eth_getStorageAt` / `eth_getLogs` latency, and which block tracer is enabled (`debug_traceBlockByNumber` `callTracer` for Geth/Reth vs. `trace_block` for Erigon/Nethermind/OpenEthereum):

```bash
export ARCHIVE_RPC_URL="http://127.0.0.1:8545"
# Optional if your internal node uses a Bearer key:
# export BLOCKMACHINE_API_KEY="<token>"

# Zero third-party Python dependencies required on the Archive Node server:
python3 python/loom_synth/harvest_archive.py \
  --rpc-url "$ARCHIVE_RPC_URL" \
  --probe
```

Confirm the probe reports `recommended_tracer` as `"geth"` (`debug_traceBlockByNumber` `callTracer`) or `"parity"` (`trace_block`) before proceeding.

### Step A.2 — 50-Sample Smoke Harvest (Sanity Gate Before Scaling)

Run a small 50-sample smoke harvest first to verify `export-graph --auto-topology`, quarantine filtering, $\lambda_{\text{EVM}}$ tree abstraction (including nested callbacks → `splice`), `eval-cegis` confirmation rate, and `MinimalUnsatCore` repair pair generation:

```bash
mkdir -p /data/loom-harvest/smoke50

NO_PROXY=127.0.0.1,localhost PYTHONPATH=python python3 python/loom_synth/harvest_archive.py \
  --rpc-url "$ARCHIVE_RPC_URL" \
  --start-block 18500000 \
  --end-block 18520000 \
  --out-dir /data/loom-harvest/smoke50 \
  --loom-fuzz-bin ./target/release/loom-fuzz \
  --quarantine-manifest /path/to/defihacklabs_quarantine.json \
  --max-samples 50 \
  --resume
```

Inspect the smoke outputs:

```bash
cat /data/loom-harvest/smoke50/checkpoint.json
wc -l /data/loom-harvest/smoke50/sft_train.jsonl /data/loom-harvest/smoke50/grpo_tasks.jsonl
```

**Smoke gate**: Confirm `sft_train.jsonl` and `grpo_tasks.jsonl` contain `sat_confirmed` multi-contract bundles (`>= 2` contracts) with non-empty `unsat_core` repair trajectories and `0` quarantine violations before scaling to the full corpus.

### Step A.3 — Full 3-Pillar Zero-Leakage Dataset Construction

Combine three strictly complementary pillars with **zero test-set leakage** enforced by `QuarantineIndex` (rejecting every DeFiHackLabs held-out address, deployer, runtime `codehash`, and 1-hop peer both pre- and post-`export-graph --auto-topology`):

| Pillar | Source & Tool | Target Volume | Role in Training |
|---|---|---:|---|
| **Pillar 1 (Primary Real Multi-Contract Corpus)** | Internal Archive Node via `harvest_archive.py` (blocks snapped strictly to `B - 1`, verified `sat_confirmed` by `loom-fuzz eval-cegis` + paired `MinimalUnsatCore` repair trajectories) | **5,000 – 20,000** real multi-contract bundles (`>= 2` contracts, positive net ETH/WETH/USDC/USDT extraction) | Primary SFT distribution (65–70%) & primary GRPO RLVR pool |
| **Pillar 2 (Strict Temporal-Split Historical Exploits)** | **Train split**: 2018–2023 historical exploits + non-ETH chains (BSC/Arbitrum/Polygon/Optimism). **Blind test split (STRICTLY QUARANTINED)**: 2024–2026 Ethereum mainnet exploits. | **200 – 500** real multi-step/callback exploit trajectories | High-signal multi-step & flash-loan/reentrancy `splice` grounding |
| **Pillar 3 (Cold-Start Grammar Scaffolding)** | `python -m loom_synth.synth_data` (grammar-driven multi-contract state machines + `.lep` algebraic perturbations + HER) | **5,000 – 10,000** records (**capped at 15–20%** of total SFT mix) | Syntax/EBNF coverage & UNSAT-repair bootstrapping without overpowering real mainnet bytecode distributions |

Run the full resumable archive harvest (safe to `Ctrl-C` and re-run with `--resume` across multiple block ranges):

```bash
mkdir -p /data/loom-harvest/full

# Pillar 1: Resumable full archive harvest (example: pre-2024 ETH mainnet window)
NO_PROXY=127.0.0.1,localhost python3 python/loom_synth/harvest_archive.py \
  --rpc-url "$ARCHIVE_RPC_URL" \
  --start-block 14000000 \
  --end-block 18900000 \
  --out-dir /data/loom-harvest/full \
  --loom-fuzz-bin ./target/release/loom-fuzz \
  --quarantine-manifest /path/to/defihacklabs_quarantine.json \
  --max-samples 15000 \
  --resume \
  --pack-tarball /data/loom-harvest/pillar1_bundle.tar.gz \
  --include-bin ./target/release/loom-fuzz

# Pillar 3: 15-20% synthetic grammar + real .lep perturbation cold-start scaffolding
PYTHONPATH=python python3 -m loom_synth.synth_data \
  --out /data/loom-harvest/full/sft_synth_pillar3.jsonl \
  --count 4000 \
  --min-contracts 2 --max-contracts 6 \
  --mainnet-graphs /data/loom-harvest/full/grpo_tasks.jsonl \
  --seed 42
```

Merge the SFT pillars cleanly (preserving Pillar 1 dominance and 15–20% Pillar 3 cap):

```bash
cat \
  /data/loom-harvest/full/sft_train.jsonl \
  /data/loom-harvest/full/sft_synth_pillar3.jsonl \
  > /data/loom-harvest/full/sft_merged.jsonl
# Append Pillar 2 (2018-2023 + non-ETH) if prepared separately:
# cat /data/loom-harvest/pillar2_train_2018_2023.jsonl >> /data/loom-harvest/full/sft_merged.jsonl
wc -l /data/loom-harvest/full/sft_merged.jsonl /data/loom-harvest/full/grpo_tasks.jsonl
```

### Step A.4 — Pack Single Self-Contained Offline Bundle for Google Drive / Colab

Bundle the verified datasets **and** the Linux `x86-64` `loom-fuzz` release binary (needed by Colab Phase 2 GRPO as the local `eval-cegis` Verifier) into a single tarball for transfer to Google Drive:

```bash
mkdir -p /data/loom-harvest/transfer/bin
cp /data/loom-harvest/full/sft_merged.jsonl /data/loom-harvest/transfer/sft_train.jsonl
cp /data/loom-harvest/full/grpo_tasks.jsonl /data/loom-harvest/transfer/quarantined_mainnet_tasks.jsonl
cp /data/loom-harvest/full/checkpoint.json /data/loom-harvest/transfer/checkpoint.json
# Use the x86-64 universal baseline binary (or x86-64-v3 AVX2; Colab A100 hosts support AVX2)
cp ./target/release/loom-fuzz /data/loom-harvest/transfer/bin/loom-fuzz

tar -czvf /data/loom-harvest/dataset_bundle.tar.gz -C /data/loom-harvest/transfer .
sha256sum /data/loom-harvest/dataset_bundle.tar.gz
```

Upload `dataset_bundle.tar.gz` to Google Drive at `/MyDrive/loom-synth-v0.3/dataset_bundle.tar.gz` (and unpack it inside Colab to `/MyDrive/loom-synth-v0.3/`).

---

## 2. Machine C — RTX 4090 (24 GB) Server (Step 0 Zero-Shot Baseline & Final Production Inference)

### Step C.0 — Zero-Shot Baseline *Before* Spending Colab CU

Before burning Colab A100 compute, measure the **untrained** `Qwen/Qwen2.5-Coder-7B-Instruct` baseline end-to-end on the 21-case real mainnet benchmark using your internal RTX 4090 server. This gives you an exact starting accuracy and error taxonomy (e.g., EBNF syntax vs. missing `splice` vs. wrong target selector vs. missing `warp`/`roll`).

```bash
# Install GPU inference dependencies (CUDA PyTorch + transformers + peft + fastapi + uvicorn)
pip install -r python/loom_synth/requirements.txt

# Terminal 1: Launch untrained Qwen2.5-Coder-7B-Instruct policy server on RTX 4090 (BF16 or FP8)
# (--preset prod-7b-a100 --dtype bf16 uses ~15 GB VRAM; --preset rtx4090-7b-fp8 --dtype fp8 uses ~8 GB VRAM)
PYTHONPATH=python python3 -m loom_synth.server \
  --preset rtx4090-7b-fp8 \
  --dtype fp8 \
  --batch-g 8 \
  --host 127.0.0.1 \
  --port 8787

# Verify server health
curl -s http://127.0.0.1:8787/health | python3 -m json.tool
```

In Terminal 2, run `loom-fuzz run` against a benchmark case (and sweep the 21-case benchmark) to record the Step 0 zero-shot pass rate:

```bash
export BLOCKMACHINE_RPC_URL="https://rpc-eth.blockmachine.io"   # or your internal archive RPC
export BLOCKMACHINE_API_KEY="<optional-bearer-token>"

NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz run \
  --contract-addr 0xc9f27a50f82571c1c8423a42970613b8dbda14ef \
  --fork --fork-block 13849006 --auto-topology \
  --goal econ \
  --model-url http://127.0.0.1:8787 \
  --batch-g 8 --max-rounds 6 \
  --out /tmp/zeroshot-vvisr
```

Record the Step 0 baseline metrics (`solved / 21`, mean CEGIS rounds, failure categories) before launching Phase 1 on Colab.

### Step C.1 — Final Production Inference (Post-Colab Trained Checkpoint)

After Phase 3 exports `loom-synth-7b-rtx4090/` (~8 GB VRAM in FP8, leaving ~16 GB VRAM on RTX 4090 for the 6-layer `d=512` Graphormer, KV-prefix cache, and `G=8..16` batched decoding), download it from Google Drive onto Machine C and launch:

```bash
# Start trained Loom-Synth v0.3 FP8 server on RTX 4090
PYTHONPATH=python python3 -m loom_synth.server \
  --checkpoint /data/models/loom-synth-7b-rtx4090 \
  --dtype fp8 \
  --batch-g 12 \
  --max-batch-g 16 \
  --host 127.0.0.1 \
  --port 8787

# Run full Neural CEGIS synthesis + Foundry PoC verification
NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz run \
  --contract-addr 0x... \
  --fork --fork-block <B-1> --auto-topology \
  --goal econ \
  --model-url http://127.0.0.1:8787 \
  --batch-g 12 --max-rounds 6 \
  --emit-poc \
  --out /tmp/out-case

# 1-command deterministic replay (automatically inherits poc.fork metadata)
NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz replay \
  /tmp/out-case/poc.json --shard /tmp/out-case/target.lep

# Foundry fork PoC verification
NO_PROXY=127.0.0.1,localhost ./target/release/loom-fuzz exploit \
  /tmp/out-case/poc.json --shard /tmp/out-case/target.lep --fork --out /tmp/exploit-case
```

---

## 3. Machine B — Google Colab 4-Phase Training Plan (2,583.08 CU Budget)

Open [`python/loom_synth/colab_train.ipynb`](../python/loom_synth/colab_train.ipynb) in Google Colab and unpack `dataset_bundle.tar.gz` into `/content/drive/MyDrive/loom-synth-v0.3/`:

```bash
mkdir -p /content/drive/MyDrive/loom-synth-v0.3
tar -xzvf /content/drive/MyDrive/loom-synth-v0.3/dataset_bundle.tar.gz -C /content/drive/MyDrive/loom-synth-v0.3/
chmod +x /content/drive/MyDrive/loom-synth-v0.3/bin/loom-fuzz
# Install Z3 on Colab runtime so local `loom-fuzz eval-cegis` executes natively during GRPO
apt-get update -qq && apt-get install -y -qq z3
```

### Compute Unit Budget Allocation (Total ~1,640 CU Spent / ~943 CU Reserve)

| Phase | Colab Runtime | Preset & Model Config | Dataset & Workload | Est. Wall Time | Est. CU |
|---|---|---|---|---:|---:|
| **Phase 0** *(Smoke Gate)* | **L4 (24 GB)** | `smoke-3b-l4` (`Qwen2.5-Coder-3B-Instruct` BF16, LoRA `r=32`, 4-layer Graphormer `d=256`, `32` soft tokens) | 2k SFT + 50-step GRPO + export sanity check verifying Drive auto-resume, `eval-cegis`, and `AUTO_UNASSIGN` | ~4 h | **~20 CU** |
| **Phase 1** *(SFT)* | **A100-80GB** | `prod-7b-a100` (`Qwen2.5-Coder-7B-Instruct` BF16, LoRA `r=64, alpha=128`, 6-layer Graphormer `d=512`, `64` soft tokens) | Merged 3-pillar SFT (`sft_train.jsonl`: Pillar 1 archive + Pillar 2 pre-2024 + 15–20% Pillar 3 synth, with paired `MinimalUnsatCore` repairs), 2 epochs, `grad_accum=16` | ~20 h *(2 sessions)* | **~320 CU** |
| **Phase 2** *(GRPO RLVR)* | **A100-80GB** | `prod-7b-a100` (7B BF16 policy + frozen SFT ref, `G=8`, `kl_beta=0.04`, `lr_lora=5e-6`, `lr_graph=2e-5`) | 100% high-solvability verified archive-node + temporal GRPO pool (`quarantined_mainnet_tasks.jsonl`), graded live by local `loom-fuzz eval-cegis` (`R ∈ {0, 1}`, 0% `sat_spurious`) | ~65 h *(5–6 auto-resuming 12h sessions)* | **~1,100 CU** |
| **Phase 3** *(Ablation & 4090 Export)* | **A100-80GB** | `rtx4090-7b-fp8` (`export_merged_checkpoint(..., target_dtype="fp8")`) | Post-GRPO validation sweep, checkpoint selection, LoRA merge + BF16/FP8 export to Google Drive | ~10 h | **~200 CU** |
| **Reserve Buffer** | — | — | Hyperparameter retries, extra GRPO epochs, or blind-eval diagnosis | — | **~943 CU** |
| **Total** | | | | **~99 h** | **~1,640 / 2,583.08 CU** |

### Exact Phase Commands (Notebook or Colab Terminal)

Every training script supports `--auto-resume`, picking up the highest `ckpt-<N>` directory on Google Drive across 12-hour Colab session boundaries, and `colab_train.ipynb` calls `google.colab.runtime.unassign()` in `finally:` immediately after `sync` so **zero idle CUs are wasted**.

```bash
export DRIVE_OUT="/content/drive/MyDrive/loom-synth-v0.3"

# Phase 0 (L4 24 GB, ~20 CU): 3B end-to-end smoke check
PYTHONPATH=python python3 -m loom_synth.train_sft \
  --dataset "$DRIVE_OUT/sft_train.jsonl" \
  --out "$DRIVE_OUT/sft-3b-smoke" \
  --preset smoke-3b-l4 --auto-resume \
  --epochs 1 --grad-accum 8 --save-every 50 --max-steps 100

PYTHONPATH=python python3 -m loom_synth.train_grpo \
  --corpus "$DRIVE_OUT/quarantined_mainnet_tasks.jsonl" \
  --sft-ckpt "$DRIVE_OUT/sft-3b-smoke" \
  --out "$DRIVE_OUT/loom-synth-3b-smoke" \
  --loom-fuzz-bin "$DRIVE_OUT/bin/loom-fuzz" \
  --preset smoke-3b-l4 --auto-resume \
  --group-size 8 --epochs 1 --save-every 25 --max-steps 50

# Phase 1 (A100-80GB, ~320 CU): 7B BF16 SFT
PYTHONPATH=python python3 -m loom_synth.train_sft \
  --dataset "$DRIVE_OUT/sft_train.jsonl" \
  --out "$DRIVE_OUT/sft-7b" \
  --preset prod-7b-a100 --auto-resume \
  --epochs 2 --grad-accum 16 --lr-lora 2e-5 --lr-graph 1e-4 \
  --save-every 250

# Phase 2 (A100-80GB, ~1,100 CU): 7B BF16 Pure Binary GRPO (G=8, local eval-cegis Verifier)
PYTHONPATH=python python3 -m loom_synth.train_grpo \
  --corpus "$DRIVE_OUT/quarantined_mainnet_tasks.jsonl" \
  --sft-ckpt "$DRIVE_OUT/sft-7b" \
  --out "$DRIVE_OUT/loom-synth-7b" \
  --loom-fuzz-bin "$DRIVE_OUT/bin/loom-fuzz" \
  --preset prod-7b-a100 --auto-resume \
  --group-size 8 --epochs 1 --lr-lora 5e-6 --lr-graph 2e-5 \
  --kl-beta 0.04 --save-every 50

# Phase 3 (A100-80GB, ~200 CU): Merge LoRA + export FP8 checkpoint for RTX 4090
PYTHONPATH=python python3 - <<'PY'
from pathlib import Path
from loom_synth.model import LoomSynthConfig, LoomSynthModel

src = Path("/content/drive/MyDrive/loom-synth-v0.3/loom-synth-7b")
out = Path("/content/drive/MyDrive/loom-synth-v0.3/loom-synth-7b-rtx4090")
cfg = LoomSynthConfig.load(src / "config.json")
model = LoomSynthModel(cfg, checkpoint_dir=src, allow_cpu_for_tests=False, dtype_mode="bf16", for_inference=True)
model.export_merged_checkpoint(out, target_dtype="fp8")
print("Exported:", out)
PY
```

---

## 4. Strict Evaluation & Zero-Leakage Discipline

1. **Temporal & Structural Quarantine**: Every contract in the 2024–2026 Ethereum mainnet blind test suite (address, deployer, runtime `codehash`, and 1-hop storage/call peers) MUST remain in `--quarantine-manifest` throughout Pillar 1 harvesting and Phase 1–2 training.
2. **Exact Verifier Parity**: Only `sat_confirmed` (concolic Z3 model verified concretely in `revm 42` + fail-closed `loom-fuzz-oracle` + deterministic `loom-fuzz replay` + Foundry `forge test`) counts as a positive solve; `sat_spurious` is strictly `0` reward.
3. **Progression Gate**: Compare **Step C.0 (0-shot 7B)** → **Post-Phase 1 (SFT 7B)** → **Post-Phase 2 (GRPO 7B)** on the identical held-out benchmark using the same `--batch-g`, `--max-rounds`, and `--smt-timeout-ms` before promoting any checkpoint to production.
