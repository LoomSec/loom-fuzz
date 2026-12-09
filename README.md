# loom-fuzz

[![Release](https://img.shields.io/github/v/release/LoomSec/loom-fuzz)](https://github.com/LoomSec/loom-fuzz/releases)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](Cargo.toml)

**Indigenous `.lep`-Born Stateful RL Fuzzer** and mechanical Foundry PoC synthesizer for Ethereum/EVM protocols, built as a single-process Rust engine directly over **[loom-evm](https://github.com/LoomSec/loom-evm) `v0.21.0`** Forward Region-MemorySSA `.lep` relational algebra.

`loom-fuzz v0.4` operates entirely inside **one Rust binary boundary**—unifying precompiled `.lep` algebraic reasoning, a 3-level copy-on-write (CoW) `revm 42` state tree, a microsecond 2-tier symbolic-concrete cascade with bilevel continuous prefix optimization, and an in-process ~1.5M-parameter Quotiented `.lep` Hypergraph Pointer-Value MPNN guided by closed-loop Gumbel-PUCT and Depth-$\ge 2$ Causal-Cone Hindsight Experience Replay (HER). There is **zero Python daemon or HTTP IPC in the fuzzing loop, zero text-IR serialization, zero duplicate shadow bytecode EVM, zero case-by-case vulnerability templates, and zero magic reward-shaping weights**.

---

## Core `v0.4` Single-Process Architecture

1. **In-Process `.lep` Topology Closure & Static Hypergraph Compilation ($E_{\text{static}}$)**
   - Automatically closes multi-contract on-chain protocol clusters from a target address and fork block $B-1$ (`EIP-1167` minimal proxies, `EIP-1967`/OZ proxies, Beacon proxies, `EIP-2535` Diamonds, storage-referenced addresses, and call targets, deduplicated by `codehash`).
   - Loads `loom-evm v0.21.0` `.lep` shards (`Region`, Forward Region-MemorySSA `MemoryChain`/`StorageChain`, `ApplyProjection`) as the **sole symbolic IR**, compiling a compact **Quotiented `.lep` Effect Hypergraph $\mathcal{H}_{\text{lep}}$** (`RegionMorphism`, `SlotFamily`, `CallSite`, `FrontierGuard`; ~50–300 nodes/cluster) and a compile-once static embedding $E_{\text{static}}$ over `ReducedProduct` (`TNum × Interval × DstClosure × ScopedZone(DBM)`), 5-element `RoundingDir` $\mathcal{R}$, WPDS `ROBDD`, `lq::world::{reentrant_feasible, torn_return}`, and `lq::cross` $\theta_{\text{call}}$.

2. **3-Level CoW `revm 42` State Tree ($\mathcal{T}$) Quotiented by $\Sigma_{\text{lep}}(J)$**
   - **Level 1 — Inter-Transaction World $W_t$**: Committed block/tx snapshots (`CommitTx`, plus `Warp(\Delta t)`/`Roll(\Delta b)` gated strictly on `.lep` `Term::Env{Timestamp|Number}` appearance in active ROBDDs).
   - **Level 2 — Intra-Transaction Checkpoint $J_{t,i}$**: $O(1)$ `revm::JournaledState` forks inside an open router transaction, natively preserving **EIP-1153 `TSTORE`** transient storage and unpaid atomic flash-loan setups.
   - **Level 3 — Algebraic Callback Splice $(J_p, \Phi^{\text{post}}_c)$**: At external calls where `lq::world::reentrant_feasible(J_p)` is SAT, expands composite reentrant morphisms $\Phi^{\text{post}}_c \circ \tau_{\text{cb}} \circ \Phi^{\text{pre}}_c$ conditioned on the suspended continuation $\Phi^{\text{post}}_c$.
   - **Pareto State Quotient $\Sigma_{\text{lep}}(J)$**: Maps states to $(\text{ROBDD\_cofactor\_mask}(J), \text{div\_sign\_regime}(J))$ across `{Zero, <1, ==1, >1}` truncation regimes, retaining a bounded **2-slot Pareto-extremal archive** $(\arg\min_J r_m(J), \arg\max_J r_m(J))$ per active `Div` ratio $r_m = \text{num}_m / \text{den}_m$.
   - **Typed Arena Morphism Actions (Zero Text IR)**: Discrete RL selects typed in-memory pointers—`Step(ContractId, RegionId, ChainId)`, `Splice(ContractId, CallInstanceId, \tau_{\text{cb}})`, and `CommitTx`—while a `ReducedProduct::DstClosure`-driven **Typed Observation Register Pool** deterministically unifies `ReturnData`/`Storage` observations with `CalldataWord` holes.

3. **2-Tier Execution Cascade & Bilevel Joint Prefix Continuous Optimization Reflex**
   - **Tier-0 Microsecond Fast-Path (~95% of edges, `<20 µs`)**: Propagates dirty `(addr, SlotFamily)` writes in $O(|\Delta J|)$ via an inverted `SlotFamily -> [GuardId, DivId]` index, saturates `ReducedProduct(J)` into parameter domain $\Pi(J)$, samples `DstClosure` bindings and `RoundingDir` kink boundaries (`num = 0, 1, den - 1, den, den + 1`), and executes raw `revm` with a lightweight `CallBoundaryRecorder` (`call`/`call_end`/`sload` only) to record child checkpoint $J'$ and concrete call spine $\sigma$.
   - **Tier-1 Concrete-Spine Lazy $\theta_{\text{call}}$ `QF_BV` (~5% of edges)**: Triggered only on unsatisfied frontier `.lep` guards $g$. Lazily substitutes sharded callee `Halt{Return, data}` `.lep` `Term` DAGs along concrete spine $\sigma$ via `lq::cross` $\theta_{\text{call}}$, and enforces the **Input-Taint Split** for unsharded external callees (Vyper / `via-IR` / inline assembly): untainted `ReturnData{call}` leaves ground directly to concrete values on $J$, whereas input-tainted leaves become existential `QF_BV` bitvectors $r_{\text{call}}$ closed via raw-`revm` secant/zero-order refinement $|C_{\text{ext}}(J, f(x)) - r^*_{\text{call}}| \to 0$ (**zero false-UNSAT, zero spurious-SAT, zero shadow EVM**).
   - **Bilevel Joint Prefix Continuous Optimization Reflex (~1.2 ms)**: Whenever prefix $\vec{a}_{1..k}$ touches a value-transfer or balance-affecting `.lep` effect, jointly maximizes $\max_{x_{1..k} \in \gamma(\Pi_{1..k})} \Delta\mathcal{V}_{\text{net}}(\vec{a}_{1..k}(x_{1..k}); W_0)$ across all prefix parameters via `.lep` interval/kink coordinates and ~64 raw-`revm` evaluations.

4. **In-Process ~1.5M Quotiented `.lep` Hypergraph MPNN, Gumbel-PUCT & Depth-$\ge 2$ HER**
   - **Incremental Pointer-Value MPNN ($f_\theta$)**: `<50 µs–0.15 ms` in-process Rust inference updating only dirty `SlotFamily` states, live `ROBDD` cofactors, Pareto `Div` deltas, suspended $\Phi^{\text{post}}$, and `UnsatCore` markers to predict morphism logits $\ell_\theta(a \mid s, g)$ and reachability value $V_\theta(s, g) \in (0, 1)$.
   - **Day-0 Parameter-Free Structural Prior**:
     $$\log P(a \mid s, g) = -d_{\mathcal{H}_{\text{lep}}(s)}(a, g) + \ell_\theta(a \mid s, g), \qquad \ell_{\theta_0} \equiv 0$$
     where $d_{\mathcal{H}_{\text{lep}}(s)}(a, g) \in \mathbb{N}$ is the exact shortest-path causal hop distance on the live `.lep` read/write hypergraph—delivering directed multi-step search on Day 0 with zero pretrained weights.
   - **Closed-Loop Gumbel-PUCT ($N = 16\text{–}32$) & Sound Cross-Contract UNSAT Sibling Masking**: Sequential halving over $\mathcal{T}$ conditioned on $g = \varphi_{\text{econ}}$; whenever an `UNSAT` core read-cone $U$ (after $\theta_{\text{call}}$ lifting) consists 100% of closed sharded `(ContractId, SlotFamily)` leaves, soundly masks sibling morphisms $a'$ with $\text{Writes}(a') \cap U = \emptyset$ until $U$ is written.
   - **Zero-Magic-Weight Loss with Depth-$\ge 2$ Causal-Cone HER**: Relabels trajectories that unlock a depth-$\ge 2$ cross-morphism frontier guard $g^*$ (provably UNSAT at depth 1 from $W_0$ whose minimal UNSAT read-cone was written by the prefix) alongside profitable trajectories ($g = \varphi_{\text{econ}}$) under pure binary cross-entropy + Gumbel improved-policy KL:
     $$\mathcal{L}(\theta) = \mathbb{E}_{(s, g, \pi_{\text{Gumbel}}, z)} \Big[ \text{BCE}\big(V_\theta(s, g), z\big) + D_{\text{KL}}\big(\pi_{\text{Gumbel}}(\cdot \mid s, g) \,\|\, \pi_\theta(\cdot \mid s, g)\big) \Big], \quad z \in \{0, 1\}.$$

5. **Universal Economic Conservation Oracle ($\varphi_{\text{econ}}$) & Mechanical Foundry PoC Emission**
   - **Sole Conviction Criterion**: Non-reverting concrete `revm` execution from $W_0$ to committed $W_T$ achieving liquidation-anchored coalition net value gain $\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$ (`0%` `sat_spurious` by construction, immune to fake-token inflation and unclosed flash loans).
   - **Mechanical PoC Serialization**: Directly serializes the winning committed transaction sequence and router callback dispatch trace $(W_0 \to W_T)$ into deterministic replay artifacts and self-contained Foundry projects (`src/Attacker.sol`, `test/PoC.t.sol`, `foundry.toml`).

---

## Documentation

| Document | Scope |
|---|---|
| **[`docs/design.md`](docs/design.md)** | **Master Mathematical & System Specification (`v0.4`)**: first-principles design ledger, exact `.lep` vs. RL boundary, 3-level CoW state tree & $\Sigma_{\text{lep}}$ Pareto quotient, 2-tier cascade & unsharded Input-Taint Split, bilevel continuous prefix optimizer, and ~1.5M Quotiented `.lep` Hypergraph MPNN + Gumbel-PUCT + Depth-$\ge 2$ Causal-Cone HER equations. |
| **[`docs/architecture.md`](docs/architecture.md)** | **System Architecture & Pipeline Overview**: end-to-end single-process Rust dataflow, subsystem boundaries, and crate responsibilities. |
| **[`docs/training-and-data-plan.md`](docs/training-and-data-plan.md)** | **2-Machine Archive Data Harvesting & Online Stateful RL Training Plan**: `phase0_1k` verified asset audit, 2-Pillar mainnet corpus & strict `DeFiHackLabs` zero-leakage quarantine law, Machine A archive harvesting gates (`loom-evm v0.21.0`), and Machine C single-RTX 4090 online self-play runbook (0 external cloud GPU compute units required). |

---

## Current Implementation & Migration Status

`loom-fuzz` has completed its **Phase 2 archive-harvesting & symbolic `revm` verifier systemic validation** and is consolidating into the unified **`v0.4` single-process `.lep` stateful RL crate layout**:

- **Verified On-Disk Foundation & Mainnet Baseline**:
  - **Systemic Verifier & Replay Integrity**: `18 / 21` (`85.7%`) verified real Ethereum mainnet `sat_confirmed` upper bound with **`0 / 21` (`0.0%`) `sat_spurious`**, `16 / 16` (`100.0%`) deterministic 1-command `replay` parity, and `55 / 55` Rust workspace release tests passing (`0` `clippy -D warnings`).
  - **`phase0_1k` Verified Multi-Era Mainnet Corpus**: `893` concretely verified 4-era mainnet value-extraction bundles (`13M`: 737, `16M`: 47, `19M`: 54, `21M`: 55; `45%` reentrant/callback `splice`, `30%` concentrated-liquidity `UniV3`) with **`0` quarantine leaks** against `DeFiHackLabs` (149 addresses, 129 victim `codehash`es) and `8 / 8` (`100%`) air-gapped offline replay verification—100% representation-independent (`manifests/`, `code_cache/`, `fork_cache/`) and reusable for `v0.4` Stage-0 warm-start and validation.
- **Active `v0.4` Single-Process Consolidation** (specified in [`docs/design.md`](docs/design.md)):
  - Upgrading sibling `loom-evm` dependency to **`v0.21.0`** Forward Region-MemorySSA `.lep` (`Region`, `StorageChain`, `ReducedProduct`, `RoundingDir`, WPDS `ROBDD`, `lq::world`, `lq::cross`).
  - Consolidating the Rust workspace crates ([`crates/bridge/`](crates/bridge/), [`crates/cegis/`](crates/cegis/), [`crates/oracle/`](crates/oracle/), [`crates/pocgen/`](crates/pocgen/), [`crates/cli/`](crates/cli/)) into the single-binary CoW `revm 42` state tree, 2-tier `.lep` cascade + bilevel prefix optimizer, and in-process ~1.5M Quotiented `.lep` Hypergraph MPNN + Gumbel-PUCT + Depth-$\ge 2$ Causal-Cone HER engine, while retiring legacy multi-process Python policy-server scaffolding (retaining [`python/`](python/) strictly for offline Machine A archive harvesting).

---

## Workspace Layout & Build

| Component | Path | Role |
|---|---|---|
| `loom-fuzz-bridge` | [`crates/bridge/`](crates/bridge/) | In-process `loom-evm` `.lep` facade: automatic multi-contract proxy/storage/call topology closure (`EIP-1167/1967/Beacon/Diamond`), `.lep` region morphism & callback split projection, and Quotiented `.lep` Effect Hypergraph construction. |
| `loom-fuzz-cegis` *(consolidating `v0.4` stateful RL core)* | [`crates/cegis/`](crates/cegis/) | Concrete/symbolic `revm 42` + `ForkDb` execution kernel and `QF_BV` solver interface, transitioning to the 3-level CoW state tree, Tier-0/Tier-1 `.lep` cascade, bilevel continuous prefix reflex, and in-process ~1.5M MPNN + Gumbel-PUCT engine per [`docs/design.md`](docs/design.md). |
| `loom-fuzz-oracle` | [`crates/oracle/`](crates/oracle/) | Fail-closed liquidation-anchored economic conservation oracle $\varphi_{\text{econ}}$ ($\Delta\mathcal{V}_{\text{net}}(W_0 \to W_T) - C_{\text{gas}} > 0$, `0%` `sat_spurious`) and deterministic PoC artifact schemas. |
| `loom-fuzz-pocgen` | [`crates/pocgen/`](crates/pocgen/) | Zero-dependency Foundry PoC synthesizer emitting self-contained `src/Attacker.sol`, `test/PoC.t.sol`, `foundry.toml`, and `run.sh` directly from verified committed execution traces. |
| `loom-fuzz-cli` | [`crates/cli/`](crates/cli/) | Unified Rust CLI for single-process exploit search, deterministic air-gapped/fork `replay`, and `exploit` Foundry PoC generation & `forge test` verification. |

### Build & Verify

- **Rust toolchain**: Rust 2021 (`Cargo.toml` links sibling `../loom-evm` in-process).
- **SMT backend**: `z3` or `yices-smt2` (Tier-1 frontier guard `QF_BV` solving).
- **Foundry verification (optional)**: `forge` and `anvil` on `PATH`.

```sh
# Build & test the Rust workspace
cargo build --release
cargo clippy --workspace --all-targets -- -D warnings
NO_PROXY=127.0.0.1,localhost cargo test --workspace --release

# Deterministic standalone replay & Foundry PoC generation from a verified PoC artifact
loom-fuzz replay /path/to/poc.json --shard /path/to/target.lep
loom-fuzz exploit /path/to/poc.json --shard /path/to/target.lep --fork --out /tmp/exploit-poc
```

---

## Historical Release Archive

Prebuilt Linux binaries (`x86-64`, `x86-64-v3` AVX2, `x86-64-v4` AVX-512) for the earlier `v0.2.0` heuristic baseline (`37 / 144` ETH `DeFiHackLabs` confirmed, `60 / 60` deterministic replay parity) remain archived on [GitHub Releases](https://github.com/LoomSec/loom-fuzz/releases/tag/v0.2.0).

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
