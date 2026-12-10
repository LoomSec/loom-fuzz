//! `loom-fuzz` v0.4 — Indigenous Single-Process `.lep` Stateful RL Fuzzer & Trainer CLI.
//!
//! Subcommands:
//! - `fuzz`           — Single-process closed-loop Gumbel-PUCT stateful RL invariant fuzzer
//!                      (Day-0 parameter-free structural prior `-d(a, g)` or `--weights <.loom_mpnn>`).
//! - `train`          — Offline/online RL trainer over `loom-dataset-v0.4` (Pillar-1 warm-start
//!                      + Pillar-1/Pillar-2 closed-loop Gumbel-PUCT + Depth>=2 causal-cone HER AdamW).
//! - `concrete-check` — Zero-`.lep` fast concrete `revm 42` profitability pre-screen (JSONL).
//! - `replay`         — Deterministic standalone `revm 42` replay verifier for `loom-fuzz-poc@4`.
//! - `poc` (`exploit`)— Mechanical Foundry PoC synthesis (`src/Attacker.sol`, `test/PoC.t.sol`,
//!                      `foundry.toml`, `run.sh`) & optional `forge test` verification.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use alloy_primitives::{Address, I256, U256};
use clap::{Args, Parser, Subcommand};
use loom_fuzz_bridge::topology::{discover_topology, TopologyConfig};
use loom_fuzz_bridge::{AnalysisBundle, ContractInput};
use loom_fuzz_cli::convert::{
    deployments_from_committed_txs, exec_concrete_steps, from_poc_deployments,
};
use loom_fuzz_fuzzer::{
    collect_rl_rollout_grads, collect_warmstart_grads, eval_terminal_econ_delta, fuzz_bundle,
    materialize_callback_contract_staged, parse_pillar1_witness_json, snapshot_initial_equity,
    BaseState, BytecodeCache, Deployment, ForkConfig, ForkDb, FuzzerConfig, MaterializedInnerCall,
    StateTreeConfig, WorldDb, CANONICAL_BLUECHIP_TOKENS, MAINNET_WETH,
};
use loom_fuzz_oracle::{
    build_econ_poc, bytes_hex, hex_addr, hex_bytes, hex_word, judge_econ, Poc, PocBuildOptions,
    PocFork, TxStep, POC_FORMAT,
};
use loom_fuzz_pocgen::{generate_poc_with, PocgenParams};
use loom_fuzz_rl::{
    AdamWConfig, AdamWOptimizer, DeterministicRng, GumbelPuctConfig, RelMpnn,
};
use serde::{Deserialize, Serialize};

const DEFAULT_VICTIM_ADDR: [u8; 20] = [0x22u8; 20];
const DEFAULT_ATTACKER_ADDR: Address = Address::new([0xaau8; 20]);
const DEFAULT_CALLBACK_ADDR: Address = Address::new([0xcbu8; 20]);
const DEFAULT_GAS_PRICE_WEI: u128 = 20_000_000_000; // 20 gwei

#[derive(Parser, Debug)]
#[command(
    name = "loom-fuzz",
    version,
    about = "Indigenous single-process .lep stateful RL fuzzer, trainer & Foundry PoC synthesizer (v0.4)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Single-process closed-loop Gumbel-PUCT stateful RL invariant fuzzer.
    Fuzz(FuzzArgs),
    /// Offline/online RL trainer over `loom-dataset-v0.4` (Pillar-1 warm-start + HER self-play).
    Train(TrainArgs),
    /// Zero-`.lep` fast concrete `revm 42` profitability pre-screen (JSONL).
    ConcreteCheck(ConcreteCheckArgs),
    /// Deterministically replay a `loom-fuzz-poc@4` JSON artifact on `revm 42`.
    Replay(ReplayArgs),
    /// Mechanically synthesize a Foundry PoC project from `loom-fuzz-poc@4` & optionally run `forge test`.
    #[command(visible_alias = "exploit")]
    Poc(PocArgs),
}

/// Shared target bundle & fork loading arguments across `fuzz` and `replay`.
#[derive(Args, Debug, Clone)]
struct BundleArgs {
    /// Pre-compiled `.lep` binary shard file.
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Raw runtime bytecode hex file.
    #[arg(long)]
    code: Option<PathBuf>,
    /// Multi-contract deployment manifest JSON.
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Target on-chain contract address (`0x...`, 20 bytes).
    #[arg(long)]
    contract_addr: Option<String>,
    /// Optional prestate JSON mapping `"0x<slot>" -> "0x<value>"` (for local mode).
    #[arg(long)]
    prestate: Option<PathBuf>,
    /// Enable live or offline-cached Ethereum fork state.
    #[arg(long)]
    fork: bool,
    /// Fork RPC URL (falls back to `BLOCKMACHINE_RPC_URL` env var; omitted for offline disk cache).
    #[arg(long)]
    fork_url: Option<String>,
    /// Fork block number to pin.
    #[arg(long)]
    fork_block: Option<u64>,
    /// Fork RPC Bearer API key (falls back to `BLOCKMACHINE_API_KEY` env var).
    #[arg(long)]
    fork_api_key: Option<String>,
    /// Persistent fork RPC disk cache directory (`block_<N>.json`, supports 100% offline mode).
    #[arg(long)]
    fork_cache_dir: Option<PathBuf>,
    /// Persistent `.lep` codehash disk cache directory (falls back to `LOOM_LEP_CACHE_DIR` env var).
    #[arg(long)]
    lep_cache_dir: Option<PathBuf>,
    /// Automatically discover multi-contract on-chain protocol topology from `--contract-addr`.
    #[arg(long)]
    auto_topology: bool,
    /// Maximum contracts discovered by `--auto-topology`.
    #[arg(long, default_value_t = 16)]
    max_topology_contracts: usize,
    /// Maximum BFS depth for `--auto-topology`.
    #[arg(long, default_value_t = 2)]
    max_topology_depth: usize,
}

#[derive(Args, Debug)]
struct FuzzArgs {
    #[command(flatten)]
    bundle: BundleArgs,
    /// Optional trained `.loom_mpnn` weights checkpoint (omit for Day-0 parameter-free `-d(a, g)` prior).
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Number of Gumbel-PUCT rollout episodes.
    #[arg(long, default_value_t = 16)]
    episodes: usize,
    /// Maximum morphism steps per episode horizon.
    #[arg(long, default_value_t = 6)]
    max_steps: usize,
    /// Gumbel-PUCT simulation budget per decision (`N`).
    #[arg(long, default_value_t = 16)]
    sim_budget: usize,
    /// Minimum strictly positive net profit threshold in wei (`\varphi_{econ}`).
    #[arg(long, default_value = "0")]
    min_profit_wei: String,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 0x5EED_0400)]
    seed: u64,
    /// Disable Tier-1 concrete-spine lazy SMT escalation (Tier-0 fast-path only).
    #[arg(long)]
    no_tier1: bool,
    /// Optional output path for verified `loom-fuzz-poc@4` JSON (`poc.json`).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct TrainArgs {
    /// Offline `loom-dataset-v0.4` corpus directory containing `pillar1_trajectories.jsonl`,
    /// `pillar2_clusters.jsonl`, `manifests/`, `fork_cache/`, and `lep_cache/`.
    #[arg(long)]
    corpus_dir: PathBuf,
    /// Maximum Pillar-1 trajectory bundles to load.
    #[arg(long, default_value_t = 100)]
    pillar1_limit: usize,
    /// Maximum Pillar-2 cluster bundles to load.
    #[arg(long, default_value_t = 100)]
    pillar2_limit: usize,
    /// Pillar-1 behavior-cloning warm-start epochs per bundle.
    #[arg(long, default_value_t = 2)]
    pillar1_epochs: usize,
    /// Online closed-loop Gumbel-PUCT + HER self-play episodes per bundle.
    #[arg(long, default_value_t = 4)]
    rl_episodes: usize,
    /// Maximum morphism steps per self-play episode.
    #[arg(long, default_value_t = 6)]
    max_steps: usize,
    /// Gumbel-PUCT simulation budget per decision (`N`).
    #[arg(long, default_value_t = 16)]
    sim_budget: usize,
    /// AdamW learning rate.
    #[arg(long, default_value_t = 1e-3)]
    lr: f32,
    /// Number of worker threads for bounded streaming data-parallel mini-batches.
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Number of full passes over the interleaved Pillar-1 + Pillar-2 corpus in Phase 2 RL.
    #[arg(long, default_value_t = 1)]
    rl_passes: usize,
    /// Save an atomic `.loom_mpnn` checkpoint and log progress every N bundles (`0` = end only).
    #[arg(long, default_value_t = 50)]
    checkpoint_every: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 0x5EED_0400)]
    seed: u64,
    /// Optional existing `.loom_mpnn` checkpoint to resume training from.
    #[arg(long)]
    load_weights: Option<PathBuf>,
    /// Output path to save trained `.loom_mpnn` weights checkpoint.
    #[arg(long)]
    save_weights: PathBuf,
}

#[derive(Args, Debug)]
struct ConcreteCheckArgs {
    /// Optional multi-contract deployment manifest JSON (reads addresses + raw `.hex`/`code_hex`
    /// bytecodes directly WITHOUT compiling or loading `.lep` shards).
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Enable live or offline-cached Ethereum fork state.
    #[arg(long)]
    fork: bool,
    /// Fork RPC URL (falls back to `BLOCKMACHINE_RPC_URL` env var; omitted for offline disk cache).
    #[arg(long)]
    fork_url: Option<String>,
    /// Fork block number to pin.
    #[arg(long)]
    fork_block: Option<u64>,
    /// Fork RPC Bearer API key (falls back to `BLOCKMACHINE_API_KEY` env var).
    #[arg(long)]
    fork_api_key: Option<String>,
    /// Persistent fork RPC disk cache directory (`block_<N>.json`, supports offline mode).
    #[arg(long)]
    fork_cache_dir: Option<PathBuf>,
    /// Optional prestate JSON mapping `"0x<slot>" -> "0x<value>"` (for local mode).
    #[arg(long)]
    prestate: Option<PathBuf>,
    /// Optional JSONL input file (reads from stdin when omitted).
    #[arg(long)]
    input: Option<PathBuf>,
    /// Concrete `revm` per-tx gas limit.
    #[arg(long, default_value_t = 10_000_000)]
    gas_per_tx: u64,
}

#[derive(Args, Debug)]
struct ReplayArgs {
    /// Path to `loom-fuzz-poc@4` JSON file.
    poc: PathBuf,
    #[command(flatten)]
    bundle: BundleArgs,
}

#[derive(Args, Debug)]
struct PocArgs {
    /// Path to `loom-fuzz-poc@4` JSON file.
    poc: PathBuf,
    /// Optional runtime bytecode hex file (for local non-fork synthesis).
    #[arg(long)]
    code: Option<PathBuf>,
    /// Optional `.lep` shard file (extracts runtime code automatically).
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Optional multi-contract deployment manifest JSON.
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Persistent `.lep` codehash disk cache directory.
    #[arg(long)]
    lep_cache_dir: Option<PathBuf>,
    /// Output Foundry project directory.
    #[arg(long, default_value = "poc-out")]
    out: PathBuf,
    /// Synthesize fork-mode Foundry test and pass `--fork-url` to `forge test`.
    #[arg(long)]
    fork: bool,
    /// Optional fork RPC URL override.
    #[arg(long)]
    fork_url: Option<String>,
    /// Optional fork block number override.
    #[arg(long)]
    fork_block: Option<u64>,
    /// Skip executing `forge test` after generating the Foundry project.
    #[arg(long)]
    no_forge: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Fuzz(args) => cmd_fuzz(args),
        Commands::Train(args) => cmd_train(args),
        Commands::ConcreteCheck(args) => cmd_concrete_check(args),
        Commands::Replay(args) => cmd_replay(args),
        Commands::Poc(args) => cmd_poc(args),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Environment / Bundle Loading
// ---------------------------------------------------------------------------

struct LoadedEnv {
    bundle: AnalysisBundle,
    base_state: Arc<BaseState>,
    bytecodes: Arc<BytecodeCache>,
    fork: Option<Arc<ForkDb>>,
    fork_meta: Option<PocFork>,
    prestate_raw: BTreeMap<[u8; 32], [u8; 32]>,
    block_number: u64,
    block_timestamp: u64,
    gas_price_wei: u128,
}

fn parse_prestate_file(path: &Path) -> Result<BTreeMap<[u8; 32], [u8; 32]>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read prestate {}: {e}", path.display()))?;
    let map: BTreeMap<String, String> = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid prestate JSON {}: {e}", path.display()))?;
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let slot = hex_word(&k).map_err(|e| format!("invalid prestate slot {k:?}: {e}"))?;
        let val = hex_word(&v).map_err(|e| format!("invalid prestate value {v:?}: {e}"))?;
        out.insert(slot, val);
    }
    Ok(out)
}

fn resolve_fork_db(
    fork: bool,
    fork_url: Option<&str>,
    fork_block: Option<u64>,
    fork_api_key: Option<&str>,
    fork_cache_dir: Option<&Path>,
    bytecodes: Arc<BytecodeCache>,
) -> Result<(Option<Arc<ForkDb>>, Option<PocFork>, u64, u64, u128), String> {
    if !fork {
        return Ok((
            None,
            None,
            fork_block.unwrap_or(18_000_000),
            1_700_000_000,
            DEFAULT_GAS_PRICE_WEI,
        ));
    }

    let block = fork_block
        .ok_or_else(|| "--fork requires --fork-block <block_number>".to_string())?;
    let rpc_url_opt = fork_url
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("BLOCKMACHINE_RPC_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let offline_cache_exists =
        fork_cache_dir.is_some_and(|dir| ForkDb::disk_cache_path(dir, block).is_file());
    let rpc_url = match rpc_url_opt {
        Some(url) => url,
        None if offline_cache_exists => "offline".to_string(),
        None => {
            return Err(format!(
                "--fork requires --fork-url / BLOCKMACHINE_RPC_URL, or an existing offline cache at --fork-cache-dir/block_{block}.json"
            ));
        }
    };

    let fcfg = ForkConfig {
        rpc_url: rpc_url.clone(),
        block_number: block,
        api_key: fork_api_key.map(ToString::to_string),
        disk_cache_dir: fork_cache_dir.map(Path::to_path_buf),
    };
    let fdb = ForkDb::shared(&fcfg, bytecodes)?;
    let pinned = fdb.pinned();
    let gas_price = pinned
        .base_fee_per_gas
        .filter(|&bf| bf > 0)
        .unwrap_or(DEFAULT_GAS_PRICE_WEI);
    let meta = PocFork {
        rpc_url,
        block_number: pinned.number,
        timestamp: pinned.timestamp,
    };
    Ok((Some(fdb), Some(meta), pinned.number, pinned.timestamp, gas_price))
}

fn build_base_state_for_bundle(
    bundle: &AnalysisBundle,
    prestate_raw: &BTreeMap<[u8; 32], [u8; 32]>,
    bytecodes: Arc<BytecodeCache>,
    fork: Option<Arc<ForkDb>>,
    state_cfg: &StateTreeConfig,
) -> Arc<BaseState> {
    let mut contract_codes: Vec<(Address, Vec<u8>)> = Vec::new();
    for unit in &bundle.contracts {
        let addr = Address::from(unit.address);
        let code = unit.runtime_code();
        if code.is_empty() {
            continue;
        }
        // Preserve on-chain balances/storage in `ForkDb`; only install local bytecode when
        // running without a fork or when an offline fork cache lacks that account's code.
        let should_install = match fork.as_ref() {
            None => true,
            Some(fdb) if fdb.is_offline() => fdb
                .get_basic(addr)
                .ok()
                .flatten()
                .and_then(|info| info.code)
                .is_none_or(|c| c.is_empty()),
            Some(_) => false,
        };
        if should_install {
            contract_codes.push((addr, code.to_vec()));
        }
    }

    let mut prestate_map: BTreeMap<(Address, U256), U256> = BTreeMap::new();
    if !prestate_raw.is_empty() {
        let primary = bundle
            .contracts
            .first()
            .map(|u| Address::from(u.address))
            .unwrap_or_else(|| Address::from(DEFAULT_VICTIM_ADDR));
        for (&slot, &val) in prestate_raw {
            prestate_map.insert((primary, U256::from_be_bytes(slot)), U256::from_be_bytes(val));
        }
    }

    let one_eth = U256::from(1_000_000_000_000_000_000u128);
    let funded = vec![
        (state_cfg.actor_eoa, U256::from(100u64) * one_eth),
        (state_cfg.router_addr, U256::from(10u64) * one_eth),
        (state_cfg.callback_addr, U256::from(10u64) * one_eth),
    ];

    BaseState::build(
        &contract_codes,
        &prestate_map,
        &[],
        &funded,
        bytecodes,
        fork,
    )
}

fn load_env(args: &BundleArgs) -> Result<LoadedEnv, String> {
    let bytecodes = Arc::new(BytecodeCache::new());
    let lep_cache_dir = args
        .lep_cache_dir
        .clone()
        .or_else(loom_fuzz_bridge::default_lep_cache_dir);

    let prestate_raw = match &args.prestate {
        Some(path) => parse_prestate_file(path)?,
        None => BTreeMap::new(),
    };

    let (fork, fork_meta, block_number, block_timestamp, gas_price_wei) = resolve_fork_db(
        args.fork,
        args.fork_url.as_deref(),
        args.fork_block,
        args.fork_api_key.as_deref(),
        args.fork_cache_dir.as_deref(),
        bytecodes.clone(),
    )?;

    let explicit_addr: Option<[u8; 20]> = match &args.contract_addr {
        Some(s) => Some(hex_addr(s).map_err(|e| format!("invalid --contract-addr {s:?}: {e}"))?),
        None => None,
    };

    let mut bundle = if let Some(ref manifest_path) = args.manifest {
        AnalysisBundle::from_manifest_file_with_lep_cache(manifest_path, lep_cache_dir.as_deref())
            .map_err(|e| format!("failed to load manifest {}: {e}", manifest_path.display()))?
    } else if let Some(ref shard_path) = args.shard {
        AnalysisBundle::from_lep_file(shard_path)
            .map_err(|e| format!("failed to load shard {}: {e}", shard_path.display()))?
    } else if let Some(ref code_path) = args.code {
        let raw = fs::read_to_string(code_path)
            .map_err(|e| format!("failed to read bytecode {}: {e}", code_path.display()))?;
        let bytes = hex_bytes(&raw)
            .map_err(|e| format!("invalid runtime hex in {}: {e}", code_path.display()))?;
        let addr = explicit_addr.unwrap_or(DEFAULT_VICTIM_ADDR);
        AnalysisBundle::load_with_lep_cache(
            vec![ContractInput::from_runtime_bytes(bytes)
                .with_address(addr)
                .with_role("target")],
            Vec::new(),
            lep_cache_dir.as_deref(),
        )
        .map_err(|e| format!("failed to build bundle from bytecode: {e}"))?
    } else if let (Some(addr), Some(ref fdb)) = (explicit_addr, fork.as_ref()) {
        if args.auto_topology {
            let seeds = [(addr, "target".to_string())];
            let topo = discover_topology(
                &seeds,
                fdb.as_ref(),
                &TopologyConfig {
                    max_contracts: args.max_topology_contracts,
                    max_depth: args.max_topology_depth,
                    lep_cache_dir: lep_cache_dir.clone(),
                    ..TopologyConfig::default()
                },
            )
            .map_err(|e| format!("auto-topology discovery failed: {e}"))?;
            topo.bundle
        } else {
            let info = fdb
                .get_basic(Address::from(addr))
                .map_err(|e| format!("fork get_basic failed: {e}"))?
                .ok_or_else(|| format!("no account found on fork at {}", bytes_hex(&addr)))?;
            let code = info
                .code
                .map(|c| c.original_bytes().to_vec())
                .filter(|b| !b.is_empty())
                .ok_or_else(|| "empty runtime bytecode at --contract-addr on fork".to_string())?;
            AnalysisBundle::load_with_lep_cache(
                vec![ContractInput::from_runtime_bytes(code)
                    .with_address(addr)
                    .with_role("target")],
                Vec::new(),
                lep_cache_dir.as_deref(),
            )
            .map_err(|e| format!("failed to compile on-chain bytecode: {e}"))?
        }
    } else {
        return Err(
            "provide one of --manifest, --shard, --code, or (--contract-addr with --fork)"
                .to_string(),
        );
    };

    if let Some(addr) = explicit_addr {
        if let Some(first) = bundle.contracts.first_mut() {
            if first.address == [0u8; 20] || args.shard.is_some() || args.code.is_some() {
                first.address = addr;
            }
        }
    } else if let Some(first) = bundle.contracts.first_mut() {
        if first.address == [0u8; 20] {
            first.address = DEFAULT_VICTIM_ADDR;
        }
    }

    let state_cfg = StateTreeConfig {
        initial_timestamp: block_timestamp,
        initial_block_number: block_number,
        gas_price_wei,
        ..StateTreeConfig::default()
    };
    let base_state = build_base_state_for_bundle(
        &bundle,
        &prestate_raw,
        bytecodes.clone(),
        fork.clone(),
        &state_cfg,
    );

    Ok(LoadedEnv {
        bundle,
        base_state,
        bytecodes,
        fork,
        fork_meta,
        prestate_raw,
        block_number,
        block_timestamp,
        gas_price_wei,
    })
}

// ---------------------------------------------------------------------------
// Subcommand 1: `loom-fuzz fuzz`
// ---------------------------------------------------------------------------

fn cmd_fuzz(args: FuzzArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let env = load_env(&args.bundle)?;

    let min_profit_wei = parse_u256_str(&args.min_profit_wei)?;
    let loaded_mpnn: Option<RelMpnn> = match &args.weights {
        Some(path) => Some(
            RelMpnn::load_binary(path)
                .map_err(|e| format!("failed to load weights {}: {e}", path.display()))?,
        ),
        None => None,
    };

    let state_cfg = StateTreeConfig {
        initial_timestamp: env.block_timestamp,
        initial_block_number: env.block_number,
        gas_price_wei: env.gas_price_wei,
        ..StateTreeConfig::default()
    };
    let cfg = FuzzerConfig {
        max_episodes: args.episodes,
        max_horizon: args.max_steps,
        gumbel_puct: GumbelPuctConfig {
            sim_budget: args.sim_budget,
            ..GumbelPuctConfig::default()
        },
        state_tree: state_cfg.clone(),
        min_profit_wei,
        enable_tier1: !args.no_tier1,
        rng_seed: args.seed,
        ..FuzzerConfig::default()
    };

    let result = fuzz_bundle(&env.bundle, env.base_state.clone(), loaded_mpnn.as_ref(), &cfg);

    let mut poc_out_str: Option<String> = None;
    let mut econ_delta_str: Option<String> = None;

    if let Some(ref win) = result.winning_path {
        econ_delta_str = Some(win.econ_report.net_delta_wei.to_string());
        if let Some(ref out_path) = args.out {
            let mut wtrace = win.witness_trace.clone();
            wtrace.prestate = env.prestate_raw.clone();
            let deployments = deployments_from_committed_txs(&win.committed_txs, &state_cfg);
            let poc = build_econ_poc(
                &win.oracle_valuation,
                &wtrace,
                &PocBuildOptions {
                    seed: args.seed,
                    fork: env.fork_meta.clone(),
                    deployments,
                    poc_filename: out_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("poc.json")
                        .to_string(),
                },
            )
            .map_err(|e| format!("failed to build loom-fuzz-poc@4 artifact: {e}"))?;
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
                }
            }
            let json = serde_json::to_string_pretty(&poc).map_err(|e| e.to_string())?;
            fs::write(out_path, json)
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
            poc_out_str = Some(out_path.display().to_string());
        }
    }

    if let Some(ref fdb) = env.fork {
        if !fdb.is_offline() {
            let _ = fdb.flush_disk_cache();
        }
    }

    let summary = serde_json::json!({
        "status": if result.winning_path.is_some() { "confirmed" } else { "no_violation_found" },
        "mode": if loaded_mpnn.is_some() { "trained_mpnn" } else { "day0_structural_prior" },
        "contracts": env.bundle.contracts.len(),
        "hypergraph_nodes": result.hypergraph_nodes,
        "hypergraph_morphisms": result.hypergraph_morphisms,
        "hypergraph_build_us": result.hypergraph_build_us,
        "static_encode_us": result.static_encode_us,
        "avg_mpnn_forward_us": result.avg_mpnn_forward_us,
        "episodes_run": result.episodes_run,
        "gumbel_puct_expansions": result.gumbel_puct_expansions,
        "state_tree_nodes": result.state_tree_nodes,
        "pareto_quotient_classes": result.pareto_quotient_classes,
        "pareto_retained_states": result.pareto_retained_states,
        "pareto_dominated_dropped": result.pareto_dominated_dropped,
        "cascade": {
            "tier0_attempts": result.cascade_stats.tier0_attempts,
            "tier0_hits": result.cascade_stats.tier0_hits,
            "tier0_algebraic_unsat": result.cascade_stats.tier0_algebraic_unsat,
            "tier1_invocations": result.cascade_stats.tier1_invocations,
            "tier1_sat_confirmed": result.cascade_stats.tier1_sat_confirmed,
            "tier1_unsat_closed": result.cascade_stats.tier1_unsat_closed,
            "tier1_unsat_open_unsharded": result.cascade_stats.tier1_unsat_open_unsharded,
        },
        "confirmed": result.winning_path.is_some(),
        "econ_delta_wei": econ_delta_str,
        "poc_out": poc_out_str,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 2: `loom-fuzz train` (100% Offline Corpus Training)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CorpusRow {
    #[serde(default)]
    task_id: String,
    #[serde(default)]
    fork_block: u64,
    #[serde(default)]
    manifest_relpath: String,
    #[serde(default)]
    witness_steps: serde_json::Value,
}

struct CorpusIndexItem {
    task_id: String,
    pillar: u8,
    fork_block: u64,
    manifest_relpath: String,
    witness_steps: serde_json::Value,
}

struct LoadedCorpusItem {
    task_id: String,
    pillar: u8,
    bundle: AnalysisBundle,
    base_state: Arc<BaseState>,
    block_number: u64,
    block_timestamp: u64,
    gas_price_wei: u128,
    witness_steps: serde_json::Value,
}

fn parse_corpus_index(
    corpus_dir: &Path,
    jsonl_name: &str,
    pillar: u8,
    limit: usize,
) -> Result<Vec<CorpusIndexItem>, String> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let jsonl_path = corpus_dir.join(jsonl_name);
    if !jsonl_path.is_file() {
        return Ok(Vec::new());
    }

    let fork_cache_dir = corpus_dir.join("fork_cache");
    let f = fs::File::open(&jsonl_path)
        .map_err(|e| format!("failed to open {}: {e}", jsonl_path.display()))?;
    let reader = BufReader::new(f);
    let mut items = Vec::new();

    for line_res in reader.lines() {
        if items.len() >= limit {
            break;
        }
        let line = match line_res {
            Ok(l) => l,
            Err(_) => continue,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: CorpusRow = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if row.manifest_relpath.is_empty() || row.fork_block == 0 {
            continue;
        }
        if !corpus_dir.join(&row.manifest_relpath).is_file() {
            continue;
        }
        // Strictly air-gapped offline fork cache requirement (zero RPC calls!).
        if !ForkDb::disk_cache_path(&fork_cache_dir, row.fork_block).is_file() {
            continue;
        }
        items.push(CorpusIndexItem {
            task_id: row.task_id,
            pillar,
            fork_block: row.fork_block,
            manifest_relpath: row.manifest_relpath,
            witness_steps: row.witness_steps,
        });
    }

    Ok(items)
}

fn hydrate_corpus_item(
    corpus_dir: &Path,
    meta: &CorpusIndexItem,
    bytecodes: Arc<BytecodeCache>,
    need_base_state: bool,
) -> Option<LoadedCorpusItem> {
    let lep_cache_dir = corpus_dir.join("lep_cache");
    let fork_cache_dir = corpus_dir.join("fork_cache");
    let lep_cache_opt = lep_cache_dir.is_dir().then_some(lep_cache_dir.as_path());
    let manifest_path = corpus_dir.join(&meta.manifest_relpath);

    let bundle =
        AnalysisBundle::from_manifest_file_with_lep_cache(&manifest_path, lep_cache_opt).ok()?;
    if bundle.contracts.is_empty() {
        return None;
    }

    if !need_base_state {
        let empty = BaseState::build(&[], &BTreeMap::new(), &[], &[], bytecodes, None);
        return Some(LoadedCorpusItem {
            task_id: meta.task_id.clone(),
            pillar: meta.pillar,
            bundle,
            base_state: empty,
            block_number: meta.fork_block,
            block_timestamp: 0,
            gas_price_wei: DEFAULT_GAS_PRICE_WEI,
            witness_steps: meta.witness_steps.clone(),
        });
    }

    let fcfg = ForkConfig {
        rpc_url: "offline".to_string(),
        block_number: meta.fork_block,
        api_key: None,
        disk_cache_dir: Some(fork_cache_dir),
    };
    let fdb = ForkDb::shared(&fcfg, bytecodes.clone()).ok()?;
    let pinned = fdb.pinned();
    let gas_price = pinned
        .base_fee_per_gas
        .filter(|&bf| bf > 0)
        .unwrap_or(DEFAULT_GAS_PRICE_WEI);
    let state_cfg = StateTreeConfig {
        initial_timestamp: pinned.timestamp,
        initial_block_number: pinned.number,
        gas_price_wei: gas_price,
        ..StateTreeConfig::default()
    };
    let empty_prestate = BTreeMap::new();
    let base_state = build_base_state_for_bundle(
        &bundle,
        &empty_prestate,
        bytecodes,
        Some(fdb),
        &state_cfg,
    );

    Some(LoadedCorpusItem {
        task_id: meta.task_id.clone(),
        pillar: meta.pillar,
        bundle,
        base_state,
        block_number: pinned.number,
        block_timestamp: pinned.timestamp,
        gas_price_wei: gas_price,
        witness_steps: meta.witness_steps.clone(),
    })
}

fn save_weights_atomic(mpnn: &RelMpnn, path: &Path) -> Result<u64, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension("loom_mpnn.tmp");
    mpnn.save_binary(&tmp)
        .map_err(|e| format!("failed to save temp weights {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path)
        .map_err(|e| format!("failed to rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(fs::metadata(path).map(|m| m.len()).unwrap_or(0))
}

fn deterministic_shuffle(indices: &mut [usize], rng: &mut DeterministicRng) {
    for i in (1..indices.len()).rev() {
        let j = rng.gen_range_usize(i + 1);
        indices.swap(i, j);
    }
}

fn cmd_train(args: TrainArgs) -> Result<(), String> {
    let t0 = Instant::now();
    if !args.corpus_dir.is_dir() {
        return Err(format!(
            "corpus directory does not exist: {}",
            args.corpus_dir.display()
        ));
    }

    let eff_threads = args.threads.max(1);
    let pillar1_idx = parse_corpus_index(
        &args.corpus_dir,
        "pillar1_trajectories.jsonl",
        1,
        args.pillar1_limit,
    )?;
    let pillar2_idx = parse_corpus_index(
        &args.corpus_dir,
        "pillar2_clusters.jsonl",
        2,
        args.pillar2_limit,
    )?;

    if pillar1_idx.is_empty() && pillar2_idx.is_empty() {
        return Err(format!(
            "no valid offline corpus bundles found in {} (checked pillar1_trajectories.jsonl and pillar2_clusters.jsonl)",
            args.corpus_dir.display()
        ));
    }

    let mut mpnn = match &args.load_weights {
        Some(path) => RelMpnn::load_binary(path)
            .map_err(|e| format!("failed to load weights {}: {e}", path.display()))?,
        None => RelMpnn::new(args.seed),
    };
    let mut optimizer = AdamWOptimizer::new(AdamWConfig {
        lr: args.lr,
        ..AdamWConfig::default()
    });
    let mut shuffle_rng = DeterministicRng::from_seed(args.seed ^ 0xA5A5_5A5A_1234_5678);
    let param_count = mpnn.param_count();
    let mut avg_grads = vec![0.0f32; param_count];

    eprintln!(
        "{}",
        serde_json::json!({
            "event": "train_start",
            "pillar1_indexed": pillar1_idx.len(),
            "pillar2_indexed": pillar2_idx.len(),
            "threads": eff_threads,
            "pillar1_epochs": args.pillar1_epochs,
            "rl_passes": args.rl_passes,
            "rl_episodes": args.rl_episodes,
            "sim_budget": args.sim_budget,
            "max_steps": args.max_steps,
            "lr": args.lr,
            "checkpoint_every": args.checkpoint_every,
            "param_count": param_count,
        })
    );

    // Phase 1: Pillar-1 Trajectory Behavior-Cloning Warm-Start (streaming mini-batches).
    let mut p1_bundles_warmed = 0usize;
    let mut p1_matched_steps = 0usize;
    let mut p1_first_epoch_loss_sum = 0.0f64;
    let mut p1_first_epoch_count = 0usize;
    let mut p1_last_epoch_loss_sum = 0.0f64;
    let mut p1_last_epoch_count = 0usize;

    if args.pillar1_epochs > 0 && !pillar1_idx.is_empty() {
        let mut order: Vec<usize> = (0..pillar1_idx.len()).collect();
        for ep in 0..args.pillar1_epochs {
            deterministic_shuffle(&mut order, &mut shuffle_rng);
            let mut ep_loss_sum = 0.0f64;
            let mut ep_count = 0usize;
            let mut since_ckpt = 0usize;

            for chunk in order.chunks(eff_threads) {
                let mpnn_ref = &mpnn;
                let corpus_dir = &args.corpus_dir;
                let batch_out: Vec<Option<(Vec<f32>, f32, usize)>> = std::thread::scope(|s| {
                    let handles: Vec<_> = chunk
                        .iter()
                        .map(|&idx| {
                            let meta = &pillar1_idx[idx];
                            s.spawn(move || {
                                let steps = parse_pillar1_witness_json(&meta.witness_steps);
                                if steps.is_empty() {
                                    return None;
                                }
                                let bc = Arc::new(BytecodeCache::new());
                                let item = hydrate_corpus_item(corpus_dir, meta, bc, false)?;
                                let _ = (&item.task_id, item.pillar, &item.witness_steps);
                                collect_warmstart_grads(&item.bundle, &steps, mpnn_ref)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().ok().flatten()).collect()
                });

                avg_grads.fill(0.0);
                let mut valid = 0usize;
                for res in batch_out.into_iter().flatten() {
                    let (g, loss, steps) = res;
                    for (dst, &src) in avg_grads.iter_mut().zip(g.iter()) {
                        *dst += src;
                    }
                    valid += 1;
                    ep_loss_sum += loss as f64;
                    ep_count += 1;
                    if ep == 0 {
                        p1_bundles_warmed += 1;
                        p1_matched_steps += steps;
                        p1_first_epoch_loss_sum += loss as f64;
                        p1_first_epoch_count += 1;
                    }
                    if ep + 1 == args.pillar1_epochs {
                        p1_last_epoch_loss_sum += loss as f64;
                        p1_last_epoch_count += 1;
                    }
                }
                if valid > 0 {
                    let inv = 1.0 / (valid as f32);
                    for g in &mut avg_grads {
                        *g *= inv;
                    }
                    let gnorm = optimizer.step(&mut mpnn, &mut avg_grads);
                    since_ckpt += valid;
                    if args.checkpoint_every > 0 && since_ckpt >= args.checkpoint_every {
                        since_ckpt = 0;
                        let _ = save_weights_atomic(&mpnn, &args.save_weights);
                        eprintln!(
                            "{}",
                            serde_json::json!({
                                "event": "p1_progress",
                                "epoch": ep + 1,
                                "epochs": args.pillar1_epochs,
                                "bundles_done_in_epoch": ep_count,
                                "bundles_total": pillar1_idx.len(),
                                "avg_loss": ep_loss_sum / (ep_count.max(1) as f64),
                                "grad_norm": gnorm,
                                "elapsed_sec": t0.elapsed().as_secs(),
                            })
                        );
                    }
                }
            }

            let _ = save_weights_atomic(&mpnn, &args.save_weights);
            eprintln!(
                "{}",
                serde_json::json!({
                    "event": "p1_epoch_done",
                    "epoch": ep + 1,
                    "epochs": args.pillar1_epochs,
                    "bundles_done": ep_count,
                    "avg_loss": if ep_count > 0 { ep_loss_sum / (ep_count as f64) } else { 0.0 },
                    "elapsed_sec": t0.elapsed().as_secs(),
                })
            );
        }
    }

    // Phase 2: Pillar-1 + Pillar-2 Closed-Loop Gumbel-PUCT + Depth>=2 Causal-Cone HER Self-Play.
    let mut rl_bundles_trained = 0usize;
    let mut total_episodes = 0usize;
    let mut total_econ_wins = 0usize;
    let mut total_her_samples = 0usize;
    let mut total_her_guards = 0usize;
    let mut total_samples_trained = 0usize;
    let mut rl_first_window_loss_sum = 0.0f64;
    let mut rl_first_window_count = 0usize;
    let mut rl_recent_loss_sum = 0.0f64;
    let mut rl_recent_count = 0usize;

    let all_meta: Vec<&CorpusIndexItem> = pillar1_idx.iter().chain(pillar2_idx.iter()).collect();
    if args.rl_episodes > 0 && args.rl_passes > 0 && !all_meta.is_empty() {
        let mut order: Vec<usize> = (0..all_meta.len()).collect();
        let total_rl_target = all_meta.len() * args.rl_passes;
        let first_window_cap = (total_rl_target / 10).max(10).min(200);

        for pass in 0..args.rl_passes {
            deterministic_shuffle(&mut order, &mut shuffle_rng);
            let mut since_ckpt = 0usize;
            let mut pass_done = 0usize;

            for chunk in order.chunks(eff_threads) {
                let mpnn_ref = &mpnn;
                let corpus_dir = &args.corpus_dir;
                let rl_episodes = args.rl_episodes;
                let max_steps = args.max_steps;
                let sim_budget = args.sim_budget;
                let seed = args.seed;

                let batch_out: Vec<Option<(Option<Vec<f32>>, loom_fuzz_fuzzer::TrainStepReport)>> =
                    std::thread::scope(|s| {
                        let handles: Vec<_> = chunk
                            .iter()
                            .map(|&idx| {
                                let meta = all_meta[idx];
                                let bundle_id = (pass as u64 + 1) * 10_000_000
                                    + (meta.pillar as u64) * 1_000_000
                                    + (idx as u64)
                                    + 1;
                                s.spawn(move || {
                                    let bc = Arc::new(BytecodeCache::new());
                                    let item = hydrate_corpus_item(corpus_dir, meta, bc, true)?;
                                    let cfg = FuzzerConfig {
                                        max_episodes: rl_episodes,
                                        max_horizon: max_steps,
                                        gumbel_puct: GumbelPuctConfig {
                                            sim_budget,
                                            ..GumbelPuctConfig::default()
                                        },
                                        state_tree: StateTreeConfig {
                                            initial_timestamp: item.block_timestamp,
                                            initial_block_number: item.block_number,
                                            gas_price_wei: item.gas_price_wei,
                                            ..StateTreeConfig::default()
                                        },
                                        enable_tier1: false,
                                        rng_seed: seed
                                            ^ bundle_id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                                        ..FuzzerConfig::default()
                                    };
                                    let _ = (&item.task_id, item.pillar, &item.witness_steps);
                                    Some(collect_rl_rollout_grads(
                                        &item.bundle,
                                        item.base_state,
                                        bundle_id,
                                        mpnn_ref,
                                        &cfg,
                                        16,
                                    ))
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().ok().flatten()).collect()
                    });

                avg_grads.fill(0.0);
                let mut grad_contributors = 0usize;
                let mut batch_loss_sum = 0.0f64;

                for (maybe_g, rep) in batch_out.into_iter().flatten() {
                    rl_bundles_trained += 1;
                    pass_done += 1;
                    since_ckpt += 1;
                    total_episodes += rep.episodes_collected;
                    total_econ_wins += rep.econ_wins;
                    total_her_samples += rep.ingest_stats.her_samples;
                    total_her_guards += rep.ingest_stats.her_accepted_guards;
                    total_samples_trained += rep.samples_trained;
                    if let Some(g) = maybe_g {
                        for (dst, &src) in avg_grads.iter_mut().zip(g.iter()) {
                            *dst += src;
                        }
                        grad_contributors += 1;
                        batch_loss_sum += rep.final_loss as f64;
                        if rl_first_window_count < first_window_cap {
                            rl_first_window_loss_sum += rep.final_loss as f64;
                            rl_first_window_count += 1;
                        }
                        rl_recent_loss_sum += rep.final_loss as f64;
                        rl_recent_count += 1;
                    }
                }

                let mut gnorm = 0.0f32;
                if grad_contributors > 0 {
                    let inv = 1.0 / (grad_contributors as f32);
                    for g in &mut avg_grads {
                        *g *= inv;
                    }
                    gnorm = optimizer.step(&mut mpnn, &mut avg_grads);
                }

                if args.checkpoint_every > 0 && since_ckpt >= args.checkpoint_every {
                    since_ckpt = 0;
                    let _ = save_weights_atomic(&mpnn, &args.save_weights);
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "event": "rl_progress",
                            "pass": pass + 1,
                            "rl_passes": args.rl_passes,
                            "bundles_done": rl_bundles_trained,
                            "bundles_total": total_rl_target,
                            "pass_done": pass_done,
                            "episodes": total_episodes,
                            "econ_wins": total_econ_wins,
                            "her_guards": total_her_guards,
                            "her_samples": total_her_samples,
                            "batch_avg_loss": if grad_contributors > 0 { batch_loss_sum / (grad_contributors as f64) } else { 0.0 },
                            "cum_avg_loss": if rl_recent_count > 0 { rl_recent_loss_sum / (rl_recent_count as f64) } else { 0.0 },
                            "grad_norm": gnorm,
                            "elapsed_sec": t0.elapsed().as_secs(),
                        })
                    );
                }
            }
        }
    }

    let ckpt_bytes = save_weights_atomic(&mpnn, &args.save_weights)?;

    let p1_avg_init = if p1_first_epoch_count > 0 {
        p1_first_epoch_loss_sum / (p1_first_epoch_count as f64)
    } else {
        0.0
    };
    let p1_avg_final = if p1_last_epoch_count > 0 {
        p1_last_epoch_loss_sum / (p1_last_epoch_count as f64)
    } else {
        0.0
    };
    let rl_avg_init = if rl_first_window_count > 0 {
        rl_first_window_loss_sum / (rl_first_window_count as f64)
    } else {
        0.0
    };
    let rl_avg_final = if rl_recent_count > 0 {
        rl_recent_loss_sum / (rl_recent_count as f64)
    } else {
        0.0
    };

    let summary = serde_json::json!({
        "status": "train_ok",
        "air_gapped": true,
        "param_count": param_count,
        "threads": eff_threads,
        "pillar1_loaded": pillar1_idx.len(),
        "pillar2_loaded": pillar2_idx.len(),
        "pillar1_warmstart": {
            "bundles_warmed": p1_bundles_warmed,
            "matched_steps": p1_matched_steps,
            "epochs": args.pillar1_epochs,
            "avg_initial_loss": p1_avg_init,
            "avg_final_loss": p1_avg_final,
        },
        "rl_selfplay": {
            "bundles_trained": rl_bundles_trained,
            "episodes_collected": total_episodes,
            "econ_wins": total_econ_wins,
            "her_accepted_guards": total_her_guards,
            "her_samples": total_her_samples,
            "samples_trained": total_samples_trained,
            "avg_initial_loss": rl_avg_init,
            "avg_final_loss": rl_avg_final,
        },
        "save_weights": args.save_weights.display().to_string(),
        "checkpoint_bytes": ckpt_bytes,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 3: `loom-fuzz concrete-check` (Zero-.lep Fast Concrete Verifier)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawManifest {
    #[serde(default)]
    contracts: Vec<RawManifestContract>,
}

#[derive(Deserialize)]
struct RawManifestContract {
    address: String,
    #[serde(default)]
    shard: Option<String>,
    #[serde(default)]
    code_hex: Option<String>,
    #[serde(default)]
    role: String,
}

struct RawManifestEntry {
    address: Address,
    role: String,
    code: Option<Vec<u8>>,
}

fn load_raw_manifest(path: &Path) -> Result<Vec<RawManifestEntry>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read manifest {}: {e}", path.display()))?;
    let manifest: RawManifest = serde_json::from_str(&text)
        .map_err(|e| format!("invalid manifest JSON {}: {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(manifest.contracts.len());
    for entry in manifest.contracts {
        let addr = Address::from(
            hex_addr(&entry.address)
                .map_err(|e| format!("invalid manifest contract address {:?}: {e}", entry.address))?,
        );
        let code = if let Some(ref code_hex) = entry.code_hex {
            let bytes = hex_bytes(code_hex)
                .map_err(|e| format!("invalid code_hex for {}: {e}", entry.address))?;
            (!bytes.is_empty()).then_some(bytes)
        } else if let Some(ref shard_ref) = entry.shard {
            let shard_path = if Path::new(shard_ref).is_absolute() {
                PathBuf::from(shard_ref)
            } else {
                base_dir.join(shard_ref)
            };
            if shard_path.extension().and_then(|e| e.to_str()) == Some("lep") {
                None
            } else {
                let raw = fs::read_to_string(&shard_path).map_err(|e| {
                    format!("failed to read bytecode {}: {e}", shard_path.display())
                })?;
                let bytes = hex_bytes(&raw).map_err(|e| {
                    format!("invalid runtime hex in {}: {e}", shard_path.display())
                })?;
                (!bytes.is_empty()).then_some(bytes)
            }
        } else {
            None
        };
        out.push(RawManifestEntry {
            address: addr,
            role: entry.role,
            code,
        });
    }
    Ok(out)
}

fn default_min_profit_wei() -> String {
    "0".to_string()
}

fn parse_u256_str(s: &str) -> Result<U256, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(U256::ZERO);
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if hex.is_empty() {
            return Ok(U256::ZERO);
        }
        U256::from_str_radix(hex, 16).map_err(|e| format!("invalid hex uint {s:?}: {e}"))
    } else {
        U256::from_str_radix(trimmed, 10).map_err(|e| format!("invalid decimal uint {s:?}: {e}"))
    }
}

fn parse_selector_u32(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.len() != 8 {
        return Err(format!("expected 4-byte hex selector, got {s:?}"));
    }
    u32::from_str_radix(hex, 16).map_err(|e| format!("invalid selector {s:?}: {e}"))
}

#[derive(Debug, Deserialize)]
struct ConcreteCheckInputLine {
    id: String,
    #[serde(default = "default_min_profit_wei")]
    min_profit_wei: String,
    steps: Vec<ConcreteStepInput>,
    #[serde(default)]
    tracked_tokens: Vec<String>,
    #[serde(default)]
    callback_returns: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    callback_fallback_return: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ConcreteStepInput {
    Call {
        target: String,
        #[serde(default)]
        calldata_hex: String,
        #[serde(default)]
        value_wei: String,
        #[serde(default)]
        caller: Option<String>,
        #[serde(default)]
        timestamp_delta: u64,
        #[serde(default)]
        block_delta: u64,
    },
    Splice {
        target: String,
        #[serde(default)]
        calldata_hex: String,
        #[serde(default)]
        value_wei: String,
        #[serde(default)]
        caller: Option<String>,
        #[serde(default)]
        body: Vec<ConcreteStepInput>,
        #[serde(default)]
        timestamp_delta: u64,
        #[serde(default)]
        block_delta: u64,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct ConcreteCheckOutputLine {
    id: String,
    profitable: bool,
    econ_delta_wei: String,
    revm_ms: f64,
    reverted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

struct CompiledConcreteRequest {
    steps: Vec<TxStep>,
    deployments: Vec<Deployment>,
    coalition: Vec<Address>,
    extra_tokens: Vec<Address>,
    value_needed: BTreeMap<Address, U256>,
}

fn compile_concrete_splice_body(
    body: &[ConcreteStepInput],
    inner_stages: &mut Vec<Vec<MaterializedInnerCall>>,
) -> Result<(), String> {
    let stage_idx = inner_stages.len();
    inner_stages.push(Vec::new());

    for bstep in body {
        match bstep {
            ConcreteStepInput::Call {
                target,
                calldata_hex,
                value_wei,
                ..
            } => {
                let itarget = Address::from(
                    hex_addr(target)
                        .map_err(|e| format!("invalid splice body target {target:?}: {e}"))?,
                );
                let icd = hex_bytes(calldata_hex)
                    .map_err(|e| format!("invalid splice body calldata_hex: {e}"))?;
                let iv = parse_u256_str(value_wei)
                    .map_err(|e| format!("invalid splice body value_wei {value_wei:?}: {e}"))?;
                inner_stages[stage_idx].push(MaterializedInnerCall {
                    target: itarget,
                    value: iv,
                    calldata: icd,
                });
            }
            ConcreteStepInput::Splice {
                target,
                calldata_hex,
                value_wei,
                body: nested_body,
                ..
            } => {
                let itarget = Address::from(
                    hex_addr(target)
                        .map_err(|e| format!("invalid nested splice target {target:?}: {e}"))?,
                );
                let icd = hex_bytes(calldata_hex)
                    .map_err(|e| format!("invalid nested splice calldata_hex: {e}"))?;
                let iv = parse_u256_str(value_wei)
                    .map_err(|e| format!("invalid nested splice value_wei {value_wei:?}: {e}"))?;
                inner_stages[stage_idx].push(MaterializedInnerCall {
                    target: itarget,
                    value: iv,
                    calldata: icd,
                });
                if !nested_body.is_empty() {
                    compile_concrete_splice_body(nested_body, inner_stages)?;
                }
            }
        }
    }
    Ok(())
}

fn compile_concrete_request(
    req: &ConcreteCheckInputLine,
    attacker: Address,
    callback_addr: Address,
) -> Result<CompiledConcreteRequest, String> {
    if req.steps.is_empty() {
        return Err("empty steps".to_string());
    }

    let has_splice = req
        .steps
        .iter()
        .any(|s| matches!(s, ConcreteStepInput::Splice { .. }));
    let default_caller = if has_splice { callback_addr } else { attacker };

    let mut tx_steps = Vec::with_capacity(req.steps.len());
    let mut inner_stages: Vec<Vec<MaterializedInnerCall>> = Vec::new();
    let mut coalition = vec![attacker, callback_addr];
    let mut value_needed: BTreeMap<Address, U256> = BTreeMap::new();

    for (idx, step) in req.steps.iter().enumerate() {
        let (target_s, calldata_s, value_s, caller_opt, ts_delta, blk_delta, body_opt) = match step
        {
            ConcreteStepInput::Call {
                target,
                calldata_hex,
                value_wei,
                caller,
                timestamp_delta,
                block_delta,
            } => (
                target,
                calldata_hex,
                value_wei,
                caller.as_deref(),
                *timestamp_delta,
                *block_delta,
                None,
            ),
            ConcreteStepInput::Splice {
                target,
                calldata_hex,
                value_wei,
                caller,
                body,
                timestamp_delta,
                block_delta,
            } => (
                target,
                calldata_hex,
                value_wei,
                caller.as_deref(),
                *timestamp_delta,
                *block_delta,
                Some(body.as_slice()),
            ),
        };

        let target = Address::from(
            hex_addr(target_s)
                .map_err(|e| format!("steps[{idx}].target {target_s:?}: {e}"))?,
        );
        let calldata = hex_bytes(calldata_s)
            .map_err(|e| format!("steps[{idx}].calldata_hex: {e}"))?;
        let value = parse_u256_str(value_s)
            .map_err(|e| format!("steps[{idx}].value_wei {value_s:?}: {e}"))?;
        let eff_caller = match caller_opt {
            Some(c) => Address::from(
                hex_addr(c).map_err(|e| format!("steps[{idx}].caller {c:?}: {e}"))?,
            ),
            None => default_caller,
        };
        if !coalition.contains(&eff_caller) {
            coalition.push(eff_caller);
        }
        *value_needed.entry(eff_caller).or_insert(U256::ZERO) = value_needed
            .get(&eff_caller)
            .copied()
            .unwrap_or(U256::ZERO)
            .saturating_add(value);

        if let Some(body) = body_opt {
            if !body.is_empty() {
                compile_concrete_splice_body(body, &mut inner_stages)?;
            }
        }

        tx_steps.push(TxStep {
            target: target.into_array(),
            caller: eff_caller.into_array(),
            value: value.to_be_bytes::<32>(),
            calldata,
            timestamp_delta: ts_delta,
            block_delta: blk_delta,
        });
    }

    for stage in &inner_stages {
        for ic in stage {
            if !ic.value.is_zero() {
                *value_needed.entry(callback_addr).or_insert(U256::ZERO) = value_needed
                    .get(&callback_addr)
                    .copied()
                    .unwrap_or(U256::ZERO)
                    .saturating_add(ic.value);
            }
        }
    }

    let mut deployments = Vec::new();
    let needs_callback_deploy = has_splice
        || !req.callback_returns.is_empty()
        || !req.callback_fallback_return.is_empty();
    if needs_callback_deploy {
        let mut sel_rets: Vec<(u32, Vec<U256>)> = Vec::with_capacity(req.callback_returns.len());
        for (sel_s, words_s) in &req.callback_returns {
            let sel = parse_selector_u32(sel_s)
                .map_err(|e| format!("invalid callback_returns selector {sel_s:?}: {e}"))?;
            let mut words = Vec::with_capacity(words_s.len());
            for w in words_s {
                words.push(parse_u256_str(w)?);
            }
            sel_rets.push((sel, words));
        }
        let fb_ret: Vec<U256> = if req.callback_fallback_return.is_empty() {
            vec![U256::ZERO]
        } else {
            let mut out = Vec::with_capacity(req.callback_fallback_return.len());
            for w in &req.callback_fallback_return {
                out.push(parse_u256_str(w)?);
            }
            out
        };
        let runtime = materialize_callback_contract_staged(&inner_stages, &sel_rets, &fb_ret);
        deployments.push(Deployment {
            address: callback_addr,
            runtime,
            balance: U256::ZERO,
        });
    }

    let mut extra_tokens = Vec::with_capacity(req.tracked_tokens.len());
    for tok_s in &req.tracked_tokens {
        let addr = Address::from(
            hex_addr(tok_s).map_err(|e| format!("invalid tracked_tokens address {tok_s:?}: {e}"))?,
        );
        if !extra_tokens.contains(&addr) {
            extra_tokens.push(addr);
        }
    }

    Ok(CompiledConcreteRequest {
        steps: tx_steps,
        deployments,
        coalition,
        extra_tokens,
        value_needed,
    })
}

struct ConcreteCheckContext {
    base: Arc<BaseState>,
    contract_codes: Vec<(Address, Vec<u8>)>,
    prestate_map: BTreeMap<(Address, U256), U256>,
    prestate_raw: BTreeMap<[u8; 32], [u8; 32]>,
    base_tokens: Vec<Address>,
    bytecodes: Arc<BytecodeCache>,
    fork: Option<Arc<ForkDb>>,
    block_number: u64,
    block_timestamp: u64,
    gas_price_wei: u128,
    gas_per_tx: u64,
}

fn default_concrete_funding() -> Vec<(Address, U256)> {
    let one_eth = U256::from(1_000_000_000_000_000_000u128);
    vec![
        (DEFAULT_ATTACKER_ADDR, U256::from(100u64) * one_eth),
        (DEFAULT_CALLBACK_ADDR, U256::from(10u64) * one_eth),
    ]
}

fn eval_concrete_check_line(
    ctx: &ConcreteCheckContext,
    req: &ConcreteCheckInputLine,
) -> ConcreteCheckOutputLine {
    let compiled = match compile_concrete_request(req, DEFAULT_ATTACKER_ADDR, DEFAULT_CALLBACK_ADDR)
    {
        Ok(c) => c,
        Err(err) => {
            return ConcreteCheckOutputLine {
                id: req.id.clone(),
                profitable: false,
                econ_delta_wei: "0".to_string(),
                revm_ms: 0.0,
                reverted: true,
                error: Some(err),
            };
        }
    };

    let min_profit_u256 = match parse_u256_str(&req.min_profit_wei) {
        Ok(v) => v,
        Err(err) => {
            return ConcreteCheckOutputLine {
                id: req.id.clone(),
                profitable: false,
                econ_delta_wei: "0".to_string(),
                revm_ms: 0.0,
                reverted: true,
                error: Some(format!("invalid min_profit_wei: {err}")),
            };
        }
    };

    let revm_t0 = Instant::now();
    let one_eth = U256::from(1_000_000_000_000_000_000u128);
    let needs_custom_funding = compiled.value_needed.iter().any(|(&addr, &val)| {
        let required = val.saturating_add(one_eth);
        let existing = ctx
            .base
            .accounts
            .get(&addr)
            .map(|a| a.balance)
            .unwrap_or(U256::ZERO);
        existing < required
    });

    let req_base = if needs_custom_funding {
        let mut funded = default_concrete_funding();
        for (&addr, &val) in &compiled.value_needed {
            let required = val.saturating_add(one_eth);
            if let Some((_, bal)) = funded.iter_mut().find(|(a, _)| *a == addr) {
                if *bal < required {
                    *bal = required;
                }
            } else {
                funded.push((addr, required));
            }
        }
        BaseState::build(
            &ctx.contract_codes,
            &ctx.prestate_map,
            &[],
            &funded,
            ctx.bytecodes.clone(),
            ctx.fork.clone(),
        )
    } else {
        ctx.base.clone()
    };

    let mut tokens = ctx.base_tokens.clone();
    for tok in compiled.extra_tokens {
        if !tokens.contains(&tok) {
            tokens.push(tok);
        }
    }

    let mut init_db = WorldDb::new(req_base.clone());
    for dep in &compiled.deployments {
        init_db.install_deployment(dep);
    }
    let init_eq = snapshot_initial_equity(
        &mut init_db,
        &compiled.coalition,
        &tokens,
        ctx.block_timestamp,
        ctx.block_number,
    );

    let victim_addr = compiled
        .steps
        .first()
        .map(|s| s.target)
        .unwrap_or([0u8; 20]);

    let mut exec = exec_concrete_steps(
        req_base,
        &compiled.deployments,
        &compiled.steps,
        victim_addr,
        victim_addr,
        &ctx.prestate_raw,
        ctx.gas_per_tx,
        ctx.gas_price_wei,
        ctx.block_timestamp,
        ctx.block_number,
    );

    let reverted = !exec.all_succeeded;
    let econ_rep = eval_terminal_econ_delta(
        &mut exec.term_db,
        &compiled.coalition,
        &init_eq,
        &tokens,
        exec.total_gas_used,
        ctx.gas_price_wei,
        exec.final_timestamp,
        exec.final_block,
    );

    let val = econ_rep.to_oracle_valuation(min_profit_u256);
    let min_profit_i256 = I256::try_from(min_profit_u256).unwrap_or(I256::MAX);
    let profitable = !reverted
        && econ_rep.net_delta_wei > I256::ZERO
        && econ_rep.net_delta_wei > min_profit_i256
        && judge_econ(&val, &exec.witness_trace).is_confirmed();

    let revm_ms = revm_t0.elapsed().as_secs_f64() * 1000.0;

    ConcreteCheckOutputLine {
        id: req.id.clone(),
        profitable,
        econ_delta_wei: econ_rep.net_delta_wei.to_string(),
        revm_ms,
        reverted,
        error: None,
    }
}

fn cmd_concrete_check(args: ConcreteCheckArgs) -> Result<(), String> {
    let bytecodes = Arc::new(BytecodeCache::new());
    let prestate_raw = match &args.prestate {
        Some(path) => parse_prestate_file(path)?,
        None => BTreeMap::new(),
    };

    let (fork, _, block_number, block_timestamp, gas_price_wei) = resolve_fork_db(
        args.fork,
        args.fork_url.as_deref(),
        args.fork_block,
        args.fork_api_key.as_deref(),
        args.fork_cache_dir.as_deref(),
        bytecodes.clone(),
    )?;

    let mut contract_codes: Vec<(Address, Vec<u8>)> = Vec::new();
    let mut base_tokens: Vec<Address> = Vec::new();
    let mut first_manifest_addr: Option<Address> = None;

    if let Some(ref manifest_path) = args.manifest {
        let entries = load_raw_manifest(manifest_path)?;
        for entry in entries {
            if first_manifest_addr.is_none() {
                first_manifest_addr = Some(entry.address);
            }
            let is_token = entry.role.to_ascii_lowercase().contains("token")
                || CANONICAL_BLUECHIP_TOKENS.contains(&entry.address);
            if is_token && !base_tokens.contains(&entry.address) {
                base_tokens.push(entry.address);
            }
            if let Some(code) = entry.code {
                let should_install = match fork.as_ref() {
                    None => true,
                    Some(fdb) if fdb.is_offline() => fdb
                        .get_basic(entry.address)
                        .ok()
                        .flatten()
                        .and_then(|info| info.code)
                        .is_none_or(|c| c.is_empty()),
                    Some(_) => false,
                };
                if should_install {
                    contract_codes.push((entry.address, code));
                }
            }
        }
    }

    for &tok in CANONICAL_BLUECHIP_TOKENS {
        if !base_tokens.contains(&tok) {
            base_tokens.push(tok);
        }
    }
    if !base_tokens.contains(&MAINNET_WETH) {
        base_tokens.push(MAINNET_WETH);
    }

    let mut prestate_map: BTreeMap<(Address, U256), U256> = BTreeMap::new();
    if !prestate_raw.is_empty() {
        let prestate_addr =
            first_manifest_addr.unwrap_or_else(|| Address::from(DEFAULT_VICTIM_ADDR));
        for (&slot, &val) in &prestate_raw {
            prestate_map.insert(
                (prestate_addr, U256::from_be_bytes(slot)),
                U256::from_be_bytes(val),
            );
        }
    }

    let funded = default_concrete_funding();
    let base = BaseState::build(
        &contract_codes,
        &prestate_map,
        &[],
        &funded,
        bytecodes.clone(),
        fork.clone(),
    );

    let ctx = ConcreteCheckContext {
        base,
        contract_codes,
        prestate_map,
        prestate_raw,
        base_tokens,
        bytecodes,
        fork: fork.clone(),
        block_number,
        block_timestamp,
        gas_price_wei,
        gas_per_tx: args.gas_per_tx,
    };

    let reader: Box<dyn BufRead> = match &args.input {
        Some(path) => {
            let f = fs::File::open(path)
                .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            Box::new(BufReader::new(f))
        }
        None => Box::new(BufReader::new(io::stdin())),
    };

    let stdout = io::stdout();
    let mut out = stdout.lock();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("read error at line {}: {e}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let out_line = match serde_json::from_str::<ConcreteCheckInputLine>(trimmed) {
            Ok(req) => eval_concrete_check_line(&ctx, &req),
            Err(e) => ConcreteCheckOutputLine {
                id: format!("line_{}", line_no + 1),
                profitable: false,
                econ_delta_wei: "0".to_string(),
                revm_ms: 0.0,
                reverted: true,
                error: Some(format!("parse error: {e}")),
            },
        };
        writeln!(out, "{}", serde_json::to_string(&out_line).unwrap())
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }

    if let Some(ref fdb) = fork {
        if !fdb.is_offline() {
            let _ = fdb.flush_disk_cache();
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 4: `loom-fuzz replay <poc.json>`
// ---------------------------------------------------------------------------

fn cmd_replay(mut args: ReplayArgs) -> Result<(), String> {
    let raw = fs::read_to_string(&args.poc)
        .map_err(|e| format!("failed to read {}: {e}", args.poc.display()))?;
    let poc: Poc = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid PoC JSON {}: {e}", args.poc.display()))?;

    if poc.format != POC_FORMAT {
        return Err(format!(
            "unsupported PoC format {:?} (expected {POC_FORMAT:?})",
            poc.format
        ));
    }
    let oracle_steps = poc.decode_steps().map_err(|e| e.to_string())?;
    let poc_prestate = poc.decode_prestate().map_err(|e| e.to_string())?;
    let contract_addr = poc.decode_contract_addr().map_err(|e| e.to_string())?;
    let victim_code_addr = poc.decode_victim_code_addr().map_err(|e| e.to_string())?;
    let deployments = from_poc_deployments(&poc.deployments)?;

    if args.bundle.contract_addr.is_none() {
        args.bundle.contract_addr = Some(poc.contract_addr.clone());
    }
    if let Some(f) = &poc.fork {
        if f.block_number > 0 {
            args.bundle.fork = true;
            if args.bundle.fork_url.is_none()
                && !f.rpc_url.trim().is_empty()
                && f.rpc_url != "offline"
            {
                args.bundle.fork_url = Some(f.rpc_url.clone());
            }
            if args.bundle.fork_block.is_none() {
                args.bundle.fork_block = Some(f.block_number);
            }
            if args.bundle.fork_api_key.is_none() {
                args.bundle.fork_api_key = std::env::var("BLOCKMACHINE_API_KEY").ok();
            }
        }
    }

    let env = load_env(&args.bundle)?;

    let mut contract_codes: Vec<(Address, Vec<u8>)> = Vec::new();
    for unit in &env.bundle.contracts {
        let addr = Address::from(unit.address);
        let code = unit.runtime_code();
        if code.is_empty() {
            continue;
        }
        let should_install = match env.fork.as_ref() {
            None => true,
            Some(fdb) if fdb.is_offline() => fdb
                .get_basic(addr)
                .ok()
                .flatten()
                .and_then(|info| info.code)
                .is_none_or(|c| c.is_empty()),
            Some(_) => false,
        };
        if should_install {
            contract_codes.push((addr, code.to_vec()));
        }
    }
    if env.fork.is_none() && !contract_codes.iter().any(|(a, _)| a.0 .0 == contract_addr) {
        if let Some(first) = env.bundle.contracts.first() {
            contract_codes.push((Address::from(contract_addr), first.runtime_code().to_vec()));
        }
    }

    let mut prestate_map: BTreeMap<(Address, U256), U256> = BTreeMap::new();
    for (&slot, &val) in &poc_prestate {
        prestate_map.insert(
            (Address::from(contract_addr), U256::from_be_bytes(slot)),
            U256::from_be_bytes(val),
        );
    }

    let one_eth = U256::from(1_000_000_000_000_000_000u128);
    let mut funded: Vec<(Address, U256)> = Vec::new();
    for s in &oracle_steps {
        let caller = Address::from(s.caller);
        let need = U256::from_be_bytes(s.value).saturating_add(U256::from(100u64) * one_eth);
        if !funded.iter().any(|(a, _)| *a == caller) {
            funded.push((caller, need));
        }
    }

    let base = BaseState::build(
        &contract_codes,
        &prestate_map,
        &[],
        &funded,
        env.bytecodes.clone(),
        env.fork.clone(),
    );

    let init_ts = poc
        .fork
        .as_ref()
        .map(|f| f.timestamp)
        .filter(|&t| t > 0)
        .unwrap_or(env.block_timestamp);
    let init_blk = poc
        .fork
        .as_ref()
        .map(|f| f.block_number)
        .filter(|&b| b > 0)
        .unwrap_or(env.block_number);

    let coalition: Vec<Address> = if !poc.econ_valuation.coalition.is_empty() {
        poc.econ_valuation
            .coalition
            .iter()
            .copied()
            .map(Address::from)
            .collect()
    } else {
        vec![Address::from(oracle_steps[0].caller)]
    };

    let mut tracked_tokens: Vec<Address> = poc
        .econ_valuation
        .token_liquidations
        .iter()
        .map(|q| Address::from(q.token))
        .collect();
    for &tok in CANONICAL_BLUECHIP_TOKENS {
        if !tracked_tokens.contains(&tok) {
            tracked_tokens.push(tok);
        }
    }

    let mut init_db = WorldDb::new(base.clone());
    for d in &deployments {
        init_db.install_deployment(d);
    }
    let init_eq = snapshot_initial_equity(&mut init_db, &coalition, &tracked_tokens, init_ts, init_blk);

    let mut exec = exec_concrete_steps(
        base,
        &deployments,
        &oracle_steps,
        contract_addr,
        victim_code_addr,
        &poc_prestate,
        10_000_000,
        env.gas_price_wei,
        init_ts,
        init_blk,
    );

    let min_profit_u256 = parse_u256_str(&poc.econ_valuation.min_profit_wei)?;
    let econ_rep = eval_terminal_econ_delta(
        &mut exec.term_db,
        &coalition,
        &init_eq,
        &tracked_tokens,
        exec.total_gas_used,
        env.gas_price_wei,
        exec.final_timestamp,
        exec.final_block,
    );
    let val = econ_rep.to_oracle_valuation(min_profit_u256);
    let verdict = judge_econ(&val, &exec.witness_trace);
    if !verdict.is_confirmed() {
        return Err(format!("replay econ verdict failed: {}", verdict.reason()));
    }

    println!(
        "{}",
        serde_json::json!({
            "status": "replay_ok",
            "format": poc.format,
            "steps": oracle_steps.len(),
            "gas_used": exec.total_gas_used,
            "econ_delta_wei": econ_rep.net_delta_wei.to_string(),
        })
    );
    if let Some(ref fdb) = env.fork {
        if !fdb.is_offline() {
            let _ = fdb.flush_disk_cache();
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 5: `loom-fuzz poc <poc.json>` (alias `exploit`)
// ---------------------------------------------------------------------------

fn cmd_poc(args: PocArgs) -> Result<(), String> {
    let raw = fs::read_to_string(&args.poc)
        .map_err(|e| format!("failed to read {}: {e}", args.poc.display()))?;
    let mut poc: Poc = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid PoC JSON {}: {e}", args.poc.display()))?;

    let use_fork = args.fork
        || (poc.fork.is_some()
            && args.code.is_none()
            && args.shard.is_none()
            && args.manifest.is_none());

    if use_fork {
        let existing = poc.fork.take();
        let rpc_url = args
            .fork_url
            .clone()
            .or_else(|| {
                existing
                    .as_ref()
                    .map(|f| f.rpc_url.clone())
                    .filter(|s| !s.is_empty() && s != "offline")
            })
            .or_else(|| std::env::var("BLOCKMACHINE_RPC_URL").ok())
            .unwrap_or_default();
        let block_number = args
            .fork_block
            .or_else(|| existing.as_ref().map(|f| f.block_number))
            .unwrap_or(0);
        let timestamp = existing.as_ref().map(|f| f.timestamp).unwrap_or(0);
        if !rpc_url.is_empty() || block_number > 0 {
            poc.fork = Some(PocFork {
                rpc_url,
                block_number,
                timestamp,
            });
        }
    }

    let lep_cache_dir = args
        .lep_cache_dir
        .clone()
        .or_else(loom_fuzz_bridge::default_lep_cache_dir);
    let code_hex = if let Some(code_path) = &args.code {
        fs::read_to_string(code_path)
            .map_err(|e| format!("read {}: {e}", code_path.display()))?
            .trim()
            .to_string()
    } else if let Some(shard_path) = &args.shard {
        let bundle = AnalysisBundle::from_lep_file(shard_path).map_err(|e| e.to_string())?;
        bytes_hex(bundle.contracts[0].runtime_code())
    } else if let Some(manifest_path) = &args.manifest {
        let bundle = AnalysisBundle::from_manifest_file_with_lep_cache(
            manifest_path,
            lep_cache_dir.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        let target_addr = poc.decode_contract_addr().unwrap_or([0u8; 20]);
        let unit = bundle
            .contracts
            .iter()
            .find(|u| u.address == target_addr)
            .unwrap_or(&bundle.contracts[0]);
        bytes_hex(unit.runtime_code())
    } else if use_fork {
        String::new()
    } else {
        return Err("provide --code, --shard, --manifest, or --fork".to_string());
    };

    let (dir, summary) = generate_poc_with(
        &poc,
        &code_hex,
        &args.out,
        use_fork,
        &PocgenParams {
            run_forge: !args.no_forge,
            ..PocgenParams::default()
        },
    )
    .map_err(|e| e.to_string())?;

    println!(
        "{}",
        serde_json::json!({
            "status": "ok",
            "out_dir": dir.display().to_string(),
            "summary": summary,
        })
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests (`concrete-check` zero-.lep fast concrete `revm` verifier)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod concrete_check_tests {
    use super::*;

    fn build_callback_payout_contract(cb_sel: Option<[u8; 4]>, payout_wei: u64) -> Vec<u8> {
        let mut code = Vec::new();
        let mut revert_patches = Vec::new();
        if let Some(sel) = cb_sel {
            code.push(0x7f); // PUSH32
            let mut word = [0u8; 32];
            word[0..4].copy_from_slice(&sel);
            code.extend_from_slice(&word);
            code.extend_from_slice(&[0x60, 0x00, 0x52]); // PUSH1 0; MSTORE
            code.extend_from_slice(&[
                0x60, 0x00, 0x60, 0x00, 0x60, 0x04, 0x60, 0x00, 0x60, 0x00, 0x33, 0x5a, 0xf1,
                0x15, 0x61,
            ]);
            revert_patches.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
        }
        code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x67]);
        code.extend_from_slice(&payout_wei.to_be_bytes());
        code.extend_from_slice(&[0x33, 0x60, 0x00, 0xf1, 0x15, 0x61]);
        revert_patches.push(code.len());
        code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
        code.push(0x00); // STOP

        let rev_pc = code.len() as u16;
        for p in revert_patches {
            code[p..p + 2].copy_from_slice(&rev_pc.to_be_bytes());
        }
        code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]); // JUMPDEST; REVERT(0,0)
        code
    }

    fn build_selector_payout_contract() -> Vec<u8> {
        let mut code = vec![
            0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c, 0x80, 0x63, 0x11, 0x11, 0x11, 0x11, 0x14, 0x61,
        ];
        let p_pay = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57]);
        code.extend_from_slice(&[0x63, 0xde, 0xad, 0xbe, 0xef, 0x14, 0x61]);
        let p_rev = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57, 0x00]);

        let pay_pc = code.len() as u16;
        code[p_pay..p_pay + 2].copy_from_slice(&pay_pc.to_be_bytes());
        code.push(0x5b);
        let payout: u64 = 500_000_000_000_000_000;
        code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x67]);
        code.extend_from_slice(&payout.to_be_bytes());
        code.extend_from_slice(&[0x33, 0x60, 0x00, 0xf1, 0x50, 0x00]);

        let rev_pc = code.len() as u16;
        code[p_rev..p_rev + 2].copy_from_slice(&rev_pc.to_be_bytes());
        code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]);
        code
    }

    fn build_local_ctx(deployments: Vec<Deployment>) -> ConcreteCheckContext {
        let bytecodes = Arc::new(BytecodeCache::new());
        let funded = default_concrete_funding();
        let base = BaseState::build(
            &[],
            &BTreeMap::new(),
            &deployments,
            &funded,
            bytecodes.clone(),
            None,
        );
        ConcreteCheckContext {
            base,
            contract_codes: Vec::new(),
            prestate_map: BTreeMap::new(),
            prestate_raw: BTreeMap::new(),
            base_tokens: Vec::new(),
            bytecodes,
            fork: None,
            block_number: 18_000_000,
            block_timestamp: 1_700_000_000,
            gas_price_wei: 20_000_000_000,
            gas_per_tx: 10_000_000,
        }
    }

    #[test]
    fn concrete_check_call_profitable_noop_and_revert() {
        let target = Address::from([0x11u8; 20]);
        let two_eth = U256::from(2_000_000_000_000_000_000u128);
        let ctx = build_local_ctx(vec![Deployment {
            address: target,
            runtime: build_selector_payout_contract(),
            balance: two_eth,
        }]);

        let req_ok: ConcreteCheckInputLine = serde_json::from_value(serde_json::json!({
            "id": "call_profitable",
            "min_profit_wei": "100000000000000000",
            "steps": [
                {"kind": "call", "target": "0x1111111111111111111111111111111111111111", "calldata_hex": "0x11111111", "value_wei": "0"}
            ]
        }))
        .expect("parse profitable call");
        let out_ok = eval_concrete_check_line(&ctx, &req_ok);
        assert!(out_ok.profitable, "expected profitable call: {out_ok:?}");
        assert!(!out_ok.reverted);
        assert!(out_ok.error.is_none());
        let delta: i128 = out_ok.econ_delta_wei.parse().expect("signed delta");
        assert!(delta > 400_000_000_000_000_000, "delta={delta}");

        let req_noop: ConcreteCheckInputLine = serde_json::from_value(serde_json::json!({
            "id": "call_noop",
            "min_profit_wei": "1000000000000000",
            "steps": [
                {"kind": "call", "target": "0x1111111111111111111111111111111111111111", "calldata_hex": "0x22222222", "value_wei": "0"}
            ]
        }))
        .expect("parse noop call");
        let out_noop = eval_concrete_check_line(&ctx, &req_noop);
        assert!(!out_noop.profitable);
        assert!(!out_noop.reverted);
        let noop_delta: i128 = out_noop.econ_delta_wei.parse().expect("signed delta");
        assert!(noop_delta < 0, "expected negative gas-only delta, got {noop_delta}");

        let req_rev: ConcreteCheckInputLine = serde_json::from_value(serde_json::json!({
            "id": "call_revert",
            "min_profit_wei": "1000000000000000",
            "steps": [
                {"kind": "call", "target": "0x1111111111111111111111111111111111111111", "calldata_hex": "0xdeadbeef", "value_wei": "0"}
            ]
        }))
        .expect("parse revert call");
        let out_rev = eval_concrete_check_line(&ctx, &req_rev);
        assert!(!out_rev.profitable);
        assert!(out_rev.reverted);
    }

    #[test]
    fn concrete_check_nested_splice_recursive_callback() {
        let outer = Address::from([0x22u8; 20]);
        let inner = Address::from([0x44u8; 20]);
        let vault = Address::from([0x55u8; 20]);
        let two_eth = U256::from(2_000_000_000_000_000_000u128);

        let ctx = build_local_ctx(vec![
            Deployment {
                address: outer,
                runtime: build_callback_payout_contract(
                    Some([0xaa, 0xaa, 0xaa, 0xaa]),
                    500_000_000_000_000_000,
                ),
                balance: two_eth,
            },
            Deployment {
                address: inner,
                runtime: build_callback_payout_contract(
                    Some([0xbb, 0xbb, 0xbb, 0xbb]),
                    250_000_000_000_000_000,
                ),
                balance: two_eth,
            },
            Deployment {
                address: vault,
                runtime: build_callback_payout_contract(None, 250_000_000_000_000_000),
                balance: two_eth,
            },
        ]);

        let req: ConcreteCheckInputLine = serde_json::from_value(serde_json::json!({
            "id": "nested_splice_recursive",
            "min_profit_wei": "900000000000000000",
            "steps": [
                {
                    "kind": "splice",
                    "target": "0x2222222222222222222222222222222222222222",
                    "calldata_hex": "0x12345678",
                    "value_wei": "0",
                    "body": [
                        {
                            "kind": "splice",
                            "target": "0x4444444444444444444444444444444444444444",
                            "calldata_hex": "0x87654321",
                            "value_wei": "0",
                            "body": [
                                {
                                    "kind": "call",
                                    "target": "0x5555555555555555555555555555555555555555",
                                    "calldata_hex": "0xabcdef01",
                                    "value_wei": "0"
                                }
                            ]
                        }
                    ]
                }
            ]
        }))
        .expect("parse nested splice");

        let out = eval_concrete_check_line(&ctx, &req);
        assert!(out.profitable, "expected nested splice profitable: {out:?}");
        assert!(!out.reverted);
        assert!(out.error.is_none());
        let delta: i128 = out.econ_delta_wei.parse().expect("signed delta");
        assert!(delta > 950_000_000_000_000_000, "delta={delta}");
    }

    #[test]
    fn concrete_check_parse_u256_str_variants() {
        assert_eq!(parse_u256_str("").unwrap(), U256::ZERO);
        assert_eq!(parse_u256_str("0").unwrap(), U256::ZERO);
        assert_eq!(parse_u256_str("0x").unwrap(), U256::ZERO);
        assert_eq!(
            parse_u256_str("1000000000000000").unwrap(),
            U256::from(1_000_000_000_000_000u64)
        );
        assert_eq!(parse_u256_str("0x10").unwrap(), U256::from(16u64));
        assert!(parse_u256_str("not_a_number").is_err());
    }
}
