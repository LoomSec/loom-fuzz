//! `loom-fuzz` v0.3 — GPU-native Neural CEGIS CLI over zero-memory `.lep`.
//!
//! Subcommands (strictly aligned with `docs/neural-cegis.md` §7):
//! - `run`          — GPU Neural CEGIS loop (`--model-url` required; zero CPU fallback).
//! - `export-graph` — Exports canonical `loom-graph@1` heterogeneous `.lep` graph JSON.
//! - `eval-cegis`     — Batch JSONL exact `Unroll + SMT + revm` Verifier (for GRPO RLVR).
//! - `concrete-check` — Zero-`.lep`, zero-Z3 concrete `revm 42` profitability pre-screen (JSONL).
//! - `replay`         — Deterministic `loom-fuzz-poc@3` independent `revm 42` replay.
//! - `exploit`        — Synthesizes Foundry PoC (`test/PoC.t.sol` / `Profit.t.sol`) & runs `forge test`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use alloy_primitives::{Address, Bytes, I256, U256};
use clap::{Args, Parser, Subcommand, ValueEnum};
use loom_fuzz_bridge::graph_export::{export_bundle_graph, GraphExportOptions};
use loom_fuzz_bridge::operator::{extract_contract_operators, EntryOperators};
use loom_fuzz_bridge::topology::{discover_topology, TopologyConfig};
use loom_fuzz_bridge::{
    detect_bundle_filtered, recover_contract_abis, AnalysisBundle, ContractInput, DetectOptions,
    FunctionAbi, Hit, HitFilter, VulnFamily,
};
use loom_fuzz_cegis::vm::econ::{CANONICAL_BLUECHIP_TOKENS, MAINNET_WETH};
use loom_fuzz_cegis::vm::materialize_callback_contract_staged;
use loom_fuzz_cegis::{
    eval_skeleton, eval_terminal_econ_delta, exec_concrete_sequence, parse_lambda_evm,
    parse_selector_hex, render_lambda_evm, run_cegis, seed_icfg_cache, snapshot_initial_equity,
    BaseState, BytecodeCache, CegisConfig, CegisDb, ContractUnrollView, Deployment, EvalVerdict,
    ForkConfig, ForkDb, GoalSpec, MaterializedInnerCall, SkeletonProgram, SmtSolver, TxSequence,
    TxStep as CegisTxStep, DEFAULT_ATTACKER_ADDR, DEFAULT_CALLBACK_ADDR, FALLBACK_SELECTOR,
};
use loom_fuzz_cli::convert::{
    from_poc_deployments, to_econ_valuation, to_poc_deployments, to_witness_trace,
};
use loom_fuzz_oracle::{
    build_econ_poc, build_poc, bytes_hex, hex_addr, hex_bytes, hex_word, judge_econ, judge_with,
    JudgeContext, Poc, PocBuildOptions, PocFork, GOAL_KIND_ECON, GOAL_KIND_LOOM_HIT, POC_FORMAT,
};
use loom_fuzz_pocgen::{generate_exploit_with, ExploitParams};
use serde::{Deserialize, Serialize};

const DEFAULT_VICTIM_ADDR: [u8; 20] = [0x22u8; 20];

#[derive(Parser, Debug)]
#[command(
    name = "loom-fuzz",
    version,
    about = "GPU-native Neural CEGIS over zero-memory .lep (v0.3)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run the GPU-native Neural CEGIS loop (requires --model-url; zero CPU fallback).
    Run(RunArgs),
    /// Export canonical `loom-graph@1` heterogeneous .lep graph JSON.
    ExportGraph(ExportGraphArgs),
    /// Exact batch JSONL Verifier (`Unroll + QF_AUFBV SMT + revm`) for GRPO RLVR training.
    EvalCegis(EvalCegisArgs),
    /// Fast concrete `revm 42` profitability pre-screen (JSONL; zero `.lep` compilation, zero Z3).
    ConcreteCheck(ConcreteCheckArgs),
    /// Deterministically replay a `loom-fuzz-poc@3` JSON artifact on `revm 42`.
    Replay(ReplayArgs),
    /// Synthesize a Foundry PoC project from `loom-fuzz-poc@3` and run `forge test`.
    Exploit(ExploitArgs),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum GoalArg {
    Econ,
    LoomHit,
}

/// Shared bundle & fork loading arguments across `run`, `export-graph`, and `eval-cegis`.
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
    /// Enable live Ethereum fork state via RPC.
    #[arg(long)]
    fork: bool,
    /// Fork RPC URL (falls back to `BLOCKMACHINE_RPC_URL` env var).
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
struct RunArgs {
    /// Required GPU `loom-synth` inference server URL (e.g. `http://127.0.0.1:8765`).
    #[arg(long, required = true)]
    model_url: String,
    #[command(flatten)]
    bundle: BundleArgs,
    /// Verification goal kind (`econ` or `loom-hit`).
    #[arg(long, value_enum, default_value_t = GoalArg::Econ)]
    goal: GoalArg,
    /// Minimum strictly positive net profit threshold in wei (for `--goal econ`).
    #[arg(long, default_value = "10000000000000000")]
    min_profit_wei: String,
    /// Vulnerability family name (required when `--goal loom-hit`, e.g. `access_control`, `reentrancy`).
    #[arg(long)]
    family: Option<String>,
    /// Optional 4-byte selector filter (`0x...`) for `--goal loom-hit`.
    #[arg(long)]
    selector: Option<String>,
    /// Optional explicit target bytecode PC for `--goal loom-hit` (bypasses LoomQL pack query).
    #[arg(long)]
    target_pc: Option<u32>,
    /// Maximum CEGIS refinement rounds.
    #[arg(long, default_value_t = 6)]
    max_rounds: usize,
    /// Number of candidate skeletons requested from GPU per round ($G$).
    #[arg(long, default_value_t = 8)]
    batch_g: usize,
    /// GPU decoding sampling temperature.
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    /// Per-skeleton `QF_AUFBV` SMT timeout in milliseconds.
    #[arg(long, default_value_t = 5000)]
    smt_timeout_ms: u64,
    /// Output directory for `poc.json`, `summary.json`, and optional Foundry PoC.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Also synthesize a Foundry PoC project (and run `forge test` unless `--no-forge`).
    #[arg(long)]
    emit_poc: bool,
    /// Skip `forge test` execution when `--emit-poc` is set.
    #[arg(long)]
    no_forge: bool,
}

#[derive(Args, Debug)]
struct ExportGraphArgs {
    #[command(flatten)]
    bundle: BundleArgs,
    /// Optional output path for `loom-graph@1` JSON (prints to stdout when omitted).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct EvalCegisArgs {
    #[command(flatten)]
    bundle: BundleArgs,
    /// Optional JSONL input file (reads from stdin when omitted).
    #[arg(long)]
    input: Option<PathBuf>,
    /// Per-skeleton `QF_AUFBV` SMT timeout in milliseconds.
    #[arg(long, default_value_t = 5000)]
    smt_timeout_ms: u64,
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
    /// Concrete `revm` per-tx opcode step cap.
    #[arg(long, default_value_t = 1_000_000)]
    step_cap: u64,
}

#[derive(Args, Debug)]
struct ReplayArgs {
    /// Path to `loom-fuzz-poc@3` JSON file.
    poc: PathBuf,
    #[command(flatten)]
    bundle: BundleArgs,
}

#[derive(Args, Debug)]
struct ExploitArgs {
    /// Path to `loom-fuzz-poc@3` JSON file.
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
    /// Persistent `.lep` codehash disk cache directory (falls back to `LOOM_LEP_CACHE_DIR` env var).
    #[arg(long)]
    lep_cache_dir: Option<PathBuf>,
    /// Run Foundry verification in fork mode (`Profit.t.sol`). Auto-enabled if `poc.fork` is set and no local code/shard is provided.
    #[arg(long)]
    fork: bool,
    /// Optional fork RPC URL override (defaults to `poc.fork.rpc_url` or `BLOCKMACHINE_RPC_URL`).
    #[arg(long)]
    fork_url: Option<String>,
    /// Optional fork block number override (defaults to `poc.fork.block_number`).
    #[arg(long)]
    fork_block: Option<u64>,
    /// Output directory for generated Foundry project.
    #[arg(long)]
    out: PathBuf,
    /// Synthesize Foundry project without running `forge test`.
    #[arg(long)]
    no_forge: bool,
}

struct LoadedEnv {
    bundle: AnalysisBundle,
    fork: Option<Arc<ForkDb>>,
    fork_meta: Option<PocFork>,
    prestate: BTreeMap<[u8; 32], [u8; 32]>,
    block_number: u64,
    block_timestamp: u64,
    bytecodes: Arc<BytecodeCache>,
}

impl LoadedEnv {
    /// Effective gas price in wei: uses the pinned fork block's `base_fee_per_gas` when
    /// available (post-London), falling back to `CegisConfig::default().gas_price_wei` (20 gwei).
    fn gas_price_wei(&self) -> u128 {
        self.fork
            .as_ref()
            .and_then(|f| f.pinned().base_fee_per_gas)
            .filter(|&bf| bf > 0)
            .unwrap_or_else(|| CegisConfig::default().gas_price_wei)
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Run(args) => cmd_run(args),
        Commands::ExportGraph(args) => cmd_export_graph(args),
        Commands::EvalCegis(args) => cmd_eval_cegis(args),
        Commands::ConcreteCheck(args) => cmd_concrete_check(args),
        Commands::Replay(args) => cmd_replay(args),
        Commands::Exploit(args) => cmd_exploit(args),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------
// Bundle & Fork Loader
// ---------------------------------------------------------------------------

fn load_env(args: &BundleArgs) -> Result<LoadedEnv, String> {
    let bytecodes = Arc::new(BytecodeCache::new());

    let prestate = match &args.prestate {
        Some(path) => parse_prestate_file(path)?,
        None => BTreeMap::new(),
    };

    let (fork, fork_meta, block_number, block_timestamp) = if args.fork {
        let block = args
            .fork_block
            .ok_or_else(|| "--fork requires --fork-block <block_number>".to_string())?;
        let rpc_url_opt = args
            .fork_url
            .clone()
            .or_else(|| std::env::var("BLOCKMACHINE_RPC_URL").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let offline_cache_exists = args
            .fork_cache_dir
            .as_ref()
            .is_some_and(|dir| ForkDb::disk_cache_path(dir, block).is_file());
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
            api_key: args.fork_api_key.clone(),
            disk_cache_dir: args.fork_cache_dir.clone(),
        };
        let fdb = ForkDb::shared(&fcfg, bytecodes.clone())?;
        let pinned = fdb.pinned();
        let meta = PocFork {
            rpc_url,
            block_number: pinned.number,
            timestamp: pinned.timestamp,
        };
        (Some(fdb), Some(meta), pinned.number, pinned.timestamp)
    } else {
        (None, None, args.fork_block.unwrap_or(18_000_000), 1_700_000_000)
    };

    let bound_addr = match &args.contract_addr {
        Some(s) => Some(hex_addr(s).map_err(|e| format!("invalid --contract-addr: {e}"))?),
        None => None,
    };

    let lep_cache_dir = args
        .lep_cache_dir
        .clone()
        .or_else(loom_fuzz_bridge::default_lep_cache_dir);

    let mut bundle = if let Some(manifest) = &args.manifest {
        AnalysisBundle::from_manifest_file_with_lep_cache(manifest, lep_cache_dir.as_deref())
            .map_err(|e| e.to_string())?
    } else if args.auto_topology {
        let fdb = fork.as_ref().ok_or_else(|| {
            "--auto-topology requires --fork --fork-block and --contract-addr".to_string()
        })?;
        let seed_addr = bound_addr
            .ok_or_else(|| "--auto-topology requires --contract-addr <0x...>".to_string())?;
        let tcfg = TopologyConfig {
            max_depth: args.max_topology_depth,
            max_contracts: args.max_topology_contracts,
            lep_cache_dir: lep_cache_dir.clone(),
            ..TopologyConfig::default()
        };
        let closed = discover_topology(&[(seed_addr, "victim".to_string())], fdb.as_ref(), &tcfg)
            .map_err(|e| e.to_string())?;
        closed.bundle
    } else if let Some(shard) = &args.shard {
        AnalysisBundle::from_lep_file(shard).map_err(|e| e.to_string())?
    } else if let Some(code) = &args.code {
        AnalysisBundle::from_runtime_hex_file_with_lep_cache(code, lep_cache_dir.as_deref())
            .map_err(|e| e.to_string())?
    } else if let (Some(fdb), Some(seed_addr)) = (fork.as_ref(), bound_addr) {
        // Fetch live (or offline-cached) runtime bytecode directly from pinned fork block.
        use loom_fuzz_bridge::topology::StateFetcher;
        let code = fdb.code_at(seed_addr).map_err(|e| e.to_string())?;
        if code.is_empty() {
            return Err(format!(
                "no deployed runtime bytecode at {} on fork block {block_number}",
                loom_fuzz_oracle::addr_hex(seed_addr)
            ));
        }
        AnalysisBundle::load_with_lep_cache(
            vec![ContractInput::from_runtime_bytes(code)
                .with_address(seed_addr)
                .with_role("victim")],
            vec![],
            lep_cache_dir.as_deref(),
        )
        .map_err(|e| e.to_string())?
    } else {
        return Err(
            "provide one of --shard, --code, --manifest, or (--contract-addr --fork --fork-block)"
                .to_string(),
        );
    };

    // Ensure every contract has a non-zero address binding (required for revm & SMT grounding).
    for (idx, unit) in bundle.contracts.iter_mut().enumerate() {
        if idx == 0 {
            if let Some(addr) = bound_addr {
                unit.address = addr;
            }
        }
        if unit.address == [0u8; 20] {
            let mut synthetic = DEFAULT_VICTIM_ADDR;
            synthetic[19] = synthetic[19].wrapping_add(idx as u8);
            unit.address = synthetic;
        }
    }

    Ok(LoadedEnv {
        bundle,
        fork,
        fork_meta,
        prestate,
        block_number,
        block_timestamp,
        bytecodes,
    })
}

fn parse_prestate_file(path: &Path) -> Result<BTreeMap<[u8; 32], [u8; 32]>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read prestate {}: {e}", path.display()))?;
    let map: BTreeMap<String, String> = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid prestate JSON {}: {e}", path.display()))?;
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let slot = hex_word(&k).map_err(|e| format!("prestate key {k:?}: {e}"))?;
        let val = hex_word(&v).map_err(|e| format!("prestate value {v:?}: {e}"))?;
        out.insert(slot, val);
    }
    Ok(out)
}

struct PreparedBundle {
    ops: Vec<BTreeMap<Option<[u8; 4]>, EntryOperators>>,
    abis: BTreeMap<(u32, u32), FunctionAbi>,
    base: Arc<BaseState>,
    tracked_tokens: Vec<Address>,
}

fn prepare_bundle(env: &LoadedEnv, attacker: Address) -> PreparedBundle {
    let mut ops = Vec::with_capacity(env.bundle.contracts.len());
    let mut abis: BTreeMap<(u32, u32), FunctionAbi> = BTreeMap::new();
    let mut contract_codes: Vec<(Address, Vec<u8>)> = Vec::with_capacity(env.bundle.contracts.len());
    let mut tracked_tokens: Vec<Address> = Vec::new();

    for unit in &env.bundle.contracts {
        seed_icfg_cache(unit.codehash, unit.icfg.clone());
        ops.push(extract_contract_operators(unit.index, &unit.program));
        let cabis = recover_contract_abis(&unit.program);
        for (sel_opt, fabi) in cabis {
            let sel_u32 = sel_opt.map(u32::from_be_bytes).unwrap_or(FALLBACK_SELECTOR);
            abis.insert((unit.index, sel_u32), fabi);
        }
        let addr = Address::from(unit.address);
        contract_codes.push((addr, unit.runtime_code().to_vec()));
        let is_token = unit.role.to_ascii_lowercase().contains("token")
            || CANONICAL_BLUECHIP_TOKENS.contains(&addr);
        if is_token && !tracked_tokens.contains(&addr) {
            tracked_tokens.push(addr);
        }
    }

    let victim_addr = Address::from(env.bundle.contracts[0].address);
    let mut prestate_map: BTreeMap<(Address, U256), U256> = BTreeMap::new();
    for (&slot, &val) in &env.prestate {
        prestate_map.insert(
            (victim_addr, U256::from_be_bytes(slot)),
            U256::from_be_bytes(val),
        );
    }

    let funded = vec![
        (attacker, U256::from(100u64) * U256::from(10u64).pow(U256::from(18u64))),
        (
            DEFAULT_CALLBACK_ADDR,
            U256::from(10u64) * U256::from(10u64).pow(U256::from(18u64)),
        ),
    ];

    let base = BaseState::build(
        &contract_codes,
        &prestate_map,
        &[],
        &funded,
        env.bytecodes.clone(),
        env.fork.clone(),
    );

    PreparedBundle {
        ops,
        abis,
        base,
        tracked_tokens,
    }
}

fn build_unroll_views<'a>(
    bundle: &'a AnalysisBundle,
    ops: &'a [BTreeMap<Option<[u8; 4]>, EntryOperators>],
) -> Vec<ContractUnrollView<'a>> {
    bundle
        .contracts
        .iter()
        .enumerate()
        .map(|(i, unit)| ContractUnrollView {
            contract_id: unit.index,
            address: Address::from(unit.address),
            operators: &ops[i],
            terms: &unit.program.graph().terms,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Subcommand 1: `loom-fuzz export-graph`
// ---------------------------------------------------------------------------

fn cmd_export_graph(args: ExportGraphArgs) -> Result<(), String> {
    let env = load_env(&args.bundle)?;
    let graph = export_bundle_graph(
        &env.bundle,
        GraphExportOptions {
            fork_block: env.fork_meta.as_ref().map(|f| f.block_number).or(args.bundle.fork_block),
            ..Default::default()
        },
    );
    let json = serde_json::to_string_pretty(&graph).map_err(|e| e.to_string())?;
    if let Some(out) = args.out {
        if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&out, &json).map_err(|e| format!("failed to write {}: {e}", out.display()))?;
    } else {
        println!("{json}");
    }
    if let Some(ref fdb) = env.fork {
        let _ = fdb.flush_disk_cache();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 2: `loom-fuzz run` (GPU-only Neural CEGIS)
// ---------------------------------------------------------------------------

fn cmd_run(args: RunArgs) -> Result<(), String> {
    if args.model_url.trim().is_empty() {
        return Err("v0.3 Neural CEGIS requires non-empty --model-url (zero CPU fallback)".into());
    }

    let env = load_env(&args.bundle)?;
    let prep = prepare_bundle(&env, DEFAULT_ATTACKER_ADDR);
    let views = build_unroll_views(&env.bundle, &prep.ops);

    let graph = export_bundle_graph(
        &env.bundle,
        GraphExportOptions {
            fork_block: env.fork_meta.as_ref().map(|f| f.block_number).or(args.bundle.fork_block),
            ..Default::default()
        },
    );

    let (goal, matched_hit): (GoalSpec, Option<Hit>) = match args.goal {
        GoalArg::Econ => (
            GoalSpec::Econ {
                min_profit_wei: args.min_profit_wei.clone(),
            },
            None,
        ),
        GoalArg::LoomHit => {
            let fam_str = args
                .family
                .as_deref()
                .ok_or_else(|| "--goal loom-hit requires --family <family_name>".to_string())?;
            let family = parse_vuln_family(fam_str)?;
            if let Some(pc) = args.target_pc {
                let sel = args.selector.clone().unwrap_or_else(|| "fallback".into());
                (
                    GoalSpec::LoomHit {
                        contract: 0,
                        selector: sel,
                        target_pcs: vec![pc],
                        family: fam_str.to_string(),
                    },
                    None,
                )
            } else {
                let sel_filter = match &args.selector {
                    Some(s) => {
                        let parsed = parse_selector_hex(s)?;
                        if parsed == FALLBACK_SELECTOR {
                            None
                        } else {
                            Some([parsed.to_be_bytes()].into_iter().collect())
                        }
                    }
                    None => None,
                };
                let opts = DetectOptions::with_families(vec![family.clone()]);
                let filter = HitFilter {
                    selectors: sel_filter,
                    families: Some([family].into_iter().collect()),
                    deduplicate: true,
                    skip_uncallable_helpers: true,
                    call_graph_closure: true,
                };
                let det = detect_bundle_filtered(&env.bundle, &opts, &filter)
                    .map_err(|e| e.to_string())?;
                let hit = det
                    .hits
                    .into_iter()
                    .next()
                    .ok_or_else(|| format!("no LoomQL hits found for family `{fam_str}`"))?;
                let sel_str = hit
                    .selector
                    .map(|b| bytes_hex(&b))
                    .unwrap_or_else(|| "fallback".to_string());
                let g = GoalSpec::LoomHit {
                    contract: hit.contract,
                    selector: sel_str,
                    target_pcs: vec![hit.target.pc],
                    family: fam_str.to_string(),
                };
                (g, Some(hit))
            }
        }
    };

    let cegis_cfg = CegisConfig {
        model_url: args.model_url.clone(),
        batch_g: args.batch_g.max(1),
        max_rounds: args.max_rounds.max(1),
        temperature: args.temperature,
        smt_timeout: Duration::from_millis(args.smt_timeout_ms.max(100)),
        attacker: DEFAULT_ATTACKER_ADDR,
        callback_addr: DEFAULT_CALLBACK_ADDR,
        block_timestamp: env.block_timestamp,
        block_number: env.block_number,
        gas_price_wei: env.gas_price_wei(),
        ..CegisConfig::default()
    };

    let target_pcs_for_trace: Vec<u32> = match &goal {
        GoalSpec::LoomHit { target_pcs, .. } => target_pcs.clone(),
        GoalSpec::Econ { .. } => Vec::new(),
    };

    let report = run_cegis(
        &graph,
        &goal,
        &views,
        &prep.abis,
        prep.base.clone(),
        &prep.tracked_tokens,
        &cegis_cfg,
        |witness, trace, econ| {
            verify_with_oracle(
                &goal,
                matched_hit.as_ref(),
                &env,
                witness,
                trace,
                econ,
                &target_pcs_for_trace,
            )
        },
    )?;

    let mut poc_out_path: Option<PathBuf> = None;
    let mut built_poc: Option<Poc> = None;

    if report.confirmed {
        if let (Some(skel), Some(win)) = (&report.winning_skeleton, &report.winning_eval) {
            if let (Some(witness), Some(trace)) = (&win.witness, &win.trace) {
                let poc = build_verified_poc(
                    &goal,
                    matched_hit.as_ref(),
                    &env,
                    skel,
                    witness,
                    trace,
                    win.econ.as_ref(),
                    &target_pcs_for_trace,
                )?;
                if let Some(out_dir) = &args.out {
                    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
                    let p = out_dir.join("poc.json");
                    fs::write(&p, serde_json::to_string_pretty(&poc).unwrap())
                        .map_err(|e| e.to_string())?;
                    poc_out_path = Some(p);

                    if args.emit_poc {
                        let code_hex = bytes_hex(env.bundle.contracts[0].runtime_code());
                        let forge_dir = out_dir.join("foundry-poc");
                        let (_, forge_summary) = generate_exploit_with(
                            &poc,
                            &code_hex,
                            &forge_dir,
                            args.bundle.fork,
                            &ExploitParams {
                                run_forge: !args.no_forge,
                                ..ExploitParams::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
                        eprintln!("[pocgen] {forge_summary}");
                    }
                }
                built_poc = Some(poc);
            }
        }
    }

    let summary = serde_json::json!({
        "confirmed": report.confirmed,
        "rounds_executed": report.rounds_executed,
        "skeletons_evaluated": report.skeletons_evaluated,
        "elapsed_ms": report.elapsed.as_secs_f64() * 1000.0,
        "unsat_cores": report.unsat_history.len(),
        "poc_path": poc_out_path.as_ref().map(|p| p.display().to_string()),
        "poc_format": built_poc.as_ref().map(|p| p.format.clone()),
        "econ_delta_wei": built_poc.as_ref().and_then(|p| p.econ_delta_wei.clone()),
    });
    if let Some(out_dir) = &args.out {
        fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
        let _ = fs::write(
            out_dir.join("summary.json"),
            serde_json::to_string_pretty(&summary).unwrap(),
        );
    }
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    if let Some(ref fdb) = env.fork {
        let _ = fdb.flush_disk_cache();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 3: `loom-fuzz eval-cegis` (GRPO RLVR Batch JSONL Verifier)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(untagged)]
enum SkeletonInput {
    Structured(SkeletonProgram),
    Source(String),
}

#[derive(Deserialize)]
struct EvalCegisInputLine {
    id: String,
    skeleton: SkeletonInput,
    goal: GoalSpec,
}

#[derive(Serialize)]
struct EvalCegisOutputLine {
    id: String,
    verdict: EvalVerdict,
    reward: f64,
    unsat_core: Option<loom_fuzz_cegis::UnsatCore>,
    econ_delta_wei: Option<String>,
    poc: Option<Poc>,
    smt_ms: f64,
    revm_ms: f64,
}

fn cmd_eval_cegis(args: EvalCegisArgs) -> Result<(), String> {
    let env = load_env(&args.bundle)?;
    let prep = prepare_bundle(&env, DEFAULT_ATTACKER_ADDR);
    let views = build_unroll_views(&env.bundle, &prep.ops);

    let cegis_cfg = CegisConfig {
        model_url: String::new(),
        smt_timeout: Duration::from_millis(args.smt_timeout_ms.max(100)),
        attacker: DEFAULT_ATTACKER_ADDR,
        callback_addr: DEFAULT_CALLBACK_ADDR,
        block_timestamp: env.block_timestamp,
        block_number: env.block_number,
        gas_price_wei: env.gas_price_wei(),
        ..CegisConfig::default()
    };

    let mut solver = SmtSolver::new(cegis_cfg.smt_timeout)
        .ok_or_else(|| "no SMT solver binary (`z3` or `yices-smt2`) found on PATH".to_string())?;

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
        let req: EvalCegisInputLine = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_line = EvalCegisOutputLine {
                    id: format!("line_{}", line_no + 1),
                    verdict: EvalVerdict::Invalid,
                    reward: 0.0,
                    unsat_core: None,
                    econ_delta_wei: None,
                    poc: None,
                    smt_ms: 0.0,
                    revm_ms: 0.0,
                };
                eprintln!("eval-cegis line {} parse error: {e}", line_no + 1);
                writeln!(out, "{}", serde_json::to_string(&err_line).unwrap())
                    .map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                continue;
            }
        };

        let prog = match req.skeleton {
            SkeletonInput::Structured(mut p) => {
                p.goal = req.goal.clone();
                p
            }
            SkeletonInput::Source(src) => match parse_lambda_evm(&src) {
                Ok(steps) => SkeletonProgram {
                    goal: req.goal.clone(),
                    steps,
                },
                Err(_) => {
                    let out_line = EvalCegisOutputLine {
                        id: req.id,
                        verdict: EvalVerdict::Invalid,
                        reward: 0.0,
                        unsat_core: None,
                        econ_delta_wei: None,
                        poc: None,
                        smt_ms: 0.0,
                        revm_ms: 0.0,
                    };
                    writeln!(out, "{}", serde_json::to_string(&out_line).unwrap())
                        .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                }
            },
        };

        let target_pcs: Vec<u32> = match &req.goal {
            GoalSpec::LoomHit { target_pcs, .. } => target_pcs.clone(),
            GoalSpec::Econ { .. } => Vec::new(),
        };

        let eval = eval_skeleton(
            &req.id,
            &prog,
            &views,
            &prep.abis,
            prep.base.clone(),
            &prep.tracked_tokens,
            &cegis_cfg,
            &mut solver,
            &|witness, trace, econ| {
                verify_with_oracle(&req.goal, None, &env, witness, trace, econ, &target_pcs)
            },
        );

        let poc = if eval.verdict == EvalVerdict::SatConfirmed {
            match (&eval.witness, &eval.trace) {
                (Some(w), Some(t)) => build_verified_poc(
                    &req.goal,
                    None,
                    &env,
                    &prog,
                    w,
                    t,
                    eval.econ.as_ref(),
                    &target_pcs,
                )
                .ok(),
                _ => None,
            }
        } else {
            None
        };

        let out_line = EvalCegisOutputLine {
            id: eval.id,
            verdict: eval.verdict,
            reward: eval.reward,
            unsat_core: eval.unsat_core,
            econ_delta_wei: eval.econ.as_ref().map(|e| e.net_delta_wei.to_string()),
            poc,
            smt_ms: eval.smt_ms,
            revm_ms: eval.revm_ms,
        };
        writeln!(out, "{}", serde_json::to_string(&out_line).unwrap())
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }

    if let Some(ref fdb) = env.fork {
        let _ = fdb.flush_disk_cache();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 3b: `loom-fuzz concrete-check` (Zero-.lep, Zero-Z3 Fast Pre-Screen)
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

/// Reads contract addresses, roles, and raw `.hex`/`code_hex` bytecodes from a deployment manifest
/// WITHOUT touching `.lep` shards or building `AnalysisBundle`.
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
            // Strictly skip `.lep` shards (never open/compile `.lep` in `concrete-check`).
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
    seq: TxSequence,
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
    // Single-principal rule matching `compile_skeleton_plan`: when any `splice` is present,
    // top-level setup calls and splice entries execute from `callback_addr` so setup calls and
    // callback body calls share one principal.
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

        tx_steps.push(CegisTxStep {
            target,
            caller: eff_caller,
            value,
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
            let sel = parse_selector_hex(sel_s)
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
            runtime: Bytes::from(runtime),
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
        seq: TxSequence { steps: tx_steps },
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
    step_cap: u64,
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

    let mut init_db = CegisDb::new(req_base.clone());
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
        .seq
        .steps
        .first()
        .map(|s| s.target)
        .unwrap_or(Address::ZERO);

    let (trace, mut term_db) = exec_concrete_sequence(
        req_base,
        &compiled.deployments,
        &compiled.seq,
        victim_addr,
        victim_addr,
        FALLBACK_SELECTOR,
        &[],
        ctx.gas_per_tx,
        ctx.step_cap,
        ctx.block_timestamp,
        ctx.block_number,
    );

    let reverted = trace.step_outcomes.is_empty()
        || !trace.step_outcomes.iter().all(|o| o.is_success())
        || trace.truncated;

    let econ_rep = eval_terminal_econ_delta(
        &mut term_db,
        &compiled.coalition,
        &init_eq,
        &tokens,
        trace.gas_used,
        ctx.gas_price_wei,
        ctx.block_timestamp,
        ctx.block_number,
    );

    let wtrace = to_witness_trace(
        &compiled.seq,
        &trace,
        &ctx.prestate_raw,
        &[],
        ctx.block_number,
        ctx.block_timestamp,
    );
    let min_profit_dec = min_profit_u256.to_string();
    let val = to_econ_valuation(&econ_rep, &min_profit_dec);
    let min_profit_i256 = I256::try_from(min_profit_u256).unwrap_or(I256::MAX);
    let profitable = !reverted
        && econ_rep.net_delta_wei > I256::ZERO
        && econ_rep.net_delta_wei > min_profit_i256
        && judge_econ(&val, &wtrace).is_confirmed();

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

    let (fork, block_number, block_timestamp) = if args.fork {
        let block = args
            .fork_block
            .ok_or_else(|| "--fork requires --fork-block <block_number>".to_string())?;
        let rpc_url_opt = args
            .fork_url
            .clone()
            .or_else(|| std::env::var("BLOCKMACHINE_RPC_URL").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let offline_cache_exists = args
            .fork_cache_dir
            .as_ref()
            .is_some_and(|dir| ForkDb::disk_cache_path(dir, block).is_file());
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
            rpc_url,
            block_number: block,
            api_key: args.fork_api_key.clone(),
            disk_cache_dir: args.fork_cache_dir.clone(),
        };
        let fdb = ForkDb::shared(&fcfg, bytecodes.clone())?;
        let pinned = fdb.pinned();
        (Some(fdb), pinned.number, pinned.timestamp)
    } else {
        (None, args.fork_block.unwrap_or(18_000_000), 1_700_000_000)
    };

    let gas_price_wei = fork
        .as_ref()
        .and_then(|f| f.pinned().base_fee_per_gas)
        .filter(|&bf| bf > 0)
        .unwrap_or_else(|| CegisConfig::default().gas_price_wei);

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
                // In local mode, always install manifest bytecode.
                // In offline fork mode, install manifest bytecode only when absent from `block_<N>.json`
                // so cached on-chain ETH balances (e.g. WETH reserves) are preserved while legacy
                // disk caches that omitted manifest accounts still replay offline.
                // In online fork mode, let `ForkDb` lazily supply exact on-chain `(balance, nonce, code)`.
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
        step_cap: args.step_cap,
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
    // Always inherit `poc.fork` (`rpc_url`, `block_number`, and env `BLOCKMACHINE_API_KEY`) when
    // present in `poc.json` — even when `--shard`/`--code`/`--manifest` is also supplied — so
    // `loom-fuzz replay <poc.json> --shard <lep>` works with one command.
    if let Some(f) = &poc.fork {
        if f.block_number > 0 {
            args.bundle.fork = true;
            if args.bundle.fork_url.is_none() && !f.rpc_url.trim().is_empty() {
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

    let mut contract_codes: Vec<(Address, Vec<u8>)> = env
        .bundle
        .contracts
        .iter()
        .map(|u| (Address::from(u.address), u.runtime_code().to_vec()))
        .collect();
    if !contract_codes.iter().any(|(a, _)| a.0 .0 == contract_addr) {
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

    let mut funded: Vec<(Address, U256)> = Vec::new();
    for s in &oracle_steps {
        let caller = Address::from(s.caller);
        let need = U256::from_be_bytes(s.value)
            .saturating_add(U256::from(100u64) * U256::from(10u64).pow(U256::from(18u64)));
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

    let seq = TxSequence {
        steps: oracle_steps
            .iter()
            .map(|s| CegisTxStep {
                target: Address::from(s.target),
                caller: Address::from(s.caller),
                value: U256::from_be_bytes(s.value),
                calldata: s.calldata.clone(),
                timestamp_delta: s.timestamp_delta,
                block_delta: s.block_delta,
            })
            .collect(),
    };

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

    let coalition: Vec<Address> = poc
        .econ_valuation
        .as_ref()
        .filter(|v| !v.coalition.is_empty())
        .map(|v| v.coalition.iter().copied().map(Address::from).collect())
        .unwrap_or_else(|| vec![seq.steps[0].caller]);
    let tracked_tokens: Vec<Address> = poc
        .econ_valuation
        .as_ref()
        .map(|v| v.token_liquidations.iter().map(|q| Address::from(q.token)).collect())
        .unwrap_or_default();

    let mut init_db = CegisDb::new(base.clone());
    for d in &deployments {
        init_db.install_deployment(d);
    }
    let init_eq = snapshot_initial_equity(&mut init_db, &coalition, &tracked_tokens, init_ts, init_blk);

    let hit_sel = poc
        .hit_meta
        .selector
        .as_deref()
        .and_then(|s| parse_selector_hex(s).ok())
        .unwrap_or(FALLBACK_SELECTOR);
    let target_pcs = if poc.hit_meta.target_pc > 0 {
        vec![poc.hit_meta.target_pc]
    } else {
        Vec::new()
    };

    let (trace, mut term_db) = exec_concrete_sequence(
        base,
        &deployments,
        &seq,
        Address::from(victim_code_addr),
        Address::from(contract_addr),
        hit_sel,
        &target_pcs,
        10_000_000,
        1_000_000,
        init_ts,
        init_blk,
    );

    let wtrace = to_witness_trace(&seq, &trace, &poc_prestate, &target_pcs, init_blk, init_ts);

    let ok = if poc.goal_kind == GOAL_KIND_ECON {
        let min_profit = poc
            .econ_valuation
            .as_ref()
            .map(|v| v.min_profit_wei.as_str())
            .unwrap_or("0");
        let econ_rep = eval_terminal_econ_delta(
            &mut term_db,
            &coalition,
            &init_eq,
            &tracked_tokens,
            trace.gas_used,
            env.gas_price_wei(),
            init_ts,
            init_blk,
        );
        let val = to_econ_valuation(&econ_rep, min_profit);
        let verdict = judge_econ(&val, &wtrace);
        if !verdict.is_confirmed() {
            return Err(format!("replay econ verdict failed: {}", verdict.reason()));
        }
        true
    } else {
        // Non-reverting execution + target PC reached (when target_pc > 0).
        let all_ok = !trace.step_outcomes.is_empty()
            && trace.step_outcomes.iter().all(|o| o.is_success());
        let reached = target_pcs.is_empty() || trace.arrival_pc.is_some();
        if !all_ok || !reached {
            return Err(format!(
                "replay failed: outcomes={:?}, arrival_pc={:?}",
                trace.step_outcomes, trace.arrival_pc
            ));
        }
        true
    };

    if ok {
        println!(
            "{}",
            serde_json::json!({
                "status": "replay_ok",
                "format": poc.format,
                "goal_kind": poc.goal_kind,
                "steps": seq.steps.len(),
                "gas_used": trace.gas_used,
            })
        );
    }
    if let Some(ref fdb) = env.fork {
        let _ = fdb.flush_disk_cache();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 5: `loom-fuzz exploit <poc.json>`
// ---------------------------------------------------------------------------

fn cmd_exploit(args: ExploitArgs) -> Result<(), String> {
    let raw = fs::read_to_string(&args.poc)
        .map_err(|e| format!("failed to read {}: {e}", args.poc.display()))?;
    let mut poc: Poc = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid PoC JSON {}: {e}", args.poc.display()))?;

    let use_fork = args.fork
        || (poc.fork.is_some()
            && args.code.is_none()
            && args.shard.is_none()
            && args.manifest.is_none());

    // Inherit `poc.fork` cleanly and apply any explicit CLI `--fork-url` / `--fork-block` overrides.
    if use_fork {
        let existing = poc.fork.take();
        let rpc_url = args
            .fork_url
            .clone()
            .or_else(|| existing.as_ref().map(|f| f.rpc_url.clone()).filter(|s| !s.is_empty()))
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
        let bundle =
            AnalysisBundle::from_manifest_file_with_lep_cache(manifest_path, lep_cache_dir.as_deref())
                .map_err(|e| e.to_string())?;
        let unit = bundle
            .contract(poc.hit_meta.contract)
            .unwrap_or(&bundle.contracts[0]);
        bytes_hex(unit.runtime_code())
    } else if use_fork {
        String::new()
    } else {
        return Err("provide --code, --shard, --manifest, or --fork".to_string());
    };

    let (dir, summary) = generate_exploit_with(
        &poc,
        &code_hex,
        &args.out,
        use_fork,
        &ExploitParams {
            run_forge: !args.no_forge,
            ..ExploitParams::default()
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
// Shared Oracle Verification & PoC@3 Construction
// ---------------------------------------------------------------------------

fn verify_with_oracle(
    goal: &GoalSpec,
    matched_hit: Option<&Hit>,
    env: &LoadedEnv,
    witness: &loom_fuzz_cegis::MaterializedWitness,
    trace: &loom_fuzz_cegis::DiagnosticTrace,
    econ: Option<&loom_fuzz_cegis::TerminalEconReport>,
    target_pcs: &[u32],
) -> bool {
    let wtrace = to_witness_trace(
        &witness.sequence,
        trace,
        &env.prestate,
        target_pcs,
        env.block_number,
        env.block_timestamp,
    );

    match goal {
        GoalSpec::Econ { min_profit_wei } => {
            let Some(rep) = econ else {
                return false;
            };
            let val = to_econ_valuation(rep, min_profit_wei);
            judge_econ(&val, &wtrace).is_confirmed()
        }
        GoalSpec::LoomHit { target_pcs, .. } => {
            if let Some(hit) = matched_hit {
                let graph = env.bundle.contracts[hit.contract as usize].program.graph();
                let ctx = JudgeContext {
                    graph: Some(graph),
                    truncated: trace.truncated,
                    unknown_reads_missing: env.fork.is_some(),
                    ..JudgeContext::default()
                };
                judge_with(hit, &wtrace, &ctx).verdict.is_confirmed()
            } else {
                // Direct PC goal (e.g. from eval-cegis or explicit --target-pc):
                // require all steps non-reverting and target_pc reached (or non-empty success if target_pcs empty).
                let all_ok = !trace.step_outcomes.is_empty()
                    && trace.step_outcomes.iter().all(|o| o.is_success());
                let reached = target_pcs.is_empty() || trace.arrival_pc.is_some();
                all_ok && reached && !trace.truncated
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_verified_poc(
    goal: &GoalSpec,
    matched_hit: Option<&Hit>,
    env: &LoadedEnv,
    skel: &SkeletonProgram,
    witness: &loom_fuzz_cegis::MaterializedWitness,
    trace: &loom_fuzz_cegis::DiagnosticTrace,
    econ: Option<&loom_fuzz_cegis::TerminalEconReport>,
    target_pcs: &[u32],
) -> Result<Poc, String> {
    let wtrace = to_witness_trace(
        &witness.sequence,
        trace,
        &env.prestate,
        target_pcs,
        env.block_number,
        env.block_timestamp,
    );
    let deployments = to_poc_deployments(&witness.deployments);
    let skel_text = render_lambda_evm(&skel.steps);

    match goal {
        GoalSpec::Econ { min_profit_wei } => {
            let rep = econ.ok_or_else(|| "missing TerminalEconReport for econ goal".to_string())?;
            let val = to_econ_valuation(rep, min_profit_wei);
            build_econ_poc(
                &val,
                &wtrace,
                &PocBuildOptions {
                    fork: env.fork_meta.clone(),
                    deployments,
                    skeleton_lambda_evm: Some(skel_text),
                    ..PocBuildOptions::default()
                },
            )
            .map_err(|e| e.to_string())
        }
        GoalSpec::LoomHit {
            contract,
            selector,
            target_pcs,
            family,
        } => {
            if let Some(hit) = matched_hit {
                let graph = env.bundle.contracts[hit.contract as usize].program.graph();
                let ctx = JudgeContext {
                    graph: Some(graph),
                    truncated: trace.truncated,
                    unknown_reads_missing: env.fork.is_some(),
                    ..JudgeContext::default()
                };
                let hr = judge_with(hit, &wtrace, &ctx);
                build_poc(
                    &hr,
                    &PocBuildOptions {
                        fork: env.fork_meta.clone(),
                        deployments,
                        goal_kind: GOAL_KIND_LOOM_HIT.to_string(),
                        skeleton_lambda_evm: Some(skel_text),
                        econ_delta_wei: econ.map(|e| e.net_delta_wei.to_string()),
                        ..PocBuildOptions::default()
                    },
                )
                .map_err(|e| e.to_string())
            } else {
                // Direct LoomHit without LoomQL Hit record -> construct clean loom-fuzz-poc@3.
                let fam = parse_vuln_family(family).unwrap_or_else(|_| VulnFamily::Custom(family.clone()));
                let tpc = target_pcs.first().copied().unwrap_or(0);
                let sel_bytes = parse_selector_hex(selector)
                    .ok()
                    .filter(|&s| s != FALLBACK_SELECTOR)
                    .map(|s| s.to_be_bytes());
                let synthetic_hit = Hit {
                    contract: *contract,
                    address: env.bundle.contracts[*contract as usize].address,
                    selector: sel_bytes,
                    func_display: selector.clone(),
                    family: fam,
                    predicate: format!("cegis_{family}"),
                    target: loom_fuzz_bridge::TargetSite {
                        node_id: None,
                        raw_node: format!("n0@{tpc:#x}"),
                        pc: tpc,
                        op: None,
                        effect_kind: None,
                        effect_args: BTreeMap::new(),
                    },
                    secondary_sites: Vec::new(),
                    dominating_guards: Vec::new(),
                    explain_guards: Vec::new(),
                    raw_row: Vec::new(),
                };
                let hr = loom_fuzz_oracle::HitReport {
                    verdict: loom_fuzz_oracle::Verdict::Confirmed {
                        evidence: Box::new(loom_fuzz_oracle::Evidence {
                            trigger_step: wtrace.steps.len().saturating_sub(1),
                            target_pc: tpc,
                            summary: format!("CEGIS SMT + revm confirmed at pc={tpc:#x}"),
                            convicting_call: None,
                            convicting_write: None,
                            evaluated_target: None,
                            guards_verified: wtrace.steps.len(),
                            guards_skipped: 0,
                        }),
                    },
                    hit: synthetic_hit,
                    trace: Some(wtrace),
                };
                build_poc(
                    &hr,
                    &PocBuildOptions {
                        fork: env.fork_meta.clone(),
                        deployments,
                        goal_kind: GOAL_KIND_LOOM_HIT.to_string(),
                        skeleton_lambda_evm: Some(skel_text),
                        econ_delta_wei: econ.map(|e| e.net_delta_wei.to_string()),
                        ..PocBuildOptions::default()
                    },
                )
                .map_err(|e| e.to_string())
            }
        }
    }
}

fn parse_vuln_family(name: &str) -> Result<VulnFamily, String> {
    let key = name.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "access_control" => Ok(VulnFamily::AccessControl),
        "arbitrary_call" => Ok(VulnFamily::ArbitraryCall),
        "arbitrary_delegatecall" => Ok(VulnFamily::ArbitraryDelegatecall),
        "calldata_tail_sender" => Ok(VulnFamily::CalldataTailSender),
        "credential_not_bound" => Ok(VulnFamily::CredentialNotBound),
        "cross_contract_auth" => Ok(VulnFamily::CrossContractAuth),
        "division_safety" => Ok(VulnFamily::DivisionSafety),
        "double_state_update" => Ok(VulnFamily::DoubleStateUpdate),
        "fixed_config_price" => Ok(VulnFamily::FixedConfigPrice),
        "lock_expiry" => Ok(VulnFamily::LockExpiry),
        "nominal_accounting" => Ok(VulnFamily::NominalAccounting),
        "own_funds_payment" => Ok(VulnFamily::OwnFundsPayment),
        "precision_loss" => Ok(VulnFamily::PrecisionLoss),
        "predictable_randomness" => Ok(VulnFamily::PredictableRandomness),
        "read_only_reentrancy" => Ok(VulnFamily::ReadOnlyReentrancy),
        "reentrancy" => Ok(VulnFamily::Reentrancy),
        "reward_checkpoint_transfer" => Ok(VulnFamily::RewardCheckpointTransfer),
        "signature_validation" => Ok(VulnFamily::SignatureValidation),
        "slippage" => Ok(VulnFamily::Slippage),
        "spot_price" => Ok(VulnFamily::SpotPrice),
        "stale_oracle" => Ok(VulnFamily::StaleOracle),
        "token_hook_pair_sync" => Ok(VulnFamily::TokenHookPairSync),
        "unchecked_call" => Ok(VulnFamily::UncheckedCall),
        other => Err(format!("unknown vulnerability family: {other:?}")),
    }
}

#[cfg(test)]
mod concrete_check_tests {
    use super::*;

    /// Builds a minimal EVM contract that:
    /// - optionally calls back `CALLER` (with 4-byte `cb_sel`) and reverts if the callback fails,
    /// - then sends `payout_wei` ETH to `CALLER` (using 0 gas = 2300 stipend) and stops.
    fn build_callback_payout_contract(cb_sel: Option<[u8; 4]>, payout_wei: u64) -> Vec<u8> {
        let mut code = Vec::new();
        let mut revert_patches = Vec::new();
        if let Some(sel) = cb_sel {
            // MSTORE(0, sel << 224)
            code.push(0x7f); // PUSH32
            let mut word = [0u8; 32];
            word[0..4].copy_from_slice(&sel);
            code.extend_from_slice(&word);
            code.extend_from_slice(&[0x60, 0x00, 0x52]); // PUSH1 0; MSTORE
            // CALL(GAS, CALLER, 0, 0, 4, 0, 0)
            code.extend_from_slice(&[
                0x60, 0x00, // retSize
                0x60, 0x00, // retOff
                0x60, 0x04, // argSize
                0x60, 0x00, // argOff
                0x60, 0x00, // value
                0x33, // CALLER
                0x5a, // GAS
                0xf1, // CALL
                0x15, // ISZERO
                0x61, // PUSH2 <revert_pc>
            ]);
            revert_patches.push(code.len());
            code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
        }
        // Send `payout_wei` to CALLER via stipend CALL(0, CALLER, payout_wei, 0, 0, 0, 0)
        code.extend_from_slice(&[
            0x60, 0x00, // retSize
            0x60, 0x00, // retOff
            0x60, 0x00, // argSize
            0x60, 0x00, // argOff
            0x67, // PUSH8 payout_wei
        ]);
        code.extend_from_slice(&payout_wei.to_be_bytes());
        code.extend_from_slice(&[
            0x33, // CALLER
            0x60, 0x00, // gas=0 (2300 stipend)
            0xf1, // CALL
            0x15, // ISZERO
            0x61, // PUSH2 <revert_pc>
        ]);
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

    /// Builds a dispatcher contract:
    /// - `0x11111111` -> sends `0.5 ETH` to CALLER and stops
    /// - `0xdeadbeef` -> reverts
    /// - anything else -> stops (no-op)
    fn build_selector_payout_contract() -> Vec<u8> {
        let mut code = vec![
            0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c, // selector = CALLDATALOAD(0) >> 224
            0x80, 0x63, 0x11, 0x11, 0x11, 0x11, 0x14, 0x61, // DUP1; PUSH4 0x11111111; EQ; PUSH2
        ];
        let p_pay = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
        code.extend_from_slice(&[0x63, 0xde, 0xad, 0xbe, 0xef, 0x14, 0x61]); // PUSH4 0xdeadbeef; EQ; PUSH2
        let p_rev = code.len();
        code.extend_from_slice(&[0x00, 0x00, 0x57, 0x00]); // JUMPI; STOP

        let pay_pc = code.len() as u16;
        code[p_pay..p_pay + 2].copy_from_slice(&pay_pc.to_be_bytes());
        code.push(0x5b); // JUMPDEST
        let payout: u64 = 500_000_000_000_000_000; // 0.5 ETH
        code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x67]);
        code.extend_from_slice(&payout.to_be_bytes());
        code.extend_from_slice(&[0x33, 0x60, 0x00, 0xf1, 0x50, 0x00]); // CALLER; 0; CALL; POP; STOP

        let rev_pc = code.len() as u16;
        code[p_rev..p_rev + 2].copy_from_slice(&rev_pc.to_be_bytes());
        code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]); // JUMPDEST; REVERT(0,0)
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
            step_cap: 1_000_000,
        }
    }

    #[test]
    fn concrete_check_call_profitable_noop_and_revert() {
        let target = Address::from([0x11u8; 20]);
        let two_eth = U256::from(2_000_000_000_000_000_000u128);
        let ctx = build_local_ctx(vec![Deployment {
            address: target,
            runtime: Bytes::from(build_selector_payout_contract()),
            balance: two_eth,
        }]);

        // 1. Profitable call (`0x11111111` pays 0.5 ETH > 0.1 ETH min_profit_wei).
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

        // 2. Non-profitable no-op call (`0x22222222` loses gas).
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

        // 3. Reverting call (`0xdeadbeef`).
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
                runtime: Bytes::from(build_callback_payout_contract(
                    Some([0xaa, 0xaa, 0xaa, 0xaa]),
                    500_000_000_000_000_000, // 0.5 ETH
                )),
                balance: two_eth,
            },
            Deployment {
                address: inner,
                runtime: Bytes::from(build_callback_payout_contract(
                    Some([0xbb, 0xbb, 0xbb, 0xbb]),
                    250_000_000_000_000_000, // 0.25 ETH
                )),
                balance: two_eth,
            },
            Deployment {
                address: vault,
                runtime: Bytes::from(build_callback_payout_contract(
                    None,
                    250_000_000_000_000_000, // 0.25 ETH
                )),
                balance: two_eth,
            },
        ]);

        // Nested recursive splice: Outer -> stage 0 calls Inner -> stage 1 calls Vault.
        // Total payout = 0.5 + 0.25 + 0.25 = 1.0 ETH; min_profit_wei = 0.9 ETH requires ALL 3 stages.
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
        assert!(
            delta > 950_000_000_000_000_000,
            "expected ~1.0 ETH minus gas, got {delta}"
        );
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
