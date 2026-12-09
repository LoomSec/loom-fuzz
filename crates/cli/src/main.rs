//! `loom-fuzz` v0.3 — GPU-native Neural CEGIS CLI over zero-memory `.lep`.
//!
//! Subcommands (strictly aligned with `docs/neural-cegis.md` §7):
//! - `run`          — GPU Neural CEGIS loop (`--model-url` required; zero CPU fallback).
//! - `export-graph` — Exports canonical `loom-graph@1` heterogeneous `.lep` graph JSON.
//! - `eval-cegis`   — Batch JSONL exact `Unroll + SMT + revm` Verifier (for GRPO RLVR).
//! - `replay`       — Deterministic `loom-fuzz-poc@3` independent `revm 42` replay.
//! - `exploit`      — Synthesizes Foundry PoC (`test/PoC.t.sol` / `Profit.t.sol`) & runs `forge test`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use alloy_primitives::{Address, U256};
use clap::{Args, Parser, Subcommand, ValueEnum};
use loom_fuzz_bridge::graph_export::{export_bundle_graph, GraphExportOptions};
use loom_fuzz_bridge::operator::{extract_contract_operators, EntryOperators};
use loom_fuzz_bridge::topology::{discover_topology, TopologyConfig};
use loom_fuzz_bridge::{
    detect_bundle_filtered, recover_contract_abis, AnalysisBundle, ContractInput, DetectOptions,
    FunctionAbi, Hit, HitFilter, VulnFamily,
};
use loom_fuzz_cegis::vm::econ::CANONICAL_BLUECHIP_TOKENS;
use loom_fuzz_cegis::{
    eval_skeleton, eval_terminal_econ_delta, exec_concrete_sequence, parse_lambda_evm,
    parse_selector_hex, render_lambda_evm, run_cegis, seed_icfg_cache, snapshot_initial_equity,
    BaseState, BytecodeCache, CegisConfig, CegisDb, ContractUnrollView, EvalVerdict, ForkConfig,
    ForkDb, GoalSpec, SkeletonProgram, SmtSolver, TxSequence, TxStep as CegisTxStep,
    DEFAULT_ATTACKER_ADDR, DEFAULT_CALLBACK_ADDR, FALLBACK_SELECTOR,
};
use loom_fuzz_cli::convert::{
    from_poc_deployments, to_econ_valuation, to_poc_deployments, to_witness_trace,
};
use loom_fuzz_oracle::{
    build_econ_poc, build_poc, bytes_hex, hex_addr, hex_word, judge_econ, judge_with,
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
