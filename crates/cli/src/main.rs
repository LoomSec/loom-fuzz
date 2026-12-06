//! `loom-fuzz` CLI — thin orchestrator over `bridge`, `engine`, `oracle`, and `pocgen`.
//!
//! Subcommands:
//! - `loom-fuzz run`: Analyze bytecode/`.lep`/manifest -> detect via LoomQL -> fuzz with
//!   live oracle gating -> emit `report.json`, `poc-*.json`, and optional Foundry PoCs.
//! - `loom-fuzz replay`: Re-execute `poc.json` under `DiagnosticInspector` and verify verdict parity.
//! - `loom-fuzz exploit`: Synthesize a Foundry PoC project from `poc.json` and run `forge test`.
//! - `loom-fuzz bench`: Measure single-core and multi-core `exec/s` throughput.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use alloy_primitives::{Address, Bytes, U256};
use clap::{Parser, Subcommand};

use loom_fuzz_bridge::eval::word_from_address;
use loom_fuzz_bridge::loom_evm::term::model::Term;
use loom_fuzz_bridge::loom_evm::word::Word;
use loom_fuzz_bridge::{
    default_packs_dir, AnalysisBundle, ContractInput, ContractUnit, DetectOptions, FuzzAnalysis,
    Hit, HitFilter, TargetSite, VulnFamily,
};
use loom_fuzz_engine::{
    build_fast_guidance_from_cfg, callback_driver_runtime, exec_diagnostic_sequence,
    from_bridge_hit, run_campaign, run_multi_target_campaign, BaseState, BytecodeCache,
    Deployment, EngineConfig, EngineInput, ForkConfig, ForkDb, FuzzReport as EngineFuzzReport,
    MultiTargetConfig, OracleDecision, RawDepGraph, TargetSpec, TxSequence, TxStep,
    FALLBACK_SELECTOR,
};
use loom_fuzz_oracle::{
    addr_hex, build_poc, build_report, bytes_hex, coverage_from_counts, hex_addr, hex_bytes,
    hex_word, judge_with, quick_check_with, Budgets, HitEntry, HitReport, JudgeContext, Poc,
    PocBuildOptions, PocDeployment, PocFork, ThroughputStats, Verdict,
};
use loom_fuzz_pocgen::{generate_exploit_with, synthesize_project, ExploitParams};

use loom_fuzz_cli::convert::{
    attach_known_codes, diagnostic_to_witness, parse_address, parse_deploy_spec,
    parse_seed_calldata, parse_selector, parse_u256, read_code_hex_file, read_prestate_json,
    resolve_fork_block, resolve_proxy_impl_addr, DEFAULT_CALLBACK_DRIVER_ADDR,
    DEFAULT_CALLER_ADDR, DEFAULT_CONTRACT_ADDR,
};

#[derive(Parser)]
#[command(
    name = "loom-fuzz",
    version,
    about = "Program-analysis-guided EVM vulnerability fuzzer & Foundry PoC synthesizer"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// Analyze target contract(s), fuzz detected hits with live oracle gating, emit report + PoCs.
    Run(RunArgs),
    /// Deterministically replay a `poc.json` witness and verify verdict parity (exit 0 = match).
    Replay(ReplayArgs),
    /// Synthesize a self-contained Foundry PoC project from a confirmed `poc.json`.
    Exploit(ExploitArgs),
    /// Benchmark single-core and multi-core EVM execution throughput (`exec/s`).
    Bench(BenchArgs),
}

#[derive(clap::Args)]
struct RunArgs {
    /// Runtime bytecode hex file (single contract, or proxy when paired with `--impl`).
    #[arg(long)]
    code: Option<PathBuf>,
    /// Pre-compiled `loom-evm` v0.20 `.lep` shard file(s).
    #[arg(long = "shard")]
    shard: Vec<PathBuf>,
    /// Optional implementation / facet / route file (`.lep` or runtime hex) paired with proxy.
    #[arg(long = "impl")]
    impl_file: Option<PathBuf>,
    /// Explicit on-chain address for `--impl` (in `--fork` mode, auto-reads EIP-1967 proxy slot if omitted).
    #[arg(long = "impl-addr")]
    impl_addr: Option<String>,
    /// Multi-contract `loom-evm` `DeploymentManifest` JSON file.
    #[arg(long)]
    manifest: Option<PathBuf>,

    /// Vulnerability family to detect (repeatable; e.g. arbitrary_call, access_control, reentrancy, unchecked_call, all).
    #[arg(long = "family")]
    family: Vec<String>,
    /// Run all 23 built-in LoomQL detection packs.
    #[arg(long)]
    all_families: bool,
    /// Custom `.lq` pack file(s) to evaluate.
    #[arg(long = "pack")]
    pack: Vec<PathBuf>,
    /// Filter hits to specific 4-byte selector(s) (`0x12345678`, repeatable).
    #[arg(long = "selector")]
    selector: Vec<String>,
    /// Override path to `loom-evm/packs/detect/`.
    #[arg(long)]
    packs_dir: Option<PathBuf>,

    /// Victim storage/execution address (`0x...`, defaults to `0x22..22` in offline mode).
    #[arg(long)]
    contract_addr: Option<String>,
    /// Prestate storage overrides JSON file (`{ "0xslot": "0xval" }`).
    #[arg(long)]
    prestate: Option<PathBuf>,
    /// Deploy auxiliary contract (`<addr>:<responder|responder-sender|forwarder|hex-or-file>`, repeatable).
    #[arg(long = "deploy")]
    deploy: Vec<String>,
    /// Optional top-level transaction entry contract (must be victim or a `--deploy` address).
    #[arg(long)]
    entry: Option<String>,
    /// Extra 256-bit constant/address word(s) injected into the static dictionary (`0x...`, repeatable).
    #[arg(long = "dict-word")]
    dict_word: Vec<String>,
    /// Seed calldata corpus entry (`<0x-hex>[@<wei>]`, repeatable).
    #[arg(long = "seed-calldata")]
    seed_calldata: Vec<String>,

    /// Enable fork mode using `BLOCKMACHINE_RPC_URL` / `BLOCKMACHINE_API_KEY` from environment.
    #[arg(long)]
    fork: bool,
    /// Explicit JSON-RPC URL for fork mode.
    #[arg(long)]
    fork_url: Option<String>,
    /// Fork block number (decimal, hex, or `"latest"`).
    #[arg(long, default_value = "latest")]
    fork_block: String,
    /// Explicit Bearer API key for fork RPC (overrides `BLOCKMACHINE_API_KEY`).
    #[arg(long)]
    fork_api_key: Option<String>,
    /// Optional persistent on-disk fork RPC cache directory.
    #[arg(long)]
    fork_cache_dir: Option<PathBuf>,

    /// Maximum fuzzing runs per hit.
    #[arg(long, default_value_t = 20_000)]
    max_runs: u64,
    /// Per-hit time budget in seconds (used for single-target runs or auto total budget).
    #[arg(long = "time-budget", alias = "time-budget-secs", default_value_t = 60)]
    time_budget_secs: u64,
    /// Shared wall-clock time budget in seconds across all hits via interleaved UCB1 bandit scheduling (`0` = `time_budget * hits`).
    #[arg(long = "total-time-budget", default_value_t = 0)]
    total_time_budget_secs: u64,
    /// Per-slice execution quantum in milliseconds for multi-target UCB1 bandit scheduling.
    #[arg(long = "slice-ms", default_value_t = 500)]
    slice_ms: u64,
    /// Gas limit per transaction step.
    #[arg(long, default_value_t = 10_000_000)]
    gas_per_tx: u64,
    /// Maximum transaction sequence length (`1` = single-tx, `>1` = stateful CoW multi-tx).
    #[arg(long, default_value_t = 1)]
    max_steps: usize,
    /// Parallel worker threads (`1` = strictly deterministic).
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Emit Foundry PoC projects for confirmed hits into `<dir>` and run `forge test`.
    #[arg(long)]
    emit_poc: Option<PathBuf>,
    /// Output directory for `report.json` and `poc-*.json`.
    #[arg(long, default_value = ".")]
    out: PathBuf,
    /// Maximum number of feasible hits to fuzz (0 = unlimited).
    #[arg(long, default_value_t = 0)]
    max_hits: usize,
}

#[derive(clap::Args)]
struct ReplayArgs {
    /// Path to `poc.json` (`loom-fuzz-poc@2`).
    poc: PathBuf,
    /// Runtime bytecode hex file (optional if `--shard` or `--manifest` is provided).
    #[arg(long)]
    code: Option<PathBuf>,
    /// `.lep` shard file (optional; embeds bytecode + `ep::Graph` for guard verification).
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Multi-contract `deployment.json` manifest (selects exact `poc.hit_meta.contract` shard).
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Optional prestate JSON overriding the prestate embedded in `poc.json`.
    #[arg(long)]
    prestate: Option<PathBuf>,
    /// Override fork RPC URL.
    #[arg(long)]
    fork_url: Option<String>,
    /// Override fork block number.
    #[arg(long)]
    fork_block: Option<u64>,
    /// Explicit Bearer API key for fork RPC.
    #[arg(long)]
    fork_api_key: Option<String>,
}

#[derive(clap::Args)]
struct ExploitArgs {
    /// Confirmed `poc.json` (`loom-fuzz-poc@2`).
    poc: PathBuf,
    /// Runtime bytecode hex file (optional if `--shard` or `--manifest` is provided).
    #[arg(long)]
    code: Option<PathBuf>,
    /// `.lep` shard file (alternative to `--code`).
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Multi-contract `deployment.json` manifest (selects exact `poc.hit_meta.contract` shard).
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Output directory for the generated Foundry project.
    #[arg(long)]
    out: PathBuf,
    /// Emit fork-direct project (`ProfitTest` + `run.sh`).
    #[arg(long)]
    fork: bool,
    /// Synthesize project files without invoking `forge test`.
    #[arg(long)]
    no_forge: bool,
}

#[derive(clap::Args)]
struct BenchArgs {
    /// Runtime bytecode hex file.
    #[arg(long)]
    code: Option<PathBuf>,
    /// `.lep` shard file (alternative to `--code`).
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Number of runs per worker configuration.
    #[arg(long, default_value_t = 50_000)]
    runs: u64,
    /// Comma-separated thread counts to benchmark (e.g. `1,4`).
    #[arg(long, default_value = "1,4")]
    jobs: String,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() -> ExitCode {
    match dispatch() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("loom-fuzz: {e}");
            ExitCode::from(2)
        }
    }
}

fn dispatch() -> Result<ExitCode, String> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run(args) => cmd_run(args),
        Cmd::Replay(args) => cmd_replay(args),
        Cmd::Exploit(args) => cmd_exploit(args),
        Cmd::Bench(args) => cmd_bench(args),
    }
}

fn is_lep_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("lep"))
}

fn load_contract_input(path: &Path, addr: [u8; 20], role: &str) -> ContractInput {
    let input = if is_lep_path(path) {
        ContractInput::from_lep_path(path)
    } else {
        ContractInput::from_runtime_hex_path(path)
    };
    input.with_address(addr).with_role(role)
}

fn load_run_bundle(
    args: &RunArgs,
    contract_addr: [u8; 20],
    impl_addr_override: Option<[u8; 20]>,
) -> Result<AnalysisBundle, String> {
    if let Some(manifest) = &args.manifest {
        return AnalysisBundle::from_manifest_file(manifest)
            .map_err(|e| format!("failed to load manifest {}: {e}", manifest.display()));
    }

    let mut inputs: Vec<ContractInput> = Vec::new();
    let mut links: Vec<(u32, u32)> = Vec::new();

    if let Some(code_path) = &args.code {
        let role = if args.impl_file.is_some() {
            "proxy"
        } else {
            "victim"
        };
        inputs.push(load_contract_input(code_path, contract_addr, role));
    }

    for (i, sp) in args.shard.iter().enumerate() {
        let addr = if inputs.is_empty() && i == 0 {
            contract_addr
        } else {
            let mut a = [0u8; 20];
            a[19] = (i + 1) as u8;
            a
        };
        let role = if inputs.is_empty() && i == 0 {
            if args.impl_file.is_some() {
                "proxy"
            } else {
                "victim"
            }
        } else {
            "aux"
        };
        inputs.push(load_contract_input(sp, addr, role));
    }

    if let Some(impl_path) = &args.impl_file {
        let impl_idx = inputs.len() as u32;
        let impl_addr = impl_addr_override.unwrap_or_else(|| {
            let mut a = [0u8; 20];
            a[0] = 0x11;
            a[19] = 0x11;
            a
        });
        inputs.push(load_contract_input(impl_path, impl_addr, "implementation"));
        if impl_idx > 0 {
            links.push((0, impl_idx));
        }
    }

    if inputs.is_empty() {
        return Err(
            "no target specified: pass --code <bytecode.hex>, --shard <file.lep>, or --manifest <file.json>"
                .into(),
        );
    }

    AnalysisBundle::load(inputs, links).map_err(|e| format!("failed to analyze contract bundle: {e}"))
}

/// Merges dynamically synthesized deployments (e.g. concolic return-value stubs) over base
/// deployments, overriding any initial passive stub at the same address.
fn merge_deployments(base: &[Deployment], synthesized: &[Deployment]) -> Vec<Deployment> {
    let mut out: Vec<Deployment> = base.to_vec();
    for syn in synthesized {
        if let Some(existing) = out.iter_mut().find(|d| d.address == syn.address) {
            existing.runtime = syn.runtime.clone();
            if !syn.balance.is_zero() {
                existing.balance = syn.balance;
            }
        } else {
            out.push(syn.clone());
        }
    }
    out
}

/// Returns `true` for internal helper hits (`selector.is_none()`) that cannot be invoked directly
/// as an external entrypoint (e.g. `helper@0x...` or non-selector hits on contracts without fallback).
fn is_uncallable_helper(hit: &Hit, unit: &ContractUnit) -> bool {
    if hit.selector.is_some() {
        return false;
    }
    if hit.func_display.starts_with("helper@") {
        return true;
    }
    let has_fallback = unit.program.entries().keys().any(|k| {
        k.eq_ignore_ascii_case("fallback") || k.eq_ignore_ascii_case("receive")
    });
    !has_fallback
}

fn parse_families(args: &RunArgs) -> Result<Vec<VulnFamily>, String> {
    if args.all_families || args.family.iter().any(|f| f.eq_ignore_ascii_case("all")) {
        return Ok(VulnFamily::all());
    }
    if args.family.is_empty() {
        if !args.pack.is_empty() {
            return Ok(Vec::new());
        }
        return Ok(vec![
            VulnFamily::ArbitraryCall,
            VulnFamily::ArbitraryDelegatecall,
            VulnFamily::AccessControl,
            VulnFamily::Reentrancy,
            VulnFamily::UncheckedCall,
        ]);
    }
    let mut out = Vec::with_capacity(args.family.len());
    for raw in &args.family {
        for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let fam = VulnFamily::from_name(part).ok_or_else(|| {
                format!("unknown --family {part:?} (use e.g. arbitrary_call, access_control, reentrancy, unchecked_call, own_funds_payment, slippage, all)")
            })?;
            if !out.contains(&fam) {
                out.push(fam);
            }
        }
    }
    Ok(out)
}

fn cmd_run(args: RunArgs) -> Result<ExitCode, String> {
    let total_started = Instant::now();

    // 1. Resolve fork configuration if requested.
    let fork_url = args.fork_url.clone().or_else(|| {
        if args.fork {
            std::env::var("BLOCKMACHINE_RPC_URL").ok()
        } else {
            None
        }
    });
    if args.fork && fork_url.is_none() {
        return Err("--fork requires --fork-url or BLOCKMACHINE_RPC_URL env var".into());
    }
    let api_key = args
        .fork_api_key
        .clone()
        .or_else(|| std::env::var("BLOCKMACHINE_API_KEY").ok())
        .unwrap_or_default();

    let (fork_cfg, fork_db_opt, pinned_block, pinned_ts) = if let Some(url) = fork_url {
        let blk = resolve_fork_block(&url, &api_key, &args.fork_block)?;
        let fc = ForkConfig {
            rpc_url: url,
            block_number: blk,
            api_key: (!api_key.is_empty()).then_some(api_key.clone()),
            disk_cache_dir: args.fork_cache_dir.clone(),
        };
        let fdb = ForkDb::shared(&fc, Arc::new(BytecodeCache::new()))?;
        let p = fdb.pinned();
        (Some(fc), Some(fdb), p.number, p.timestamp)
    } else {
        (None, None, 18_000_000, 1_700_000_000)
    };

    // 2. Contract address & bundle loading.
    let contract_addr: [u8; 20] = match &args.contract_addr {
        Some(s) => parse_address(s)?.into(),
        None => {
            if fork_cfg.is_some() && args.manifest.is_none() {
                return Err(
                    "fork mode requires --contract-addr <0x...> (or --manifest with addresses)".into(),
                );
            }
            DEFAULT_CONTRACT_ADDR
        }
    };
    let victim_addr = Address::from(contract_addr);

    let impl_addr_override: Option<[u8; 20]> = if let Some(s) = &args.impl_addr {
        Some(parse_address(s)?.into())
    } else if args.impl_file.is_some() {
        let hint_sel = args
            .selector
            .first()
            .and_then(|s| parse_selector(s).ok())
            .map(u32::from_be_bytes);
        if let Some(fdb) = &fork_db_opt {
            if let Some(resolved) = fdb.resolve_proxy_impl(victim_addr, hint_sel) {
                let raw: [u8; 20] = resolved.into();
                println!(
                    "Resolved --impl address from on-chain proxy/beacon/diamond: {}",
                    addr_hex(raw)
                );
                Some(raw)
            } else if let Some(fc) = &fork_cfg {
                match resolve_proxy_impl_addr(&fc.rpc_url, &api_key, pinned_block, contract_addr) {
                    Ok(Some(resolved)) => {
                        println!(
                            "Resolved --impl address from proxy slot: {}",
                            addr_hex(resolved)
                        );
                        Some(resolved)
                    }
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let bundle = load_run_bundle(&args, contract_addr, impl_addr_override)?;

    // 3. Parse prestate, deployments, entry, dict words, selector filters.
    let prestate = match &args.prestate {
        Some(p) => read_prestate_json(p)?,
        None => BTreeMap::new(),
    };

    let mut deployments: Vec<Deployment> = Vec::with_capacity(args.deploy.len());
    for spec in &args.deploy {
        deployments.push(parse_deploy_spec(spec, victim_addr)?);
    }

    let entry_addr = match &args.entry {
        Some(s) => {
            let a = parse_address(s)?;
            if a != victim_addr && !deployments.iter().any(|d| d.address == a) {
                return Err(format!(
                    "--entry {} is not in the contract table (must match --contract-addr or a --deploy address)",
                    addr_hex(a.into())
                ));
            }
            Some(a)
        }
        None => None,
    };

    let mut extra_dict: Vec<U256> = Vec::with_capacity(args.dict_word.len());
    for w in &args.dict_word {
        extra_dict.push(parse_u256(w)?);
    }

    let selector_filters: Vec<[u8; 4]> = args
        .selector
        .iter()
        .map(|s| parse_selector(s))
        .collect::<Result<_, _>>()?;

    // 4. Run lazy, pre-filtered in-process LoomQL detection + inter-contract CallGraphClosure +
    //    fast RawDepGraph + pure-bytecode ABI decompilation + ReducedProduct seeding via `bridge`.
    let families = parse_families(&args)?;
    let detect_opts = DetectOptions {
        packs_dir: args.packs_dir.clone().unwrap_or_else(default_packs_dir),
        families: families.clone(),
        custom_pack_paths: args.pack.clone(),
        ..DetectOptions::default()
    };
    let hit_filter = HitFilter {
        selectors: if selector_filters.is_empty() {
            None
        } else {
            Some(selector_filters.iter().copied().collect())
        },
        families: if families.is_empty() {
            None
        } else {
            Some(families.iter().cloned().collect())
        },
        deduplicate: true,
        skip_uncallable_helpers: true,
        call_graph_closure: true,
    };
    let analysis = FuzzAnalysis::analyze_filtered(bundle, &detect_opts, &hit_filter)
        .map_err(|e| format!("static analysis failed: {e}"))?;

    let caller_addr = Address::from(DEFAULT_CALLER_ADDR);
    let callers = vec![caller_addr, Address::from([0x44; 20])];
    let mut attacker_addrs: Vec<[u8; 20]> = vec![DEFAULT_CALLER_ADDR, [0x44; 20]];
    for d in &deployments {
        attacker_addrs.push(d.address.into());
    }

    // Parse manual seed calldata entries (if any).
    let seed_target = entry_addr.unwrap_or(victim_addr);
    let mut user_seeds: Vec<TxSequence> = Vec::with_capacity(args.seed_calldata.len());
    for sc in &args.seed_calldata {
        let st = parse_seed_calldata(sc, seed_target, caller_addr)?;
        user_seeds.push(TxSequence::single(st));
    }

    // 5. Prepare feasible targets and fuzz with live oracle gating (UCB1 interleaved bandit when
    //    multiple targets or `--total-time-budget > 0`, streaming confirmed `poc-*.json` immediately).
    let mut hit_reports: Vec<HitReport> = Vec::new();
    let mut hit_entries: Vec<HitEntry> = Vec::new();
    let mut seen_hits: BTreeSet<(u32, VulnFamily, Option<[u8; 4]>, u32)> = BTreeSet::new();
    let mut session_visited_pcs: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut total_runs: u64 = 0;
    let mut corpus_total: usize = 0;
    let mut static_pruned: usize = 0;
    let mut skipped_helpers: usize = 0;
    let mut dedup_skipped: usize = 0;

    std::fs::create_dir_all(&args.out)
        .map_err(|e| format!("failed to create output dir {}: {e}", args.out.display()))?;

    struct PreparedTarget {
        hit_idx: usize,
        eng_in: EngineInput,
        seed: u64,
    }

    let mut prepared: Vec<PreparedTarget> = Vec::new();
    let mut shared_deployments = deployments.clone();
    let mut shared_attackers = attacker_addrs.clone();

    let synthetic_impl = Address::from({
        let mut a = [0u8; 20];
        a[0] = 0x11;
        a[19] = 0x11;
        a
    });

    for (hit_idx, hit) in analysis.detection.hits.iter().enumerate() {
        let unit = analysis
            .bundle
            .contract(hit.contract)
            .ok_or("hit contract index out of range")?;
        if is_uncallable_helper(hit, unit) {
            skipped_helpers += 1;
            continue;
        }
        let dedup_key = (hit.contract, hit.family.clone(), hit.selector, hit.target.pc);
        if seen_hits.contains(&dedup_key) {
            dedup_skipped += 1;
            continue;
        }

        let plan = &analysis.seed_plans[hit_idx];
        if !plan.feasible {
            static_pruned += 1;
            let report = HitReport {
                verdict: Verdict::Unreachable {
                    reason: "statically pruned as UNSAT by ReducedProduct".into(),
                },
                hit: hit.clone(),
                trace: None,
            };
            hit_entries.push(HitEntry::from_report(&report, 0, None));
            hit_reports.push(report);
            continue;
        }
        seen_hits.insert(dedup_key);

        if args.max_hits > 0 && prepared.len() >= args.max_hits {
            break;
        }

        let victim_storage_override = Some(victim_addr);
        let Some(mut eng_in) =
            from_bridge_hit(&analysis, hit_idx, callers.clone(), victim_storage_override)
        else {
            continue;
        };

        // In fork mode with multi-contract manifests/proxies, auto-resolve unset/synthetic
        // implementation/facet addresses directly from on-chain EIP-1967/OZ/Beacon/Diamond state.
        if let Some(fdb) = &fork_db_opt {
            if hit.contract > 0
                && (eng_in.target.victim_code_address == Address::ZERO
                    || eng_in.target.victim_code_address == synthetic_impl)
            {
                if let Some(resolved) = fdb.resolve_proxy_impl(
                    eng_in.target.victim_address,
                    hit.selector.map(u32::from_be_bytes),
                ) {
                    eng_in.target.victim_code_address = resolved;
                    if let Some(g) = Arc::get_mut(&mut eng_in.guidance) {
                        g.victim_code_addr = resolved;
                    }
                }
            }
        }

        // Merge CLI extra dict words and deployment addresses into static_dict.
        for &w in &extra_dict {
            if !eng_in.target.static_dict.contains(&w) {
                eng_in.target.static_dict.push(w);
            }
        }
        for d in &deployments {
            let aw = U256::from_be_slice(d.address.as_slice());
            if !eng_in.target.static_dict.contains(&aw) {
                eng_in.target.static_dict.push(aw);
            }
        }

        // Route deterministic seeds through `--entry` if set, and append manual user seeds.
        if let Some(entry) = entry_addr {
            for seq in &mut eng_in.initial_seeds {
                for st in &mut seq.steps {
                    if st.target == victim_addr {
                        st.target = entry;
                    }
                }
            }
        }
        eng_in.initial_seeds.extend(user_seeds.iter().cloned());

        // Auto-deploy programmable reentrant callback driver for Reentrancy / ReadOnlyReentrancy
        // (and callback-predicate hits) when no custom contract occupies DEFAULT_CALLBACK_DRIVER_ADDR.
        let needs_callback = matches!(
            hit.family,
            VulnFamily::Reentrancy | VulnFamily::ReadOnlyReentrancy
        ) || hit.predicate.contains("callback");
        if needs_callback {
            let cb_addr = Address::from(DEFAULT_CALLBACK_DRIVER_ADDR);
            if !shared_deployments.iter().any(|d| d.address == cb_addr) {
                let reenter_cd: Vec<u8> = eng_in
                    .initial_seeds
                    .first()
                    .and_then(|s| s.steps.last())
                    .map(|st| st.calldata.clone())
                    .unwrap_or_else(|| {
                        let mut cd = Vec::with_capacity(36);
                        if let Some(sel) = hit.selector {
                            cd.extend_from_slice(&sel);
                            cd.extend_from_slice(&[0u8; 32]);
                        }
                        cd
                    });
                shared_deployments.push(Deployment {
                    address: cb_addr,
                    runtime: Bytes::from(callback_driver_runtime(
                        eng_in.target.victim_address,
                        &reenter_cd,
                    )),
                    balance: U256::from(u128::MAX),
                });
            }
            if !eng_in.target.callers.contains(&cb_addr) {
                eng_in.target.callers.push(cb_addr);
            }
            let cb_word = U256::from_be_slice(cb_addr.as_slice());
            if !eng_in.target.static_dict.contains(&cb_word) {
                eng_in.target.static_dict.push(cb_word);
            }
            if !shared_attackers.contains(&DEFAULT_CALLBACK_DRIVER_ADDR) {
                shared_attackers.push(DEFAULT_CALLBACK_DRIVER_ADDR);
            }
        }

        if eng_in.target.victim_code_address != eng_in.target.victim_address
            && fork_cfg.is_none()
        {
            if let Some(proxy_unit) = analysis.bundle.contract(0) {
                if proxy_unit.index != hit.contract
                    && !shared_deployments
                        .iter()
                        .any(|d| d.address == eng_in.target.victim_address)
                {
                    shared_deployments.push(Deployment {
                        address: eng_in.target.victim_address,
                        runtime: Bytes::copy_from_slice(proxy_unit.runtime_code()),
                        balance: U256::ZERO,
                    });
                }
            }
        }

        prepared.push(PreparedTarget {
            hit_idx,
            eng_in,
            seed: args.seed.wrapping_add(hit_idx as u64),
        });
    }

    // In fork mode, automatically enable >= 2 steps so stateful RAW-slice chains &
    // local-fork provisioned setup chains work without requiring manual `--max-steps 2`.
    let effective_max_steps = if fork_cfg.is_some() {
        args.max_steps.max(2)
    } else {
        args.max_steps.max(1)
    };

    // Helper: judge one finished campaign report, persist synthesized concolic stubs into `poc.json`,
    // stream confirmed PoCs immediately to disk, and optionally emit Foundry exploits.
    let judge_and_emit = |hit_idx: usize,
                          campaign: &EngineFuzzReport,
                          seed_used: u64,
                          already_emitted_poc: Option<&String>|
     -> Result<(HitReport, Option<String>), String> {
        let hit = &analysis.detection.hits[hit_idx];
        let unit = analysis
            .bundle
            .contract(hit.contract)
            .ok_or("hit contract index out of range")?;
        let graph = unit.program.graph();
        let unit_runtime = unit.runtime_code();
        let effective_deployments =
            merge_deployments(&shared_deployments, &campaign.synthesized_deployments);

        let report = match (&campaign.best_sequence, &campaign.best_trace) {
            (Some(seq), Some(dtrace)) => {
                let mut wt =
                    diagnostic_to_witness(seq, dtrace, &prestate, pinned_block, pinned_ts);
                attach_known_codes(&mut wt, unit_runtime, &effective_deployments);
                let jctx = JudgeContext {
                    graph: Some(graph),
                    truncated: dtrace.truncated,
                    attacker_addrs: &shared_attackers,
                    privileged_addrs: &[],
                    chain_id: 1,
                    unknown_reads_missing: true,
                };
                judge_with(hit, &wt, &jctx)
            }
            _ => HitReport {
                verdict: Verdict::Unreachable {
                    reason: format!(
                        "budget exhausted without reaching target pc 0x{:x} ({} runs)",
                        hit.target.pc, campaign.runs_completed
                    ),
                },
                hit: hit.clone(),
                trace: None,
            },
        };

        let runs_used = campaign.runs_to_confirm.unwrap_or(campaign.runs_completed);
        let mut poc_file_opt = already_emitted_poc.cloned();

        if report.verdict.is_confirmed() && poc_file_opt.is_none() {
            let sel_tag = hit
                .selector
                .map(|s| format!("{:08x}", u32::from_be_bytes(s)))
                .unwrap_or_else(|| "fallback".into());
            let poc_name = format!("poc-c{}-{sel_tag}-{:x}.json", hit.contract, hit.target.pc);
            let poc_opts = PocBuildOptions {
                seed: seed_used,
                max_runs: args.max_runs,
                time_budget_secs: args.time_budget_secs,
                fork: fork_cfg.as_ref().map(|f| PocFork {
                    rpc_url: f.rpc_url.clone(),
                    block_number: f.block_number,
                    timestamp: pinned_ts,
                }),
                deployments: effective_deployments
                    .iter()
                    .map(|d| PocDeployment {
                        address: addr_hex(d.address.into()),
                        runtime_hex: bytes_hex(d.runtime.as_ref()),
                    })
                    .collect(),
                entry: entry_addr.map(Into::into),
                poc_filename: poc_name.clone(),
            };
            let poc = build_poc(&report, &poc_opts)
                .map_err(|e| format!("failed to build poc artifact: {e}"))?;
            let poc_json = serde_json::to_vec_pretty(&poc)
                .map_err(|e| format!("failed to serialize poc: {e}"))?;
            std::fs::write(args.out.join(&poc_name), poc_json)
                .map_err(|e| format!("failed to write {poc_name}: {e}"))?;

            println!(
                "[CONFIRMED] {:?} {} @pc=0x{:x} ({runs_used} runs, {:.0} exec/s) -> {poc_name}",
                hit.family, hit.func_display, hit.target.pc, campaign.execs_per_sec
            );
            let _ = std::io::stdout().flush();
            poc_file_opt = Some(poc_name);

            if let Some(emit_dir) = &args.emit_poc {
                let code_hex = bytes_hex(unit.runtime_code());
                let exploit_dir = emit_dir.join(format!("exploit-{sel_tag}-{:x}", hit.target.pc));
                let params = ExploitParams::default();
                match generate_exploit_with(
                    &poc,
                    &code_hex,
                    &exploit_dir,
                    fork_cfg.is_some(),
                    &params,
                ) {
                    Ok((path, summary)) => {
                        println!(
                            "  [FORGE PASS] {} — {}",
                            path.display(),
                            summary.lines().last().unwrap_or("ok")
                        );
                    }
                    Err(e) => {
                        println!("  [POCGEN DEGRADED] {e}");
                    }
                }
                let _ = std::io::stdout().flush();
            }
        } else if !report.verdict.is_confirmed() && already_emitted_poc.is_none() {
            println!(
                "[{}] {:?} {} @pc=0x{:x} ({runs_used} runs, {:.0} exec/s) — {}",
                report.verdict.status_str().to_uppercase(),
                hit.family,
                hit.func_display,
                hit.target.pc,
                campaign.execs_per_sec,
                report.verdict.reason()
            );
            let _ = std::io::stdout().flush();
        }

        Ok((report, poc_file_opt))
    };

    if prepared.len() > 1 || (prepared.len() == 1 && args.total_time_budget_secs > 0) {
        let total_budget_secs = if args.total_time_budget_secs > 0 {
            args.total_time_budget_secs
        } else {
            args.time_budget_secs
                .saturating_mul(prepared.len().max(1) as u64)
        };
        let hit_indices: Vec<usize> = prepared.iter().map(|p| p.hit_idx).collect();
        let target_seeds: Vec<u64> = prepared.iter().map(|p| p.seed).collect();
        let eng_inputs: Vec<EngineInput> = prepared.into_iter().map(|p| p.eng_in).collect();

        let base_cfg = EngineConfig {
            seed: args.seed,
            max_runs: args.max_runs,
            time_budget: Duration::from_secs(total_budget_secs),
            gas_per_tx: args.gas_per_tx,
            max_steps: effective_max_steps,
            jobs: args.jobs.max(1),
            block_timestamp: pinned_ts,
            block_number: pinned_block,
            prestate: prestate.clone(),
            deployments: shared_deployments.clone(),
            fork: fork_cfg.clone(),
            ..EngineConfig::default()
        };
        let multi_cfg = MultiTargetConfig {
            base_config: base_cfg,
            total_time_budget: Duration::from_secs(total_budget_secs),
            slice_duration: Duration::from_millis(args.slice_ms.max(20)),
            max_runs_per_target: args.max_runs,
            ucb_c: 1.2,
            skip_infeasible: true,
        };

        let target_oracle_ctx: Vec<(
            &Hit,
            &[u8],
            &loom_fuzz_bridge::loom_evm::ep::graph::Graph,
        )> = hit_indices
            .iter()
            .map(|&hi| {
                let hit = &analysis.detection.hits[hi];
                let unit = analysis
                    .bundle
                    .contract(hit.contract)
                    .expect("hit contract index in range");
                (hit, unit.runtime_code(), unit.program.graph())
            })
            .collect();

        let mut streamed_pocs: Vec<Option<String>> = vec![None; hit_indices.len()];
        let mut stream_err: Option<String> = None;

        let reports = run_multi_target_campaign(
            eng_inputs,
            multi_cfg,
            |t_idx, seq, dtrace| {
                let (hit, unit_runtime, graph) = target_oracle_ctx[t_idx];
                let mut wt =
                    diagnostic_to_witness(seq, dtrace, &prestate, pinned_block, pinned_ts);
                attach_known_codes(&mut wt, unit_runtime, &shared_deployments);
                let jctx = JudgeContext {
                    graph: Some(graph),
                    truncated: dtrace.truncated,
                    attacker_addrs: &shared_attackers,
                    privileged_addrs: &[],
                    chain_id: 1,
                    unknown_reads_missing: true,
                };
                if quick_check_with(hit, &wt, &jctx) {
                    OracleDecision::Confirmed
                } else {
                    OracleDecision::DegenerateArrival
                }
            },
            |t_idx, rep| {
                if stream_err.is_some() {
                    return;
                }
                match judge_and_emit(hit_indices[t_idx], rep, target_seeds[t_idx], None) {
                    Ok((_, poc_opt)) => {
                        streamed_pocs[t_idx] = poc_opt;
                    }
                    Err(e) => {
                        stream_err = Some(e);
                    }
                }
            },
        );
        if let Some(e) = stream_err {
            return Err(e);
        }

        for (t_idx, campaign) in reports.iter().enumerate() {
            let hit_idx = hit_indices[t_idx];
            let hit = &analysis.detection.hits[hit_idx];
            total_runs += campaign.runs_completed;
            corpus_total += campaign.snapshots_created;
            for &pc in &campaign.visited_pcs {
                session_visited_pcs.insert((hit.contract, pc));
            }
            if let Some(dtrace) = &campaign.best_trace {
                for &pc in &dtrace.visited_pcs {
                    session_visited_pcs.insert((hit.contract, pc));
                }
            }
            let (report, poc_file_opt) = judge_and_emit(
                hit_idx,
                campaign,
                target_seeds[t_idx],
                streamed_pocs[t_idx].as_ref(),
            )?;
            let runs_used = campaign.runs_to_confirm.unwrap_or(campaign.runs_completed);
            hit_entries.push(HitEntry::from_report(&report, runs_used, poc_file_opt));
            hit_reports.push(report);
        }
    } else if let Some(item) = prepared.into_iter().next() {
        let hit_idx = item.hit_idx;
        let hit = &analysis.detection.hits[hit_idx];
        let unit = analysis
            .bundle
            .contract(hit.contract)
            .ok_or("hit contract index out of range")?;
        let graph = unit.program.graph();
        let unit_runtime = unit.runtime_code();

        let eng_cfg = EngineConfig {
            seed: item.seed,
            max_runs: args.max_runs,
            time_budget: Duration::from_secs(args.time_budget_secs),
            gas_per_tx: args.gas_per_tx,
            max_steps: effective_max_steps,
            jobs: args.jobs.max(1),
            block_timestamp: pinned_ts,
            block_number: pinned_block,
            prestate: prestate.clone(),
            deployments: shared_deployments.clone(),
            fork: fork_cfg.clone(),
            ..EngineConfig::default()
        };

        let campaign = run_campaign(
            &eng_cfg,
            &item.eng_in.target,
            Some(item.eng_in.guidance),
            &item.eng_in.raw_graph,
            &item.eng_in.guard_slots,
            &item.eng_in.initial_seeds,
            |seq, dtrace| {
                let mut wt =
                    diagnostic_to_witness(seq, dtrace, &prestate, pinned_block, pinned_ts);
                attach_known_codes(&mut wt, unit_runtime, &shared_deployments);
                let jctx = JudgeContext {
                    graph: Some(graph),
                    truncated: dtrace.truncated,
                    attacker_addrs: &shared_attackers,
                    privileged_addrs: &[],
                    chain_id: 1,
                    unknown_reads_missing: true,
                };
                if quick_check_with(hit, &wt, &jctx) {
                    OracleDecision::Confirmed
                } else {
                    OracleDecision::DegenerateArrival
                }
            },
        );

        total_runs += campaign.runs_completed;
        corpus_total += campaign.snapshots_created;
        for &pc in &campaign.visited_pcs {
            session_visited_pcs.insert((hit.contract, pc));
        }
        if let Some(dtrace) = &campaign.best_trace {
            for &pc in &dtrace.visited_pcs {
                session_visited_pcs.insert((hit.contract, pc));
            }
        }
        let (report, poc_file_opt) = judge_and_emit(hit_idx, &campaign, item.seed, None)?;
        let runs_used = campaign.runs_to_confirm.unwrap_or(campaign.runs_completed);
        hit_entries.push(HitEntry::from_report(&report, runs_used, poc_file_opt));
        hit_reports.push(report);
    }

    // 6. Write report.json.
    for r in &hit_reports {
        if let Some(trace) = &r.trace {
            for step in &trace.steps {
                for &pc in &step.hit_pcs_in_target_frame {
                    session_visited_pcs.insert((r.hit.contract, pc));
                }
            }
        }
    }
    let total_pcs: usize = analysis
        .bundle
        .contracts
        .iter()
        .map(|c| c.icfg.functions.values().map(|f| f.pcs.len()).sum::<usize>())
        .sum();
    let cov = coverage_from_counts(session_visited_pcs.len(), total_pcs);
    let elapsed_ms = total_started.elapsed().as_millis() as u64;
    let fuzz_report = build_report(
        args.seed,
        Budgets {
            max_runs: args.max_runs,
            time_budget_secs: args.time_budget_secs,
            gas_per_tx: args.gas_per_tx,
            max_steps: args.max_steps as u32,
            jobs: args.jobs.max(1),
        },
        hit_entries,
        cov,
        ThroughputStats {
            total_runs,
            elapsed_ms,
            execs_per_sec: 0.0,
            corpus_size: corpus_total,
            static_pruned_hits: static_pruned,
        },
    );

    let report_json = serde_json::to_vec_pretty(&fuzz_report)
        .map_err(|e| format!("failed to serialize report.json: {e}"))?;
    std::fs::write(args.out.join("report.json"), report_json)
        .map_err(|e| format!("failed to write report.json: {e}"))?;

    println!(
        "Summary: {} confirmed, {} unreachable, {} inconclusive ({} statically pruned, {} dupes skipped, {} helpers skipped) | {} total runs ({:.0} exec/s) -> {}",
        fuzz_report.counts.confirmed,
        fuzz_report.counts.unreachable,
        fuzz_report.counts.inconclusive,
        static_pruned,
        dedup_skipped,
        skipped_helpers,
        total_runs,
        fuzz_report.throughput.execs_per_sec,
        args.out.join("report.json").display()
    );

    Ok(ExitCode::SUCCESS)
}

fn cmd_replay(args: ReplayArgs) -> Result<ExitCode, String> {
    let text = std::fs::read_to_string(&args.poc)
        .map_err(|e| format!("failed to read {}: {e}", args.poc.display()))?;
    let poc: Poc = serde_json::from_str(&text)
        .map_err(|e| format!("invalid poc.json {}: {e}", args.poc.display()))?;

    let contract_addr = poc
        .decode_contract_addr()
        .map_err(|e| format!("poc contract_addr: {e}"))?;
    let victim_code_addr = poc
        .decode_victim_code_addr()
        .map_err(|e| format!("poc victim_code_addr: {e}"))?;

    // Load runtime bytecode (and optional ep::Graph when --manifest or --shard is given).
    let (runtime_bytes, opt_bundle, unit_idx) = match (&args.manifest, &args.shard, &args.code) {
        (Some(mp), _, _) => {
            let b = AnalysisBundle::from_manifest_file(mp)
                .map_err(|e| format!("failed to load manifest {}: {e}", mp.display()))?;
            let idx = (poc.hit_meta.contract as usize).min(b.contracts.len().saturating_sub(1));
            let bytes = b.contracts[idx].runtime_code().to_vec();
            (bytes, Some(b), idx)
        }
        (None, Some(sp), _) => {
            let b = AnalysisBundle::load(
                vec![ContractInput::from_lep_path(sp).with_address(victim_code_addr)],
                Vec::new(),
            )
            .map_err(|e| format!("failed to load shard {}: {e}", sp.display()))?;
            let bytes = b.contracts[0].runtime_code().to_vec();
            (bytes, Some(b), 0)
        }
        (None, None, Some(cp)) => {
            let (_, bytes) = read_code_hex_file(cp)?;
            (bytes, None, 0)
        }
        (None, None, None) => {
            return Err(
                "replay requires --code <bytecode.hex>, --shard <file.lep>, or --manifest <file.json>"
                    .into(),
            );
        }
    };

    let prestate: BTreeMap<U256, U256> = match &args.prestate {
        Some(p) => read_prestate_json(p)?,
        None => poc
            .decode_prestate()
            .map_err(|e| format!("poc prestate: {e}"))?
            .into_iter()
            .map(|(k, v)| (U256::from_be_bytes(k), U256::from_be_bytes(v)))
            .collect(),
    };

    let ora_steps = poc
        .decode_steps()
        .map_err(|e| format!("poc steps: {e}"))?;
    let seq = TxSequence {
        steps: ora_steps
            .iter()
            .map(|s| TxStep {
                target: Address::from(s.target),
                caller: Address::from(s.caller),
                value: U256::from_be_bytes(s.value),
                calldata: s.calldata.clone(),
            })
            .collect(),
    };

    let mut deployments = Vec::with_capacity(poc.deployments.len());
    let mut attacker_addrs: Vec<[u8; 20]> = ora_steps.iter().map(|s| s.caller).collect();
    for d in &poc.deployments {
        let addr = parse_address(&d.address)?;
        let rt = hex_bytes(&d.runtime_hex)?;
        attacker_addrs.push(addr.into());
        deployments.push(Deployment {
            address: addr,
            runtime: Bytes::from(rt),
            balance: U256::from(u128::MAX),
        });
    }

    let api_key = args
        .fork_api_key
        .clone()
        .or_else(|| std::env::var("BLOCKMACHINE_API_KEY").ok())
        .unwrap_or_default();
    let fork_cfg = match (&args.fork_url, &poc.fork) {
        (Some(url), pf) => Some(ForkConfig {
            rpc_url: url.clone(),
            block_number: args
                .fork_block
                .or_else(|| pf.as_ref().map(|f| f.block_number))
                .unwrap_or(18_000_000),
            api_key: (!api_key.is_empty()).then_some(api_key.clone()),
            disk_cache_dir: None,
        }),
        (None, Some(pf)) => Some(ForkConfig {
            rpc_url: pf.rpc_url.clone(),
            block_number: args.fork_block.unwrap_or(pf.block_number),
            api_key: (!api_key.is_empty()).then_some(api_key.clone()),
            disk_cache_dir: None,
        }),
        (None, None) => None,
    };

    let bytecodes = Arc::new(BytecodeCache::new());
    let (fork_db, blk_num, blk_ts) = if let Some(fc) = &fork_cfg {
        let fdb = ForkDb::shared(fc, bytecodes.clone())?;
        let p = fdb.pinned();
        (Some(fdb), p.number, p.timestamp)
    } else {
        (
            None,
            poc.fork.as_ref().map_or(18_000_000, |f| f.block_number),
            poc.fork.as_ref().map_or(1_700_000_000, |f| f.timestamp),
        )
    };

    let callers: Vec<Address> = seq.steps.iter().map(|s| s.caller).collect();
    let base = BaseState::build(
        Address::from(contract_addr),
        Address::from(victim_code_addr),
        &runtime_bytes,
        &prestate,
        &deployments,
        &callers,
        bytecodes,
        fork_db,
    );

    let sel_bytes = poc
        .hit_meta
        .selector
        .as_deref()
        .map(parse_selector)
        .transpose()?;
    let sel_u32 = sel_bytes.map(u32::from_be_bytes).unwrap_or(FALLBACK_SELECTOR);

    let target = TargetSpec {
        victim_address: Address::from(contract_addr),
        victim_code_address: Address::from(victim_code_addr),
        victim_code: Bytes::from(runtime_bytes),
        selector: sel_u32,
        target_pcs: vec![poc.hit_meta.target_pc],
        static_dict: Vec::new(),
        callers,
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };
    let cfg = EngineConfig {
        seed: poc.seed,
        gas_per_tx: 10_000_000,
        block_number: blk_num,
        block_timestamp: blk_ts,
        prestate: prestate.clone(),
        deployments,
        fork: fork_cfg,
        ..EngineConfig::default()
    };

    let dtrace = exec_diagnostic_sequence(base, &cfg, &target, &seq);
    let mut wt = diagnostic_to_witness(&seq, &dtrace, &prestate, blk_num, blk_ts);
    attach_known_codes(&mut wt, target.victim_code.as_ref(), &cfg.deployments);

    let mut effect_args: BTreeMap<String, Term> = BTreeMap::new();
    if let Some(slot_hex) = &poc.evidence.convicting_write_slot {
        if let Ok(slot) = hex_word(slot_hex) {
            effect_args.insert("slot".into(), Term::Const { value: Word(slot) });
        }
    }
    if let Some(target_hex) = &poc.evidence.evaluated_target {
        if let Ok(addr) = hex_addr(target_hex) {
            effect_args.insert(
                "target".into(),
                Term::Const {
                    value: word_from_address(addr),
                },
            );
        }
    }

    let hit = Hit {
        contract: poc.hit_meta.contract,
        address: victim_code_addr,
        selector: sel_bytes,
        func_display: poc.hit_meta.func_display.clone(),
        family: poc.hit_meta.family.clone(),
        predicate: poc.hit_meta.predicate.clone(),
        target: TargetSite {
            node_id: None,
            raw_node: poc.hit_meta.target_node.clone(),
            pc: poc.hit_meta.target_pc,
            op: None,
            effect_kind: None,
            effect_args,
        },
        secondary_sites: Vec::new(),
        dominating_guards: Vec::new(),
        explain_guards: Vec::new(),
        raw_row: Vec::new(),
    };

    let graph = opt_bundle.as_ref().map(|b| b.contracts[unit_idx].program.graph());
    let jctx = JudgeContext {
        graph,
        truncated: dtrace.truncated,
        attacker_addrs: &attacker_addrs,
        privileged_addrs: &[],
        chain_id: 1,
        unknown_reads_missing: true,
    };
    let report = judge_with(&hit, &wt, &jctx);

    let out = serde_json::json!({
        "verdict": report.verdict.status_str(),
        "poc_verdict": poc.verdict,
        "reason": report.verdict.reason(),
        "matches": report.verdict.status_str() == poc.verdict,
    });
    println!("{}", serde_json::to_string_pretty(&out).expect("json"));

    if report.verdict.status_str() == poc.verdict {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_exploit(args: ExploitArgs) -> Result<ExitCode, String> {
    let text = std::fs::read_to_string(&args.poc)
        .map_err(|e| format!("failed to read {}: {e}", args.poc.display()))?;
    let poc: Poc = serde_json::from_str(&text)
        .map_err(|e| format!("invalid poc.json {}: {e}", args.poc.display()))?;
    let code_hex = match (&args.manifest, &args.shard, &args.code) {
        (Some(mp), _, _) => {
            let b = AnalysisBundle::from_manifest_file(mp)
                .map_err(|e| format!("failed to load manifest {}: {e}", mp.display()))?;
            let idx = (poc.hit_meta.contract as usize).min(b.contracts.len().saturating_sub(1));
            bytes_hex(b.contracts[idx].runtime_code())
        }
        (None, Some(sp), _) => {
            let b = AnalysisBundle::from_lep_file(sp)
                .map_err(|e| format!("failed to load shard {}: {e}", sp.display()))?;
            bytes_hex(b.contracts[0].runtime_code())
        }
        (None, None, Some(cp)) => read_code_hex_file(cp)?.0,
        (None, None, None) => {
            return Err(
                "exploit requires --code <bytecode.hex>, --shard <file.lep>, or --manifest <file.json>"
                    .into(),
            );
        }
    };

    let params = ExploitParams {
        run_forge: !args.no_forge,
        ..ExploitParams::default()
    };

    if args.no_forge {
        let dir = synthesize_project(&poc, &code_hex, &args.out, args.fork, &params)
            .map_err(|e| format!("exploit synthesis failed: {e}"))?;
        println!("Synthesized Foundry project (forge skipped): {}", dir.display());
    } else {
        let (dir, summary) =
            generate_exploit_with(&poc, &code_hex, &args.out, args.fork, &params)
                .map_err(|e| format!("exploit generation / forge test failed: {e}"))?;
        println!("forge test PASS: {}", dir.display());
        println!("{summary}");
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_bench(args: BenchArgs) -> Result<ExitCode, String> {
    let bundle = match (&args.shard, &args.code) {
        (Some(sp), _) => AnalysisBundle::from_lep_file(sp)
            .map_err(|e| format!("failed to load shard {}: {e}", sp.display()))?,
        (None, Some(cp)) => AnalysisBundle::from_runtime_hex_file(cp)
            .map_err(|e| format!("failed to load code {}: {e}", cp.display()))?,
        (None, None) => {
            return Err("bench requires --code <bytecode.hex> or --shard <file.lep>".into());
        }
    };

    let unit = &bundle.contracts[0];
    let victim = Address::from(DEFAULT_CONTRACT_ADDR);
    let sel = unit
        .program
        .entries()
        .keys()
        .filter_map(|k| loom_fuzz_bridge::parse_selector_key(k).map(u32::from_be_bytes))
        .next()
        .unwrap_or(FALLBACK_SELECTOR);

    let target_pcs = vec![u32::MAX - 1]; // unreachable target so full run budget executes!
    let guidance = Arc::new(build_fast_guidance_from_cfg(
        &unit.cfg,
        unit.runtime_code(),
        victim,
        victim,
        sel,
        &target_pcs,
    ));
    let raw_graph = RawDepGraph::new();
    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::copy_from_slice(unit.runtime_code()),
        selector: sel,
        target_pcs,
        static_dict: Vec::new(),
        callers: vec![Address::from(DEFAULT_CALLER_ADDR)],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };

    let job_counts: Vec<usize> = args
        .jobs
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| format!("invalid --jobs entry: {s:?}"))
        })
        .collect::<Result<_, _>>()?;

    println!(
        "Benchmarking {} bytes (selector 0x{sel:08x}, {} runs per config):",
        unit.runtime_code().len(),
        args.runs
    );
    for jobs in job_counts {
        let cfg = EngineConfig {
            seed: args.seed,
            max_runs: args.runs,
            time_budget: Duration::from_secs(60),
            max_steps: 1,
            jobs: jobs.max(1),
            ..EngineConfig::default()
        };
        let rep = run_campaign(
            &cfg,
            &target,
            Some(guidance.clone()),
            &raw_graph,
            &[],
            &[],
            |_, _| OracleDecision::DegenerateArrival,
        );
        println!(
            "  jobs={:<2} | {:>8} runs in {:>7.2} ms | {:>10.0} exec/s",
            jobs.max(1),
            rep.runs_completed,
            rep.elapsed.as_secs_f64() * 1000.0,
            rep.execs_per_sec
        );
    }

    Ok(ExitCode::SUCCESS)
}
