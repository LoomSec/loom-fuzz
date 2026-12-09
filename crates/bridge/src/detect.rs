//! In-process LoomQL vulnerability detection across all 23 `loom-evm/packs/detect/*.lq`
//! packs (plus custom packs), enriching every row with exact `ep::Graph` nodes, PCs,
//! effect arguments, structured `Term` dominating guards, and WPDS `--explain` guards.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use loom_evm::ep::graph::views::{dominating_guards, entry_nodes, helper_nodes};
use loom_evm::ep::graph::{Graph, GuardId, Node, NodeId, NodeOp};
use loom_evm::ep::model::EffectKind;
use loom_evm::ep::render::term_text;
use loom_evm::ep::Program as EpProgram;
use loom_evm::lq::{
    expand_includes, min_contracts_required, run_with_config, QueryConfig, QueryStatus,
    RowExplanation,
};
use loom_evm::reason::Completeness;
use loom_evm::rpc::StorageSnapshot;
use loom_evm::term::model::Term;
use serde::{Deserialize, Serialize};

use crate::callgraph::reachable_entries;
use crate::error::BridgeError;
use crate::icfg::{format_selector, parse_selector_key};
use crate::loader::AnalysisBundle;

/// All 23 built-in vulnerability families in `loom-evm/packs/detect/`, plus custom packs.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulnFamily {
    AccessControl,
    ArbitraryCall,
    ArbitraryDelegatecall,
    CalldataTailSender,
    CredentialNotBound,
    CrossContractAuth,
    DivisionSafety,
    DoubleStateUpdate,
    FixedConfigPrice,
    LockExpiry,
    NominalAccounting,
    OwnFundsPayment,
    PrecisionLoss,
    PredictableRandomness,
    ReadOnlyReentrancy,
    Reentrancy,
    RewardCheckpointTransfer,
    SignatureValidation,
    Slippage,
    SpotPrice,
    StaleOracle,
    TokenHookPairSync,
    UncheckedCall,
    Custom(String),
}

impl VulnFamily {
    /// All 23 built-in detector families in deterministic order.
    pub fn all() -> Vec<Self> {
        vec![
            Self::AccessControl,
            Self::ArbitraryCall,
            Self::ArbitraryDelegatecall,
            Self::CalldataTailSender,
            Self::CredentialNotBound,
            Self::CrossContractAuth,
            Self::DivisionSafety,
            Self::DoubleStateUpdate,
            Self::FixedConfigPrice,
            Self::LockExpiry,
            Self::NominalAccounting,
            Self::OwnFundsPayment,
            Self::PrecisionLoss,
            Self::PredictableRandomness,
            Self::ReadOnlyReentrancy,
            Self::Reentrancy,
            Self::RewardCheckpointTransfer,
            Self::SignatureValidation,
            Self::Slippage,
            Self::SpotPrice,
            Self::StaleOracle,
            Self::TokenHookPairSync,
            Self::UncheckedCall,
        ]
    }

    /// Corresponding `.lq` filename under `loom-evm/packs/detect/`.
    pub fn pack_filename(&self) -> Option<&'static str> {
        Some(match self {
            Self::AccessControl => "access_control.lq",
            Self::ArbitraryCall => "arbitrary_call.lq",
            Self::ArbitraryDelegatecall => "arbitrary_delegatecall.lq",
            Self::CalldataTailSender => "calldata_tail_sender.lq",
            Self::CredentialNotBound => "credential_not_bound.lq",
            Self::CrossContractAuth => "cross_contract_auth.lq",
            Self::DivisionSafety => "division_safety.lq",
            Self::DoubleStateUpdate => "double_state_update.lq",
            Self::FixedConfigPrice => "fixed_config_price.lq",
            Self::LockExpiry => "lock_expiry.lq",
            Self::NominalAccounting => "nominal_accounting.lq",
            Self::OwnFundsPayment => "own_funds_payment.lq",
            Self::PrecisionLoss => "precision_loss.lq",
            Self::PredictableRandomness => "predictable_randomness.lq",
            Self::ReadOnlyReentrancy => "read_only_reentrancy.lq",
            Self::Reentrancy => "reentrancy.lq",
            Self::RewardCheckpointTransfer => "reward_checkpoint_transfer.lq",
            Self::SignatureValidation => "signature_validation.lq",
            Self::Slippage => "slippage.lq",
            Self::SpotPrice => "spot_price.lq",
            Self::StaleOracle => "stale_oracle.lq",
            Self::TokenHookPairSync => "token_hook_pair_sync.lq",
            Self::UncheckedCall => "unchecked_call.lq",
            Self::Custom(_) => return None,
        })
    }

    /// Maps a LoomQL `.query` predicate name back to its [`VulnFamily`].
    pub fn from_predicate(pred: &str) -> Self {
        match pred {
            "vuln_access_control"
            | "vuln_erc20_allowance_bypass"
            | "vuln_privileged_balance_override"
            | "vuln_third_party_allowance_override" => Self::AccessControl,
            "vuln_arbitrary_call_target" => Self::ArbitraryCall,
            "vuln_arbitrary_delegatecall" => Self::ArbitraryDelegatecall,
            "vuln_calldata_tail_sender" => Self::CalldataTailSender,
            "vuln_credential_not_bound" => Self::CredentialNotBound,
            "vuln_cross_contract_auth" => Self::CrossContractAuth,
            "vuln_unchecked_denominator" => Self::DivisionSafety,
            "vuln_double_state_update" => Self::DoubleStateUpdate,
            "vuln_fixed_config_price" => Self::FixedConfigPrice,
            "vuln_stale_lock_expiry" => Self::LockExpiry,
            "vuln_nominal_accounting" => Self::NominalAccounting,
            "vuln_own_funds_payment" => Self::OwnFundsPayment,
            "vuln_precision_loss" => Self::PrecisionLoss,
            "vuln_predictable_randomness" => Self::PredictableRandomness,
            "vuln_ror" => Self::ReadOnlyReentrancy,
            "vuln_reentrancy_cei"
            | "vuln_callback_consistency"
            | "vuln_callback_authorization"
            | "vuln_eth_reentrancy" => Self::Reentrancy,
            "vuln_no_checkpoint_transfer" => Self::RewardCheckpointTransfer,
            "vuln_signature_zero" | "vuln_signature_not_bound" | "vuln_signature_replay" => {
                Self::SignatureValidation
            }
            "vuln_slippage" => Self::Slippage,
            "vuln_spot" => Self::SpotPrice,
            "vuln_stale_oracle" => Self::StaleOracle,
            "vuln_token_hook_pair_sync" => Self::TokenHookPairSync,
            "vuln_unchecked_call" => Self::UncheckedCall,
            other => Self::Custom(other.to_string()),
        }
    }

    /// Parses a family name or pack stem (e.g. `"arbitrary_call"`, `"reentrancy"`).
    pub fn from_name(name: &str) -> Option<Self> {
        let key = name.trim().strip_suffix(".lq").unwrap_or(name.trim());
        match key {
            "access_control" => Some(Self::AccessControl),
            "arbitrary_call" => Some(Self::ArbitraryCall),
            "arbitrary_delegatecall" => Some(Self::ArbitraryDelegatecall),
            "calldata_tail_sender" => Some(Self::CalldataTailSender),
            "credential_not_bound" => Some(Self::CredentialNotBound),
            "cross_contract_auth" => Some(Self::CrossContractAuth),
            "division_safety" => Some(Self::DivisionSafety),
            "double_state_update" => Some(Self::DoubleStateUpdate),
            "fixed_config_price" => Some(Self::FixedConfigPrice),
            "lock_expiry" => Some(Self::LockExpiry),
            "nominal_accounting" => Some(Self::NominalAccounting),
            "own_funds_payment" => Some(Self::OwnFundsPayment),
            "precision_loss" => Some(Self::PrecisionLoss),
            "predictable_randomness" => Some(Self::PredictableRandomness),
            "read_only_reentrancy" | "ror" => Some(Self::ReadOnlyReentrancy),
            "reentrancy" => Some(Self::Reentrancy),
            "reward_checkpoint_transfer" => Some(Self::RewardCheckpointTransfer),
            "signature_validation" => Some(Self::SignatureValidation),
            "slippage" => Some(Self::Slippage),
            "spot_price" => Some(Self::SpotPrice),
            "stale_oracle" => Some(Self::StaleOracle),
            "token_hook_pair_sync" => Some(Self::TokenHookPairSync),
            "unchecked_call" => Some(Self::UncheckedCall),
            _ => None,
        }
    }
}

/// One dominating guard resolved to a structured `loom_evm::term::model::Term`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GuardConstraint {
    pub guard_id: u32,
    pub pc: u32,
    pub cond: Term,
    pub polarity: bool,
    pub rendered: String,
}

/// Concrete program location and effect metadata for a hit site.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TargetSite {
    /// Static `NodeId` in `ep::Graph` (if matched uniquely or first matching node).
    pub node_id: Option<u32>,
    /// Raw LoomQL node rendering (e.g. `"n42@0x1a4"`).
    pub raw_node: String,
    /// Exact bytecode PC of the sink/effect.
    pub pc: u32,
    /// Human-readable opcode description from `--explain` or `EffectKind`.
    pub op: Option<String>,
    /// Resolved `EffectKind` when the site is an `ep::Graph` effect node.
    pub effect_kind: Option<EffectKind>,
    /// Effect arguments (`"target"`, `"value"`, `"input"`, `"slot"`, `"new"`, ...).
    pub effect_args: BTreeMap<String, Term>,
}

/// One structured vulnerability hit returned by LoomQL detection.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    /// Contract index in [`AnalysisBundle::contracts`].
    pub contract: u32,
    /// Contract 20-byte address (all zeros when unbound).
    pub address: [u8; 20],
    /// External 4-byte selector (`None` for fallback/receive).
    pub selector: Option<[u8; 4]>,
    /// Function display name from LoomQL (e.g. `"0xdeadbeef"` or `"fallback"`).
    pub func_display: String,
    /// Vulnerability family.
    pub family: VulnFamily,
    /// Exact LoomQL query predicate that fired.
    pub predicate: String,
    /// Primary target site (exact PC, node, effect kind & args).
    pub target: TargetSite,
    /// Additional node sites present in multi-node predicates (e.g. `reentrancy_cei(call, write)`).
    pub secondary_sites: Vec<TargetSite>,
    /// Structured dominating guards extracted from `ep::Graph` (resolved `Term`s).
    pub dominating_guards: Vec<GuardConstraint>,
    /// WPDS/ROBDD interprocedural dominating guard strings from LoomQL `--explain`.
    pub explain_guards: Vec<String>,
    /// Full raw LoomQL row strings.
    pub raw_row: Vec<String>,
}

/// Configuration for [`detect_bundle`].
#[derive(Clone, Debug)]
pub struct DetectOptions {
    /// Path to `loom-evm/packs/detect/`. Auto-discovered if not overridden.
    pub packs_dir: PathBuf,
    /// Built-in families to run. Empty = all 23 built-in packs.
    pub families: Vec<VulnFamily>,
    /// Additional `.lq` pack files to evaluate.
    pub custom_pack_paths: Vec<PathBuf>,
    /// Inline `(label, expanded_or_raw_lq_source)` packs.
    pub custom_pack_sources: Vec<(String, String)>,
    /// LoomQL fuel budget (`u64::MAX` = unbounded).
    pub fuel: u64,
    /// Optional on-chain `W_0` storage snapshot (`loom_evm::rpc::StorageSnapshot`).
    pub grounding_snapshot: Option<StorageSnapshot>,
    /// Optional Tier-3 interface-fingerprint candidate cap (`0` = disabled).
    pub infer_max_candidates: usize,
}

impl Default for DetectOptions {
    fn default() -> Self {
        Self {
            packs_dir: default_packs_dir(),
            families: Vec::new(),
            custom_pack_paths: Vec::new(),
            custom_pack_sources: Vec::new(),
            fuel: u64::MAX,
            grounding_snapshot: None,
            infer_max_candidates: 0,
        }
    }
}

impl DetectOptions {
    /// Creates options running only the specified vulnerability families.
    pub fn with_families(families: Vec<VulnFamily>) -> Self {
        Self {
            families,
            ..Self::default()
        }
    }
}

/// Aggregated detection output with formal `Completeness` certificate.
#[derive(Clone, Debug)]
pub struct DetectionReport {
    pub hits: Vec<Hit>,
    pub completeness: Completeness,
    pub truncated: bool,
    pub status: QueryStatus,
}

/// Resolves the default `loom-evm/packs/detect` directory via `LOOM_PACKS_DIR` or
/// relative to `CARGO_MANIFEST_DIR` (`../../../loom-evm/packs/detect`).
pub fn default_packs_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("LOOM_PACKS_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("detect").is_dir() {
            return p.join("detect");
        }
        return p;
    }
    let candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../loom-evm/packs/detect");
    if candidate.is_dir() {
        return candidate;
    }
    PathBuf::from("packs/detect")
}

/// Pre-resolution hit filter applied BEFORE expensive `ep::Graph` dominating-guard
/// materialization and `ReducedProduct` saturation (eliminates prep timeouts on huge shards).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HitFilter {
    /// Restrict hits to these 4-byte selectors (`None` = all selectors).
    pub selectors: Option<BTreeSet<[u8; 4]>>,
    /// Restrict detection to these vulnerability families (`None` = use `DetectOptions.families`).
    pub families: Option<BTreeSet<VulnFamily>>,
    /// Deduplicate hits on `(contract, family, selector, target.pc)` before resolving guards.
    pub deduplicate: bool,
    /// Skip internal `helper@...` rows and `selector.is_none()` rows when contract has no fallback.
    pub skip_uncallable_helpers: bool,
    /// Expand `selectors` through inter-contract `CallGraphClosure` (`DELEGATECALL`/`CALL`).
    pub call_graph_closure: bool,
}

impl Default for HitFilter {
    fn default() -> Self {
        Self {
            selectors: None,
            families: None,
            deduplicate: true,
            skip_uncallable_helpers: true,
            call_graph_closure: true,
        }
    }
}

impl HitFilter {
    /// Unfiltered filter preserving full backwards compatibility for [`detect_bundle`].
    pub fn unfiltered() -> Self {
        Self {
            selectors: None,
            families: None,
            deduplicate: false,
            skip_uncallable_helpers: false,
            call_graph_closure: false,
        }
    }
}

/// Runs LoomQL detection packs in-process over an [`AnalysisBundle`] and returns
/// enriched [`Hit`] records with exact PCs, effect terms, and dominating guards.
pub fn detect_bundle(
    bundle: &AnalysisBundle,
    opts: &DetectOptions,
) -> Result<DetectionReport, BridgeError> {
    detect_bundle_filtered(bundle, opts, &HitFilter::unfiltered())
}

/// Runs LoomQL detection with pre-resolution [`HitFilter`] pruning, call-graph closure,
/// and memoized `ep::Graph` guard resolution.
pub fn detect_bundle_filtered(
    bundle: &AnalysisBundle,
    opts: &DetectOptions,
    filter: &HitFilter,
) -> Result<DetectionReport, BridgeError> {
    let mut pack_jobs: Vec<(String, String)> = Vec::new();

    let mut families = if let Some(ref fset) = filter.families {
        fset.iter().cloned().collect()
    } else if opts.families.is_empty()
        && opts.custom_pack_paths.is_empty()
        && opts.custom_pack_sources.is_empty()
    {
        VulnFamily::all()
    } else {
        opts.families.clone()
    };
    if let Some(ref fset) = filter.families {
        families.retain(|f| fset.contains(f));
    }

    for fam in &families {
        let Some(filename) = fam.pack_filename() else {
            continue;
        };
        let path = opts.packs_dir.join(filename);
        let expanded = load_and_expand_pack(&path)?;
        pack_jobs.push((filename.to_string(), expanded));
    }

    for path in &opts.custom_pack_paths {
        let expanded = load_and_expand_pack(path)?;
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("custom.lq")
            .to_string();
        pack_jobs.push((label, expanded));
    }

    for (label, src) in &opts.custom_pack_sources {
        let expanded = expand_includes(src, &opts.packs_dir, &mut Vec::new())
            .map_err(BridgeError::InvalidPack)?;
        pack_jobs.push((label.clone(), expanded));
    }

    // Compute inter-contract reachability closure when `selectors` + `call_graph_closure` are active.
    let closure_allowed: Option<BTreeSet<(u32, Option<[u8; 4]>)>> =
        if let Some(ref sels) = filter.selectors {
            if filter.call_graph_closure && bundle.contracts.len() > 1 {
                let mut roots = Vec::new();
                for unit in &bundle.contracts {
                    for &sel in sels {
                        roots.push((unit.index, Some(sel)));
                    }
                }
                Some(reachable_entries(bundle, &roots).reachable)
            } else {
                None
            }
        } else {
            None
        };

    // Precompute which contracts actually define a fallback/receive entry.
    let contract_has_fallback: Vec<bool> = bundle
        .contracts
        .iter()
        .map(|u| {
            u.program
                .graph()
                .entries
                .keys()
                .any(|k| parse_selector_key(k).is_none())
        })
        .collect();

    let program_refs = bundle.program_refs();
    let bindings = bundle.bindings();

    let mut all_hits = Vec::new();
    let mut completeness = Completeness::Exact;
    let mut truncated = false;
    let mut worst_status = QueryStatus::Complete;
    let mut seen_dedup: BTreeSet<(u32, VulnFamily, Option<[u8; 4]>, u32)> = BTreeSet::new();
    type SiteCache = BTreeMap<(u32, Option<[u8; 4]>, u32), (TargetSite, Vec<GuardConstraint>)>;
    let mut site_cache: SiteCache = BTreeMap::new();

    for (_label, source) in &pack_jobs {
        if let Ok(min_c) = min_contracts_required(source) {
            if bundle.contracts.len() < min_c {
                continue;
            }
        }
        let output = run_with_config(
            source,
            &program_refs,
            &bindings,
            &bundle.links,
            QueryConfig {
                fuel: opts.fuel,
                explain: true,
                grounding_snapshot: opts.grounding_snapshot.as_ref(),
                infer_max_candidates: opts.infer_max_candidates,
                corpus_loaded: 0,
            },
        )
        .map_err(BridgeError::LoomQl)?;

        completeness.merge(&output.completeness);
        truncated |= output.truncated;
        worst_status = merge_status(worst_status, output.status);

        for qres in output.queries {
            let family = VulnFamily::from_predicate(&qres.predicate);
            if let Some(ref fset) = filter.families {
                if !fset.contains(&family) {
                    continue;
                }
            }
            for (idx, row) in qres.rows.iter().enumerate() {
                let explanation = qres.explanations.get(idx);
                let contract: u32 = row.first().and_then(|s| s.parse().ok()).unwrap_or(0);
                if contract as usize >= bundle.contracts.len() {
                    continue;
                }
                let func_display = explanation
                    .and_then(|e| e.func.as_deref())
                    .or_else(|| row.get(1).map(String::as_str))
                    .unwrap_or("fallback");
                let selector = parse_selector_key(func_display);

                if filter.skip_uncallable_helpers {
                    if func_display.starts_with("helper@") {
                        continue;
                    }
                    if selector.is_none() && !contract_has_fallback[contract as usize] {
                        continue;
                    }
                }

                if let Some(ref allowed_pairs) = closure_allowed {
                    if !allowed_pairs.contains(&(contract, selector)) {
                        continue;
                    }
                } else if let Some(ref sels) = filter.selectors {
                    match selector {
                        Some(sel) if sels.contains(&sel) => {}
                        _ => continue,
                    }
                }

                let primary_pc = row
                    .iter()
                    .find_map(|c| parse_node_pc(c))
                    .or_else(|| {
                        explanation
                            .and_then(|e| e.node.as_deref())
                            .and_then(parse_node_pc)
                    })
                    .unwrap_or(0);

                if filter.deduplicate
                    && !seen_dedup.insert((contract, family.clone(), selector, primary_pc))
                {
                    continue;
                }

                if let Some(hit) = build_hit_cached(
                    bundle,
                    &family,
                    &qres.predicate,
                    row,
                    explanation,
                    &mut site_cache,
                ) {
                    all_hits.push(hit);
                }
            }
        }
    }

    // Deterministic order and deduplication on (contract, selector, family, predicate, target.pc).
    all_hits.sort_by(|a, b| {
        (
            a.contract,
            a.selector,
            &a.family,
            &a.predicate,
            a.target.pc,
            &a.target.raw_node,
        )
            .cmp(&(
                b.contract,
                b.selector,
                &b.family,
                &b.predicate,
                b.target.pc,
                &b.target.raw_node,
            ))
    });
    all_hits.dedup_by(|a, b| {
        a.contract == b.contract
            && a.selector == b.selector
            && a.family == b.family
            && a.predicate == b.predicate
            && a.target.pc == b.target.pc
            && a.target.raw_node == b.target.raw_node
    });

    Ok(DetectionReport {
        hits: all_hits,
        completeness,
        truncated,
        status: worst_status,
    })
}

/// Runs an arbitrary inline LoomQL query over an [`AnalysisBundle`].
pub fn run_custom_query(
    bundle: &AnalysisBundle,
    source: &str,
    base_dir: Option<&Path>,
    explain: bool,
    fuel: u64,
) -> Result<loom_evm::lq::Output, BridgeError> {
    let base = base_dir.unwrap_or_else(|| Path::new("."));
    let expanded =
        expand_includes(source, base, &mut Vec::new()).map_err(BridgeError::InvalidPack)?;
    let program_refs = bundle.program_refs();
    let bindings = bundle.bindings();
    run_with_config(
        &expanded,
        &program_refs,
        &bindings,
        &bundle.links,
        QueryConfig {
            fuel,
            explain,
            ..Default::default()
        },
    )
    .map_err(BridgeError::LoomQl)
}

fn load_and_expand_pack(path: &Path) -> Result<String, BridgeError> {
    let text = fs::read_to_string(path).map_err(|e| BridgeError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    expand_includes(&text, base, &mut Vec::new()).map_err(BridgeError::InvalidPack)
}

fn merge_status(a: QueryStatus, b: QueryStatus) -> QueryStatus {
    fn rank(s: QueryStatus) -> u8 {
        match s {
            QueryStatus::Complete => 0,
            QueryStatus::Partial => 1,
            QueryStatus::Timeout => 2,
            QueryStatus::ResourceExceeded => 3,
        }
    }
    if rank(b) > rank(a) {
        b
    } else {
        a
    }
}

type SiteCache = BTreeMap<(u32, Option<[u8; 4]>, u32), (TargetSite, Vec<GuardConstraint>)>;

fn build_hit_cached(
    bundle: &AnalysisBundle,
    family: &VulnFamily,
    predicate: &str,
    row: &[String],
    explanation: Option<&RowExplanation>,
    cache: &mut SiteCache,
) -> Option<Hit> {
    // Parse contract index from col 0 (all standard LoomQL detect predicates start with contract).
    let contract: u32 = row.first().and_then(|s| s.parse().ok()).unwrap_or(0);
    let unit = bundle.contract(contract)?;

    // Resolve function string from explanation or col 1.
    let func_display = explanation
        .and_then(|e| e.func.clone())
        .or_else(|| row.get(1).cloned())
        .unwrap_or_else(|| "fallback".to_string());
    let selector = parse_selector_key(&func_display);

    // Collect all node cells ("n<id>@0x<pc>") across the row.
    let mut node_cells: Vec<(String, u32)> = Vec::new();
    for cell in row {
        if let Some(pc) = parse_node_pc(cell) {
            node_cells.push((cell.clone(), pc));
        }
    }
    if node_cells.is_empty() {
        if let Some(exp_node) = explanation.and_then(|e| e.node.as_deref()) {
            if let Some(pc) = parse_node_pc(exp_node) {
                node_cells.push((exp_node.to_string(), pc));
            }
        }
    }

    // Primary site: first node cell (or entry PC 0 for function-only predicates like `vuln_ror`).
    let (primary_raw, primary_pc) = node_cells
        .first()
        .cloned()
        .unwrap_or_else(|| (String::new(), 0));

    let primary_op = explanation.and_then(|e| e.op.clone());
    let (mut target, mut dominating_guards) = cache
        .entry((contract, selector, primary_pc))
        .or_insert_with(|| {
            resolve_site_and_guards(
                &unit.program,
                selector,
                &func_display,
                primary_raw.clone(),
                primary_pc,
                primary_op.clone(),
            )
        })
        .clone();
    target.raw_node = primary_raw;
    if primary_op.is_some() {
        target.op = primary_op;
    }

    let mut secondary_sites = Vec::new();
    for (raw, pc) in node_cells.into_iter().skip(1) {
        let (mut site, _) = cache
            .entry((contract, selector, pc))
            .or_insert_with(|| {
                resolve_site_and_guards(&unit.program, selector, &func_display, raw.clone(), pc, None)
            })
            .clone();
        site.raw_node = raw;
        secondary_sites.push(site);
    }

    // Deduplicate guards deterministically by (pc, polarity, guard_id).
    dominating_guards.sort_by_key(|g| (g.pc, g.polarity, g.guard_id));
    dominating_guards.dedup_by(|a, b| a.guard_id == b.guard_id && a.polarity == b.polarity);

    let explain_guards = explanation
        .map(|e| e.dominating_guards.clone())
        .unwrap_or_default();

    Some(Hit {
        contract,
        address: unit.address,
        selector,
        func_display,
        family: family.clone(),
        predicate: predicate.to_string(),
        target,
        secondary_sites,
        dominating_guards,
        explain_guards,
        raw_row: row.to_vec(),
    })
}

/// Parses a LoomQL rendered node `"n142@0x4a8"` -> `Some(0x4a8)`.
pub fn parse_node_pc(cell: &str) -> Option<u32> {
    let rest = cell.strip_prefix('n')?;
    let (_, pc_str) = rest.split_once('@')?;
    let hex = pc_str
        .strip_prefix("0x")
        .or_else(|| pc_str.strip_prefix("0X"))?;
    u32::from_str_radix(hex, 16).ok()
}

/// Resolves a target `(selector, pc)` against `ep::Program::graph()`, returning
/// the enriched [`TargetSite`] and all structured [`GuardConstraint`]s dominating it
/// (combining direct entry guards and helper call-site guards when the sink lives in a helper).
fn resolve_site_and_guards(
    program: &EpProgram,
    selector: Option<[u8; 4]>,
    func_display: &str,
    raw_node: String,
    pc: u32,
    explain_op: Option<String>,
) -> (TargetSite, Vec<GuardConstraint>) {
    let graph = program.graph();
    let entry_key = resolve_entry_key(graph, selector, func_display);

    // 1. Try finding the node directly inside the entry's reachable regions.
    let mut matched_node: Option<&Node> = None;
    let mut guard_pairs: BTreeSet<(GuardId, bool)> = BTreeSet::new();

    if let Some(ekey) = entry_key.as_deref() {
        let nodes = entry_nodes(graph, ekey);
        if let Some(n) = select_best_node_at_pc(&nodes, pc) {
            matched_node = Some(n);
            guard_pairs.extend(dominating_guards(graph, n.id));
        } else {
            // 2. Sink may reside inside an applied helper region called from `ekey`.
            if let Some((helper_node, call_sites)) = find_node_in_applied_helpers(graph, &nodes, pc)
            {
                matched_node = Some(helper_node);
                guard_pairs.extend(dominating_guards(graph, helper_node.id));
                // Intersect guards across all call sites in the entry that invoke this helper.
                let mut call_guards: Option<BTreeSet<(GuardId, bool)>> = None;
                for site_id in call_sites {
                    let g = dominating_guards(graph, site_id);
                    call_guards = Some(match call_guards {
                        None => g,
                        Some(prev) => prev.intersection(&g).copied().collect(),
                    });
                }
                if let Some(cg) = call_guards {
                    guard_pairs.extend(cg);
                }
            }
        }
    }

    // 3. Fallback: scan all graph nodes at `pc` if entry key wasn't found.
    if matched_node.is_none() && pc > 0 {
        let all: Vec<&Node> = graph.nodes.values().collect();
        if let Some(n) = select_best_node_at_pc(&all, pc) {
            matched_node = Some(n);
            guard_pairs.extend(dominating_guards(graph, n.id));
        }
    }

    let (node_id, effect_kind, effect_args, fallback_op) = match matched_node {
        Some(node) => match &node.op {
            NodeOp::Effect { kind, args, .. } => {
                let resolved_args = args
                    .iter()
                    .map(|(k, t)| (k.clone(), resolve_term_shallow(graph, t)))
                    .collect();
                (
                    Some(node.id.0),
                    Some(*kind),
                    resolved_args,
                    Some(format!("{kind:?} @ {pc:#x}").to_ascii_lowercase()),
                )
            }
            NodeOp::Read { slot, .. } => {
                let mut map = BTreeMap::new();
                map.insert("slot".to_string(), resolve_term_shallow(graph, slot));
                (Some(node.id.0), None, map, Some(format!("sload @ {pc:#x}")))
            }
            _ => (Some(node.id.0), None, BTreeMap::new(), None),
        },
        None => (None, None, BTreeMap::new(), None),
    };

    let mut guards = Vec::with_capacity(guard_pairs.len());
    for (gid, polarity) in guard_pairs {
        if let Some(gnode) = graph.guards.get(&gid) {
            let cond = resolve_term_shallow(graph, &gnode.cond);
            let rendered = format_guard_term(graph, &gnode.cond, polarity);
            guards.push(GuardConstraint {
                guard_id: gid.0,
                pc: gnode.site.pc,
                cond,
                polarity,
                rendered,
            });
        }
    }

    let site = TargetSite {
        node_id,
        raw_node,
        pc,
        op: explain_op.or(fallback_op),
        effect_kind,
        effect_args,
    };
    (site, guards)
}

fn resolve_entry_key(
    graph: &Graph,
    selector: Option<[u8; 4]>,
    func_display: &str,
) -> Option<String> {
    if graph.entries.contains_key(func_display) {
        return Some(func_display.to_string());
    }
    let formatted = format_selector(selector);
    if graph.entries.contains_key(&formatted) {
        return Some(formatted);
    }
    if selector.is_none() {
        for key in ["fallback", "receive", ""] {
            if graph.entries.contains_key(key) {
                return Some(key.to_string());
            }
        }
        // Any non-0x entry key
        for key in graph.entries.keys() {
            if parse_selector_key(key).is_none() {
                return Some(key.clone());
            }
        }
    }
    None
}

fn select_best_node_at_pc<'a>(nodes: &[&'a Node], pc: u32) -> Option<&'a Node> {
    let mut best: Option<&'a Node> = None;
    for &n in nodes {
        if n.site.pc != pc {
            continue;
        }
        // Prefer Effect nodes over Read/Decision/Join nodes sharing the same PC.
        let is_effect = matches!(n.op, NodeOp::Effect { .. });
        match best {
            None => best = Some(n),
            Some(prev) => {
                let prev_effect = matches!(prev.op, NodeOp::Effect { .. });
                if is_effect && !prev_effect {
                    best = Some(n);
                }
            }
        }
    }
    best
}

fn find_node_in_applied_helpers<'a>(
    graph: &'a Graph,
    entry_region_nodes: &[&'a Node],
    target_pc: u32,
) -> Option<(&'a Node, Vec<NodeId>)> {
    // BFS over helper callees reachable via `NodeOp::Apply`.
    let mut helper_callers: BTreeMap<u32, Vec<NodeId>> = BTreeMap::new();
    let mut queue: Vec<u32> = Vec::new();
    let mut visited_helpers: BTreeSet<u32> = BTreeSet::new();

    for &node in entry_region_nodes {
        if let NodeOp::Apply { application } = node.op {
            if let Some(app) = graph.applications.get(&application) {
                helper_callers.entry(app.callee).or_default().push(node.id);
                if visited_helpers.insert(app.callee) {
                    queue.push(app.callee);
                }
            }
        }
    }

    while let Some(callee) = queue.pop() {
        let hnodes = helper_nodes(graph, callee);
        if let Some(found) = select_best_node_at_pc(&hnodes, target_pc) {
            let callers = helper_callers.get(&callee).cloned().unwrap_or_default();
            return Some((found, callers));
        }
        for &hn in &hnodes {
            if let NodeOp::Apply { application } = hn.op {
                if let Some(app) = graph.applications.get(&application) {
                    if visited_helpers.insert(app.callee) {
                        let inherited = helper_callers.get(&callee).cloned().unwrap_or_default();
                        helper_callers
                            .entry(app.callee)
                            .or_default()
                            .extend(inherited);
                        queue.push(app.callee);
                    }
                }
            }
        }
    }
    None
}

/// Resolves top-level `Term::Ref` chain one or more hops so callers see the concrete operator.
pub(crate) fn resolve_term_shallow(graph: &Graph, term: &Term) -> Term {
    let mut current = term;
    let mut depth = 0;
    while let Term::Ref { id } = current {
        depth += 1;
        if depth > 32 {
            break;
        }
        match graph.terms.get(id) {
            Some(next) => current = next,
            None => break,
        }
    }
    current.clone()
}

fn format_guard_term(graph: &Graph, cond: &Term, polarity: bool) -> String {
    let text = match cond {
        Term::Ref { id } => term_text(graph, *id),
        _ => format!("{cond:?}"),
    };
    if polarity {
        text
    } else {
        format!("!({text})")
    }
}
