//! Deterministic PoC artifact (`poc.json`) serialization & deserialization.
//!
//! `loom-fuzz-oracle` stays decoupled from execution engines (`loom-fuzz-engine`): this module
//! builds, validates, digests, and round-trips [`Poc`] JSON artifacts so `cli` and `pocgen`
//! can replay witnesses and synthesize Foundry PoCs cleanly.

use std::collections::BTreeMap;
use std::fmt;

use loom_fuzz_bridge::detect::VulnFamily;
use serde::{Deserialize, Serialize};
use tiny_keccak::{Hasher, Keccak};

use crate::econ::{judge_econ, EconValuation};
use crate::family::Evidence;
use crate::trace::{
    addr_hex, bytes_hex, hex_addr, hex_bytes, hex_word, word_hex, CallKind, TxStep, WitnessTrace,
};
use crate::verdict::{HitReport, Verdict};

/// Schema identifier for v0.3 PoC JSON artifacts (strictly `loom-fuzz-poc@3`, no legacy compat).
pub const POC_FORMAT: &str = "loom-fuzz-poc@3";

/// Canonical `goal_kind` values for `loom-fuzz-poc@3`.
pub const GOAL_KIND_ECON: &str = "econ";
pub const GOAL_KIND_LOOM_HIT: &str = "loom_hit";

/// Typed error for PoC construction and validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleError {
    NotConfirmed { status: String },
    MissingTrace,
    EmptySteps,
    UnsupportedFormat { found: String, expected: &'static str },
    InvalidField { field: &'static str, reason: String },
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotConfirmed { status } => {
                write!(f, "cannot build PoC for non-confirmed verdict: {status}")
            }
            Self::MissingTrace => write!(f, "confirmed HitReport is missing WitnessTrace"),
            Self::EmptySteps => write!(f, "witness trace has zero transaction steps"),
            Self::UnsupportedFormat { found, expected } => {
                write!(f, "unsupported PoC format {found:?} (expected {expected:?})")
            }
            Self::InvalidField { field, reason } => write!(f, "invalid PoC field {field}: {reason}"),
        }
    }
}

impl std::error::Error for OracleError {}

/// Single transaction step in `poc.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocStep {
    pub target: String,
    pub caller: String,
    pub value: String,
    pub calldata: String,
    #[serde(default)]
    pub timestamp_delta: u64,
    #[serde(default)]
    pub block_delta: u64,
}

impl PocStep {
    pub fn from_tx_step(step: &TxStep) -> Self {
        Self {
            target: addr_hex(step.target),
            caller: addr_hex(step.caller),
            value: word_hex(step.value),
            calldata: bytes_hex(&step.calldata),
            timestamp_delta: step.timestamp_delta,
            block_delta: step.block_delta,
        }
    }

    pub fn to_tx_step(&self) -> Result<TxStep, OracleError> {
        Ok(TxStep {
            target: hex_addr(&self.target).map_err(|reason| OracleError::InvalidField {
                field: "steps[].target",
                reason,
            })?,
            caller: hex_addr(&self.caller).map_err(|reason| OracleError::InvalidField {
                field: "steps[].caller",
                reason,
            })?,
            value: hex_word(&self.value).map_err(|reason| OracleError::InvalidField {
                field: "steps[].value",
                reason,
            })?,
            calldata: hex_bytes(&self.calldata).map_err(|reason| OracleError::InvalidField {
                field: "steps[].calldata",
                reason,
            })?,
            timestamp_delta: self.timestamp_delta,
            block_delta: self.block_delta,
        })
    }
}

/// Optional fork metadata persisted in `poc.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocFork {
    pub rpc_url: String,
    pub block_number: u64,
    #[serde(default)]
    pub timestamp: u64,
}

/// Deployed harness/attacker contract etched into EVM state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocDeployment {
    pub address: String,
    pub runtime_hex: String,
}

/// Summary of an observed call recorded in `poc.json` (used by `pocgen` for asset inventory).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocCall {
    pub step_idx: usize,
    pub kind: CallKind,
    pub from: String,
    pub to: String,
    pub code_addr: String,
    pub pc: u32,
    pub value: String,
    pub input: String,
    pub success: bool,
}

/// Static hit metadata persisted in `poc.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocHitMeta {
    pub contract: u32,
    pub family: VulnFamily,
    pub predicate: String,
    pub func_display: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    pub target_node: String,
    pub target_pc: u32,
}

/// Concrete witness evidence persisted in `poc.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocEvidence {
    pub trigger_step: usize,
    pub target_pc: u32,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convicting_call: Option<PocCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convicting_write_slot: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluated_target: Option<String>,
    pub guards_verified: usize,
    pub guards_skipped: usize,
}

/// Configuration passed into [`build_poc`] / [`build_econ_poc`].
#[derive(Clone, Debug, Default)]
pub struct PocBuildOptions {
    pub seed: u64,
    pub max_runs: u64,
    pub time_budget_secs: u64,
    pub fork: Option<PocFork>,
    pub deployments: Vec<PocDeployment>,
    pub entry: Option<[u8; 20]>,
    pub poc_filename: String,
    /// `"econ"` or `"loom_hit"` (defaults to `"loom_hit"` for [`build_poc`], `"econ"` for [`build_econ_poc`]).
    pub goal_kind: String,
    /// Optional canonical `\lambda_{EVM}` witness skeleton source string.
    pub skeleton_lambda_evm: Option<String>,
    /// Optional net profit delta in wei (for `econ` or profit-enriched `loom_hit` witnesses).
    pub econ_delta_wei: Option<String>,
    /// Optional full liquidation-anchored [`EconValuation`] breakdown.
    pub econ_valuation: Option<EconValuation>,
}

/// Deterministic, self-contained v0.3 PoC JSON artifact (`loom-fuzz-poc@3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Poc {
    pub format: String,
    pub digest: String,
    pub verdict: String,
    /// Verification goal kind (`"econ"` | `"loom_hit"`).
    pub goal_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton_lambda_evm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub econ_delta_wei: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub econ_valuation: Option<EconValuation>,
    pub contract_addr: String,
    pub victim_code_addr: String,
    pub hit_meta: PocHitMeta,
    pub evidence: PocEvidence,
    pub steps: Vec<PocStep>,
    pub prestate: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<PocFork>,
    #[serde(default)]
    pub deployments: Vec<PocDeployment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    #[serde(default)]
    pub trace_calls: Vec<PocCall>,
    pub seed: u64,
    pub max_runs: u64,
    pub time_budget_secs: u64,
    pub replay_cmd: String,
}

impl Poc {
    /// Parses all [`PocStep`] entries into typed [`TxStep`]s.
    pub fn decode_steps(&self) -> Result<Vec<TxStep>, OracleError> {
        if self.format != POC_FORMAT {
            return Err(OracleError::UnsupportedFormat {
                found: self.format.clone(),
                expected: POC_FORMAT,
            });
        }
        if self.steps.is_empty() {
            return Err(OracleError::EmptySteps);
        }
        self.steps.iter().map(PocStep::to_tx_step).collect()
    }

    /// Parses the `prestate` map into raw `(slot, value)` 32-byte words.
    pub fn decode_prestate(&self) -> Result<BTreeMap<[u8; 32], [u8; 32]>, OracleError> {
        let mut out = BTreeMap::new();
        for (k, v) in &self.prestate {
            let slot = hex_word(k).map_err(|reason| OracleError::InvalidField {
                field: "prestate.key",
                reason,
            })?;
            let val = hex_word(v).map_err(|reason| OracleError::InvalidField {
                field: "prestate.value",
                reason,
            })?;
            out.insert(slot, val);
        }
        Ok(out)
    }

    /// Parses `contract_addr` into a 20-byte address.
    pub fn decode_contract_addr(&self) -> Result<[u8; 20], OracleError> {
        hex_addr(&self.contract_addr).map_err(|reason| OracleError::InvalidField {
            field: "contract_addr",
            reason,
        })
    }

    /// Parses `victim_code_addr` into a 20-byte address.
    pub fn decode_victim_code_addr(&self) -> Result<[u8; 20], OracleError> {
        hex_addr(&self.victim_code_addr).map_err(|reason| OracleError::InvalidField {
            field: "victim_code_addr",
            reason,
        })
    }
}

/// Computes a deterministic keccak-256 digest over `(contract_addr, victim_code_addr, target_pc, steps, prestate)`.
pub fn witness_digest(target_pc: u32, trace: &WitnessTrace) -> String {
    let mut hasher = Keccak::v256();
    hasher.update(&trace.contract_addr);
    hasher.update(&trace.victim_code_addr);
    hasher.update(&target_pc.to_be_bytes());
    hasher.update(&(trace.steps.len() as u64).to_be_bytes());
    for s in &trace.steps {
        hasher.update(&s.step.target);
        hasher.update(&s.step.caller);
        hasher.update(&s.step.value);
        hasher.update(&s.step.timestamp_delta.to_be_bytes());
        hasher.update(&s.step.block_delta.to_be_bytes());
        hasher.update(&(s.step.calldata.len() as u64).to_be_bytes());
        hasher.update(&s.step.calldata);
    }
    for (slot, val) in &trace.prestate {
        hasher.update(slot);
        hasher.update(val);
    }
    let mut out = [0u8; 32];
    hasher.finalize(&mut out);
    word_hex(out)
}

/// Builds a serializable [`Poc`] from a confirmed [`HitReport`].
pub fn build_poc(report: &HitReport, opts: &PocBuildOptions) -> Result<Poc, OracleError> {
    let evidence: &Evidence = match &report.verdict {
        Verdict::Confirmed { evidence } => evidence.as_ref(),
        other => {
            return Err(OracleError::NotConfirmed {
                status: other.status_str().to_string(),
            });
        }
    };
    let trace = report.trace.as_ref().ok_or(OracleError::MissingTrace)?;
    if trace.steps.is_empty() {
        return Err(OracleError::EmptySteps);
    }

    let steps: Vec<PocStep> = trace
        .steps
        .iter()
        .map(|s| PocStep::from_tx_step(&s.step))
        .collect();

    let prestate: BTreeMap<String, String> = trace
        .prestate
        .iter()
        .map(|(&k, &v)| (word_hex(k), word_hex(v)))
        .collect();

    let trace_calls: Vec<PocCall> = trace
        .steps
        .iter()
        .flat_map(|s| s.calls.iter())
        .map(|c| PocCall {
            step_idx: c.step_idx,
            kind: c.kind,
            from: addr_hex(c.from),
            to: addr_hex(c.to),
            code_addr: addr_hex(c.code_addr),
            pc: c.pc,
            value: word_hex(c.value),
            input: bytes_hex(&c.input),
            success: c.success,
        })
        .collect();

    let poc_evidence = PocEvidence {
        trigger_step: evidence.trigger_step,
        target_pc: evidence.target_pc,
        summary: evidence.summary.clone(),
        convicting_call: evidence.convicting_call.as_ref().map(|c| PocCall {
            step_idx: c.step_idx,
            kind: c.kind,
            from: addr_hex(c.from),
            to: addr_hex(c.to),
            code_addr: addr_hex(c.code_addr),
            pc: c.pc,
            value: word_hex(c.value),
            input: bytes_hex(&c.input),
            success: c.success,
        }),
        convicting_write_slot: evidence.convicting_write.as_ref().map(|w| word_hex(w.slot)),
        evaluated_target: evidence.evaluated_target.map(addr_hex),
        guards_verified: evidence.guards_verified,
        guards_skipped: evidence.guards_skipped,
    };

    let hit_meta = PocHitMeta {
        contract: report.hit.contract,
        family: report.hit.family.clone(),
        predicate: report.hit.predicate.clone(),
        func_display: report.hit.func_display.clone(),
        selector: report.hit.selector.map(|s| bytes_hex(&s)),
        target_node: report.hit.target.raw_node.clone(),
        target_pc: report.hit.target.pc,
    };

    let filename = if opts.poc_filename.is_empty() {
        "poc.json"
    } else {
        &opts.poc_filename
    };
    let replay_cmd = if prestate.is_empty() {
        format!("loom-fuzz replay {filename} --code <bytecode.hex>")
    } else {
        format!("loom-fuzz replay {filename} --code <bytecode.hex> --prestate <slots.json>")
    };

    let goal_kind = if opts.goal_kind.is_empty() {
        GOAL_KIND_LOOM_HIT.to_string()
    } else {
        opts.goal_kind.clone()
    };

    Ok(Poc {
        format: POC_FORMAT.to_string(),
        digest: witness_digest(report.hit.target.pc, trace),
        verdict: report.verdict.status_str().to_string(),
        goal_kind,
        skeleton_lambda_evm: opts.skeleton_lambda_evm.clone(),
        econ_delta_wei: opts.econ_delta_wei.clone(),
        econ_valuation: opts.econ_valuation.clone(),
        contract_addr: addr_hex(trace.contract_addr),
        victim_code_addr: addr_hex(trace.victim_code_addr),
        hit_meta,
        evidence: poc_evidence,
        steps,
        prestate,
        fork: opts.fork.clone(),
        deployments: opts.deployments.clone(),
        entry: opts.entry.map(addr_hex),
        trace_calls,
        seed: opts.seed,
        max_runs: opts.max_runs,
        time_budget_secs: opts.time_budget_secs,
        replay_cmd,
    })
}

/// Builds a serializable `loom-fuzz-poc@3` artifact directly from a verified economic
/// conservation violation (`goal_kind = "econ"`), fail-closed via [`judge_econ`].
pub fn build_econ_poc(
    val: &EconValuation,
    trace: &WitnessTrace,
    opts: &PocBuildOptions,
) -> Result<Poc, OracleError> {
    let verdict = judge_econ(val, trace);
    let evidence = match &verdict {
        Verdict::Confirmed { evidence } => evidence.as_ref(),
        other => {
            return Err(OracleError::NotConfirmed {
                status: format!("{}: {}", other.status_str(), other.reason()),
            });
        }
    };
    if trace.steps.is_empty() {
        return Err(OracleError::EmptySteps);
    }

    let steps: Vec<PocStep> = trace
        .steps
        .iter()
        .map(|s| PocStep::from_tx_step(&s.step))
        .collect();
    let prestate: BTreeMap<String, String> = trace
        .prestate
        .iter()
        .map(|(&k, &v)| (word_hex(k), word_hex(v)))
        .collect();
    let trace_calls: Vec<PocCall> = trace
        .steps
        .iter()
        .flat_map(|s| s.calls.iter())
        .map(|c| PocCall {
            step_idx: c.step_idx,
            kind: c.kind,
            from: addr_hex(c.from),
            to: addr_hex(c.to),
            code_addr: addr_hex(c.code_addr),
            pc: c.pc,
            value: word_hex(c.value),
            input: bytes_hex(&c.input),
            success: c.success,
        })
        .collect();

    let last_sel = trace.steps.last().and_then(|s| s.step.selector());
    let hit_meta = PocHitMeta {
        contract: 0,
        family: VulnFamily::Custom("econ".to_string()),
        predicate: "econ_conservation_violation".to_string(),
        func_display: last_sel
            .map(|s| bytes_hex(&s))
            .unwrap_or_else(|| "fallback".to_string()),
        selector: last_sel.map(|s| bytes_hex(&s)),
        target_node: "econ@terminal".to_string(),
        target_pc: 0,
    };

    let poc_evidence = PocEvidence {
        trigger_step: evidence.trigger_step,
        target_pc: 0,
        summary: evidence.summary.clone(),
        convicting_call: None,
        convicting_write_slot: None,
        evaluated_target: None,
        guards_verified: evidence.guards_verified,
        guards_skipped: 0,
    };

    let filename = if opts.poc_filename.is_empty() {
        "poc-econ.json"
    } else {
        &opts.poc_filename
    };
    let replay_cmd = format!("loom-fuzz replay {filename}");

    Ok(Poc {
        format: POC_FORMAT.to_string(),
        digest: witness_digest(0, trace),
        verdict: verdict.status_str().to_string(),
        goal_kind: GOAL_KIND_ECON.to_string(),
        skeleton_lambda_evm: opts.skeleton_lambda_evm.clone(),
        econ_delta_wei: Some(val.net_delta_wei.clone()),
        econ_valuation: Some(val.clone()),
        contract_addr: addr_hex(trace.contract_addr),
        victim_code_addr: addr_hex(trace.victim_code_addr),
        hit_meta,
        evidence: poc_evidence,
        steps,
        prestate,
        fork: opts.fork.clone(),
        deployments: opts.deployments.clone(),
        entry: opts.entry.map(addr_hex),
        trace_calls,
        seed: opts.seed,
        max_runs: opts.max_runs,
        time_budget_secs: opts.time_budget_secs,
        replay_cmd,
    })
}
