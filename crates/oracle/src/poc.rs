//! Deterministic `loom-fuzz-poc@4` artifact (`poc.json`) serialization & deserialization.
//!
//! Strictly enforces the sole universal economic conservation invariant `\varphi_{econ}`
//! (`\Delta\mathcal{V}_{net}(W_0 \to W_T) - C_{gas} > 0`) over committed execution traces
//! `(W_0 -> W_T)` from `loom-fuzz-fuzzer`.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use tiny_keccak::{Hasher, Keccak};

use crate::econ::{judge_econ, EconValuation};
use crate::trace::{
    addr_hex, bytes_hex, hex_addr, hex_bytes, hex_word, word_hex, CallKind, TxStep, WitnessTrace,
};
use crate::verdict::Verdict;

/// Schema identifier for v0.4 PoC JSON artifacts (`loom-fuzz-poc@4`).
pub const POC_FORMAT: &str = "loom-fuzz-poc@4";

/// Typed error for PoC construction and validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleError {
    NotConfirmed { status: String },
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
            Self::EmptySteps => write!(f, "witness trace has zero transaction steps"),
            Self::UnsupportedFormat { found, expected } => {
                write!(f, "unsupported PoC format {found:?} (expected {expected:?})")
            }
            Self::InvalidField { field, reason } => write!(f, "invalid PoC field {field}: {reason}"),
        }
    }
}

impl std::error::Error for OracleError {}

/// Single committed transaction step in `poc.json`.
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

/// Materialized router/callback contract etched into EVM state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocDeployment {
    pub address: String,
    pub runtime_hex: String,
}

/// Summary of an observed inner/router call recorded in `poc.json`.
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

/// Concrete economic witness evidence persisted in `poc.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocEvidence {
    pub trigger_step: usize,
    pub summary: String,
    pub steps_verified: usize,
}

/// Configuration passed into [`build_econ_poc`].
#[derive(Clone, Debug, Default)]
pub struct PocBuildOptions {
    pub seed: u64,
    pub fork: Option<PocFork>,
    pub deployments: Vec<PocDeployment>,
    pub poc_filename: String,
}

/// Deterministic, self-contained v0.4 PoC JSON artifact (`loom-fuzz-poc@4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Poc {
    pub format: String,
    pub digest: String,
    pub verdict: String,
    pub contract_addr: String,
    pub victim_code_addr: String,
    pub econ_delta_wei: String,
    pub econ_valuation: EconValuation,
    pub evidence: PocEvidence,
    pub steps: Vec<PocStep>,
    #[serde(default)]
    pub prestate: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<PocFork>,
    #[serde(default)]
    pub deployments: Vec<PocDeployment>,
    #[serde(default)]
    pub trace_calls: Vec<PocCall>,
    pub seed: u64,
    pub replay_cmd: String,
}

impl Poc {
    /// Parses all [`PocStep`] entries into typed [`TxStep`]s after validating `loom-fuzz-poc@4`.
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

/// Computes a deterministic keccak-256 digest over `(contract_addr, victim_code_addr, steps, prestate)`.
pub fn witness_digest(trace: &WitnessTrace) -> String {
    let mut hasher = Keccak::v256();
    hasher.update(&trace.contract_addr);
    hasher.update(&trace.victim_code_addr);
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

/// Builds a serializable `loom-fuzz-poc@4` artifact directly from a verified economic
/// conservation violation (`\varphi_{econ}`), fail-closed via [`judge_econ`].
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

    let poc_evidence = PocEvidence {
        trigger_step: evidence.trigger_step,
        summary: evidence.summary.clone(),
        steps_verified: evidence.steps_verified,
    };

    let filename = if opts.poc_filename.is_empty() {
        "poc.json"
    } else {
        &opts.poc_filename
    };
    let replay_cmd = format!("loom-fuzz replay {filename}");

    Ok(Poc {
        format: POC_FORMAT.to_string(),
        digest: witness_digest(trace),
        verdict: verdict.status_str().to_string(),
        contract_addr: addr_hex(trace.contract_addr),
        victim_code_addr: addr_hex(trace.victim_code_addr),
        econ_delta_wei: val.net_delta_wei.clone(),
        econ_valuation: val.clone(),
        evidence: poc_evidence,
        steps,
        prestate,
        fork: opts.fork.clone(),
        deployments: opts.deployments.clone(),
        trace_calls,
        seed: opts.seed,
        replay_cmd,
    })
}
