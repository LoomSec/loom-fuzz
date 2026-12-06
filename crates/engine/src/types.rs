//! Core data types shared across `vm`, `inspect`, `guide`, `solve`, `mutate`, and `sched`.

use alloy_primitives::{Address, Bytes, U256};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Duration;

/// Sentinel selector for fallback / receive / selector-less hits.
pub const FALLBACK_SELECTOR: u32 = u32::MAX;

/// Canonical storage-slot root for static & dynamic Read-After-Write (RAW) analysis.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum SlotRoot {
    /// Direct scalar storage slot `s`.
    Scalar(U256),
    /// Solidity mapping or dynamic array rooted at base slot `base` (`keccak256(k || base)`).
    Mapping(U256),
}

/// Typed ABI parameter descriptor (recovered from `loom_evm::sigdb` + `ep::Graph` offsets).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AbiType {
    Uint(u16),
    Int(u16),
    Address,
    Bool,
    BytesFixed(u8),
    Bytes,
    String,
    Array(Box<AbiType>),
    FixedArray(Box<AbiType>, usize),
    Tuple(Vec<AbiType>),
}

impl AbiType {
    /// Whether this type is ABI-dynamic (encoded via head offset pointer + tail payload).
    pub fn is_dynamic(&self) -> bool {
        match self {
            Self::Bytes | Self::String | Self::Array(_) => true,
            Self::FixedArray(inner, len) => *len > 0 && inner.is_dynamic(),
            Self::Tuple(elems) => elems.iter().any(Self::is_dynamic),
            _ => false,
        }
    }

    /// Number of 32-byte head slots occupied by this type.
    pub fn head_words(&self) -> usize {
        if self.is_dynamic() {
            return 1;
        }
        match self {
            Self::FixedArray(inner, len) => inner.head_words() * (*len),
            Self::Tuple(elems) => elems.iter().map(Self::head_words).sum(),
            _ => 1,
        }
    }
}

/// Typed ABI schema for one contract function selector.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AbiSchema {
    pub selector: u32,
    pub name: Option<String>,
    pub params: Vec<AbiType>,
    pub payable: bool,
}

impl AbiSchema {
    /// Fallback generic schema with `n` `uint256` head words when signature is unknown.
    pub fn unknown(selector: u32, head_words: usize) -> Self {
        Self {
            selector,
            name: None,
            params: vec![AbiType::Uint(256); head_words.max(1)],
            payable: true,
        }
    }
}

/// One concrete transaction step in a stateful call sequence.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct TxStep {
    pub target: Address,
    pub caller: Address,
    pub value: U256,
    pub calldata: Vec<u8>,
}

impl TxStep {
    /// Extracts the 4-byte function selector (or `FALLBACK_SELECTOR` if `< 4` bytes).
    #[inline]
    pub fn selector(&self) -> u32 {
        if self.calldata.len() >= 4 {
            u32::from_be_bytes([
                self.calldata[0],
                self.calldata[1],
                self.calldata[2],
                self.calldata[3],
            ])
        } else {
            FALLBACK_SELECTOR
        }
    }

    /// Number of 32-byte words after the 4-byte selector.
    #[inline]
    pub fn word_count(&self) -> usize {
        self.calldata.len().saturating_sub(4).div_ceil(32)
    }

    /// Reads the `idx`-th 32-byte argument word after the 4-byte selector (zero-padded).
    pub fn arg_word(&self, idx: usize) -> U256 {
        let start = 4 + idx * 32;
        if start >= self.calldata.len() {
            return U256::ZERO;
        }
        let mut buf = [0u8; 32];
        let avail = (self.calldata.len() - start).min(32);
        buf[..avail].copy_from_slice(&self.calldata[start..start + avail]);
        U256::from_be_bytes(buf)
    }

    /// Writes a 32-byte argument word at `idx` (extending calldata if needed).
    pub fn set_arg_word(&mut self, idx: usize, val: U256) {
        let start = 4 + idx * 32;
        if self.calldata.len() < start + 32 {
            self.calldata.resize(start + 32, 0);
        }
        self.calldata[start..start + 32].copy_from_slice(&val.to_be_bytes::<32>());
    }
}

/// Multi-transaction witness sequence.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct TxSequence {
    pub steps: Vec<TxStep>,
}

impl TxSequence {
    pub fn single(step: TxStep) -> Self {
        Self { steps: vec![step] }
    }
}

/// Deployment entry for an auxiliary contract (victim proxy/impl, attacker responder/forwarder).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Deployment {
    pub address: Address,
    pub runtime: Bytes,
    pub balance: U256,
}

/// Execution outcome of a single transaction step.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OutcomeKind {
    Return,
    Stop,
    SelfDestruct,
    Revert,
    OutOfGas,
    Invalid,
}

impl OutcomeKind {
    #[inline]
    pub fn is_success(self) -> bool {
        matches!(self, Self::Return | Self::Stop | Self::SelfDestruct)
    }
}

/// Kind of EVM call / create / selfdestruct effect captured by `DiagnosticInspector`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CallKind {
    Call,
    CallCode,
    DelegateCall,
    StaticCall,
    Create,
    Create2,
    SelfDestruct,
}

/// Rich call event captured on-demand by `DiagnosticInspector`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CallEvent {
    pub step: u32,
    pub depth: u16,
    pub kind: CallKind,
    /// Calling contract (storage context executing the CALL opcode).
    pub from: Address,
    /// Target storage/account address.
    pub to: Address,
    /// Executing bytecode address (differs from `to` on `DELEGATECALL`).
    pub code_addr: Address,
    pub value: U256,
    pub input: Vec<u8>,
    pub output: Vec<u8>,
    pub pc: Option<u32>,
    pub success: bool,
}

/// Storage write event captured on-demand (with exact pre-write `old_value`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StorageWriteEvent {
    pub step: u32,
    pub contract: Address,
    pub slot: U256,
    #[serde(default)]
    pub old_value: U256,
    pub value: U256,
    pub pc: u32,
}

/// Storage read (`SLOAD`) event captured on-demand for concrete oracle guard evaluation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StorageReadEvent {
    pub step: u32,
    pub contract: Address,
    pub slot: U256,
    pub value: U256,
}

/// Emitted EVM log captured on-demand.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LogEvent {
    pub step: u32,
    pub contract: Address,
    pub topics: Vec<U256>,
    pub data: Vec<u8>,
}

/// Return-value constraint observed when a `CALL`/`STATICCALL` return word flows into
/// a comparison (`EQ`/`LT`/`GT`/`SLT`/`SGT`) inside the victim frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReturnValueConstraint {
    pub pc: u32,
    pub callee: Address,
    pub selector: u32,
    pub word_offset: u16,
    /// EVM comparison opcode (`0x10`=LT, `0x11`=GT, `0x12`=SLT, `0x13`=SGT, `0x14`=EQ).
    pub opcode: u8,
    /// Concrete value returned by `callee` (possibly masked, e.g. `uint160`).
    pub observed: U256,
    /// Other operand of the comparison (e.g. expected storage word or address).
    pub expected: U256,
}

/// Full diagnostic witness trace (collected ONLY when a candidate hits the target).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticTrace {
    pub victim_address: Address,
    pub victim_code_address: Address,
    pub step_outcomes: Vec<OutcomeKind>,
    pub step_return_data: Vec<Vec<u8>>,
    pub calls: Vec<CallEvent>,
    pub storage_writes: Vec<StorageWriteEvent>,
    #[serde(default)]
    pub storage_reads: Vec<StorageReadEvent>,
    #[serde(default)]
    pub touched_codes: BTreeMap<Address, Vec<u8>>,
    #[serde(default)]
    pub visited_pcs: Vec<u32>,
    /// Last comparison operands `(pc, a, b)` observed inside victim frame before a revert.
    #[serde(default)]
    pub last_revert_cmp: Option<(u32, U256, U256)>,
    /// Cross-call return-value constraints observed before revert (for concolic stub synthesis).
    #[serde(default)]
    pub return_constraints: Vec<ReturnValueConstraint>,
    pub logs: Vec<LogEvent>,
    pub arrival_step: Option<usize>,
    pub arrival_pc: Option<u32>,
    pub gas_used: u64,
    pub truncated: bool,
}

/// Target specification for one directed fuzzing campaign.
#[derive(Clone, Debug)]
pub struct TargetSpec {
    /// Address whose storage is targeted (e.g., proxy address).
    pub victim_address: Address,
    /// Address holding the analyzed runtime bytecode (equals `victim_address` for non-proxy,
    /// or implementation/facet address when executing through a proxy).
    pub victim_code_address: Address,
    /// Runtime bytecode of the analyzed contract.
    pub victim_code: Bytes,
    /// Target function selector (`FALLBACK_SELECTOR` if selector-less).
    pub selector: u32,
    /// Target PCs inside `victim_code` corresponding to the vulnerability site.
    pub target_pcs: Vec<u32>,
    /// Static constant dictionary extracted from `loom-evm` IR + bytecode PUSH immediates.
    pub static_dict: Vec<U256>,
    /// Candidate caller addresses (attacker EOAs, deployed attack contracts, static constants).
    pub callers: Vec<Address>,
    /// Known ABI schemas by selector (target contract + deployed helpers).
    pub schemas: BTreeMap<u32, AbiSchema>,
    /// Optional symbolic dominating guard terms from `loom-evm` (used by Stage A solver).
    pub guard_terms: Vec<GuardTermHint>,
}

/// Static symbolic guard predicate attached to a `JUMPI` PC (from `loom-evm::ep::Graph`).
#[derive(Clone, Debug)]
pub struct GuardTermHint {
    pub pc: u32,
    pub want_taken: bool,
    pub cond: loom_evm::term::model::Term,
    /// Shared term table reference IDs resolved lazily from the `ep::Graph`.
    pub terms: std::sync::Arc<BTreeMap<u32, loom_evm::term::model::Term>>,
}

/// Engine runtime configuration.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub seed: u64,
    pub max_runs: u64,
    pub time_budget: Duration,
    pub gas_per_tx: u64,
    pub step_cap: u64,
    pub max_steps: usize,
    /// Number of parallel worker threads (`1` = strictly deterministic).
    pub jobs: usize,
    /// Runs per worker micro-epoch before syncing with `GlobalCorpus`.
    pub epoch_size: u64,
    /// Stalled frontier count before triggering Precision-Tier taint + Stage A/B solver.
    pub solver_stall_threshold: u32,
    /// Block timestamp (pinned from fork or explicitly configured).
    pub block_timestamp: u64,
    /// Block number (pinned from fork or explicitly configured).
    pub block_number: u64,
    /// Prestate storage overrides on `victim_address`.
    pub prestate: BTreeMap<U256, U256>,
    /// Extra contracts deployed into the base EVM state (attackers, responders, proxies).
    pub deployments: Vec<Deployment>,
    /// Optional RPC fork configuration.
    pub fork: Option<crate::vm::ForkConfig>,
    /// Static slots to batch-prewarm on fork startup.
    pub prewarm_slots: Vec<(Address, U256)>,
    /// Static accounts to prewarm on fork startup.
    pub prewarm_accounts: Vec<Address>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            max_runs: 50_000,
            time_budget: Duration::from_secs(60),
            gas_per_tx: 10_000_000,
            step_cap: 1_000_000,
            max_steps: 1,
            jobs: 1,
            epoch_size: 256,
            solver_stall_threshold: 32,
            block_timestamp: 1_700_000_000,
            block_number: 18_000_000,
            prestate: BTreeMap::new(),
            deployments: Vec::new(),
            fork: None,
            prewarm_slots: Vec::new(),
            prewarm_accounts: Vec::new(),
        }
    }
}

/// Live oracle callback evaluated when a candidate reaches `target_pcs`.
///
/// Returning `OracleDecision::Confirmed` terminates the search immediately;
/// returning `OracleDecision::DegenerateArrival` keeps searching (preventing
/// degenerate hits like `call(0x0)` in LiFi from terminating the campaign early).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OracleDecision {
    Confirmed,
    DegenerateArrival,
}

/// Summary report returned by a fuzzing campaign.
#[derive(Clone, Debug)]
pub struct FuzzReport {
    pub confirmed: bool,
    pub reached: bool,
    pub runs_completed: u64,
    pub runs_to_confirm: Option<u64>,
    pub elapsed: Duration,
    pub execs_per_sec: f64,
    pub best_fitness: f32,
    pub best_sequence: Option<TxSequence>,
    pub best_trace: Option<DiagnosticTrace>,
    pub snapshots_created: usize,
    pub solver_invocations: u64,
    pub solver_hits: u64,
    /// Deduplicated sorted victim-frame PCs visited across all workers during the campaign.
    pub visited_pcs: Vec<u32>,
    /// Total basic blocks in victim bytecode (denominator for coverage reporting).
    pub total_blocks: usize,
    /// Any deployments dynamically synthesized/upgraded during the campaign (e.g. concolic stubs).
    pub synthesized_deployments: Vec<Deployment>,
}
