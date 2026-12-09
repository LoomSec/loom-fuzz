//! Core concrete execution, witness, and diagnostic types for `loom-fuzz-cegis`.

use alloy_primitives::{Address, Bytes, U256};
use loom_evm::term::model::Term;
use loom_fuzz_bridge::operator::EntryOperators;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Static contract metadata view consumed by `eval_skeleton`, `eval_skeleton_batch`, and `run_cegis`
/// (provides contract address + canonical `.lep` guard metadata for `loom-graph@1` attribution).
pub struct ContractUnrollView<'a> {
    pub contract_id: u32,
    pub address: Address,
    pub operators: &'a BTreeMap<Option<[u8; 4]>, EntryOperators>,
    pub terms: &'a BTreeMap<u32, Term>,
}

/// Sentinel selector for fallback / receive / selector-less calls.
pub const FALLBACK_SELECTOR: u32 = u32::MAX;

/// One concrete transaction step in a materialized sequence.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct TxStep {
    pub target: Address,
    pub caller: Address,
    pub value: U256,
    pub calldata: Vec<u8>,
    /// Optional timestamp advance (`warp`) applied immediately before this step.
    #[serde(default)]
    pub timestamp_delta: u64,
    /// Optional block-number advance (`roll`) applied immediately before this step.
    #[serde(default)]
    pub block_delta: u64,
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

/// Auxiliary contract deployment (e.g. SMT-materialized callback/splice contract).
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

/// Frame-accurate EVM call event captured during concrete verification.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CallEvent {
    pub step: u32,
    pub depth: u16,
    pub kind: CallKind,
    pub from: Address,
    pub to: Address,
    pub code_addr: Address,
    pub value: U256,
    pub input: Vec<u8>,
    pub output: Vec<u8>,
    pub pc: Option<u32>,
    pub success: bool,
}

/// Storage write event with exact pre-write `old_value`.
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

/// Storage read (`SLOAD`) event captured for concrete oracle verification.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StorageReadEvent {
    pub step: u32,
    pub contract: Address,
    pub slot: U256,
    pub value: U256,
}

/// Emitted EVM log event.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LogEvent {
    pub step: u32,
    pub contract: Address,
    pub topics: Vec<U256>,
    pub data: Vec<u8>,
}

/// Complete concrete verification trace collected by `DiagnosticInspector`.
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
    pub logs: Vec<LogEvent>,
    pub arrival_step: Option<usize>,
    pub arrival_pc: Option<u32>,
    /// Last `JUMPI` PC executed inside the victim frame before a revert (for canonical guard attribution).
    #[serde(default)]
    pub last_revert_jumpi_pc: Option<u32>,
    /// Concrete 64-byte `KECCAK256(key || base) -> digest` preimages observed during execution (for CEGAR grounding).
    #[serde(default)]
    pub keccak_preimages: Vec<(U256, U256, U256)>,
    /// All concrete `KECCAK256` preimages of length `<= 256` bytes observed during execution.
    #[serde(default)]
    pub keccak_raw_preimages: Vec<(Vec<u8>, U256)>,
    /// Concrete `EXTCODESIZE(addr) -> size` observations (CEGAR Channel c).
    #[serde(default)]
    pub ext_codesizes: BTreeMap<Address, u64>,
    /// Concrete `EXTCODEHASH(addr) -> hash` observations (CEGAR Channel c).
    #[serde(default)]
    pub ext_codehashes: BTreeMap<Address, U256>,
    /// Concrete `BALANCE(addr)` / `SELFBALANCE` observations (CEGAR Channel d).
    #[serde(default)]
    pub observed_balances: BTreeMap<Address, U256>,
    pub gas_used: u64,
    pub truncated: bool,
}
