//! Concrete execution trace and witness types consumed by the multi-family oracle.
//!
//! Designed to be self-contained (depending only on `serde` and standard types) so both
//! `loom-fuzz-engine` and `loom-fuzz-cli` can convert execution traces into [`WitnessTrace`]
//! without circular dependencies.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// A single transaction step in a concrete witness sequence.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TxStep {
    /// Top-level call destination (victim contract, proxy, or attacker forwarder).
    pub target: [u8; 20],
    /// Transaction sender (`msg.sender` / `tx.origin` of the top-level frame).
    pub caller: [u8; 20],
    /// Big-endian 256-bit ETH `msg.value` in wei.
    pub value: [u8; 32],
    /// Raw transaction calldata bytes.
    pub calldata: Vec<u8>,
    /// Optional timestamp advance (`vm.warp(block.timestamp + timestamp_delta)`) before this step.
    #[serde(default)]
    pub timestamp_delta: u64,
    /// Optional block number advance (`vm.roll(block.number + block_delta)`) before this step.
    #[serde(default)]
    pub block_delta: u64,
}

impl TxStep {
    /// Extracts the 4-byte function selector if `calldata.len() >= 4`.
    pub fn selector(&self) -> Option<[u8; 4]> {
        self.calldata.get(..4).and_then(|s| s.try_into().ok())
    }

    /// Builder helper attaching `warp`/`roll` deltas before executing this step.
    pub fn with_env_deltas(mut self, timestamp_delta: u64, block_delta: u64) -> Self {
        self.timestamp_delta = timestamp_delta;
        self.block_delta = block_delta;
        self
    }
}

/// EVM inter-contract call/creation/destruction opcode kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CallKind {
    Call,
    DelegateCall,
    CallCode,
    StaticCall,
    Create,
    Create2,
    SelfDestruct,
}

impl CallKind {
    /// Returns `true` for call kinds that can mutate EVM state (`StaticCall` is `false`).
    pub fn is_state_changing(self) -> bool {
        !matches!(self, Self::StaticCall)
    }

    /// Returns `true` for standard message calls (`CALL`, `CALLCODE`, `DELEGATECALL`).
    pub fn is_message_call(self) -> bool {
        matches!(self, Self::Call | Self::CallCode | Self::DelegateCall)
    }

    /// Returns `true` for `CALL` or `CALLCODE` (excludes `DELEGATECALL` and `STATICCALL`).
    pub fn is_direct_call(self) -> bool {
        matches!(self, Self::Call | Self::CallCode)
    }
}

impl fmt::Display for CallKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Call => "CALL",
            Self::DelegateCall => "DELEGATECALL",
            Self::CallCode => "CALLCODE",
            Self::StaticCall => "STATICCALL",
            Self::Create => "CREATE",
            Self::Create2 => "CREATE2",
            Self::SelfDestruct => "SELFDESTRUCT",
        };
        f.write_str(s)
    }
}

/// One concrete call/create/selfdestruct event observed during execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallEvent {
    /// Index of the transaction step in [`WitnessTrace::steps`].
    pub step_idx: usize,
    /// EVM call stack depth (0 = top-level tx call, 1+ = subcall).
    pub depth: u16,
    /// Storage/context address (`address(this)`) of the frame issuing the call.
    pub from: [u8; 20],
    /// Target address being called (or created contract / selfdestruct beneficiary).
    pub to: [u8; 20],
    /// Runtime bytecode address of the **calling frame** that executed the opcode at `pc`.
    ///
    /// For direct calls this equals `from`. Under `DELEGATECALL` (proxy -> impl/facet/route),
    /// `from` is the proxy address while `code_addr` is the implementation/facet address,
    /// allowing exact `(code_addr, pc)` disambiguation across proxies and multi-contract traces.
    pub code_addr: [u8; 20],
    /// Opcode kind.
    pub kind: CallKind,
    /// Exact bytecode PC of the call opcode in `code_addr`.
    pub pc: u32,
    /// 4-byte selector of `input` (if `input.len() >= 4`).
    pub selector: Option<[u8; 4]>,
    /// Big-endian 256-bit ETH value transferred.
    pub value: [u8; 32],
    /// Calldata passed to callee (or initcode for `CREATE`/`CREATE2`).
    pub input: Vec<u8>,
    /// Return data produced by callee.
    pub output: Vec<u8>,
    /// Whether the subcall succeeded (`true`) or reverted/halted (`false`).
    pub success: bool,
}

/// One concrete `SSTORE` observed during execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageWrite {
    /// Index of the transaction step in [`WitnessTrace::steps`].
    pub step_idx: usize,
    /// Account address whose storage was written.
    pub contract: [u8; 20],
    /// Big-endian 256-bit storage slot key.
    pub slot: [u8; 32],
    /// Value prior to this write.
    pub old_value: [u8; 32],
    /// Value written by this `SSTORE`.
    pub new_value: [u8; 32],
    /// Exact bytecode PC of the `SSTORE` opcode.
    pub pc: u32,
}

impl StorageWrite {
    /// Returns `true` if the write actually modified the stored word.
    pub fn is_mutation(&self) -> bool {
        self.old_value != self.new_value
    }
}

/// One concrete EVM `LOG0..LOG4` event emitted during execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEvent {
    pub step_idx: usize,
    pub address: [u8; 20],
    pub topics: Vec<[u8; 32]>,
    pub data: Vec<u8>,
}

/// Concrete execution trace of a single transaction step.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTrace {
    pub step: TxStep,
    /// `true` iff the transaction completed without revert/halt (`STOP`/`RETURN`/`SELFDESTRUCT`).
    pub success: bool,
    /// `true` iff the transaction reverted (or halted with error/OOG).
    pub reverted: bool,
    pub gas_used: u64,
    pub return_data: Vec<u8>,
    /// `true` iff execution entered the target victim code frame (`victim_code_addr`)
    /// matching the target selector context.
    pub target_frame_hit: bool,
    /// Exact PCs visited inside the target victim code frame during this step.
    pub hit_pcs_in_target_frame: Vec<u32>,
    /// All call events observed during this step (in execution order).
    pub calls: Vec<CallEvent>,
    /// All `SSTORE` writes observed during this step (in execution order).
    pub storage_writes: Vec<StorageWrite>,
    /// All EVM logs emitted during this step.
    pub logs: Vec<LogEvent>,
    /// Observed storage values before this step: `(account, slot) -> word`.
    pub storage_before: BTreeMap<([u8; 20], [u8; 32]), [u8; 32]>,
    /// Observed storage values after this step: `(account, slot) -> word`.
    pub storage_after: BTreeMap<([u8; 20], [u8; 32]), [u8; 32]>,
}

impl StepTrace {
    /// Returns `true` if this step executed cleanly (non-reverting).
    pub fn succeeded_cleanly(&self) -> bool {
        self.success && !self.reverted
    }

    /// Returns `true` if `pc` was reached inside the target victim frame during this step.
    pub fn reached_target_pc(&self, pc: u32) -> bool {
        self.target_frame_hit && self.hit_pcs_in_target_frame.contains(&pc)
    }
}

/// Complete multi-step concrete execution witness trace.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WitnessTrace {
    /// Storage/context address of the target contract (for proxies, this is the proxy address).
    pub contract_addr: [u8; 20],
    /// Runtime bytecode address where `hit.target.pc` lives (for standalone contracts this
    /// equals `contract_addr`; for proxy/facet/route `DELEGATECALL` setups this is the
    /// implementation/facet/route address).
    pub victim_code_addr: [u8; 20],
    /// Executed transaction steps in chronological order.
    pub steps: Vec<StepTrace>,
    /// Initial prestate storage overrides for `contract_addr` (`slot -> word`).
    pub prestate: BTreeMap<[u8; 32], [u8; 32]>,
    /// Known deployed/fork runtime bytecodes (`addr -> runtime bytes`) for `EXTCODESIZE`/`EXTCODEHASH` evaluation.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub codes: BTreeMap<[u8; 20], Vec<u8>>,
    /// Known account balances (`addr -> big-endian wei`) for `BALANCE`/`SELFBALANCE` evaluation.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub balances: BTreeMap<[u8; 20], [u8; 32]>,
    /// Block number of the execution environment.
    pub block_number: u64,
    /// Block timestamp (unix seconds) of the execution environment.
    pub timestamp: u64,
}

/// Returns `true` if all bytes in `word` are zero.
pub fn is_zero_word(word: &[u8]) -> bool {
    word.iter().all(|&b| b == 0)
}

/// Returns `true` if `addr` is `address(0)` or an Ethereum precompile (`0x01..=0x0a`).
pub fn is_degenerate_address(addr: [u8; 20]) -> bool {
    addr[..19].iter().all(|&b| b == 0) && addr[19] <= 0x0a
}

/// Formats bytes as `"0x"`-prefixed lowercase hex.
pub fn bytes_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(2 + bytes.len() * 2);
    out.push_str("0x");
    for &b in bytes {
        out.push(hex_nibble(b >> 4));
        out.push(hex_nibble(b & 0x0f));
    }
    out
}

/// Formats a 20-byte address as `"0x"` + 40 lowercase hex chars.
pub fn addr_hex(addr: [u8; 20]) -> String {
    bytes_hex(&addr)
}

/// Formats a 32-byte word as `"0x"` + 64 lowercase hex chars.
pub fn word_hex(word: [u8; 32]) -> String {
    bytes_hex(&word)
}

/// Parses `"0x"`-optional even-length hex string into raw bytes.
pub fn hex_bytes(s: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if !hex.len().is_multiple_of(2) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid hex bytes: {s:?}"));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().as_chunks::<2>().0 {
        let hi = from_hex_digit(chunk[0]).ok_or_else(|| format!("invalid hex: {s:?}"))?;
        let lo = from_hex_digit(chunk[1]).ok_or_else(|| format!("invalid hex: {s:?}"))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Parses a `"0x"`-optional 20-byte address hex string.
pub fn hex_addr(s: &str) -> Result<[u8; 20], String> {
    let bytes = hex_bytes(s)?;
    if bytes.len() != 20 {
        return Err(format!(
            "expected 20-byte address, got {} bytes: {s:?}",
            bytes.len()
        ));
    }
    let mut out = [0u8; 20];
    out.copy_from_slice(&bytes);
    Ok(out)
}

/// Parses a `"0x"`-optional hex scalar (up to 32 bytes) into a big-endian 32-byte word.
pub fn hex_word(s: &str) -> Result<[u8; 32], String> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() || hex.len() > 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid 256-bit hex word: {s:?}"));
    }
    let padded = if hex.len().is_multiple_of(2) {
        hex.to_string()
    } else {
        format!("0{hex}")
    };
    let raw = hex_bytes(&padded)?;
    let mut out = [0u8; 32];
    out[32 - raw.len()..].copy_from_slice(&raw);
    Ok(out)
}

fn hex_nibble(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'a' + (n - 10)) as char,
        _ => unreachable!(),
    }
}

fn from_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
