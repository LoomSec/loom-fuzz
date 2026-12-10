//! Lightweight `CallBoundaryRecorder` (`revm::Inspector`).
//!
//! Hooks **only** `call`, `call_end`, and `sload` (via `on_sload` / journal state harvest),
//! with **zero** per-opcode `step`/`step_end` hook and **zero** shadow symbolic stack:
//! - Records the exact **Concrete Call Spine** `\sigma` (callee address, selector, calldata,
//!   concrete return data, reverted flag, depth);
//! - Preserves and snapshots EIP-1153 `TSTORE`/`TLOAD` transient storage across intra-tx steps;
//! - Captures mid-call checkpoint `J_p` at callback splice entry points;
//! - Extracts dirty `(Address, U256)` storage touches `\Delta J` and observed return/storage words
//!   for the per-state `RegisterPool`.

use alloy_primitives::{Address, U256};
use revm::context::{BlockEnv, CfgEnv, Context, Journal, TxEnv};
use revm::context_interface::Database;
use revm::inspector::Inspector;
use revm::interpreter::{CallInputs, CallOutcome, CallScheme};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Call scheme tag recorded along the concrete call spine `\sigma`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SpineCallKind {
    Call,
    StaticCall,
    DelegateCall,
    CallCode,
}

/// One call-boundary frame along the concrete call spine `\sigma`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CallSpineEdge {
    pub caller: Address,
    /// Storage context target address (`inputs.target_address`).
    pub callee: Address,
    /// Executed bytecode address (`inputs.bytecode_address`, differs from `callee` under `DELEGATECALL`).
    pub bytecode_address: Address,
    pub kind: SpineCallKind,
    /// First 4 bytes of calldata, or `None` if `calldata.len() < 4`.
    pub selector: Option<[u8; 4]>,
    pub value: U256,
    pub calldata: Vec<u8>,
    pub return_data: Vec<u8>,
    pub reverted: bool,
    /// 0-indexed call depth (`0` = root call).
    pub depth: u16,
}

/// Dirty persistent storage write `(contract, slot, old_value -> new_value)` in `\Delta J`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DirtyStorageTouch {
    pub contract: Address,
    pub slot: U256,
    pub old_value: U256,
    pub new_value: U256,
}

/// Mid-call checkpoint snapshot `J_p` captured upon entering `callback_addr` (after `\Phi^{pre}_c`,
/// before `\Phi^{post}_c`).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct MidCallCheckpoint {
    pub depth: u16,
    pub caller: Address,
    pub callback_selector: Option<[u8; 4]>,
    pub callback_calldata: Vec<u8>,
    pub storage_overlay: BTreeMap<(Address, U256), U256>,
    pub transient_storage: BTreeMap<(Address, U256), U256>,
}

/// Lightweight boundary-only `revm::Inspector` (zero per-opcode `step` hooks).
#[derive(Clone, Debug, Default)]
pub struct CallBoundaryRecorder {
    /// Pre-existing intra-tx EIP-1153 transient storage injected at root `call` entry (`depth == 0`).
    pub initial_transient_storage: BTreeMap<(Address, U256), U256>,
    /// Optional controlled callback address; entering it snapshots `MidCallCheckpoint` (`J_p`).
    pub callback_addr: Option<Address>,

    /// Recorded concrete call spine `\sigma` in pre-order.
    pub spine: Vec<CallSpineEdge>,
    /// Dirty `(Address, U256)` persistent storage touches `\Delta J`.
    pub dirty_storage: Vec<DirtyStorageTouch>,
    /// Dirty `(Address, U256)` EIP-1153 transient storage touches `\Delta T`.
    pub dirty_transient: Vec<(Address, U256, U256)>,
    /// Live EIP-1153 transient storage map at root call completion (before tx `finalize` clears it).
    pub post_transient_storage: BTreeMap<(Address, U256), U256>,
    /// Observed `SLOAD` reads `(contract, slot, value)`.
    pub sload_reads: Vec<(Address, U256, U256)>,
    /// Observed 32-byte return words `(callee, word)` harvested from non-empty `call_end` outputs.
    pub observed_return_words: Vec<(Address, U256)>,
    /// Observed 32-byte storage words `(contract, word)` harvested from `SLOAD` / `SSTORE` touches.
    pub observed_storage_words: Vec<(Address, U256)>,
    /// Observed external call target addresses.
    pub observed_addresses: Vec<Address>,
    /// Mid-call snapshots `J_p` captured when `callee == callback_addr`.
    pub mid_call_checkpoints: Vec<MidCallCheckpoint>,

    open_stack: Vec<usize>,
    seen_sloads: FxHashSet<(Address, U256)>,
}

impl CallBoundaryRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_intra_tx_context(
        initial_transient_storage: BTreeMap<(Address, U256), U256>,
        callback_addr: Option<Address>,
    ) -> Self {
        Self {
            initial_transient_storage,
            callback_addr,
            ..Self::default()
        }
    }

    /// Boundary `sload` hook invoked from `WorldDb::observed_sloads` (zero per-opcode `step` hook).
    pub fn on_sload(&mut self, contract: Address, slot: U256, value: U256) {
        if self.seen_sloads.insert((contract, slot)) {
            self.sload_reads.push((contract, slot, value));
            if !value.is_zero() {
                self.observed_storage_words.push((contract, value));
            }
        }
    }

    /// Merges cold DB `SLOAD` observations collected by `WorldDb` during execution.
    pub fn ingest_db_sloads(&mut self, sloads: &[(Address, U256, U256)]) {
        for &(addr, slot, val) in sloads {
            self.on_sload(addr, slot, val);
        }
    }

    fn record_return_words(&mut self, callee: Address, output: &[u8]) {
        let mut off = 0usize;
        let max_words = 8usize;
        let mut count = 0usize;
        while off + 32 <= output.len() && count < max_words {
            let w = U256::from_be_slice(&output[off..off + 32]);
            if !w.is_zero() {
                self.observed_return_words.push((callee, w));
            }
            off += 32;
            count += 1;
        }
    }

    fn harvest_journal<DB: Database>(&mut self, journal: &Journal<DB>, root_succeeded: bool) {
        for (&addr, acc) in &journal.inner.state {
            for (&slot, slot_val) in &acc.storage {
                let orig = slot_val.original_value();
                let pres = slot_val.present_value();
                self.on_sload(addr, slot, orig);
                if root_succeeded && slot_val.is_changed() {
                    self.dirty_storage.push(DirtyStorageTouch {
                        contract: addr,
                        slot,
                        old_value: orig,
                        new_value: pres,
                    });
                    if !pres.is_zero() {
                        self.observed_storage_words.push((addr, pres));
                    }
                }
            }
        }

        if root_succeeded {
            let mut post_t = BTreeMap::new();
            for (&addr, slot_map) in journal.inner.transient_storage.iter() {
                for (&slot, &val) in slot_map.iter() {
                    if !val.is_zero() {
                        post_t.insert((addr, slot), val);
                    }
                }
            }
            // Compute transient delta relative to `initial_transient_storage`.
            for (&(addr, slot), &new_v) in &post_t {
                let old_v = self
                    .initial_transient_storage
                    .get(&(addr, slot))
                    .copied()
                    .unwrap_or(U256::ZERO);
                if new_v != old_v {
                    self.dirty_transient.push((addr, slot, new_v));
                }
            }
            for (&(addr, slot), &old_v) in &self.initial_transient_storage {
                if !old_v.is_zero() && !post_t.contains_key(&(addr, slot)) {
                    self.dirty_transient.push((addr, slot, U256::ZERO));
                }
            }
            self.post_transient_storage = post_t;
        } else {
            self.post_transient_storage = self.initial_transient_storage.clone();
        }
    }

    fn snapshot_mid_call<DB: Database>(
        &self,
        journal: &Journal<DB>,
        depth: u16,
        caller: Address,
        selector: Option<[u8; 4]>,
        calldata: &[u8],
    ) -> MidCallCheckpoint {
        let mut storage_overlay = BTreeMap::new();
        for (&addr, acc) in &journal.inner.state {
            for (&slot, slot_val) in &acc.storage {
                if slot_val.is_changed() {
                    storage_overlay.insert((addr, slot), slot_val.present_value());
                }
            }
        }
        let mut transient_storage = BTreeMap::new();
        for (&addr, slot_map) in journal.inner.transient_storage.iter() {
            for (&slot, &val) in slot_map.iter() {
                if !val.is_zero() {
                    transient_storage.insert((addr, slot), val);
                }
            }
        }
        MidCallCheckpoint {
            depth,
            caller,
            callback_selector: selector,
            callback_calldata: calldata.to_vec(),
            storage_overlay,
            transient_storage,
        }
    }
}

impl<DB: Database> Inspector<Context<BlockEnv, TxEnv, CfgEnv, DB, Journal<DB>, ()>>
    for CallBoundaryRecorder
{
    #[inline]
    fn call(
        &mut self,
        context: &mut Context<BlockEnv, TxEnv, CfgEnv, DB, Journal<DB>, ()>,
        inputs: &mut CallInputs,
    ) -> Option<CallOutcome> {
        let depth = self.open_stack.len() as u16;

        // At root call entry (`depth == 0`), restore open intra-tx EIP-1153 transient storage.
        if depth == 0 && !self.initial_transient_storage.is_empty() {
            for (&(addr, slot), &val) in &self.initial_transient_storage {
                if !val.is_zero() {
                    context
                        .journaled_state
                        .inner
                        .transient_storage
                        .insert_value(addr, slot, val);
                }
            }
        }

        let calldata = inputs.input.bytes(context).to_vec();
        let selector = if calldata.len() >= 4 {
            Some([calldata[0], calldata[1], calldata[2], calldata[3]])
        } else {
            None
        };
        let kind = match inputs.scheme {
            CallScheme::Call => SpineCallKind::Call,
            CallScheme::StaticCall => SpineCallKind::StaticCall,
            CallScheme::DelegateCall => SpineCallKind::DelegateCall,
            CallScheme::CallCode => SpineCallKind::CallCode,
        };

        if Some(inputs.target_address) == self.callback_addr {
            let snap = self.snapshot_mid_call(
                &context.journaled_state,
                depth,
                inputs.caller,
                selector,
                &calldata,
            );
            self.mid_call_checkpoints.push(snap);
        }

        if !inputs.target_address.is_zero()
            && !self.observed_addresses.contains(&inputs.target_address)
        {
            self.observed_addresses.push(inputs.target_address);
        }

        let idx = self.spine.len();
        self.spine.push(CallSpineEdge {
            caller: inputs.caller,
            callee: inputs.target_address,
            bytecode_address: inputs.bytecode_address,
            kind,
            selector,
            value: inputs.value.get(),
            calldata,
            return_data: Vec::new(),
            reverted: false,
            depth,
        });
        self.open_stack.push(idx);
        None
    }

    #[inline]
    fn call_end(
        &mut self,
        context: &mut Context<BlockEnv, TxEnv, CfgEnv, DB, Journal<DB>, ()>,
        _inputs: &CallInputs,
        outcome: &mut CallOutcome,
    ) {
        let is_ok = outcome.result.result.is_ok();
        let out_bytes = outcome.result.output.to_vec();
        if let Some(idx) = self.open_stack.pop() {
            if let Some(edge) = self.spine.get_mut(idx) {
                edge.reverted = !is_ok;
                edge.return_data = out_bytes.clone();
                let callee = edge.callee;
                if is_ok && !out_bytes.is_empty() {
                    self.record_return_words(callee, &out_bytes);
                }
            }
            // Root frame completion: harvest journal storage + transient storage BEFORE `finalize()` clears transient storage.
            if self.open_stack.is_empty() {
                self.harvest_journal(&context.journaled_state, is_ok);
            }
        }
    }
}
