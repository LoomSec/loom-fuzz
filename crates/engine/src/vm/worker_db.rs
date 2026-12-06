//! Zero-alloc revertable `WorkerDb` with O(1) CoW `StateSnapshot` overlay.
//!
//! Architecture:
//!   Layer 3 (mutable, per-run):  `working_accounts` / `working_storage` (cleared in <100ns)
//!   Layer 2 (immutable, O(1)):   `active_snapshot: Option<Arc<StateDiff>>`
//!   Layer 1 (immutable, shared): `base: Arc<BaseState>` (pre-analyzed contracts + prestate)
//!   Layer 0 (optional L1->L2):   `fork: Option<LocalForkCache>`

use alloy_primitives::{Address, Bytes, B256, U256};
use parking_lot::RwLock;
use revm::database::AlloyDBError;
use revm::database_interface::{DBErrorMarker, Database, DatabaseCommit};
use revm::primitives::{AddressMap, StorageKey, StorageValue};
use revm::state::{Account, AccountInfo, Bytecode};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::types::Deployment;
use crate::vm::bytecode::BytecodeCache;
use crate::vm::fork::{ForkDb, LocalForkCache};
use crate::vm::snapshot::StateDiff;

/// Error type for `WorkerDb` (wraps `AlloyDBError` when fork is active).
#[derive(Debug)]
pub enum WorkerDbError {
    Fork(AlloyDBError),
}

impl fmt::Display for WorkerDbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fork(e) => write!(f, "fork db error: {e}"),
        }
    }
}

impl std::error::Error for WorkerDbError {}
impl DBErrorMarker for WorkerDbError {}

/// Immutable base state shared across all worker threads for a session.
pub struct BaseState {
    pub accounts: FxHashMap<Address, AccountInfo>,
    pub storage: FxHashMap<(Address, U256), U256>,
    pub bytecodes: Arc<BytecodeCache>,
    pub fork: Option<Arc<ForkDb>>,
    /// Address -> small dense `code_id` for O(1) frame disambiguation.
    pub code_ids: FxHashMap<Address, u16>,
    /// Fast atomic guard so hot-loop `WorkerDb::basic` never locks unless a dynamic stub was upgraded.
    has_dynamic_accounts: AtomicBool,
    /// Dynamically upgraded stub accounts (e.g. synthesized `concolic_stub_runtime` bytecode).
    dynamic_accounts: RwLock<FxHashMap<Address, AccountInfo>>,
    /// Recorded synthesized deployments for deterministic `FuzzReport` export & replay.
    synthesized_deployments: RwLock<BTreeMap<Address, Deployment>>,
}

impl BaseState {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        victim_address: Address,
        victim_code_address: Address,
        victim_code: &[u8],
        prestate: &BTreeMap<U256, U256>,
        deployments: &[Deployment],
        callers: &[Address],
        bytecodes: Arc<BytecodeCache>,
        fork: Option<Arc<ForkDb>>,
    ) -> Arc<Self> {
        let mut accounts = FxHashMap::default();
        let mut storage = FxHashMap::default();
        let mut code_ids = FxHashMap::default();

        // Pre-analyze victim bytecode once.
        let (v_hash, v_bc) = bytecodes.get_or_analyze(victim_code);
        let v_info = AccountInfo {
            balance: U256::ZERO,
            nonce: 1,
            code_hash: v_hash,
            code: Some(v_bc),
            ..Default::default()
        };
        if victim_code_address == victim_address {
            accounts.insert(victim_address, v_info);
            code_ids.insert(victim_address, 1);
        } else {
            // Proxy + implementation: if not on fork, install impl code directly on code addr.
            accounts.insert(victim_code_address, v_info);
            code_ids.insert(victim_code_address, 1);
            code_ids.insert(victim_address, 2);
        }

        // Prestate overrides on victim storage address.
        for (&slot, &val) in prestate {
            storage.insert((victim_address, slot), val);
        }

        // Auxiliary deployments (attackers, responders, forwarders, mocks).
        let mut next_id = 3u16;
        for dep in deployments {
            let (hash, bc) = bytecodes.get_or_analyze(&dep.runtime);
            accounts.insert(
                dep.address,
                AccountInfo {
                    balance: dep.balance,
                    nonce: 1,
                    code_hash: hash,
                    code: Some(bc),
                    ..Default::default()
                },
            );
            code_ids.entry(dep.address).or_insert_with(|| {
                let id = next_id;
                next_id = next_id.saturating_add(1);
                id
            });
        }

        // Pre-fund known callers so hot loop avoids inserting them on every tx.
        for &caller in callers {
            accounts.entry(caller).or_insert_with(|| AccountInfo {
                balance: U256::from(u128::MAX),
                nonce: 0,
                ..Default::default()
            });
        }

        Arc::new(Self {
            accounts,
            storage,
            bytecodes,
            fork,
            code_ids,
            has_dynamic_accounts: AtomicBool::new(false),
            dynamic_accounts: RwLock::new(FxHashMap::default()),
            synthesized_deployments: RwLock::new(BTreeMap::new()),
        })
    }

    /// Dynamically installs or upgrades a controlled stub deployment (e.g. `concolic_stub_runtime`)
    /// visible immediately to all worker threads and `exec_diagnostic_sequence`.
    pub fn override_deployment(&self, address: Address, runtime: Vec<u8>) {
        let balance = self
            .accounts
            .get(&address)
            .map(|a| a.balance)
            .unwrap_or(U256::ZERO);
        let (hash, bc) = self.bytecodes.get_or_analyze(&runtime);
        let info = AccountInfo {
            balance,
            nonce: 1,
            code_hash: hash,
            code: Some(bc),
            ..Default::default()
        };
        self.dynamic_accounts.write().insert(address, info);
        self.synthesized_deployments.write().insert(
            address,
            Deployment {
                address,
                runtime: Bytes::from(runtime),
                balance,
            },
        );
        self.has_dynamic_accounts.store(true, Ordering::Release);
    }

    /// Returns all dynamically synthesized/upgraded deployments recorded during this session.
    pub fn synthesized_deployments(&self) -> Vec<Deployment> {
        if !self.has_dynamic_accounts.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.synthesized_deployments
            .read()
            .values()
            .cloned()
            .collect()
    }
}

/// Persistent per-worker EVM database with zero-alloc reset and O(1) snapshot switching.
pub struct WorkerDb {
    base: Arc<BaseState>,
    fork_l1: Option<LocalForkCache>,
    strict_fork: bool,
    snapshot: Option<Arc<StateDiff>>,
    working_accounts: FxHashMap<Address, Option<AccountInfo>>,
    working_storage: FxHashMap<(Address, U256), U256>,
    /// Tracks addresses whose storage was cleared (e.g., SELFDESTRUCT / recreated).
    cleared_storage: Vec<Address>,
}

impl WorkerDb {
    pub fn new(base: Arc<BaseState>) -> Self {
        let fork_l1 = base.fork.as_ref().map(|f| LocalForkCache::new(f.clone()));
        Self {
            base,
            fork_l1,
            strict_fork: false,
            snapshot: None,
            working_accounts: FxHashMap::with_capacity_and_hasher(16, Default::default()),
            working_storage: FxHashMap::with_capacity_and_hasher(64, Default::default()),
            cleared_storage: Vec::with_capacity(4),
        }
    }

    /// Enables strict exact RPC fetching (used by `DiagnosticInspector` & `replay`).
    #[inline]
    pub fn set_strict_fork(&mut self, strict: bool) {
        self.strict_fork = strict;
    }

    /// Resets the working delta in O(touched) without freeing HashMap capacity,
    /// and mounts `snapshot` as the active CoW overlay in O(1).
    #[inline]
    pub fn reset_to_snapshot(&mut self, snapshot: Option<Arc<StateDiff>>) {
        self.working_accounts.clear();
        self.working_storage.clear();
        self.cleared_storage.clear();
        self.snapshot = snapshot;
    }

    /// Ensures `caller` has ample ETH balance in the current run without touching `BaseState`.
    #[inline]
    pub fn ensure_caller_funded(&mut self, caller: Address) {
        if self.base.accounts.contains_key(&caller)
            || self.working_accounts.contains_key(&caller)
        {
            return;
        }
        let info = self
            .basic(caller)
            .ok()
            .flatten()
            .map(|mut a| {
                if a.balance < U256::from(u128::MAX / 2) {
                    a.balance = U256::from(u128::MAX);
                }
                a
            })
            .unwrap_or_else(|| AccountInfo {
                balance: U256::from(u128::MAX),
                nonce: 0,
                ..Default::default()
            });
        self.working_accounts.insert(caller, Some(info));
    }

    /// Whether the current working delta contains any storage mutations.
    #[inline]
    pub fn has_storage_writes(&self) -> bool {
        !self.working_storage.is_empty()
    }

    /// Exports a merged immutable `StateDiff` combining the mounted snapshot and working delta.
    pub fn export_merged_diff(&self) -> StateDiff {
        let mut merged = match &self.snapshot {
            Some(parent) => (**parent).clone(),
            None => StateDiff::default(),
        };
        for &cleared in &self.cleared_storage {
            merged.storage.retain(|(a, _), _| *a != cleared);
        }
        for (&addr, acc) in &self.working_accounts {
            merged.accounts.insert(addr, acc.clone());
        }
        for (&key, &val) in &self.working_storage {
            merged.storage.insert(key, val);
        }
        merged
    }

    /// Returns a read-only view of all storage slots written in the working delta.
    pub fn working_storage(&self) -> &FxHashMap<(Address, U256), U256> {
        &self.working_storage
    }

    pub fn base(&self) -> &Arc<BaseState> {
        &self.base
    }
}

impl Database for WorkerDb {
    type Error = WorkerDbError;

    #[inline]
    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        if let Some(acc) = self.working_accounts.get(&address) {
            return Ok(acc.clone());
        }
        if let Some(snap) = &self.snapshot {
            if let Some(acc) = snap.accounts.get(&address) {
                return Ok(acc.clone());
            }
        }
        if self.base.has_dynamic_accounts.load(Ordering::Acquire) {
            if let Some(acc) = self.base.dynamic_accounts.read().get(&address) {
                return Ok(Some(acc.clone()));
            }
        }
        if let Some(acc) = self.base.accounts.get(&address) {
            return Ok(Some(acc.clone()));
        }
        if let Some(fork) = &mut self.fork_l1 {
            return fork.basic(address, self.strict_fork).map_err(WorkerDbError::Fork);
        }
        Ok(None)
    }

    #[inline]
    fn code_by_hash(&mut self, code_hash: B256) -> Result<Bytecode, Self::Error> {
        if let Some(code) = self.base.bytecodes.get(&code_hash) {
            return Ok(code);
        }
        if let Some(fork) = &self.fork_l1 {
            return Ok(fork.code_by_hash(code_hash));
        }
        Ok(Bytecode::new())
    }

    #[inline]
    fn storage(
        &mut self,
        address: Address,
        index: StorageKey,
    ) -> Result<StorageValue, Self::Error> {
        if let Some(&val) = self.working_storage.get(&(address, index)) {
            return Ok(val);
        }
        if self.cleared_storage.contains(&address) {
            return Ok(U256::ZERO);
        }
        if let Some(snap) = &self.snapshot {
            if let Some(&val) = snap.storage.get(&(address, index)) {
                return Ok(val);
            }
        }
        if let Some(&val) = self.base.storage.get(&(address, index)) {
            return Ok(val);
        }
        if let Some(fork) = &mut self.fork_l1 {
            return fork.storage(address, index).map_err(WorkerDbError::Fork);
        }
        Ok(U256::ZERO)
    }

    #[inline]
    fn block_hash(&mut self, number: u64) -> Result<B256, Self::Error> {
        if let Some(fork) = &mut self.fork_l1 {
            return fork.block_hash(number).map_err(WorkerDbError::Fork);
        }
        Ok(alloy_primitives::keccak256(number.to_be_bytes()))
    }
}

impl DatabaseCommit for WorkerDb {
    fn commit(&mut self, changes: AddressMap<Account>) {
        for (addr, account) in changes {
            if !account.is_touched() {
                continue;
            }
            if account.is_selfdestructed() {
                self.working_accounts.insert(addr, None);
                self.working_storage.retain(|(a, _), _| *a != addr);
                if !self.cleared_storage.contains(&addr) {
                    self.cleared_storage.push(addr);
                }
                continue;
            }
            let is_newly_created = account.is_created();
            if is_newly_created {
                self.working_storage.retain(|(a, _), _| *a != addr);
                if !self.cleared_storage.contains(&addr) {
                    self.cleared_storage.push(addr);
                }
            }
            let mut info = account.info;
            if let Some(ref code) = info.code {
                if !code.is_empty() {
                    self.base.bytecodes.insert_analyzed(info.code_hash, code.clone());
                }
            } else if info.code_hash != revm::primitives::KECCAK_EMPTY {
                info.code = self.base.bytecodes.get(&info.code_hash);
            }
            self.working_accounts.insert(addr, Some(info));

            for (slot, slot_val) in account.storage {
                if slot_val.is_changed() || is_newly_created {
                    self.working_storage
                        .insert((addr, slot), slot_val.present_value());
                }
            }
        }
    }
}
