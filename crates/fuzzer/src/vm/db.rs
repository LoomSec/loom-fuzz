//! Copy-on-Write `revm 42` execution database (`BaseState` + `WorldDb`) for state-tree execution.

use alloy_primitives::{Address, B256, U256};
use revm::database::AlloyDBError;
use revm::database_interface::{DBErrorMarker, Database, DatabaseCommit};
use revm::primitives::{AddressMap, StorageKey, StorageValue};
use revm::state::{Account, AccountInfo, Bytecode};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::vm::bytecode::BytecodeCache;
use crate::vm::fork::{ForkDb, LocalForkCache};

/// Runtime bytecode deployment installed at a deterministic address.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Deployment {
    pub address: Address,
    pub runtime: Vec<u8>,
    pub balance: U256,
}

#[derive(Debug)]
pub enum WorldDbError {
    Fork(AlloyDBError),
}

impl fmt::Display for WorldDbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fork(e) => write!(f, "fork db error: {e}"),
        }
    }
}

impl std::error::Error for WorldDbError {}
impl DBErrorMarker for WorldDbError {}

/// Immutable base EVM state shared across CoW state-tree nodes.
pub struct BaseState {
    pub accounts: FxHashMap<Address, AccountInfo>,
    pub storage: FxHashMap<(Address, U256), U256>,
    pub bytecodes: Arc<BytecodeCache>,
    pub fork: Option<Arc<ForkDb>>,
}

impl BaseState {
    pub fn build(
        contracts: &[(Address, Vec<u8>)],
        prestate: &BTreeMap<(Address, U256), U256>,
        deployments: &[Deployment],
        funded_callers: &[(Address, U256)],
        bytecodes: Arc<BytecodeCache>,
        fork: Option<Arc<ForkDb>>,
    ) -> Arc<Self> {
        let mut accounts = FxHashMap::default();
        let mut storage = FxHashMap::default();

        for (addr, code) in contracts {
            if code.is_empty() {
                continue;
            }
            let (hash, bc) = bytecodes.get_or_analyze(code);
            accounts.insert(
                *addr,
                AccountInfo {
                    balance: U256::ZERO,
                    nonce: 1,
                    code_hash: hash,
                    code: Some(bc),
                    ..Default::default()
                },
            );
        }

        for (&(addr, slot), &val) in prestate {
            storage.insert((addr, slot), val);
        }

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
        }

        for &(caller, bal) in funded_callers {
            accounts.entry(caller).or_insert_with(|| AccountInfo {
                balance: bal,
                nonce: 0,
                ..Default::default()
            });
        }

        Arc::new(Self {
            accounts,
            storage,
            bytecodes,
            fork,
        })
    }

    pub fn read_initial_storage(&self, addr: Address, slot: U256) -> U256 {
        if let Some(&v) = self.storage.get(&(addr, slot)) {
            return v;
        }
        if let Some(ref f) = self.fork {
            if let Ok(v) = f.get_storage(addr, slot) {
                return v;
            }
        }
        U256::ZERO
    }

    pub fn read_initial_balance(&self, addr: Address) -> U256 {
        if let Some(info) = self.accounts.get(&addr) {
            return info.balance;
        }
        if let Some(ref f) = self.fork {
            if let Ok(Some(info)) = f.get_basic(addr) {
                return info.balance;
            }
        }
        U256::ZERO
    }
}

/// Lightweight CoW overlay snapshot of accounts and storage relative to `BaseState`.
#[derive(Clone, Default)]
pub struct CowOverlay {
    pub accounts: FxHashMap<Address, Option<AccountInfo>>,
    pub storage: FxHashMap<(Address, U256), U256>,
    pub cleared_storage: Vec<Address>,
}

/// Mutable EVM database layering a `CowOverlay` over `BaseState`, cheaply cloneable for CoW branches.
pub struct WorldDb {
    base: Arc<BaseState>,
    fork_l1: Option<LocalForkCache>,
    pub overlay: CowOverlay,
    /// Optional `SLOAD` read observer `(address, slot, value)` populated during `Database::storage`.
    pub observed_sloads: Vec<(Address, U256, U256)>,
    pub record_sloads: bool,
}

impl WorldDb {
    pub fn new(base: Arc<BaseState>) -> Self {
        let fork_l1 = base.fork.as_ref().map(|f| LocalForkCache::new(f.clone()));
        Self {
            base,
            fork_l1,
            overlay: CowOverlay::default(),
            observed_sloads: Vec::new(),
            record_sloads: false,
        }
    }

    pub fn from_overlay(base: Arc<BaseState>, overlay: CowOverlay) -> Self {
        let fork_l1 = base.fork.as_ref().map(|f| LocalForkCache::new(f.clone()));
        Self {
            base,
            fork_l1,
            overlay,
            observed_sloads: Vec::new(),
            record_sloads: false,
        }
    }

    pub fn base(&self) -> &Arc<BaseState> {
        &self.base
    }

    pub fn fork_cow(&self) -> Self {
        Self::from_overlay(self.base.clone(), self.overlay.clone())
    }

    pub fn install_deployment(&mut self, dep: &Deployment) {
        let (hash, bc) = self.base.bytecodes.get_or_analyze(&dep.runtime);
        let prev_bal = self.eth_balance(dep.address);
        self.overlay.accounts.insert(
            dep.address,
            Some(AccountInfo {
                balance: prev_bal.max(dep.balance),
                nonce: 1,
                code_hash: hash,
                code: Some(bc),
                ..Default::default()
            }),
        );
    }

    pub fn ensure_caller_balance(&mut self, caller: Address, min_balance: U256) {
        let cur = self.basic(caller).ok().flatten();
        let mut info = cur.unwrap_or_default();
        if info.balance < min_balance {
            info.balance = min_balance;
            self.overlay.accounts.insert(caller, Some(info));
        }
    }

    pub fn eth_balance(&mut self, addr: Address) -> U256 {
        self.basic(addr)
            .ok()
            .flatten()
            .map(|a| a.balance)
            .unwrap_or(U256::ZERO)
    }

    pub fn eth_balance_readonly(&self, addr: Address) -> U256 {
        if let Some(acc) = self.overlay.accounts.get(&addr) {
            return acc.as_ref().map(|a| a.balance).unwrap_or(U256::ZERO);
        }
        self.base.read_initial_balance(addr)
    }

    pub fn read_storage(&mut self, addr: Address, slot: U256) -> U256 {
        let prev = self.record_sloads;
        self.record_sloads = false;
        let v = self.storage(addr, slot).unwrap_or(U256::ZERO);
        self.record_sloads = prev;
        v
    }

    pub fn read_storage_readonly(&self, addr: Address, slot: U256) -> U256 {
        if let Some(&val) = self.overlay.storage.get(&(addr, slot)) {
            return val;
        }
        if self.overlay.cleared_storage.contains(&addr) {
            return U256::ZERO;
        }
        self.base.read_initial_storage(addr, slot)
    }
}

impl Database for WorldDb {
    type Error = WorldDbError;

    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        if let Some(acc) = self.overlay.accounts.get(&address) {
            return Ok(acc.clone());
        }
        if let Some(acc) = self.base.accounts.get(&address) {
            return Ok(Some(acc.clone()));
        }
        if let Some(fork) = &mut self.fork_l1 {
            return fork.basic(address).map_err(WorldDbError::Fork);
        }
        Ok(None)
    }

    fn code_by_hash(&mut self, code_hash: B256) -> Result<Bytecode, Self::Error> {
        if let Some(code) = self.base.bytecodes.get(&code_hash) {
            return Ok(code);
        }
        if let Some(fork) = &self.fork_l1 {
            return Ok(fork.code_by_hash(code_hash));
        }
        Ok(Bytecode::new())
    }

    fn storage(
        &mut self,
        address: Address,
        index: StorageKey,
    ) -> Result<StorageValue, Self::Error> {
        let val = if let Some(&v) = self.overlay.storage.get(&(address, index)) {
            v
        } else if self.overlay.cleared_storage.contains(&address) {
            U256::ZERO
        } else if let Some(&v) = self.base.storage.get(&(address, index)) {
            v
        } else if let Some(fork) = &mut self.fork_l1 {
            fork.storage(address, index).map_err(WorldDbError::Fork)?
        } else {
            U256::ZERO
        };
        if self.record_sloads {
            self.observed_sloads.push((address, index, val));
        }
        Ok(val)
    }

    fn block_hash(&mut self, number: u64) -> Result<B256, Self::Error> {
        if let Some(fork) = &mut self.fork_l1 {
            return fork.block_hash(number).map_err(WorldDbError::Fork);
        }
        Ok(alloy_primitives::keccak256(number.to_be_bytes()))
    }
}

impl DatabaseCommit for WorldDb {
    fn commit(&mut self, changes: AddressMap<Account>) {
        for (addr, account) in changes {
            if !account.is_touched() {
                continue;
            }
            if account.is_selfdestructed() {
                self.overlay.accounts.insert(addr, None);
                self.overlay.storage.retain(|(a, _), _| *a != addr);
                if !self.overlay.cleared_storage.contains(&addr) {
                    self.overlay.cleared_storage.push(addr);
                }
                continue;
            }
            let is_newly_created = account.is_created();
            if is_newly_created {
                self.overlay.storage.retain(|(a, _), _| *a != addr);
                if !self.overlay.cleared_storage.contains(&addr) {
                    self.overlay.cleared_storage.push(addr);
                }
            }
            let mut info = account.info;
            if let Some(ref code) = info.code {
                if !code.is_empty() {
                    self.base
                        .bytecodes
                        .insert_analyzed(info.code_hash, code.clone());
                }
            } else if info.code_hash != revm::primitives::KECCAK_EMPTY {
                info.code = self.base.bytecodes.get(&info.code_hash);
            }
            self.overlay.accounts.insert(addr, Some(info));

            for (slot, slot_val) in account.storage {
                if slot_val.is_changed() || is_newly_created {
                    self.overlay
                        .storage
                        .insert((addr, slot), slot_val.present_value());
                }
            }
        }
    }
}
