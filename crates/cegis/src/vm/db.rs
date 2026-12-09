//! Clean `revm 42` execution database (`BaseState` + `CegisDb`) for exact concrete verification.

use alloy_primitives::{Address, B256, U256};
use revm::database::AlloyDBError;
use revm::database_interface::{DBErrorMarker, Database, DatabaseCommit};
use revm::primitives::{AddressMap, StorageKey, StorageValue};
use revm::state::{Account, AccountInfo, Bytecode};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::types::Deployment;
use crate::vm::bytecode::BytecodeCache;
use crate::vm::fork::{ForkDb, LocalForkCache};

#[derive(Debug)]
pub enum CegisDbError {
    Fork(AlloyDBError),
}

impl fmt::Display for CegisDbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fork(e) => write!(f, "fork db error: {e}"),
        }
    }
}

impl std::error::Error for CegisDbError {}
impl DBErrorMarker for CegisDbError {}

/// Immutable base EVM state shared across concurrent CEGIS skeleton verifications.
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

    /// Reads an initial storage word directly from `BaseState` (or `ForkDb` if active).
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

    /// Reads initial on-chain `(extcodesize, extcodehash, eth_balance)` for `addr`
    /// with exact EIP-1052 empty-account semantics (`codehash == 0` if non-existent).
    pub fn read_initial_account_meta(&self, addr: Address) -> (u64, U256, U256) {
        let info_opt = self
            .accounts
            .get(&addr)
            .cloned()
            .or_else(|| self.fork.as_ref().and_then(|f| f.get_basic(addr).ok().flatten()));
        let Some(info) = info_opt else {
            return (0, U256::ZERO, U256::ZERO);
        };
        let codesize = if let Some(ref code) = info.code {
            code.original_bytes().len() as u64
        } else if info.code_hash != revm::primitives::KECCAK_EMPTY {
            self.bytecodes
                .get(&info.code_hash)
                .map(|c| c.original_bytes().len() as u64)
                .unwrap_or(0)
        } else {
            0
        };
        let codehash = if codesize == 0 && info.balance.is_zero() && info.nonce == 0 {
            U256::ZERO
        } else {
            U256::from_be_bytes(info.code_hash.0)
        };
        (codesize, codehash, info.balance)
    }
}

/// Mutable per-verification EVM database layering dynamic deployments + working mutations over `BaseState`.
pub struct CegisDb {
    base: Arc<BaseState>,
    fork_l1: Option<LocalForkCache>,
    working_accounts: FxHashMap<Address, Option<AccountInfo>>,
    working_storage: FxHashMap<(Address, U256), U256>,
    cleared_storage: Vec<Address>,
}

impl CegisDb {
    pub fn new(base: Arc<BaseState>) -> Self {
        let fork_l1 = base.fork.as_ref().map(|f| LocalForkCache::new(f.clone()));
        Self {
            base,
            fork_l1,
            working_accounts: FxHashMap::default(),
            working_storage: FxHashMap::default(),
            cleared_storage: Vec::new(),
        }
    }

    /// Installs an SMT-materialized deployment (e.g. callback contract) before concrete execution,
    /// preserving any pre-funded ETH balance at `dep.address` so $W_0^{\text{init}} \equiv W_0^{\text{exec}}$.
    pub fn install_deployment(&mut self, dep: &Deployment) {
        let (hash, bc) = self.base.bytecodes.get_or_analyze(&dep.runtime);
        let prev_bal = self.eth_balance(dep.address);
        self.working_accounts.insert(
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

    /// Ensures `caller` has at least `min_balance` ETH (for `tx.value` & gas) without altering other state.
    pub fn ensure_caller_balance(&mut self, caller: Address, min_balance: U256) {
        let cur = self.basic(caller).ok().flatten();
        let mut info = cur.unwrap_or_default();
        if info.balance < min_balance {
            info.balance = min_balance;
            self.working_accounts.insert(caller, Some(info));
        }
    }

    pub fn eth_balance(&mut self, addr: Address) -> U256 {
        self.basic(addr)
            .ok()
            .flatten()
            .map(|a| a.balance)
            .unwrap_or(U256::ZERO)
    }

    pub fn read_storage(&mut self, addr: Address, slot: U256) -> U256 {
        self.storage(addr, slot).unwrap_or(U256::ZERO)
    }
}

impl Database for CegisDb {
    type Error = CegisDbError;

    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        if let Some(acc) = self.working_accounts.get(&address) {
            return Ok(acc.clone());
        }
        if let Some(acc) = self.base.accounts.get(&address) {
            return Ok(Some(acc.clone()));
        }
        if let Some(fork) = &mut self.fork_l1 {
            return fork.basic(address).map_err(CegisDbError::Fork);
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
        if let Some(&val) = self.working_storage.get(&(address, index)) {
            return Ok(val);
        }
        if self.cleared_storage.contains(&address) {
            return Ok(U256::ZERO);
        }
        if let Some(&val) = self.base.storage.get(&(address, index)) {
            return Ok(val);
        }
        if let Some(fork) = &mut self.fork_l1 {
            return fork.storage(address, index).map_err(CegisDbError::Fork);
        }
        Ok(U256::ZERO)
    }

    fn block_hash(&mut self, number: u64) -> Result<B256, Self::Error> {
        if let Some(fork) = &mut self.fork_l1 {
            return fork.block_hash(number).map_err(CegisDbError::Fork);
        }
        Ok(alloy_primitives::keccak256(number.to_be_bytes()))
    }
}

impl DatabaseCommit for CegisDb {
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
                    self.base
                        .bytecodes
                        .insert_analyzed(info.code_hash, code.clone());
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
