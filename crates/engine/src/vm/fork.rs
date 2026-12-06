//! 2-level + disk-cached `ForkDb` with static RPC batch pre-warming.
//!
//! Fixes every fork bottleneck audited in #6:
//! 1. **Caches `None` accounts** (non-existent random addresses never fire repeated RPCs).
//! 2. **Caches `block_hash_ref`**.
//! 3. **Disables system HTTP proxy for loopback URLs** (`127.0.0.1`, `localhost`, `[::1]`)
//!    so local `anvil` forks never fail under corporate/container `http_proxy`.
//! 4. **Lock-free L2 `DashMap`** shared across all workers + **worker-local L1 `FxHashMap`**
//!    (`LocalForkCache`) for zero-contention hot-loop reads.
//! 5. **Optional on-disk cache** (`fork_cache_<hash>_<block>.json`) for 0-RPC warm restarts.
//! 6. **Static RPC batch pre-warming** (`prewarm`) via concurrent async futures before fuzzing.

use alloy_eips::BlockId;
use alloy_primitives::{keccak256, Address, Bytes, B256, U256};
use alloy_provider::{network::Ethereum, Provider, RootProvider};
use alloy_rpc_client::ClientBuilder;
use dashmap::DashMap;
use revm::database::{AlloyDB, AlloyDBError};
use revm::database_interface::{DatabaseRef, WrapDatabaseAsync};
use revm::primitives::{StorageKey, StorageValue};
use revm::state::{AccountInfo, Bytecode};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::vm::bytecode::BytecodeCache;

/// Pinned fork configuration.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ForkConfig {
    pub rpc_url: String,
    pub block_number: u64,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional directory for persistent on-disk fork cache.
    #[serde(default)]
    pub disk_cache_dir: Option<PathBuf>,
}

/// Block header metadata pinned from the fork block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PinnedBlock {
    pub number: u64,
    pub timestamp: u64,
}

type HttpProvider = RootProvider<Ethereum>;

fn is_loopback_url(url: &reqwest::Url) -> bool {
    match url.host_str() {
        Some("localhost") | Some("127.0.0.1") | Some("::1") | Some("[::1]") => true,
        Some(h) if h.starts_with("127.") => true,
        _ => false,
    }
}

fn build_provider(rpc_url: &str, api_key: &str) -> Result<HttpProvider, String> {
    let url: reqwest::Url = rpc_url
        .parse()
        .map_err(|e| format!("invalid fork RPC URL `{rpc_url}`: {e}"))?;
    let mut builder = reqwest::Client::builder();
    if is_loopback_url(&url) {
        builder = builder.no_proxy();
    }
    if !api_key.is_empty() {
        let mut headers = reqwest::header::HeaderMap::new();
        let val = reqwest::header::HeaderValue::from_str(&format!("Bearer {api_key}"))
            .map_err(|e| format!("invalid API key header: {e}"))?;
        headers.insert(reqwest::header::AUTHORIZATION, val);
        builder = builder.default_headers(headers);
    }
    let client = builder
        .build()
        .map_err(|e| format!("failed to build reqwest client: {e}"))?;
    let rpc_client = ClientBuilder::default().http_with_client(client, url);
    Ok(RootProvider::new(rpc_client))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MinedContext {
    /// Discovered non-zero contract/router/pool/token/user addresses (from storage & recent logs).
    pub addresses: Vec<Address>,
    /// Discovered non-zero 256-bit scalars/IDs (`lockId`, `poolId`, fees, bounds, nonces).
    pub words: Vec<U256>,
    /// Addresses found in typical owner/admin slots (slot 0, EIP-1967 admin) — kept separate from
    /// attacker callers so `access_control` checks never impersonate privileged owners!
    pub owner_candidates: Vec<Address>,
}

#[derive(Default, Serialize, Deserialize)]
struct DiskCacheBlob {
    accounts: Vec<(Address, Option<DiskAccount>)>,
    storage: Vec<(Address, U256, U256)>,
    block_hashes: Vec<(u64, B256)>,
    #[serde(default)]
    mined: Vec<(Address, MinedContext)>,
}

#[derive(Serialize, Deserialize)]
struct DiskAccount {
    balance: U256,
    nonce: u64,
    code: Bytes,
}

/// Maximum uncached random/unknown account RPC fetches permitted during fast fuzzing
/// before returning `Ok(None)` without firing further HTTP calls (prevents RPC quota
/// blowouts from random 160-bit mutations; bypassed in strict diagnostic/replay mode).
const DEFAULT_MAX_UNKNOWN_RPC_ACCOUNTS: usize = 256;

/// Shared L2 lock-free fork database backed by `AlloyDB` + optional disk persistence.
pub struct ForkDb {
    provider: HttpProvider,
    alloy: WrapDatabaseAsync<AlloyDB<Ethereum, HttpProvider>>,
    runtime: Arc<tokio::runtime::Runtime>,
    accounts: DashMap<Address, Option<AccountInfo>>,
    storage: DashMap<(Address, StorageKey), StorageValue>,
    block_hashes: DashMap<u64, B256>,
    mined: DashMap<Address, MinedContext>,
    bytecodes: Arc<BytecodeCache>,
    pinned: PinnedBlock,
    block_id: BlockId,
    disk_path: Option<PathBuf>,
    unknown_rpc_fetches: AtomicUsize,
    max_unknown_rpc_fetches: usize,
}

type SharedForkTable = DashMap<(String, u64), Arc<ForkDb>>;
static SHARED_FORKS: OnceLock<SharedForkTable> = OnceLock::new();

impl ForkDb {
    /// Connects (or reuses a process-global cached instance) for `(rpc_url, block_number)`.
    pub fn shared(cfg: &ForkConfig, bytecodes: Arc<BytecodeCache>) -> Result<Arc<Self>, String> {
        let table = SHARED_FORKS.get_or_init(DashMap::new);
        let key = (cfg.rpc_url.clone(), cfg.block_number);
        if let Some(existing) = table.get(&key) {
            return Ok(existing.clone());
        }

        let api_key = cfg
            .api_key
            .clone()
            .or_else(|| std::env::var("BLOCKMACHINE_API_KEY").ok())
            .unwrap_or_default();
        let provider = build_provider(&cfg.rpc_url, &api_key)?;
        let runtime = Arc::new(
            tokio::runtime::Runtime::new()
                .map_err(|e| format!("failed to create tokio runtime: {e}"))?,
        );
        let block_id = BlockId::from(cfg.block_number);
        let pinned = {
            let p = provider.clone();
            runtime
                .block_on(async move { p.get_block(block_id).await })
                .map_err(|e| format!("failed to fetch fork block header {}: {e}", cfg.block_number))?
                .ok_or_else(|| format!("fork block {} not found", cfg.block_number))
                .map(|b| PinnedBlock {
                    number: b.header.number,
                    timestamp: b.header.timestamp,
                })?
        };

        let disk_path = cfg.disk_cache_dir.as_ref().map(|dir| {
            let url_hash = keccak256(cfg.rpc_url.as_bytes());
            let prefix = format!(
                "{:02x}{:02x}{:02x}{:02x}",
                url_hash[0], url_hash[1], url_hash[2], url_hash[3]
            );
            dir.join(format!("fork_{prefix}_{}.json", cfg.block_number))
        });

        let alloy_rt = tokio::runtime::Runtime::new()
            .map_err(|e| format!("failed to create alloydb runtime: {e}"))?;
        let alloy = AlloyDB::new(provider.clone(), block_id);
        let db = Arc::new(Self {
            provider,
            alloy: WrapDatabaseAsync::with_runtime(alloy, alloy_rt),
            runtime,
            accounts: DashMap::new(),
            storage: DashMap::new(),
            block_hashes: DashMap::new(),
            mined: DashMap::new(),
            bytecodes,
            pinned,
            block_id,
            disk_path,
            unknown_rpc_fetches: AtomicUsize::new(0),
            max_unknown_rpc_fetches: DEFAULT_MAX_UNKNOWN_RPC_ACCOUNTS,
        });

        if let Some(path) = &db.disk_path {
            let _ = db.load_disk_cache(path);
        }

        table.insert(key, db.clone());
        Ok(db)
    }

    pub fn pinned(&self) -> PinnedBlock {
        self.pinned
    }

    /// Concurrently pre-warms static accounts and storage slots before the fuzz loop starts.
    pub fn prewarm(&self, accounts: &[Address], slots: &[(Address, U256)]) {
        let missing_accounts: Vec<Address> = accounts
            .iter()
            .copied()
            .filter(|a| !self.accounts.contains_key(a))
            .collect();
        let missing_slots: Vec<(Address, U256)> = slots
            .iter()
            .copied()
            .filter(|k| !self.storage.contains_key(k))
            .collect();
        if missing_accounts.is_empty() && missing_slots.is_empty() {
            return;
        }

        let provider = self.provider.clone();
        let block_id = self.block_id;
        let fetched = self.runtime.block_on(async move {
            let mut acc_handles = Vec::with_capacity(missing_accounts.len());
            for addr in missing_accounts {
                let p = provider.clone();
                acc_handles.push(tokio::spawn(async move {
                    let bal = p.get_balance(addr).block_id(block_id).await.ok()?;
                    let nonce = p.get_transaction_count(addr).block_id(block_id).await.ok()?;
                    let code = p.get_code_at(addr).block_id(block_id).await.ok()?;
                    Some((addr, bal, nonce, code))
                }));
            }
            let mut slot_handles = Vec::with_capacity(missing_slots.len());
            for (addr, slot) in missing_slots {
                let p = provider.clone();
                slot_handles.push(tokio::spawn(async move {
                    let val = p.get_storage_at(addr, slot).block_id(block_id).await.ok()?;
                    Some((addr, slot, val))
                }));
            }
            let mut acc_out = Vec::new();
            for h in acc_handles {
                if let Ok(Some(item)) = h.await {
                    acc_out.push(item);
                }
            }
            let mut slot_out = Vec::new();
            for h in slot_handles {
                if let Ok(Some(item)) = h.await {
                    slot_out.push(item);
                }
            }
            (acc_out, slot_out)
        });

        for (addr, balance, nonce, raw_code) in fetched.0 {
            if balance.is_zero() && nonce == 0 && raw_code.is_empty() {
                self.accounts.insert(addr, None);
            } else {
                let (code_hash, code) = self.bytecodes.get_or_analyze(&raw_code);
                let info = AccountInfo {
                    balance,
                    nonce,
                    code_hash,
                    code: Some(code),
                    ..Default::default()
                };
                self.accounts.insert(addr, Some(info));
            }
        }
        for (addr, slot, val) in fetched.1 {
            self.storage.insert((addr, slot), val);
        }
    }

    /// Persists the L2 cache to disk if `disk_cache_dir` was configured.
    pub fn flush_disk_cache(&self) -> Result<(), String> {
        let Some(path) = &self.disk_path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create fork cache dir: {e}"))?;
        }
        let mut blob = DiskCacheBlob::default();
        for entry in self.accounts.iter() {
            let disk = entry.value().as_ref().map(|info| DiskAccount {
                balance: info.balance,
                nonce: info.nonce,
                code: info
                    .code
                    .as_ref()
                    .map(|c| c.original_bytes())
                    .unwrap_or_default(),
            });
            blob.accounts.push((*entry.key(), disk));
        }
        for entry in self.storage.iter() {
            blob.storage.push((entry.key().0, entry.key().1, *entry.value()));
        }
        for entry in self.block_hashes.iter() {
            blob.block_hashes.push((*entry.key(), *entry.value()));
        }
        for entry in self.mined.iter() {
            blob.mined.push((*entry.key(), entry.value().clone()));
        }
        let bytes = serde_json::to_vec(&blob).map_err(|e| format!("cache serialize: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, bytes).map_err(|e| format!("cache write: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("cache rename: {e}"))?;
        Ok(())
    }

    fn load_disk_cache(&self, path: &Path) -> Result<(), String> {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let blob: DiskCacheBlob = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        for (addr, acc) in blob.accounts {
            let info = acc.map(|a| {
                let (code_hash, code) = self.bytecodes.get_or_analyze(&a.code);
                AccountInfo {
                    balance: a.balance,
                    nonce: a.nonce,
                    code_hash,
                    code: Some(code),
                    ..Default::default()
                }
            });
            self.accounts.insert(addr, info);
        }
        for (addr, slot, val) in blob.storage {
            self.storage.insert((addr, slot), val);
        }
        for (num, hash) in blob.block_hashes {
            self.block_hashes.insert(num, hash);
        }
        for (addr, ctx) in blob.mined {
            self.mined.insert(addr, ctx);
        }
        Ok(())
    }

    /// Mines on-chain storage slots (`static_slots` ∪ `0..=16`) and recent `eth_getLogs`
    /// for `contract_addr` at the pinned fork block, caching results in memory and on disk
    /// so reruns make 0 RPC calls.
    pub fn mine_contract_context(
        &self,
        contract_addr: Address,
        static_slots: &[U256],
    ) -> MinedContext {
        if let Some(cached) = self.mined.get(&contract_addr) {
            return cached.clone();
        }

        // 1. Collect unique slots to inspect: slots 0..=16 + EIP-1967 admin/impl + static slots.
        let mut slots_to_read: Vec<U256> = (0u64..=16).map(U256::from).collect();
        // EIP-1967 implementation & admin slots.
        let eip1967_impl = U256::from_be_bytes([
            0x36, 0x08, 0x94, 0xa1, 0x3b, 0xa1, 0xa3, 0x21, 0x06, 0x67, 0xc8, 0x28, 0x49, 0x2d,
            0xb9, 0x8d, 0xca, 0x3e, 0x20, 0x76, 0xcc, 0x37, 0x35, 0xa9, 0x20, 0xa3, 0xca, 0x50,
            0x5d, 0x38, 0x2b, 0xbc,
        ]);
        let eip1967_admin = U256::from_be_bytes([
            0xb5, 0x31, 0x27, 0x68, 0x4a, 0x56, 0x8b, 0x31, 0x73, 0xae, 0x13, 0xb9, 0xf8, 0xa6,
            0x01, 0x6e, 0x24, 0x3e, 0x63, 0xb6, 0xe8, 0xee, 0x11, 0x78, 0xd6, 0xa7, 0x17, 0x85,
            0x0b, 0x5d, 0x61, 0x03,
        ]);
        slots_to_read.push(eip1967_impl);
        slots_to_read.push(eip1967_admin);
        for &s in static_slots.iter().take(32) {
            if !slots_to_read.contains(&s) {
                slots_to_read.push(s);
            }
        }

        // Batch-prewarm any missing slots concurrently.
        let missing_pairs: Vec<(Address, U256)> = slots_to_read
            .iter()
            .copied()
            .filter(|s| !self.storage.contains_key(&(contract_addr, *s)))
            .map(|s| (contract_addr, s))
            .collect();
        if !missing_pairs.is_empty() {
            self.prewarm(&[], &missing_pairs);
        }

        let mut ctx = MinedContext::default();
        for &slot in &slots_to_read {
            let Some(val) = self.storage.get(&(contract_addr, slot)).map(|v| *v) else {
                continue;
            };
            if val.is_zero() {
                continue;
            }
            if !ctx.words.contains(&val) && ctx.words.len() < 128 {
                ctx.words.push(val);
            }
            let is_owner_slot = slot == U256::ZERO || slot == eip1967_admin;
            for addr in extract_addresses_from_storage_word(val) {
                if is_owner_slot && !ctx.owner_candidates.contains(&addr) {
                    ctx.owner_candidates.push(addr);
                }
                if !ctx.addresses.contains(&addr) && ctx.addresses.len() < 96 {
                    ctx.addresses.push(addr);
                }
            }
        }

        // 2. Adaptive `eth_getLogs` mining over recent blocks before `pinned.number`.
        // Shrinks window `[20_000 -> 2_000 -> 500]` if RPC rejects range size; fails gracefully.
        let to_blk = self.pinned.number;
        let provider = self.provider.clone();
        let addr_hex = format!("0x{}", alloy_primitives::hex::encode(contract_addr.as_slice()));
        let logs_val = self.runtime.block_on(async move {
            for window in [20_000u64, 2_000u64, 500u64] {
                let from_blk = to_blk.saturating_sub(window);
                let filter = serde_json::json!({
                    "address": addr_hex,
                    "fromBlock": format!("0x{from_blk:x}"),
                    "toBlock": format!("0x{to_blk:x}"),
                });
                let req = tokio::time::timeout(
                    Duration::from_secs(4),
                    provider.raw_request::<_, serde_json::Value>("eth_getLogs".into(), [filter]),
                )
                .await;
                match req {
                    Ok(Ok(val)) if val.is_array() => return Some(val),
                    _ => continue,
                }
            }
            None
        });

        if let Some(val) = logs_val {
            parse_eth_logs_json(&val, &mut ctx.addresses, &mut ctx.words, 128);
        }

        self.mined.insert(contract_addr, ctx.clone());
        ctx
    }

    /// Resolves the implementation or Diamond facet address behind `proxy` at the pinned fork block:
    /// 1. EIP-1967 implementation slot (`0x360894a1...2bbc`)
    /// 2. Legacy OpenZeppelin implementation slot (`0x7050c9e0...f8c3`)
    /// 3. EIP-1967 Beacon slot (`0xa3f0ad74...3d50`) -> `eth_call implementation()` (`0x5c60da1b`)
    /// 4. EIP-2535 Diamond `facetAddress(bytes4)` (`0xcdffacc6`) when `selector` is provided.
    pub fn resolve_proxy_impl(&self, proxy: Address, selector: Option<u32>) -> Option<Address> {
        let slots = [
            // EIP-1967 implementation
            U256::from_be_bytes([
                0x36, 0x08, 0x94, 0xa1, 0x3b, 0xa1, 0xa3, 0x21, 0x06, 0x67, 0xc8, 0x28, 0x49, 0x2d,
                0xb9, 0x8d, 0xca, 0x3e, 0x20, 0x76, 0xcc, 0x37, 0x35, 0xa9, 0x20, 0xa3, 0xca, 0x50,
                0x5d, 0x38, 0x2b, 0xbc,
            ]),
            // Legacy OpenZeppelin implementation
            U256::from_be_bytes([
                0x70, 0x50, 0xc9, 0xe0, 0xf4, 0xca, 0x76, 0x9c, 0x69, 0xbd, 0x3a, 0x8e, 0xf7, 0x40,
                0xbc, 0x37, 0x93, 0x4f, 0x8e, 0x2c, 0x03, 0x6e, 0x5a, 0x72, 0x3f, 0xd8, 0xee, 0x04,
                0x8e, 0xd3, 0xf8, 0xc3,
            ]),
        ];
        for slot in slots {
            if let Ok(val) = self.storage_l2(proxy, slot) {
                let bytes = val.to_be_bytes::<32>();
                let addr = Address::from_slice(&bytes[12..32]);
                if addr != Address::ZERO {
                    return Some(addr);
                }
            }
        }
        // EIP-1967 Beacon slot -> call `implementation()` (`0x5c60da1b`) on beacon.
        let beacon_slot = U256::from_be_bytes([
            0xa3, 0xf0, 0xad, 0x74, 0xe5, 0x42, 0x3a, 0xeb, 0xfd, 0x80, 0xd3, 0xef, 0x43, 0x46,
            0x57, 0x83, 0x35, 0xa9, 0xa7, 0x2a, 0xea, 0xee, 0x59, 0xff, 0x6c, 0xb3, 0x58, 0x2b,
            0x35, 0x13, 0x3d, 0x50,
        ]);
        if let Ok(bval) = self.storage_l2(proxy, beacon_slot) {
            let beacon = Address::from_slice(&bval.to_be_bytes::<32>()[12..32]);
            if beacon != Address::ZERO {
                if let Some(impl_addr) = self.eth_call_address(beacon, "0x5c60da1b") {
                    return Some(impl_addr);
                }
            }
        }
        // EIP-2535 Diamond `facetAddress(bytes4)` (`0xcdffacc6`).
        if let Some(sel) = selector {
            let data = format!("0xcdffacc6{:08x}{}", sel, "0".repeat(56));
            if let Some(facet) = self.eth_call_address(proxy, &data) {
                return Some(facet);
            }
        }
        None
    }

    fn eth_call_address(&self, to: Address, data_hex: &str) -> Option<Address> {
        let to_hex = format!("0x{}", alloy_primitives::hex::encode(to.as_slice()));
        let blk_hex = format!("0x{:x}", self.pinned.number);
        let provider = self.provider.clone();
        let data_owned = data_hex.to_string();
        let res = self.runtime.block_on(async move {
            let call_obj = serde_json::json!({ "to": to_hex, "data": data_owned });
            tokio::time::timeout(
                Duration::from_secs(3),
                provider.raw_request::<_, serde_json::Value>("eth_call".into(), (call_obj, blk_hex)),
            )
            .await
        });
        let val = res.ok()?.ok()?;
        let hex_s = val.as_str()?;
        let word = parse_hex_u256(hex_s)?;
        let addr = Address::from_slice(&word.to_be_bytes::<32>()[12..32]);
        (addr != Address::ZERO).then_some(addr)
    }

    fn is_rate_limit_err(err: &AlloyDBError) -> bool {
        let s = err.to_string();
        s.contains("-32029") || s.contains("429") || s.contains("compute units") || s.contains("rate limit")
    }

    /// Fetches account info from L2 cache or RPC with rate-limit backoff.
    /// When `strict == false` (hot fuzz loop) and unknown-account RPC budget is exhausted,
    /// returns `Ok(None)` immediately without firing HTTP RPCs (preventing `-32029` storms).
    pub fn basic_l2(&self, address: Address, strict: bool) -> Result<Option<AccountInfo>, AlloyDBError> {
        if let Some(hit) = self.accounts.get(&address) {
            return Ok(hit.clone());
        }
        if !strict
            && self.unknown_rpc_fetches.load(Ordering::Relaxed) >= self.max_unknown_rpc_fetches
        {
            return Ok(None);
        }
        // Fast-mode optimization: check `eth_getCode` first (1 RPC instead of 3!) so empty/random
        // addresses immediately cache as `None` with 3x fewer compute units.
        if !strict {
            let p = self.provider.clone();
            let block_id = self.block_id;
            let code_res = self
                .runtime
                .block_on(async move { p.get_code_at(address).block_id(block_id).await });
            match code_res {
                Ok(raw_code) if raw_code.is_empty() => {
                    self.unknown_rpc_fetches.fetch_add(1, Ordering::Relaxed);
                    self.accounts.insert(address, None);
                    return Ok(None);
                }
                Ok(_) => {
                    // Real contract with code: fall through to full `basic_ref` so balance/nonce are exact.
                }
                Err(e) => {
                    let s = e.to_string();
                    if s.contains("-32029") || s.contains("429") || s.contains("compute units") {
                        std::thread::sleep(Duration::from_millis(150));
                        return Ok(None);
                    }
                    // Fall through to full AlloyDB lookup on transient/other error.
                }
            }
        }
        let mut attempt = 0u32;
        let mut info = loop {
            match self.alloy.basic_ref(address) {
                Ok(val) => break val,
                Err(e) if Self::is_rate_limit_err(&e) && attempt < 3 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(150 * u64::from(attempt)));
                }
                Err(e) if !strict && Self::is_rate_limit_err(&e) => {
                    // Fail soft in fast fuzz mode on persistent rate limit instead of aborting.
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        };
        if info.is_none() {
            self.unknown_rpc_fetches.fetch_add(1, Ordering::Relaxed);
        }
        // Deduplicate & pre-analyze bytecode via BytecodeCache.
        if let Some(ref mut acc) = info {
            if let Some(code) = acc.code.take() {
                let raw = code.original_bytes();
                let (hash, analyzed) = self.bytecodes.get_or_analyze(&raw);
                acc.code_hash = hash;
                acc.code = Some(analyzed);
            }
        }
        // Cache BOTH Some(...) and None so random addresses never re-hit RPC!
        self.accounts.insert(address, info.clone());
        Ok(info)
    }

    pub fn storage_l2(
        &self,
        address: Address,
        index: StorageKey,
    ) -> Result<StorageValue, AlloyDBError> {
        if let Some(hit) = self.storage.get(&(address, index)) {
            return Ok(*hit);
        }
        let mut attempt = 0u32;
        let val = loop {
            match self.alloy.storage_ref(address, index) {
                Ok(v) => break v,
                Err(e) if Self::is_rate_limit_err(&e) && attempt < 3 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(150 * u64::from(attempt)));
                }
                Err(e) => return Err(e),
            }
        };
        self.storage.insert((address, index), val);
        Ok(val)
    }

    pub fn block_hash_l2(&self, number: u64) -> Result<B256, AlloyDBError> {
        if let Some(hit) = self.block_hashes.get(&number) {
            return Ok(*hit);
        }
        let mut attempt = 0u32;
        let hash = loop {
            match self.alloy.block_hash_ref(number) {
                Ok(h) => break h,
                Err(e) if Self::is_rate_limit_err(&e) && attempt < 3 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(150 * u64::from(attempt)));
                }
                Err(e) => return Err(e),
            }
        };
        self.block_hashes.insert(number, hash);
        Ok(hash)
    }

    pub fn code_by_hash_l2(&self, code_hash: B256) -> Bytecode {
        self.bytecodes.get(&code_hash).unwrap_or_default()
    }
}

/// Worker-local L1 cache over `Arc<ForkDb>`: zero atomic/lock contention on hot hits.
#[derive(Clone)]
pub struct LocalForkCache {
    l2: Arc<ForkDb>,
    accounts: FxHashMap<Address, Option<AccountInfo>>,
    storage: FxHashMap<(Address, StorageKey), StorageValue>,
    block_hashes: FxHashMap<u64, B256>,
}

impl LocalForkCache {
    pub fn new(l2: Arc<ForkDb>) -> Self {
        Self {
            l2,
            accounts: FxHashMap::default(),
            storage: FxHashMap::default(),
            block_hashes: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn basic(&mut self, address: Address, strict: bool) -> Result<Option<AccountInfo>, AlloyDBError> {
        if let Some(hit) = self.accounts.get(&address) {
            return Ok(hit.clone());
        }
        let val = self.l2.basic_l2(address, strict)?;
        self.accounts.insert(address, val.clone());
        Ok(val)
    }

    #[inline]
    pub fn storage(
        &mut self,
        address: Address,
        index: StorageKey,
    ) -> Result<StorageValue, AlloyDBError> {
        if let Some(hit) = self.storage.get(&(address, index)) {
            return Ok(*hit);
        }
        let val = self.l2.storage_l2(address, index)?;
        self.storage.insert((address, index), val);
        Ok(val)
    }

    #[inline]
    pub fn block_hash(&mut self, number: u64) -> Result<B256, AlloyDBError> {
        if let Some(hit) = self.block_hashes.get(&number) {
            return Ok(*hit);
        }
        let val = self.l2.block_hash_l2(number)?;
        self.block_hashes.insert(number, val);
        Ok(val)
    }

    #[inline]
    pub fn code_by_hash(&self, code_hash: B256) -> Bytecode {
        self.l2.code_by_hash_l2(code_hash)
    }
}

/// Extracts candidate 20-byte addresses from a 32-byte EVM storage word.
///
/// Handles both standard right-aligned addresses (`[0; 12] || addr[20]`) and packed
/// Solidity storage words (e.g. `bool initialized + address owner` shifted left by 1–4 bytes).
pub fn extract_addresses_from_storage_word(word: U256) -> Vec<Address> {
    let mut out = Vec::new();
    let bytes = word.to_be_bytes::<32>();
    // 1. Standard right-aligned address (upper 12 bytes all zero, lower 20 bytes non-trivial).
    if bytes[..12].iter().all(|&b| b == 0) {
        let low = U256::from_be_slice(&bytes[12..32]);
        if low > U256::from(0xffffu64) && looks_like_real_address(&bytes[12..32]) {
            out.push(Address::from_slice(&bytes[12..32]));
            return out;
        }
    }
    // 2. Packed storage word: leading bytes zero, 20B address shifted left by 1..=4 bytes
    //    (e.g. `bool paused` at byte 31, `address owner` at bytes 11..31).
    for shift in 1..=4usize {
        let start = 12 - shift;
        let end = 32 - shift;
        if bytes[..start].iter().all(|&b| b == 0) {
            let slice = &bytes[start..end];
            if looks_like_real_address(slice) {
                let addr = Address::from_slice(slice);
                if !out.contains(&addr) {
                    out.push(addr);
                }
            }
        }
    }
    out
}

/// Heuristic filter rejecting tiny integers, bitmasks (`0xff..ff`), or ASCII strings.
fn looks_like_real_address(b: &[u8]) -> bool {
    debug_assert_eq!(b.len(), 20);
    let non_zero = b.iter().filter(|&&x| x != 0).count();
    let non_ff = b.iter().filter(|&&x| x != 0xff).count();
    // Real addresses have high entropy across most of the 20 bytes (reject small ints & masks).
    non_zero >= 8 && non_ff >= 8
}

/// Parses a JSON array returned by `eth_getLogs` (taking up to `max_logs` most recent entries),
/// extracting indexed addresses from `topics[1..]` and 32-byte words/addresses from `data`.
pub fn parse_eth_logs_json(
    logs_val: &serde_json::Value,
    out_addrs: &mut Vec<Address>,
    out_words: &mut Vec<U256>,
    max_logs: usize,
) {
    let Some(arr) = logs_val.as_array() else {
        return;
    };
    // Iterate newest logs first (most relevant active routers/pools/lockIds at `fork_block`).
    for log in arr.iter().rev().take(max_logs) {
        if let Some(topics) = log.get("topics").and_then(|t| t.as_array()) {
            // Skip topic[0] (event signature hash); inspect indexed params topics[1..].
            for topic in topics.iter().skip(1) {
                if let Some(hex_s) = topic.as_str() {
                    if let Some(word) = parse_hex_u256(hex_s) {
                        absorb_mined_word(word, out_addrs, out_words);
                    }
                }
            }
        }
        if let Some(data_hex) = log.get("data").and_then(|d| d.as_str()) {
            let trimmed = data_hex.strip_prefix("0x").unwrap_or(data_hex);
            if let Ok(bytes) = alloy_primitives::hex::decode(trimmed) {
                let mut off = 0usize;
                while off + 32 <= bytes.len() && off < 256 {
                    let word = U256::from_be_slice(&bytes[off..off + 32]);
                    absorb_mined_word(word, out_addrs, out_words);
                    off += 32;
                }
            }
        }
    }
}

fn parse_hex_u256(hex_s: &str) -> Option<U256> {
    let s = hex_s.strip_prefix("0x").unwrap_or(hex_s);
    let bytes = alloy_primitives::hex::decode(s).ok()?;
    if bytes.is_empty() || bytes.len() > 32 {
        return None;
    }
    Some(U256::from_be_slice(&bytes))
}

fn absorb_mined_word(word: U256, out_addrs: &mut Vec<Address>, out_words: &mut Vec<U256>) {
    if word.is_zero() {
        return;
    }
    let bytes = word.to_be_bytes::<32>();
    if bytes[..12].iter().all(|&b| b == 0) && looks_like_real_address(&bytes[12..32]) {
        let addr = Address::from_slice(&bytes[12..32]);
        if !out_addrs.contains(&addr) && out_addrs.len() < 96 {
            out_addrs.push(addr);
        }
    } else if !out_words.contains(&word) && out_words.len() < 128 {
        out_words.push(word);
    }
}
