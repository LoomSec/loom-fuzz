//! 2-level + disk-cached `ForkDb` for exact `W_0` SMT storage grounding and concrete `revm` verification.
//!
//! Features:
//! - Negative caching of `None` accounts (zero repeated RPCs on empty addresses).
//! - Loopback `NO_PROXY` for local `anvil` forks under container proxies.
//! - `-32029` rate-limit exponential backoff retry.
//! - Persistent JSON disk cache (`fork_<hash>_<block>.json`) for 0-RPC warm restarts.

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
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::vm::bytecode::BytecodeCache;

/// Pinned fork RPC configuration.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ForkConfig {
    pub rpc_url: String,
    pub block_number: u64,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub disk_cache_dir: Option<PathBuf>,
}

/// Pinned block header metadata fetched once from the fork RPC.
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

#[derive(Default, Serialize, Deserialize)]
struct DiskCacheBlob {
    accounts: Vec<(Address, Option<DiskAccount>)>,
    storage: Vec<(Address, U256, U256)>,
    block_hashes: Vec<(u64, B256)>,
}

#[derive(Serialize, Deserialize)]
struct DiskAccount {
    balance: U256,
    nonce: u64,
    code: Bytes,
}

/// Shared L2 lock-free fork database backed by `AlloyDB` + optional disk persistence.
pub struct ForkDb {
    provider: HttpProvider,
    alloy: WrapDatabaseAsync<AlloyDB<Ethereum, HttpProvider>>,
    runtime: Arc<tokio::runtime::Runtime>,
    accounts: DashMap<Address, Option<AccountInfo>>,
    storage: DashMap<(Address, StorageKey), StorageValue>,
    block_hashes: DashMap<u64, B256>,
    log_keys: DashMap<Address, Vec<U256>>,
    bytecodes: Arc<BytecodeCache>,
    pinned: PinnedBlock,
    disk_path: Option<PathBuf>,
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
                .map_err(|e| format!("failed to fetch fork block {}: {e}", cfg.block_number))?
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
            log_keys: DashMap::new(),
            bytecodes,
            pinned,
            disk_path,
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

    pub fn bytecodes(&self) -> &Arc<BytecodeCache> {
        &self.bytecodes
    }

    /// Reads an account (with L2 + disk cache and `-32029` retry).
    pub fn get_basic(&self, address: Address) -> Result<Option<AccountInfo>, AlloyDBError> {
        if let Some(cached) = self.accounts.get(&address) {
            return Ok(cached.clone());
        }
        let fetched = self.retry_rpc(|| self.alloy.basic_ref(address))?;
        let processed = fetched.map(|mut info| {
            if let Some(ref code) = info.code {
                if !code.is_empty() {
                    let (hash, analyzed) = self.bytecodes.get_or_analyze(code.original_bytes().as_ref());
                    info.code_hash = hash;
                    info.code = Some(analyzed);
                }
            } else if info.code_hash != revm::primitives::KECCAK_EMPTY {
                if let Ok(code) = self.alloy.code_by_hash_ref(info.code_hash) {
                    if !code.is_empty() {
                        let (hash, analyzed) =
                            self.bytecodes.get_or_analyze(code.original_bytes().as_ref());
                        info.code_hash = hash;
                        info.code = Some(analyzed);
                    }
                }
            }
            info
        });
        self.accounts.insert(address, processed.clone());
        Ok(processed)
    }

    /// Reads a storage slot (with L2 + disk cache and `-32029` retry).
    pub fn get_storage(&self, address: Address, index: StorageKey) -> Result<StorageValue, AlloyDBError> {
        if let Some(cached) = self.storage.get(&(address, index)) {
            return Ok(*cached);
        }
        let val = self.retry_rpc(|| self.alloy.storage_ref(address, index))?;
        self.storage.insert((address, index), val);
        Ok(val)
    }

    /// Reads runtime bytecode for `address` (returns empty `Vec` for EOAs).
    pub fn get_code(&self, address: Address) -> Vec<u8> {
        self.get_basic(address)
            .ok()
            .flatten()
            .and_then(|i| i.code)
            .map(|c| c.original_bytes().to_vec())
            .unwrap_or_default()
    }

    /// Reads a block hash (cached).
    pub fn get_block_hash(&self, number: u64) -> Result<B256, AlloyDBError> {
        if let Some(h) = self.block_hashes.get(&number) {
            return Ok(*h);
        }
        let h = self.retry_rpc(|| self.alloy.block_hash_ref(number))?;
        self.block_hashes.insert(number, h);
        Ok(h)
    }

    pub fn code_by_hash(&self, hash: B256) -> Bytecode {
        if let Some(c) = self.bytecodes.get(&hash) {
            return c;
        }
        self.alloy.code_by_hash_ref(hash).unwrap_or_default()
    }

    /// Adaptive `eth_getLogs` query for topology discovery (`[20_000 -> 2_000 -> 500]` block windows).
    pub fn get_logs_json(&self, address: Address) -> Option<serde_json::Value> {
        let to_blk = self.pinned.number;
        let provider = self.provider.clone();
        let addr_hex = format!("0x{}", alloy_primitives::hex::encode(address.as_slice()));
        self.runtime.block_on(async move {
            for window in [20_000u64, 2_000u64, 500u64] {
                let from_blk = to_blk.saturating_sub(window);
                let filter = serde_json::json!({
                    "address": addr_hex,
                    "fromBlock": format!("0x{from_blk:x}"),
                    "toBlock": format!("0x{to_blk:x}"),
                });
                if let Ok(val) = provider
                    .raw_request::<_, serde_json::Value>("eth_getLogs".into(), (filter,))
                    .await
                {
                    if val.is_array() {
                        return Some(val);
                    }
                }
            }
            None
        })
    }

    /// Cached recent on-chain mapping key words (indexed event topics & 20-byte addresses
    /// in log data) extracted from `eth_getLogs` at the pinned fork block.
    pub fn recent_log_keys(&self, address: Address) -> Vec<U256> {
        if let Some(cached) = self.log_keys.get(&address) {
            return cached.clone();
        }
        let mut keys = Vec::new();
        if let Some(val) = self.get_logs_json(address) {
            if let Some(arr) = val.as_array() {
                for entry in arr.iter().rev() {
                    if let Some(topics) = entry.get("topics").and_then(|v| v.as_array()) {
                        for t in topics.iter().skip(1).rev() {
                            if let Some(s) = t.as_str() {
                                if let Some(u) = parse_u256_hex_word(s) {
                                    if !u.is_zero() && !keys.contains(&u) {
                                        keys.push(u);
                                        if keys.len() >= 24 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if keys.len() >= 24 {
                        break;
                    }
                    if let Some(data_hex) = entry.get("data").and_then(|v| v.as_str()) {
                        let clean = data_hex.strip_prefix("0x").unwrap_or(data_hex);
                        if clean.len() >= 64 && clean.len() % 64 == 0 {
                            let (chunks, _) = clean.as_bytes().as_chunks::<64>();
                            for chunk in chunks.iter().take(8) {
                                if let Ok(word_str) = std::str::from_utf8(chunk) {
                                    if let Some(u) = parse_u256_hex_word(word_str) {
                                        let bytes = u.to_be_bytes::<32>();
                                        let is_addr = bytes[..12].iter().all(|&b| b == 0)
                                            && u > U256::from(0xffffu64);
                                        if is_addr && !keys.contains(&u) {
                                            keys.push(u);
                                            if keys.len() >= 24 {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if keys.len() >= 24 {
                        break;
                    }
                }
            }
        }
        self.log_keys.insert(address, keys.clone());
        keys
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
            blob.storage
                .push((entry.key().0, entry.key().1, *entry.value()));
        }
        for entry in self.block_hashes.iter() {
            blob.block_hashes.push((*entry.key(), *entry.value()));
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
        Ok(())
    }

    fn retry_rpc<T, F>(&self, mut f: F) -> Result<T, AlloyDBError>
    where
        F: FnMut() -> Result<T, AlloyDBError>,
    {
        let mut backoff = Duration::from_millis(80);
        for attempt in 0..5 {
            match f() {
                Ok(v) => return Ok(v),
                Err(e) => {
                    let msg = e.to_string();
                    let retryable = msg.contains("-32029")
                        || msg.contains("429")
                        || msg.contains("rate limit")
                        || msg.contains("timeout");
                    if !retryable || attempt == 4 {
                        return Err(e);
                    }
                    std::thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_millis(1500));
                }
            }
        }
        unreachable!()
    }
}

/// Thread-local L1 cache wrapping a shared `Arc<ForkDb>`.
pub struct LocalForkCache {
    shared: Arc<ForkDb>,
    accounts: FxHashMap<Address, Option<AccountInfo>>,
    storage: FxHashMap<(Address, StorageKey), StorageValue>,
    block_hashes: FxHashMap<u64, B256>,
}

impl LocalForkCache {
    pub fn new(shared: Arc<ForkDb>) -> Self {
        Self {
            shared,
            accounts: FxHashMap::default(),
            storage: FxHashMap::default(),
            block_hashes: FxHashMap::default(),
        }
    }

    pub fn basic(&mut self, addr: Address) -> Result<Option<AccountInfo>, AlloyDBError> {
        if let Some(a) = self.accounts.get(&addr) {
            return Ok(a.clone());
        }
        let v = self.shared.get_basic(addr)?;
        self.accounts.insert(addr, v.clone());
        Ok(v)
    }

    pub fn storage(&mut self, addr: Address, key: StorageKey) -> Result<StorageValue, AlloyDBError> {
        if let Some(&v) = self.storage.get(&(addr, key)) {
            return Ok(v);
        }
        let v = self.shared.get_storage(addr, key)?;
        self.storage.insert((addr, key), v);
        Ok(v)
    }

    pub fn block_hash(&mut self, number: u64) -> Result<B256, AlloyDBError> {
        if let Some(&h) = self.block_hashes.get(&number) {
            return Ok(h);
        }
        let h = self.shared.get_block_hash(number)?;
        self.block_hashes.insert(number, h);
        Ok(h)
    }

    pub fn code_by_hash(&self, hash: B256) -> Bytecode {
        self.shared.code_by_hash(hash)
    }
}

impl loom_fuzz_bridge::topology::StateFetcher for ForkDb {
    fn code_at(&self, address: [u8; 20]) -> Result<Vec<u8>, loom_fuzz_bridge::BridgeError> {
        Ok(self.get_code(Address::from(address)))
    }

    fn storage_at(
        &self,
        address: [u8; 20],
        slot: [u8; 32],
    ) -> Result<[u8; 32], loom_fuzz_bridge::BridgeError> {
        let val = self
            .get_storage(Address::from(address), U256::from_be_bytes(slot))
            .unwrap_or(U256::ZERO);
        Ok(val.to_be_bytes::<32>())
    }

    fn recent_log_addresses(
        &self,
        address: [u8; 20],
    ) -> Result<Vec<[u8; 20]>, loom_fuzz_bridge::BridgeError> {
        let Some(val) = self.get_logs_json(Address::from(address)) else {
            return Ok(Vec::new());
        };
        let mut out: Vec<[u8; 20]> = Vec::new();
        if let Some(arr) = val.as_array() {
            for log in arr.iter().take(64) {
                if let Some(topics) = log.get("topics").and_then(|t| t.as_array()) {
                    for topic in topics.iter().skip(1) {
                        if let Some(s) = topic.as_str() {
                            if let Ok(u) = crate::calculus::parse_u256_hex(s) {
                                let b = u.to_be_bytes::<32>();
                                if b[..12].iter().all(|&x| x == 0)
                                    && b[12..].iter().any(|&x| x != 0)
                                {
                                    let mut a = [0u8; 20];
                                    a.copy_from_slice(&b[12..32]);
                                    if !out.contains(&a) && out.len() < 32 {
                                        out.push(a);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

fn parse_u256_hex_word(s: &str) -> Option<U256> {
    let clean = s.trim().strip_prefix("0x").or_else(|| s.trim().strip_prefix("0X")).unwrap_or(s.trim());
    if clean.is_empty() || clean.len() > 64 {
        return None;
    }
    U256::from_str_radix(clean, 16).ok()
}
