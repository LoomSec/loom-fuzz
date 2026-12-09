//! 2-level + offline disk-cached `ForkDb` for exact `W_0` SMT storage grounding and concrete `revm` verification.
//!
//! Features:
//! - Block-keyed disk cache (`block_<pinned_block>.json` or `block_latest.json`), independent of `rpc_url`,
//!   so caches captured on an internal Archive Node load identically on air-gapped Colab GPUs.
//! - True offline cache-first boot (`ForkDb::open_offline` / `ForkDb::shared` with empty/`"offline"` RPC URL):
//!   persists full block header (`pinned_block`, `pinned_timestamp`, `chain_id`, `basefee`), accounts,
//!   storage, and block hashes, loading purely from disk with ZERO HTTP RPC calls.
//! - Concurrent-safe atomic merge flush (temp-file + `rename`) on explicit `flush_disk_cache()` AND `Drop`.
//! - Negative caching of `None` accounts (zero repeated RPCs on empty addresses).
//! - Loopback `NO_PROXY` for local `anvil` forks under container proxies.
//! - `-32029` rate-limit exponential backoff retry and bounded 15s adaptive `[2_000, 500, 100]` `eth_getLogs`.

use alloy_eips::BlockId;
use alloy_primitives::{Address, Bytes, B256, U256};
use alloy_provider::{network::Ethereum, Provider, RootProvider};
use alloy_rpc_client::ClientBuilder;
use dashmap::DashMap;
use revm::database::{AlloyDB, AlloyDBError};
use revm::database_interface::{DatabaseRef, WrapDatabaseAsync};
use revm::primitives::{StorageKey, StorageValue};
use revm::state::{AccountInfo, Bytecode};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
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

/// Pinned block header metadata fetched once from the fork RPC (or loaded offline from disk cache).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PinnedBlock {
    pub number: u64,
    pub timestamp: u64,
    pub base_fee_per_gas: Option<u128>,
}

type HttpProvider = RootProvider<Ethereum>;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn is_loopback_url(url: &reqwest::Url) -> bool {
    match url.host_str() {
        Some("localhost") | Some("127.0.0.1") | Some("::1") | Some("[::1]") => true,
        Some(h) if h.starts_with("127.") => true,
        _ => false,
    }
}

fn is_offline_rpc_url(rpc_url: &str) -> bool {
    let trimmed = rpc_url.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("offline")
        || (!trimmed.starts_with("http://") && !trimmed.starts_with("https://"))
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
    #[serde(default)]
    pinned_block: u64,
    #[serde(default)]
    pinned_timestamp: u64,
    #[serde(default)]
    chain_id: u64,
    #[serde(default)]
    basefee: u64,
    #[serde(default)]
    base_fee_per_gas: Option<u128>,
    #[serde(default)]
    accounts: Vec<(Address, Option<DiskAccount>)>,
    #[serde(default)]
    storage: Vec<(Address, U256, U256)>,
    #[serde(default)]
    block_hashes: Vec<(u64, B256)>,
    #[serde(default)]
    log_keys: Vec<(Address, Vec<U256>)>,
}

#[derive(Clone, Serialize, Deserialize)]
struct DiskAccount {
    balance: U256,
    nonce: u64,
    code: Bytes,
}

/// Shared L2 lock-free fork database backed by optional `AlloyDB` RPC + block-keyed disk persistence.
pub struct ForkDb {
    provider: Option<HttpProvider>,
    alloy: Option<WrapDatabaseAsync<AlloyDB<Ethereum, HttpProvider>>>,
    runtime: Option<Arc<tokio::runtime::Runtime>>,
    accounts: DashMap<Address, Option<AccountInfo>>,
    storage: DashMap<(Address, StorageKey), StorageValue>,
    block_hashes: DashMap<u64, B256>,
    log_keys: DashMap<Address, Vec<U256>>,
    bytecodes: Arc<BytecodeCache>,
    pinned: PinnedBlock,
    chain_id: u64,
    basefee: u64,
    disk_path: Option<PathBuf>,
}

type SharedForkKey = (String, u64, Option<PathBuf>);
type SharedForkTable = DashMap<SharedForkKey, Weak<ForkDb>>;
static SHARED_FORKS: OnceLock<SharedForkTable> = OnceLock::new();

impl ForkDb {
    /// Canonical block-keyed disk cache path: `block_<N>.json` (or `block_latest.json` when `N == 0`).
    /// Independent of `rpc_url` so caches written on an archive node load identically offline.
    pub fn disk_cache_path(dir: &Path, block_number: u64) -> PathBuf {
        if block_number > 0 {
            dir.join(format!("block_{block_number}.json"))
        } else {
            dir.join("block_latest.json")
        }
    }

    /// Opens a purely offline `ForkDb` strictly from `disk_cache_dir/block_<block_number>.json`
    /// with ZERO HTTP RPC connections.
    pub fn open_offline(
        disk_cache_dir: &Path,
        block_number: u64,
        bytecodes: Arc<BytecodeCache>,
    ) -> Result<Arc<Self>, String> {
        let cfg = ForkConfig {
            rpc_url: "offline".to_string(),
            block_number,
            api_key: None,
            disk_cache_dir: Some(disk_cache_dir.to_path_buf()),
        };
        Self::shared(&cfg, bytecodes)
    }

    /// Connects (or reuses an active cached instance) for `(rpc_url, block_number, disk_cache_dir)`.
    ///
    /// Cache-first boot: if `disk_cache_dir/block_<N>.json` exists on disk, loads block header,
    /// accounts, storage, and block hashes purely from disk WITHOUT calling HTTP `get_block`.
    /// When `rpc_url` is empty or `"offline"`, never opens any HTTP connection.
    pub fn shared(cfg: &ForkConfig, bytecodes: Arc<BytecodeCache>) -> Result<Arc<Self>, String> {
        let table = SHARED_FORKS.get_or_init(DashMap::new);
        let key: SharedForkKey = (
            cfg.rpc_url.clone(),
            cfg.block_number,
            cfg.disk_cache_dir.clone(),
        );
        if let Some(existing) = table.get(&key).and_then(|w| w.upgrade()) {
            return Ok(existing);
        }

        let offline = is_offline_rpc_url(&cfg.rpc_url);
        let disk_path = cfg
            .disk_cache_dir
            .as_ref()
            .map(|dir| Self::disk_cache_path(dir, cfg.block_number));

        // Cache-first check: load header + state directly from `block_<N>.json` if present.
        let disk_blob: Option<DiskCacheBlob> = disk_path.as_ref().and_then(|p| {
            let raw = std::fs::read(p).ok()?;
            serde_json::from_slice::<DiskCacheBlob>(&raw).ok()
        });

        let (provider_opt, alloy_opt, runtime_opt) = if offline {
            (None, None, None)
        } else {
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
            let alloy_rt = tokio::runtime::Runtime::new()
                .map_err(|e| format!("failed to create alloydb runtime: {e}"))?;
            let block_id = if cfg.block_number > 0 {
                BlockId::from(cfg.block_number)
            } else {
                BlockId::latest()
            };
            let alloy = AlloyDB::new(provider.clone(), block_id);
            (
                Some(provider),
                Some(WrapDatabaseAsync::with_runtime(alloy, alloy_rt)),
                Some(runtime),
            )
        };

        let (pinned, chain_id, basefee) = if let Some(ref blob) = disk_blob {
            let number = if blob.pinned_block > 0 {
                blob.pinned_block
            } else {
                cfg.block_number
            };
            let cid = if blob.chain_id > 0 { blob.chain_id } else { 1 };
            let base_fee_per_gas = blob
                .base_fee_per_gas
                .or_else(|| (blob.basefee > 0).then_some(blob.basefee as u128));
            let basefee_u64 = base_fee_per_gas
                .map(|v| v.min(u64::MAX as u128) as u64)
                .unwrap_or(blob.basefee);
            (
                PinnedBlock {
                    number,
                    timestamp: blob.pinned_timestamp,
                    base_fee_per_gas,
                },
                cid,
                basefee_u64,
            )
        } else if offline {
            let expected = disk_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<no --fork-cache-dir>".to_string());
            return Err(format!(
                "offline fork cache not found at `{expected}` (and no HTTP --fork-url provided)"
            ));
        } else {
            let provider = provider_opt.as_ref().expect("online provider");
            let runtime = runtime_opt.as_ref().expect("online runtime");
            let block_id = if cfg.block_number > 0 {
                BlockId::from(cfg.block_number)
            } else {
                BlockId::latest()
            };
            let p = provider.clone();
            let (blk_num, blk_ts, base_fee_opt, cid) = runtime.block_on(async move {
                let blk = p
                    .get_block(block_id)
                    .await
                    .map_err(|e| format!("failed to fetch fork block {}: {e}", cfg.block_number))?
                    .ok_or_else(|| format!("fork block {} not found", cfg.block_number))?;
                let cid = p.get_chain_id().await.unwrap_or(1);
                Ok::<_, String>((
                    blk.header.number,
                    blk.header.timestamp,
                    blk.header.base_fee_per_gas.map(u128::from),
                    cid,
                ))
            })?;
            (
                PinnedBlock {
                    number: blk_num,
                    timestamp: blk_ts,
                    base_fee_per_gas: base_fee_opt,
                },
                cid,
                base_fee_opt.map(|v| v.min(u64::MAX as u128) as u64).unwrap_or(0),
            )
        };

        // If `cfg.block_number == 0` resolved via RPC to a concrete block, upgrade `disk_path` to `block_<N>.json`.
        let final_disk_path = cfg
            .disk_cache_dir
            .as_ref()
            .map(|dir| Self::disk_cache_path(dir, pinned.number));

        let db = Arc::new(Self {
            provider: provider_opt,
            alloy: alloy_opt,
            runtime: runtime_opt,
            accounts: DashMap::new(),
            storage: DashMap::new(),
            block_hashes: DashMap::new(),
            log_keys: DashMap::new(),
            bytecodes,
            pinned,
            chain_id,
            basefee,
            disk_path: final_disk_path,
        });

        if let Some(blob) = disk_blob {
            db.populate_from_blob(blob);
        } else if let Some(ref path) = db.disk_path {
            let _ = db.load_disk_cache(path);
        }

        table.insert(key, Arc::downgrade(&db));
        Ok(db)
    }

    pub fn pinned(&self) -> PinnedBlock {
        self.pinned
    }

    pub fn chain_id(&self) -> u64 {
        self.chain_id
    }

    pub fn basefee(&self) -> u64 {
        self.basefee
    }

    pub fn is_offline(&self) -> bool {
        self.provider.is_none()
    }

    pub fn bytecodes(&self) -> &Arc<BytecodeCache> {
        &self.bytecodes
    }

    /// Reads an account (with L2 + disk cache and `-32029` retry; returns `Ok(None)` in offline mode on miss).
    pub fn get_basic(&self, address: Address) -> Result<Option<AccountInfo>, AlloyDBError> {
        if let Some(cached) = self.accounts.get(&address) {
            return Ok(cached.clone());
        }
        let Some(ref alloy) = self.alloy else {
            return Ok(None);
        };
        let fetched = self.retry_rpc(|| alloy.basic_ref(address))?;
        let processed = fetched.map(|mut info| {
            if let Some(ref code) = info.code {
                if !code.is_empty() {
                    let (hash, analyzed) =
                        self.bytecodes.get_or_analyze(code.original_bytes().as_ref());
                    info.code_hash = hash;
                    info.code = Some(analyzed);
                }
            } else if info.code_hash != revm::primitives::KECCAK_EMPTY {
                if let Ok(code) = alloy.code_by_hash_ref(info.code_hash) {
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

    /// Reads a storage slot (with L2 + disk cache and `-32029` retry; returns `0` in offline mode on miss).
    pub fn get_storage(
        &self,
        address: Address,
        index: StorageKey,
    ) -> Result<StorageValue, AlloyDBError> {
        if let Some(cached) = self.storage.get(&(address, index)) {
            return Ok(*cached);
        }
        let Some(ref alloy) = self.alloy else {
            return Ok(U256::ZERO);
        };
        let val = self.retry_rpc(|| alloy.storage_ref(address, index))?;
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

    /// Reads a block hash (cached; returns `B256::ZERO` in offline mode on miss).
    pub fn get_block_hash(&self, number: u64) -> Result<B256, AlloyDBError> {
        if let Some(h) = self.block_hashes.get(&number) {
            return Ok(*h);
        }
        let Some(ref alloy) = self.alloy else {
            return Ok(B256::ZERO);
        };
        let h = self.retry_rpc(|| alloy.block_hash_ref(number))?;
        self.block_hashes.insert(number, h);
        Ok(h)
    }

    pub fn code_by_hash(&self, hash: B256) -> Bytecode {
        if let Some(c) = self.bytecodes.get(&hash) {
            return c;
        }
        self.alloy
            .as_ref()
            .and_then(|a| a.code_by_hash_ref(hash).ok())
            .unwrap_or_default()
    }

    /// Adaptive ascending `eth_getLogs` query (`[64 -> 512 -> 2_000]` block windows, capped at 5s per
    /// attempt): high-volume contracts (WETH/USDC/routers) return in ~15ms on the first 64-block window
    /// instead of stalling on 2,000-block scans, while dormant contracts widen automatically.
    /// Returns `None` immediately in offline mode.
    pub fn get_logs_json(&self, address: Address) -> Option<serde_json::Value> {
        let provider = self.provider.as_ref()?.clone();
        let runtime = self.runtime.as_ref()?;
        let to_blk = self.pinned.number;
        let addr_hex = format!("0x{}", alloy_primitives::hex::encode(address.as_slice()));
        runtime.block_on(async move {
            let mut last_empty: Option<serde_json::Value> = None;
            for window in [64u64, 512u64, 2_000u64] {
                let from_blk = to_blk.saturating_sub(window);
                let filter = serde_json::json!({
                    "address": addr_hex,
                    "fromBlock": format!("0x{from_blk:x}"),
                    "toBlock": format!("0x{to_blk:x}"),
                });
                let fut = provider
                    .raw_request::<_, serde_json::Value>("eth_getLogs".into(), (filter,));
                if let Ok(Ok(val)) = tokio::time::timeout(Duration::from_secs(5), fut).await {
                    if let Some(arr) = val.as_array() {
                        if !arr.is_empty() {
                            return Some(val);
                        }
                        last_empty = Some(val);
                    }
                } else {
                    break;
                }
            }
            last_empty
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

    /// Atomically merges and persists the L2 cache + block header to `block_<N>.json` if
    /// `disk_cache_dir` was configured. Safe under concurrent parallel worker processes.
    pub fn flush_disk_cache(&self) -> Result<(), String> {
        let Some(path) = &self.disk_path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create fork cache dir: {e}"))?;
        }

        // Acquire an exclusive OS file lock on `<path>.lock` so concurrent workers writing
        // to the same `block_<N>.json` serialize their read-merge-rename without lost updates.
        let lock_fname = format!(
            "{}.lock",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("block_cache.json")
        );
        let lock_path = path.with_file_name(lock_fname);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("failed to open fork cache lock: {e}"))?;
        lock_file
            .lock()
            .map_err(|e| format!("failed to lock fork cache: {e}"))?;

        // Merge with any concurrent on-disk `block_<N>.json` so parallel workers never clobber entries.
        let mut merged_accounts: BTreeMap<Address, Option<DiskAccount>> = BTreeMap::new();
        let mut merged_storage: BTreeMap<(Address, U256), U256> = BTreeMap::new();
        let mut merged_hashes: BTreeMap<u64, B256> = BTreeMap::new();
        let mut merged_log_keys: BTreeMap<Address, Vec<U256>> = BTreeMap::new();

        let mut pinned_block = self.pinned.number;
        let mut pinned_timestamp = self.pinned.timestamp;
        let mut chain_id = self.chain_id;
        let mut basefee = self.basefee;
        let mut base_fee_per_gas = self.pinned.base_fee_per_gas;

        if let Ok(raw) = std::fs::read(path) {
            if let Ok(existing) = serde_json::from_slice::<DiskCacheBlob>(&raw) {
                if pinned_block == 0 {
                    pinned_block = existing.pinned_block;
                }
                if pinned_timestamp == 0 {
                    pinned_timestamp = existing.pinned_timestamp;
                }
                if chain_id == 0 {
                    chain_id = existing.chain_id;
                }
                if basefee == 0 {
                    basefee = existing.basefee;
                }
                if base_fee_per_gas.is_none() {
                    base_fee_per_gas = existing
                        .base_fee_per_gas
                        .or_else(|| (existing.basefee > 0).then_some(existing.basefee as u128));
                }
                for (addr, acc) in existing.accounts {
                    merged_accounts.insert(addr, acc);
                }
                for (addr, slot, val) in existing.storage {
                    merged_storage.insert((addr, slot), val);
                }
                for (num, h) in existing.block_hashes {
                    merged_hashes.insert(num, h);
                }
                for (addr, keys) in existing.log_keys {
                    merged_log_keys.insert(addr, keys);
                }
            }
        }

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
            merged_accounts.insert(*entry.key(), disk);
        }
        for entry in self.storage.iter() {
            merged_storage.insert((entry.key().0, entry.key().1), *entry.value());
        }
        for entry in self.block_hashes.iter() {
            merged_hashes.insert(*entry.key(), *entry.value());
        }
        for entry in self.log_keys.iter() {
            merged_log_keys.insert(*entry.key(), entry.value().clone());
        }

        let blob = DiskCacheBlob {
            pinned_block,
            pinned_timestamp,
            chain_id: if chain_id > 0 { chain_id } else { 1 },
            basefee: base_fee_per_gas
                .map(|v| v.min(u64::MAX as u128) as u64)
                .unwrap_or(basefee),
            base_fee_per_gas,
            accounts: merged_accounts.into_iter().collect(),
            storage: merged_storage
                .into_iter()
                .map(|((a, s), v)| (a, s, v))
                .collect(),
            block_hashes: merged_hashes.into_iter().collect(),
            log_keys: merged_log_keys.into_iter().collect(),
        };

        let bytes = serde_json::to_vec(&blob).map_err(|e| format!("cache serialize: {e}"))?;
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("block_cache.json");
        let tmp = path.with_file_name(format!("{fname}.tmp.{}.{seq:x}", std::process::id()));
        std::fs::write(&tmp, bytes).map_err(|e| format!("cache write: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("cache rename: {e}"))?;
        drop(lock_file);
        Ok(())
    }

    fn load_disk_cache(&self, path: &Path) -> Result<(), String> {
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let blob: DiskCacheBlob = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        self.populate_from_blob(blob);
        Ok(())
    }

    fn populate_from_blob(&self, blob: DiskCacheBlob) {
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
        for (addr, keys) in blob.log_keys {
            self.log_keys.insert(addr, keys);
        }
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

impl Drop for ForkDb {
    fn drop(&mut self) {
        // Only flush on drop if online (or if cache file already exists and we have data).
        if self.disk_path.is_some() && !self.is_offline() {
            let _ = self.flush_disk_cache();
        }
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
    let clean = s
        .trim()
        .strip_prefix("0x")
        .or_else(|| s.trim().strip_prefix("0X"))
        .unwrap_or(s.trim());
    if clean.is_empty() || clean.len() > 64 {
        return None;
    }
    U256::from_str_radix(clean, 16).ok()
}
