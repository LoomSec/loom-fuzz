//! Automatic On-Chain Protocol Topology Closure.
//!
//! Given seed contract address(es) and a [`StateFetcher`] (implemented by `crates/cegis`'s
//! `ForkDb` or a mock in tests), automatically discovers the closed protocol graph:
//!
//! 1. **Proxy / Beacon / Diamond / Minimal Clone resolution** (EIP-1967 implementation &
//!    beacon slots, OpenZeppelin legacy proxy slot, EIP-1167 minimal proxy bytecode, and
//!    EIP-2535 Diamond `facetAddresses()`).
//! 2. **Storage-referenced contracts** (low contiguous storage slots `0..=low_slot_probe_max`
//!    plus static scalar storage slots observed in each compiled `.lep` graph).
//! 3. **Bytecode `PUSH20` embedded contract addresses** (immutable tokens, pools, routers, oracles).
//! 4. **Log-interacting contract addresses** (`StateFetcher::recent_log_addresses`).
//!
//! Every discovered runtime bytecode is deduplicated & cached by `keccak256(code)` so identical
//! clones/proxies compile to `.lep` + exact CFG/ICFG at most once, returning a closed
//! multi-contract [`AnalysisBundle`] with proxy/diamond `links` automatically populated.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;

use loom_evm::bytecode::Bytecode;
use loom_evm::cfg::Program as CfgProgram;
use loom_evm::ep::graph::NodeOp;
use loom_evm::ep::model::EffectKind;
use loom_evm::ep::Program as EpProgram;
use loom_evm::term::model::Term;
use serde::{Deserialize, Serialize};

use crate::error::BridgeError;
use crate::icfg::ExactIcfg;
use crate::loader::{
    analyze_runtime_bytes_cached, build_exact_icfg_cached, keccak256, AnalysisBundle, ContractUnit,
};
use crate::raw_dep::{classify_slot_term, SlotRoot};

/// EIP-1967 implementation slot: `bytes32(uint256(keccak256('eip1967.proxy.implementation')) - 1)`.
pub const EIP1967_IMPL_SLOT: [u8; 32] = [
    0x36, 0x08, 0x94, 0xa1, 0x3b, 0xa1, 0xa3, 0x21, 0x06, 0x67, 0xc8, 0x28, 0x49, 0x2d, 0xb9,
    0x8d, 0xca, 0x3e, 0x20, 0x76, 0xcc, 0x37, 0x35, 0xa9, 0x20, 0xa3, 0xca, 0x50, 0x5d, 0x38,
    0x2b, 0xbc,
];

/// EIP-1967 beacon slot: `bytes32(uint256(keccak256('eip1967.proxy.beacon')) - 1)`.
pub const EIP1967_BEACON_SLOT: [u8; 32] = [
    0xa3, 0xf0, 0xad, 0x74, 0xe5, 0x42, 0x3a, 0xeb, 0xfd, 0x80, 0xd3, 0xef, 0x43, 0x46, 0x57,
    0x83, 0x35, 0xa9, 0xa7, 0x2a, 0xea, 0xee, 0x59, 0xff, 0x6c, 0xb3, 0x58, 0x2b, 0x35, 0x13,
    0x3d, 0x50,
];

/// OpenZeppelin legacy proxy implementation slot: `keccak256('org.zeppelinos.proxy.implementation')`.
pub const OZ_LEGACY_IMPL_SLOT: [u8; 32] = [
    0x70, 0x50, 0xc9, 0xe0, 0xf4, 0xca, 0x76, 0x9c, 0x69, 0xbd, 0x3a, 0x8e, 0xf7, 0x40, 0xbc,
    0x37, 0x93, 0x4f, 0x8e, 0x2c, 0x03, 0x6e, 0x5a, 0x72, 0x3f, 0xd8, 0xee, 0x04, 0x8e, 0xd3,
    0xf8, 0xc3,
];

/// `implementation()` selector (`0x5c60da1b`) for EIP-1967 beacons & proxies.
pub const SEL_IMPLEMENTATION: [u8; 4] = [0x5c, 0x60, 0xda, 0x1b];

/// `facetAddresses()` selector (`0x52ef6b2c`) for EIP-2535 Diamond loupe.
pub const SEL_FACET_ADDRESSES: [u8; 4] = [0x52, 0xef, 0x6b, 0x2c];

/// Read-only on-chain state interface consumed by [`discover_topology`].
///
/// Keeping this as a trait decouples `loom-fuzz-bridge` from HTTP/RPC clients while allowing
/// `crates/cegis`'s `ForkDb` (and deterministic unit tests) to plug directly in.
pub trait StateFetcher {
    /// Returns deployed runtime bytecode at `address` (empty `Vec` if EOA / no code).
    fn code_at(&self, address: [u8; 20]) -> Result<Vec<u8>, BridgeError>;

    /// Returns the 32-byte storage word at `(address, slot)`.
    fn storage_at(&self, address: [u8; 20], slot: [u8; 32]) -> Result<[u8; 32], BridgeError>;

    /// Executes a read-only `STATICCALL` (`eth_call`) against `to` with `calldata`.
    /// Default returns empty bytes (graceful no-op when `eth_call` is unavailable).
    fn static_call(&self, _to: [u8; 20], _calldata: &[u8]) -> Result<Vec<u8>, BridgeError> {
        Ok(Vec::new())
    }

    /// Returns distinct contract addresses observed in recent logs emitted by/involving `address`.
    /// Default returns empty `Vec`.
    fn recent_log_addresses(&self, _address: [u8; 20]) -> Result<Vec<[u8; 20]>, BridgeError> {
        Ok(Vec::new())
    }
}

/// Configuration for [`discover_topology`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TopologyConfig {
    /// Maximum BFS discovery depth from seed addresses (default: 2).
    pub max_depth: usize,
    /// Maximum total contracts in the closed [`AnalysisBundle`] (default: 16).
    pub max_contracts: usize,
    /// Probe contiguous low storage slots `0..=low_slot_probe_max` (default: 16).
    pub low_slot_probe_max: u64,
    /// Probe static scalar storage slots observed inside each compiled `.lep` graph (default: true).
    pub probe_lep_scalar_slots: bool,
    /// Probe `PUSH20` addresses embedded in contract bytecode (default: true).
    pub probe_push20_addresses: bool,
    /// Probe interacting contract addresses from `StateFetcher::recent_log_addresses` (default: true).
    pub probe_logs: bool,
    /// Optional `.lep` codehash disk cache directory (falls back to `LOOM_LEP_CACHE_DIR`).
    #[serde(default)]
    pub lep_cache_dir: Option<PathBuf>,
}

impl Default for TopologyConfig {
    fn default() -> Self {
        Self {
            max_depth: 2,
            max_contracts: 16,
            low_slot_probe_max: 16,
            probe_lep_scalar_slots: true,
            probe_push20_addresses: true,
            probe_logs: true,
            lep_cache_dir: None,
        }
    }
}

/// Provenance explaining how a contract entered the closed topology.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DiscoverySource {
    Seed,
    Eip1967Impl { proxy: [u8; 20] },
    Eip1967Beacon { proxy: [u8; 20], beacon: [u8; 20] },
    OzLegacyImpl { proxy: [u8; 20] },
    Eip1167Clone { proxy: [u8; 20] },
    DiamondFacet { diamond: [u8; 20] },
    StorageSlot { from: [u8; 20], slot: [u8; 32] },
    Push20Literal { from: [u8; 20] },
    LogInteraction { from: [u8; 20] },
}

/// Metadata for one contract discovered during topology closure.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DiscoveredContract {
    pub index: u32,
    pub address: [u8; 20],
    pub role: String,
    pub codehash: [u8; 32],
    pub depth: usize,
    pub source: DiscoverySource,
}

/// Result of [`discover_topology`]: a closed multi-contract [`AnalysisBundle`] plus provenance.
#[derive(Clone, Debug)]
pub struct ClosedTopology {
    pub bundle: AnalysisBundle,
    pub discovered: Vec<DiscoveredContract>,
    /// Number of unique runtime codehashes compiled (shows deduplication savings).
    pub unique_codehashes_compiled: usize,
}

struct CompiledTemplate {
    program: EpProgram,
    cfg: Option<CfgProgram>,
    icfg: ExactIcfg,
}

struct TopologyBuilder<'a, F: StateFetcher> {
    fetcher: &'a F,
    max_contracts: usize,
    lep_cache_dir: Option<PathBuf>,
    addr_to_idx: BTreeMap<[u8; 20], u32>,
    compiled_cache: BTreeMap<[u8; 32], CompiledTemplate>,
    units: Vec<ContractUnit>,
    discovered: Vec<DiscoveredContract>,
    link_pairs: BTreeSet<(u32, u32)>,
    queue: VecDeque<([u8; 20], usize)>,
    checked_non_contract: BTreeSet<[u8; 20]>,
}

impl<'a, F: StateFetcher> TopologyBuilder<'a, F> {
    fn new(fetcher: &'a F, max_contracts: usize, lep_cache_dir: Option<PathBuf>) -> Self {
        Self {
            fetcher,
            max_contracts,
            lep_cache_dir,
            addr_to_idx: BTreeMap::new(),
            compiled_cache: BTreeMap::new(),
            units: Vec::new(),
            discovered: Vec::new(),
            link_pairs: BTreeSet::new(),
            queue: VecDeque::new(),
            checked_non_contract: BTreeSet::new(),
        }
    }

    fn register(
        &mut self,
        addr: [u8; 20],
        role: String,
        depth: usize,
        source: DiscoverySource,
        parent_link: Option<u32>,
    ) -> Result<Option<u32>, BridgeError> {
        if is_ignored_address(&addr) {
            return Ok(None);
        }
        if let Some(&existing_idx) = self.addr_to_idx.get(&addr) {
            if let Some(from) = parent_link {
                if from != existing_idx {
                    self.link_pairs.insert((from, existing_idx));
                }
            }
            return Ok(Some(existing_idx));
        }
        if self.units.len() >= self.max_contracts || self.checked_non_contract.contains(&addr) {
            return Ok(None);
        }

        let code = self.fetcher.code_at(addr)?;
        if code.is_empty() {
            self.checked_non_contract.insert(addr);
            return Ok(None);
        }

        let codehash = keccak256(&code);
        if let std::collections::btree_map::Entry::Vacant(e) = self.compiled_cache.entry(codehash) {
            let program = analyze_runtime_bytes_cached(&code, self.lep_cache_dir.as_deref())?;
            let (icfg, exact_cfg) =
                build_exact_icfg_cached(&code, self.lep_cache_dir.as_deref())?;
            e.insert(CompiledTemplate {
                program,
                cfg: exact_cfg,
                icfg,
            });
        }

        let tmpl = self
            .compiled_cache
            .get(&codehash)
            .expect("template just inserted");
        let idx = self.units.len() as u32;
        self.units.push(ContractUnit {
            index: idx,
            address: addr,
            role: role.clone(),
            codehash,
            program: tmpl.program.clone(),
            cfg: tmpl.cfg.clone(),
            icfg: tmpl.icfg.clone(),
        });
        self.discovered.push(DiscoveredContract {
            index: idx,
            address: addr,
            role,
            codehash,
            depth,
            source,
        });
        self.addr_to_idx.insert(addr, idx);
        if let Some(from) = parent_link {
            if from != idx {
                self.link_pairs.insert((from, idx));
            }
        }
        self.queue.push_back((addr, depth));
        Ok(Some(idx))
    }
}

/// Automatically discovers and compiles the closed multi-contract protocol topology starting
/// from `seeds` (`(address, role)`), deduplicating `.lep` compilation by `keccak256(runtime_code)`.
pub fn discover_topology<F: StateFetcher>(
    seeds: &[([u8; 20], String)],
    fetcher: &F,
    cfg: &TopologyConfig,
) -> Result<ClosedTopology, BridgeError> {
    let max_contracts = cfg.max_contracts.max(seeds.len().max(1));
    let mut b = TopologyBuilder::new(fetcher, max_contracts, cfg.lep_cache_dir.clone());

    for (addr, role) in seeds {
        let label = if role.is_empty() {
            "victim".to_string()
        } else {
            role.clone()
        };
        b.register(*addr, label, 0, DiscoverySource::Seed, None)?;
    }

    while let Some((addr, depth)) = b.queue.pop_front() {
        if depth >= cfg.max_depth || b.units.len() >= max_contracts {
            continue;
        }
        let Some(&from_idx) = b.addr_to_idx.get(&addr) else {
            continue;
        };
        let code = b.units[from_idx as usize].runtime_code().to_vec();
        let next_depth = depth + 1;

        // 1. EIP-1167 Minimal Proxy (pure bytecode check, zero RPC).
        if let Some(impl_addr) = parse_eip1167_target(&code) {
            b.register(
                impl_addr,
                "impl".to_string(),
                next_depth,
                DiscoverySource::Eip1167Clone { proxy: addr },
                Some(from_idx),
            )?;
        }

        // 2. EIP-1967 Implementation Slot.
        if let Ok(word) = fetcher.storage_at(addr, EIP1967_IMPL_SLOT) {
            if let Some(impl_addr) = word_as_candidate_address(&word) {
                b.register(
                    impl_addr,
                    "impl".to_string(),
                    next_depth,
                    DiscoverySource::Eip1967Impl { proxy: addr },
                    Some(from_idx),
                )?;
            }
        }

        // 3. EIP-1967 Beacon Slot -> Beacon.implementation().
        if let Ok(word) = fetcher.storage_at(addr, EIP1967_BEACON_SLOT) {
            if let Some(beacon_addr) = word_as_candidate_address(&word) {
                if let Ok(ret) = fetcher.static_call(beacon_addr, &SEL_IMPLEMENTATION) {
                    if let Some(impl_addr) = decode_abi_single_address(&ret) {
                        b.register(
                            impl_addr,
                            "beacon_impl".to_string(),
                            next_depth,
                            DiscoverySource::Eip1967Beacon {
                                proxy: addr,
                                beacon: beacon_addr,
                            },
                            Some(from_idx),
                        )?;
                    }
                }
            }
        }

        // 4. OpenZeppelin Legacy Proxy Slot.
        if let Ok(word) = fetcher.storage_at(addr, OZ_LEGACY_IMPL_SLOT) {
            if let Some(impl_addr) = word_as_candidate_address(&word) {
                b.register(
                    impl_addr,
                    "impl".to_string(),
                    next_depth,
                    DiscoverySource::OzLegacyImpl { proxy: addr },
                    Some(from_idx),
                )?;
            }
        }

        // 5. EIP-2535 Diamond Loupe (`facetAddresses()`).
        if let Ok(ret) = fetcher.static_call(addr, &SEL_FACET_ADDRESSES) {
            for facet_addr in decode_abi_address_array(&ret) {
                b.register(
                    facet_addr,
                    "facet".to_string(),
                    next_depth,
                    DiscoverySource::DiamondFacet { diamond: addr },
                    Some(from_idx),
                )?;
                if b.units.len() >= max_contracts {
                    break;
                }
            }
        }

        if b.units.len() >= max_contracts {
            continue;
        }

        // 6. Contiguous low storage slots `0..=low_slot_probe_max` + `.lep` static scalar slots.
        let mut slots_to_probe: BTreeSet<[u8; 32]> = BTreeSet::new();
        for s in 0..=cfg.low_slot_probe_max {
            let mut slot = [0u8; 32];
            slot[24..32].copy_from_slice(&s.to_be_bytes());
            slots_to_probe.insert(slot);
        }
        if cfg.probe_lep_scalar_slots {
            collect_lep_scalar_slots(&b.units[from_idx as usize].program, &mut slots_to_probe);
        }
        for slot in slots_to_probe {
            if b.units.len() >= max_contracts {
                break;
            }
            if let Ok(word) = fetcher.storage_at(addr, slot) {
                if let Some(target_addr) = word_as_candidate_address(&word) {
                    b.register(
                        target_addr,
                        "dependency".to_string(),
                        next_depth,
                        DiscoverySource::StorageSlot { from: addr, slot },
                        None,
                    )?;
                }
            }
        }

        // 7. Embedded `PUSH20` addresses in runtime bytecode.
        if cfg.probe_push20_addresses && b.units.len() < max_contracts {
            for lit_addr in extract_push20_addresses(&code) {
                if b.units.len() >= max_contracts {
                    break;
                }
                b.register(
                    lit_addr,
                    "embedded".to_string(),
                    next_depth,
                    DiscoverySource::Push20Literal { from: addr },
                    None,
                )?;
            }
        }

        // 8. Recent log-interacting contract addresses.
        if cfg.probe_logs && b.units.len() < max_contracts {
            if let Ok(log_addrs) = fetcher.recent_log_addresses(addr) {
                for log_addr in log_addrs {
                    if b.units.len() >= max_contracts {
                        break;
                    }
                    b.register(
                        log_addr,
                        "log_peer".to_string(),
                        next_depth,
                        DiscoverySource::LogInteraction { from: addr },
                        None,
                    )?;
                }
            }
        }
    }

    let unique_codehashes_compiled = b.compiled_cache.len();
    let bundle = AnalysisBundle {
        contracts: b.units,
        links: b.link_pairs.into_iter().collect(),
    };

    Ok(ClosedTopology {
        bundle,
        discovered: b.discovered,
        unique_codehashes_compiled,
    })
}

/// Parses an EIP-1167 minimal proxy clone runtime bytecode (`363d3d373d3d3d363d73<20B>5af4...`).
pub fn parse_eip1167_target(code: &[u8]) -> Option<[u8; 20]> {
    const PREFIX: &[u8] = &[0x36, 0x3d, 0x3d, 0x37, 0x3d, 0x3d, 0x3d, 0x36, 0x3d, 0x73];
    const SUFFIX: &[u8] = &[0x5a, 0xf4, 0x3d, 0x82, 0x80, 0x3e, 0x90, 0x3d, 0x91, 0x60, 0x2b, 0x57, 0xfd, 0x5b, 0xf3];
    if code.len() == PREFIX.len() + 20 + SUFFIX.len()
        && code.starts_with(PREFIX)
        && code.ends_with(SUFFIX)
    {
        let mut addr = [0u8; 20];
        addr.copy_from_slice(&code[PREFIX.len()..PREFIX.len() + 20]);
        if !is_ignored_address(&addr) {
            return Some(addr);
        }
    }
    None
}

/// Decodes a single ABI-encoded `address` return word (32 bytes, top 12 bytes zero).
pub fn decode_abi_single_address(ret: &[u8]) -> Option<[u8; 20]> {
    if ret.len() < 32 {
        return None;
    }
    let mut word = [0u8; 32];
    word.copy_from_slice(&ret[..32]);
    word_as_candidate_address(&word)
}

/// Decodes an ABI-encoded `address[]` return payload (e.g. EIP-2535 `facetAddresses()`).
pub fn decode_abi_address_array(ret: &[u8]) -> Vec<[u8; 20]> {
    if ret.len() < 64 {
        return Vec::new();
    }
    let offset = read_u64_be(&ret[24..32]) as usize;
    if offset + 32 > ret.len() {
        return Vec::new();
    }
    let len = read_u64_be(&ret[offset + 24..offset + 32]) as usize;
    let max_items = ((ret.len() - (offset + 32)) / 32).min(len).min(128);
    let mut out = Vec::with_capacity(max_items);
    for i in 0..max_items {
        let start = offset + 32 + i * 32;
        let mut word = [0u8; 32];
        word.copy_from_slice(&ret[start..start + 32]);
        if let Some(addr) = word_as_candidate_address(&word) {
            out.push(addr);
        }
    }
    out
}

fn read_u64_be(bytes: &[u8]) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    u64::from_be_bytes(arr)
}

fn word_as_candidate_address(word: &[u8; 32]) -> Option<[u8; 20]> {
    // Require top 12 bytes zero (standard uncompressed storage / ABI address encoding).
    if !word[..12].iter().all(|&b| b == 0) {
        return None;
    }
    let mut addr = [0u8; 20];
    addr.copy_from_slice(&word[12..32]);
    if is_ignored_address(&addr) {
        return None;
    }
    Some(addr)
}

fn is_ignored_address(addr: &[u8; 20]) -> bool {
    // Reject zero address, EVM precompiles (0x01..=0x20), and all-0xff bitmasks.
    if addr.iter().all(|&b| b == 0) || addr.iter().all(|&b| b == 0xff) {
        return true;
    }
    if addr[..19].iter().all(|&b| b == 0) && addr[19] <= 0x20 {
        return true;
    }
    false
}

fn extract_push20_addresses(code: &[u8]) -> Vec<[u8; 20]> {
    let mut out = BTreeSet::new();
    if let Ok(bc) = Bytecode::decode(code.to_vec()) {
        for inst in bc.instructions() {
            if inst.opcode.push_width() == Some(20) && inst.immediate.len() == 20 {
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&inst.immediate);
                if !is_ignored_address(&addr) {
                    out.insert(addr);
                }
            }
        }
    }
    out.into_iter().collect()
}

fn collect_lep_scalar_slots(program: &EpProgram, out: &mut BTreeSet<[u8; 32]>) {
    let graph = program.graph();
    for term in graph.terms.values() {
        if let Term::Storage { slot, .. } | Term::StorageRead { slot, .. } = term {
            if let Some(SlotRoot::Scalar(bytes)) = classify_slot_term(graph, slot, 0) {
                out.insert(bytes);
            }
        }
    }
    for node in graph.nodes.values() {
        match &node.op {
            NodeOp::Read { slot, .. } => {
                if let Some(SlotRoot::Scalar(bytes)) = classify_slot_term(graph, slot, 0) {
                    out.insert(bytes);
                }
            }
            NodeOp::Effect {
                kind: EffectKind::Sstore,
                args,
                ..
            } => {
                if let Some(slot) = args.get("slot") {
                    if let Some(SlotRoot::Scalar(bytes)) = classify_slot_term(graph, slot, 0) {
                        out.insert(bytes);
                    }
                }
            }
            _ => {}
        }
    }
}
