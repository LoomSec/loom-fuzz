//! Input loader: `.lep` LOOMEP shards, raw runtime bytecode (bytes/hex), and
//! multi-contract deployment manifests (`DeploymentManifest`) -> `AnalysisBundle`.

use std::fs;
use std::path::{Path, PathBuf};

use loom_evm::bytecode::{parse_hex_bytes, Bytecode};
use loom_evm::cfg::{self, Program as CfgProgram};
use loom_evm::corpus::{address_of, parse_address_hex, DeploymentManifest};
use loom_evm::ep::shard::{read_shard, write_shard};
use loom_evm::ep::Program as EpProgram;
use loom_evm::exact::{BuildInput, BuildResult, ExactBuilder};
use loom_evm::sem::engine::Engine;
use tiny_keccak::{Hasher, Keccak};

use crate::error::BridgeError;
use crate::icfg::ExactIcfg;

/// Input source for one contract in an [`AnalysisBundle`].
#[derive(Clone, Debug)]
pub enum ContractSource {
    /// Pre-compiled compact binary `LOOMEP` (`.lep`) shard bytes.
    LepBytes(Vec<u8>),
    /// Path to a `.lep` shard on disk.
    LepPath(PathBuf),
    /// Raw EVM runtime bytecode bytes.
    RuntimeBytes(Vec<u8>),
    /// Hex-encoded EVM runtime bytecode (optional `0x` prefix).
    RuntimeHex(String),
    /// Path to a file containing hex-encoded EVM runtime bytecode.
    RuntimeHexPath(PathBuf),
}

/// One contract specification for [`AnalysisBundle::load`].
#[derive(Clone, Debug)]
pub struct ContractInput {
    /// On-chain 20-byte address (all-zero when unbound).
    pub address: [u8; 20],
    /// Optional human/protocol role label (e.g. `"proxy"`, `"impl"`, `"vault"`).
    pub role: String,
    /// Bytecode or `.lep` shard source.
    pub source: ContractSource,
}

impl ContractInput {
    pub fn from_runtime_bytes(bytes: Vec<u8>) -> Self {
        Self {
            address: [0u8; 20],
            role: String::new(),
            source: ContractSource::RuntimeBytes(bytes),
        }
    }

    pub fn from_runtime_hex(hex: impl Into<String>) -> Self {
        Self {
            address: [0u8; 20],
            role: String::new(),
            source: ContractSource::RuntimeHex(hex.into()),
        }
    }

    pub fn from_runtime_hex_path(path: impl Into<PathBuf>) -> Self {
        Self {
            address: [0u8; 20],
            role: String::new(),
            source: ContractSource::RuntimeHexPath(path.into()),
        }
    }

    pub fn from_lep_bytes(bytes: Vec<u8>) -> Self {
        Self {
            address: [0u8; 20],
            role: String::new(),
            source: ContractSource::LepBytes(bytes),
        }
    }

    pub fn from_lep_path(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let addr = address_of(&path).unwrap_or([0u8; 20]);
        Self {
            address: addr,
            role: String::new(),
            source: ContractSource::LepPath(path),
        }
    }

    pub fn with_address(mut self, address: [u8; 20]) -> Self {
        self.address = address;
        self
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role = role.into();
        self
    }
}

/// Analyzed single-contract artifact: closed EP, exact CFG, and indexed ICFG.
#[derive(Clone, Debug)]
pub struct ContractUnit {
    /// Zero-based index inside [`AnalysisBundle::contracts`].
    pub index: u32,
    /// Bound 20-byte address (all zeros if unbound).
    pub address: [u8; 20],
    /// Optional deployment role label.
    pub role: String,
    /// Keccak-256 of runtime bytecode.
    pub codehash: [u8; 32],
    /// Public effect program (`loom_evm::ep::Program`).
    pub program: EpProgram,
    /// Exact function-cut CFG (`loom_evm::cfg::Program`).
    pub cfg: CfgProgram,
    /// Context-sensitive ICFG helper view built from `cfg`.
    pub icfg: ExactIcfg,
}

impl ContractUnit {
    /// Raw runtime bytecode slice embedded in the EP program.
    pub fn runtime_code(&self) -> &[u8] {
        self.program.code()
    }

    /// Serializes this unit's `ep::Program` as a deterministic `.lep` shard.
    pub fn to_lep_bytes(&self) -> Result<Vec<u8>, BridgeError> {
        write_shard(&self.program).map_err(BridgeError::ShardDecode)
    }

    /// Lowercase hex codehash (without `0x`).
    pub fn codehash_hex(&self) -> String {
        encode_hex_no_prefix(&self.codehash)
    }

    /// Lowercase `0x`-prefixed address string.
    pub fn address_hex(&self) -> String {
        format!("0x{}", encode_hex_no_prefix(&self.address))
    }
}

/// Multi-contract analysis bundle ready for LoomQL detection, ICFG distance,
/// RAW dependency slicing, and seed compilation.
#[derive(Clone, Debug)]
pub struct AnalysisBundle {
    pub contracts: Vec<ContractUnit>,
    /// Directed inter-contract links `(from_index, to_index)` (e.g. proxy -> impl).
    pub links: Vec<(u32, u32)>,
}

impl AnalysisBundle {
    /// Loads a single contract from raw runtime bytecode bytes.
    pub fn from_runtime_bytes(bytes: Vec<u8>) -> Result<Self, BridgeError> {
        Self::load(vec![ContractInput::from_runtime_bytes(bytes)], Vec::new())
    }

    /// Loads a single contract from hex-encoded runtime bytecode.
    pub fn from_runtime_hex(hex: &str) -> Result<Self, BridgeError> {
        Self::load(vec![ContractInput::from_runtime_hex(hex)], Vec::new())
    }

    /// Loads a single contract from a hex file on disk (e.g. `*.bin-runtime`).
    pub fn from_runtime_hex_file(path: &Path) -> Result<Self, BridgeError> {
        Self::load(vec![ContractInput::from_runtime_hex_path(path)], Vec::new())
    }

    /// Loads a single contract from in-memory `LOOMEP` (`.lep`) shard bytes.
    pub fn from_lep_bytes(bytes: Vec<u8>) -> Result<Self, BridgeError> {
        Self::load(vec![ContractInput::from_lep_bytes(bytes)], Vec::new())
    }

    /// Loads a single contract from a `.lep` shard file on disk.
    pub fn from_lep_file(path: &Path) -> Result<Self, BridgeError> {
        Self::load(vec![ContractInput::from_lep_path(path)], Vec::new())
    }

    /// Loads a multi-contract bundle from a `loom-evm` `DeploymentManifest` JSON file.
    pub fn from_manifest_file(path: &Path) -> Result<Self, BridgeError> {
        let text = fs::read_to_string(path).map_err(|e| BridgeError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let manifest: DeploymentManifest =
            serde_json::from_str(&text).map_err(|e| BridgeError::Manifest(e.to_string()))?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

        let mut inputs = Vec::with_capacity(manifest.contracts.len());
        let mut stems = Vec::with_capacity(manifest.contracts.len());
        let mut addrs = Vec::with_capacity(manifest.contracts.len());

        for entry in &manifest.contracts {
            let addr = parse_address_hex(&entry.address).ok_or_else(|| {
                BridgeError::Manifest(format!("invalid contract address {:?}", entry.address))
            })?;
            let shard_path = if Path::new(&entry.shard).is_absolute() {
                PathBuf::from(&entry.shard)
            } else {
                base_dir.join(&entry.shard)
            };
            let stem = shard_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let source = if shard_path.extension().and_then(|e| e.to_str()) == Some("lep") {
                ContractSource::LepPath(shard_path)
            } else {
                ContractSource::RuntimeHexPath(shard_path)
            };
            inputs.push(ContractInput {
                address: addr,
                role: entry.role.clone(),
                source,
            });
            stems.push(stem);
            addrs.push(addr);
        }

        let resolve = |target: &str| -> Option<u32> {
            if let Some(a) = parse_address_hex(target) {
                if let Some(pos) = addrs.iter().position(|x| *x == a) {
                    return Some(pos as u32);
                }
            }
            let key = target
                .trim()
                .strip_prefix("0x")
                .or_else(|| target.trim().strip_prefix("0X"))
                .unwrap_or(target.trim())
                .to_ascii_lowercase();
            stems.iter().position(|s| s == &key).map(|i| i as u32)
        };

        let mut links = Vec::new();
        for link in &manifest.links {
            let from = resolve(&link.from).ok_or_else(|| {
                BridgeError::Manifest(format!("unresolved link.from {:?}", link.from))
            })?;
            let to = resolve(&link.to).ok_or_else(|| {
                BridgeError::Manifest(format!("unresolved link.to {:?}", link.to))
            })?;
            links.push((from, to));
        }

        Self::load(inputs, links)
    }

    /// Loads an arbitrary list of contract inputs + explicit directed links.
    pub fn load(inputs: Vec<ContractInput>, links: Vec<(u32, u32)>) -> Result<Self, BridgeError> {
        let count = inputs.len();
        for &(from, to) in &links {
            if from as usize >= count || to as usize >= count {
                return Err(BridgeError::InvalidLink { from, to, count });
            }
        }
        let mut contracts = Vec::with_capacity(count);
        for (idx, input) in inputs.into_iter().enumerate() {
            contracts.push(load_contract_unit(idx as u32, input)?);
        }
        Ok(Self { contracts, links })
    }

    /// Convenience view of `ep::Program` references for `loom_evm::lq::run*`.
    pub fn program_refs(&self) -> Vec<&EpProgram> {
        self.contracts.iter().map(|c| &c.program).collect()
    }

    /// Convenience view of 20-byte address bindings for `loom_evm::lq::run*`.
    pub fn bindings(&self) -> Vec<[u8; 20]> {
        self.contracts.iter().map(|c| c.address).collect()
    }

    /// Lookup contract by index.
    pub fn contract(&self, index: u32) -> Option<&ContractUnit> {
        self.contracts.get(index as usize)
    }
}

fn load_contract_unit(index: u32, input: ContractInput) -> Result<ContractUnit, BridgeError> {
    let (program, runtime_bytes) = match input.source {
        ContractSource::LepBytes(bytes) => {
            let program = read_shard(&bytes).map_err(BridgeError::ShardDecode)?;
            let code = program.code().to_vec();
            (program, code)
        }
        ContractSource::LepPath(path) => {
            let bytes = fs::read(&path).map_err(|e| BridgeError::Io {
                path: path.display().to_string(),
                detail: e.to_string(),
            })?;
            let program = read_shard(&bytes).map_err(BridgeError::ShardDecode)?;
            let code = program.code().to_vec();
            (program, code)
        }
        ContractSource::RuntimeBytes(bytes) => {
            let program = analyze_runtime_bytes(&bytes)?;
            (program, bytes)
        }
        ContractSource::RuntimeHex(hex) => {
            let bytes = parse_hex_bytes(&hex).map_err(|e| BridgeError::InvalidHex(e.to_string()))?;
            let program = analyze_runtime_bytes(&bytes)?;
            (program, bytes)
        }
        ContractSource::RuntimeHexPath(path) => {
            let text = fs::read_to_string(&path).map_err(|e| BridgeError::Io {
                path: path.display().to_string(),
                detail: e.to_string(),
            })?;
            let bytes =
                parse_hex_bytes(&text).map_err(|e| BridgeError::InvalidHex(e.to_string()))?;
            let program = analyze_runtime_bytes(&bytes)?;
            (program, bytes)
        }
    };

    let cfg = build_exact_cfg(&runtime_bytes)?;
    let icfg = ExactIcfg::from_cfg(&cfg, runtime_bytes.len());
    let codehash = keccak256(&runtime_bytes);

    Ok(ContractUnit {
        index,
        address: input.address,
        role: input.role,
        codehash,
        program,
        cfg,
        icfg,
    })
}

pub(crate) fn analyze_runtime_bytes(bytes: &[u8]) -> Result<EpProgram, BridgeError> {
    loom_evm::exact::reset_chain_arena();
    let bytecode =
        Bytecode::decode(bytes.to_vec()).map_err(|e| BridgeError::BytecodeDecode(e.to_string()))?;
    let analysis =
        Engine::analyze(&bytecode).map_err(|e| BridgeError::SemanticAnalysis(e.to_string()))?;
    Ok(analysis.program)
}

/// Recovers the exact function-cut CFG directly from raw runtime bytecode.
pub fn build_exact_cfg(runtime_bytes: &[u8]) -> Result<CfgProgram, BridgeError> {
    loom_evm::exact::reset_chain_arena();
    let build_input = BuildInput::new(runtime_bytes.to_vec());
    match ExactBuilder::build(build_input) {
        BuildResult::Complete { artifact, .. } => Ok(cfg::recover_exact(&artifact)),
        other => Err(BridgeError::ExactBuild(format!("{other:?}"))),
    }
}

pub(crate) fn keccak256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Keccak::v256();
    hasher.update(bytes);
    let mut out = [0u8; 32];
    hasher.finalize(&mut out);
    out
}

pub(crate) fn encode_hex_no_prefix(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}
