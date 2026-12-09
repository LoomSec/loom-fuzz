//! Shared Solidity templates, Foundry project layout, and deterministic formatting helpers.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use alloy_primitives::U256;
use loom_fuzz_oracle::{hex_addr, hex_bytes, Poc, PocDeployment, TxStep};
use tiny_keccak::{Hasher, Keccak};

use crate::synth::PocgenError;

/// Canonical Foundry `Vm` cheatcode precompile address (`address(uint160(uint256(keccak256("hevm cheat code"))))`).
pub(crate) const VM_ADDRESS: &str = "0x7109709ECfa91a80626fF3989D68f67F5b1DD12D";

/// Files written into an output Foundry PoC directory.
#[derive(Debug, Default)]
pub(crate) struct ProjectArtifacts {
    pub(crate) foundry_toml: String,
    pub(crate) run_sh: Option<String>,
    pub(crate) readme_md: String,
    pub(crate) extra_src: Vec<(String, String)>,
    pub(crate) extra_test: Vec<(String, String)>,
}

/// Writes a self-contained Foundry project cleanly to `out_dir`.
pub(crate) fn write_project(out_dir: &Path, artifacts: &ProjectArtifacts) -> Result<(), PocgenError> {
    let src_dir = out_dir.join("src");
    let test_dir = out_dir.join("test");
    fs::create_dir_all(&src_dir).map_err(PocgenError::Io)?;
    fs::create_dir_all(&test_dir).map_err(PocgenError::Io)?;

    fs::write(out_dir.join("foundry.toml"), &artifacts.foundry_toml).map_err(PocgenError::Io)?;
    fs::write(out_dir.join("README.md"), &artifacts.readme_md).map_err(PocgenError::Io)?;

    if let Some(script) = &artifacts.run_sh {
        let path = out_dir.join("run.sh");
        fs::write(&path, script).map_err(PocgenError::Io)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&path).map_err(PocgenError::Io)?.permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).map_err(PocgenError::Io)?;
        }
    }

    for (name, content) in &artifacts.extra_src {
        fs::write(src_dir.join(name), content).map_err(PocgenError::Io)?;
    }
    for (name, content) in &artifacts.extra_test {
        fs::write(test_dir.join(name), content).map_err(PocgenError::Io)?;
    }
    Ok(())
}

/// Generates `foundry.toml` (zero external `forge-std` dependencies).
pub(crate) fn foundry_toml(fork: bool) -> String {
    let mut s = String::from(
        "[profile.default]\n\
         src = \"src\"\n\
         test = \"test\"\n\
         out = \"out\"\n\
         libs = []\n\
         solc_version = \"0.8.19\"\n\
         optimizer = true\n\
         optimizer_runs = 200\n",
    );
    if fork {
        s.push_str(
            "\n[profile.fork]\n\
             eth_rpc_url = \"${BLOCKMACHINE_RPC_URL}\"\n",
        );
    }
    s
}

/// Generates `run.sh` with automatic `NO_PROXY=127.0.0.1,localhost` isolation for local anvil/fork proxies.
pub(crate) fn run_sh(poc: &Poc, fork: bool) -> String {
    let block_arg = poc
        .fork
        .as_ref()
        .filter(|f| f.block_number > 0)
        .map(|f| format!(" --fork-block-number {}", f.block_number))
        .unwrap_or_default();
    let default_rpc = poc
        .fork
        .as_ref()
        .map(|f| f.rpc_url.as_str())
        .unwrap_or("https://rpc-eth.blockmachine.io");

    if !fork {
        return "#!/usr/bin/env bash\n\
                set -euo pipefail\n\
                export NO_PROXY=\"${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost\"\n\
                export no_proxy=\"$NO_PROXY\"\n\
                exec forge test -vv \"$@\"\n"
            .to_string();
    }

    format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         export NO_PROXY=\"${{NO_PROXY:+$NO_PROXY,}}127.0.0.1,localhost\"\n\
         export no_proxy=\"$NO_PROXY\"\n\
         RPC=\"${{BLOCKMACHINE_RPC_URL:-{default_rpc}}}\"\n\
         KEY=\"${{BLOCKMACHINE_API_KEY:-}}\"\n\
         if [ -n \"$KEY\" ]; then\n\
           PORT=\"${{ANVIL_PORT:-18545}}\"\n\
           anvil --host 127.0.0.1 --port \"$PORT\" --fork-url \"$RPC\"{block_arg} --fork-header \"Authorization: Bearer $KEY\" --silent &\n\
           ANVIL_PID=$!\n\
           trap 'kill \"$ANVIL_PID\" 2>/dev/null || true' EXIT\n\
           for _ in $(seq 1 60); do\n\
             if (echo >/dev/tcp/127.0.0.1/\"$PORT\") 2>/dev/null; then break; fi\n\
             sleep 0.1\n\
           done\n\
           forge test -vv --fork-url \"http://127.0.0.1:$PORT\" \"$@\"\n\
         else\n\
           exec forge test -vv --fork-url \"$RPC\"{block_arg} \"$@\"\n\
         fi\n"
    )
}

/// Minimal zero-dependency `Vm` cheatcode interface.
pub(crate) fn vm_sol() -> String {
    r#"// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

interface Vm {
    function etch(address target, bytes calldata newRuntimeBytecode) external;
    function store(address target, bytes32 slot, bytes32 value) external;
    function load(address target, bytes32 slot) external view returns (bytes32);
    function deal(address account, uint256 newBalance) external;
    function prank(address msgSender) external;
    function prank(address msgSender, address txOrigin) external;
    function startPrank(address msgSender) external;
    function stopPrank() external;
    function warp(uint256 newTimestamp) external;
    function roll(uint256 newHeight) external;
    function createSelectFork(string calldata urlOrAlias) external returns (uint256);
    function createSelectFork(string calldata urlOrAlias, uint256 blockNumber) external returns (uint256);
}
"#
    .to_string()
}

/// Minimal ERC20 interface.
pub(crate) fn ierc20_sol() -> String {
    r#"// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

interface IERC20 {
    function balanceOf(address account) external view returns (uint256);
    function allowance(address owner, address spender) external view returns (uint256);
    function approve(address spender, uint256 amount) external returns (bool);
    function transfer(address to, uint256 amount) external returns (bool);
    function transferFrom(address from, address to, uint256 amount) external returns (bool);
}
"#
    .to_string()
}

/// Minimal ERC721 interface.
pub(crate) fn ierc721_sol() -> String {
    r#"// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

interface IERC721 {
    function ownerOf(uint256 tokenId) external view returns (address);
}
"#
    .to_string()
}

/// Self-contained MockERC20 with deterministic storage layout:
/// - slot 0: `mapping(address => uint256) balanceOf`
/// - slot 1: `mapping(address => mapping(address => uint256)) allowance`
pub(crate) fn mock_erc20_sol() -> String {
    r#"// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

contract MockERC20 {
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
    }

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        return true;
    }

    function transfer(address to, uint256 amount) external returns (bool) {
        require(balanceOf[msg.sender] >= amount, "MockERC20: insufficient balance");
        balanceOf[msg.sender] -= amount;
        balanceOf[to] += amount;
        return true;
    }

    function transferFrom(address from, address to, uint256 amount) external returns (bool) {
        require(balanceOf[from] >= amount, "MockERC20: insufficient balance");
        uint256 allowed = allowance[from][msg.sender];
        if (allowed != type(uint256).max) {
            require(allowed >= amount, "MockERC20: insufficient allowance");
            allowance[from][msg.sender] = allowed - amount;
        }
        balanceOf[from] -= amount;
        balanceOf[to] += amount;
        return true;
    }
}
"#
    .to_string()
}

/// Formats a 20-byte address as a Solidity `address(uint160(0x00...))` expression.
/// The leading `00` avoids Solc Error 9429 EIP-55 checksum checks on 40-hex literals.
pub(crate) fn addr_expr(addr: [u8; 20]) -> String {
    let mut s = String::with_capacity(61);
    s.push_str("address(uint160(0x00");
    for b in addr {
        let _ = write!(&mut s, "{b:02x}");
    }
    s.push_str("))");
    s
}

/// Formats a `U256` as a 64-hex-digit `0x...` literal.
pub(crate) fn u256_hex64(v: U256) -> String {
    let bytes: [u8; 32] = v.to_be_bytes();
    let mut s = String::with_capacity(66);
    s.push_str("0x");
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Formats arbitrary bytes as a Solidity `hex"..."` literal.
pub(crate) fn hex_literal(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(5 + bytes.len() * 2);
    s.push_str("hex\"");
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s.push('"');
    s
}

/// Renders `vm.store(target, bytes32(...), bytes32(...));` lines for every prestate slot.
pub(crate) fn render_prestate_stores(target_expr: &str, prestate: &[(U256, U256)]) -> String {
    let mut out = String::new();
    for &(slot, val) in prestate {
        let _ = writeln!(
            out,
            "        vm.store({target_expr}, bytes32(uint256({})), bytes32(uint256({})));",
            u256_hex64(slot),
            u256_hex64(val),
        );
    }
    out
}

/// Renders `vm.warp(block.timestamp + dt);` and `vm.roll(block.number + db);` for steps
/// with non-zero `timestamp_delta` / `block_delta` (`\lambda_{EVM}` `warp`/`roll`).
pub(crate) fn render_step_env_advances(indent: &str, step: &TxStep) -> String {
    let mut out = String::new();
    if step.timestamp_delta > 0 {
        let _ = writeln!(
            out,
            "{indent}vm.warp(block.timestamp + {});",
            step.timestamp_delta
        );
    }
    if step.block_delta > 0 {
        let _ = writeln!(out, "{indent}vm.roll(block.number + {});", step.block_delta);
    }
    out
}

/// Renders `vm.etch(deployAddr, hex"...");` lines for every auxiliary deployment in `poc.deployments`.
pub(crate) fn render_deploy_etches(deployments: &[PocDeployment]) -> Result<String, PocgenError> {
    let mut out = String::new();
    for (idx, dep) in deployments.iter().enumerate() {
        let addr = hex_addr(&dep.address)
            .map_err(|e| PocgenError::BadPoc(format!("deployments[{idx}].address: {e}")))?;
        let code = hex_bytes(&dep.runtime_hex)
            .map_err(|e| PocgenError::BadPoc(format!("deployments[{idx}].runtime_hex: {e}")))?;
        let _ = writeln!(
            out,
            "        vm.etch({}, {});",
            addr_expr(addr),
            hex_literal(&code),
        );
    }
    Ok(out)
}

/// Computes `keccak256(abi.encode(key, base_slot))` for Solidity `mapping(address => T)`.
pub(crate) fn mapping_slot_addr(key: [u8; 20], base_slot: U256) -> U256 {
    let mut preimage = [0u8; 64];
    preimage[12..32].copy_from_slice(&key);
    preimage[32..64].copy_from_slice(&base_slot.to_be_bytes::<32>());
    keccak256_u256(&preimage)
}

/// Computes `keccak256(abi.encode(inner_key, keccak256(abi.encode(outer_key, base_slot))))`
/// for nested `mapping(address => mapping(address => T))` (ERC20 allowance layout).
pub(crate) fn nested_mapping_slot_addr(
    outer_key: [u8; 20],
    inner_key: [u8; 20],
    base_slot: U256,
) -> U256 {
    let first = mapping_slot_addr(outer_key, base_slot);
    mapping_slot_addr(inner_key, first)
}

/// Computes 4-byte function selector via keccak256.
pub(crate) fn selector_u32(sig: &str) -> u32 {
    let mut h = Keccak::v256();
    h.update(sig.as_bytes());
    let mut out = [0u8; 32];
    h.finalize(&mut out);
    u32::from_be_bytes([out[0], out[1], out[2], out[3]])
}

pub(crate) fn keccak256_u256(bytes: &[u8]) -> U256 {
    let mut h = Keccak::v256();
    h.update(bytes);
    let mut out = [0u8; 32];
    h.finalize(&mut out);
    U256::from_be_bytes(out)
}
