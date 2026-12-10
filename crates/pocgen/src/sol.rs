//! Shared Solidity templates, Foundry project layout, and deterministic formatting helpers.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use alloy_primitives::U256;
use loom_fuzz_oracle::{hex_addr, hex_bytes, Poc, PocDeployment, TxStep};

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
        .filter(|s| !s.is_empty() && *s != "offline")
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

/// Formats a 20-byte address as a Solidity `address(uint160(0x00...))` expression.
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
/// with non-zero `timestamp_delta` / `block_delta`.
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

/// Renders `vm.etch(deployAddr, hex"...");` lines for every auxiliary router/callback deployment.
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
