//! Mechanical Foundry project synthesizer directly from `loom-fuzz-poc@4` committed traces
//! `(W_0 -> W_T)`.
//!
//! Emits a self-contained Foundry project containing:
//! - `src/Attacker.sol`: mechanical sequence/callback driver for the committed trace;
//! - `src/Vm.sol`: minimal zero-dependency Foundry cheatcode interface;
//! - `test/PoC.t.sol`: deterministic replay harness etching materialized router/callback
//!   contracts, applying `prestate`/`warp`/`roll`, replaying every committed transaction step,
//!   and asserting strict economic conservation violation (`\Delta V_{net} > 0`) across the
//!   coalition's native ETH and tracked ERC-20 holdings;
//! - `foundry.toml`, `run.sh`, and `README.md`.

use std::fmt::{self, Write as _};
use std::io;
use std::path::{Path, PathBuf};

use alloy_primitives::U256;
use loom_fuzz_oracle::{hex_addr, hex_bytes, Poc, TxStep, POC_FORMAT};

use crate::project::forge_test;
use crate::sol::{
    addr_expr, foundry_toml, hex_literal, render_deploy_etches, render_prestate_stores,
    render_step_env_advances, run_sh, u256_hex64, vm_sol, write_project, ProjectArtifacts,
    VM_ADDRESS,
};

/// Typed error returned by `loom-fuzz-pocgen`.
#[derive(Debug)]
pub enum PocgenError {
    BadPoc(String),
    Io(io::Error),
    ForgeUnavailable(io::Error),
    ForgeFailed { output: String },
}

impl fmt::Display for PocgenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadPoc(msg) => write!(f, "invalid PoC artifact: {msg}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::ForgeUnavailable(e) => write!(f, "Foundry `forge` unavailable on PATH: {e}"),
            Self::ForgeFailed { output } => write!(f, "`forge test` failed:\n{output}"),
        }
    }
}

impl std::error::Error for PocgenError {}

/// Parameters controlling mechanical Foundry PoC synthesis and verification.
#[derive(Clone, Debug)]
pub struct PocgenParams {
    /// Whether to execute `forge test` after writing the Foundry project.
    pub run_forge: bool,
    /// Optional local ETH endowment (wei) applied to the victim contract in non-fork mode when
    /// its initial balance is zero (`default: 10 ether`).
    pub local_victim_eth_wei: U256,
}

impl Default for PocgenParams {
    fn default() -> Self {
        Self {
            run_forge: true,
            local_victim_eth_wei: U256::from(10u64) * U256::from(10u64).pow(U256::from(18u64)),
        }
    }
}

/// Synthesizes a Foundry PoC project to `out_dir` without running `forge test`.
pub fn synthesize_project(
    poc: &Poc,
    code_hex: &str,
    out_dir: &Path,
    fork: bool,
    params: &PocgenParams,
) -> Result<PathBuf, PocgenError> {
    if poc.format != POC_FORMAT {
        return Err(PocgenError::BadPoc(format!(
            "unsupported format {:?} (expected {POC_FORMAT:?})",
            poc.format
        )));
    }
    let steps = poc
        .decode_steps()
        .map_err(|e| PocgenError::BadPoc(e.to_string()))?;
    let contract = poc
        .decode_contract_addr()
        .map_err(|e| PocgenError::BadPoc(e.to_string()))?;
    let prestate_raw = poc
        .decode_prestate()
        .map_err(|e| PocgenError::BadPoc(e.to_string()))?;
    let prestate: Vec<(U256, U256)> = prestate_raw
        .into_iter()
        .map(|(k, v)| (U256::from_be_bytes(k), U256::from_be_bytes(v)))
        .collect();

    let runtime_code = if code_hex.trim().is_empty() {
        Vec::new()
    } else {
        hex_bytes(code_hex).map_err(|e| PocgenError::BadPoc(format!("invalid code_hex: {e}")))?
    };

    if !fork && runtime_code.is_empty() && poc.deployments.is_empty() {
        return Err(PocgenError::BadPoc(
            "local non-fork synthesis requires non-empty contract runtime bytecode or deployments"
                .into(),
        ));
    }

    let artifacts = build_mechanical_artifacts(
        poc,
        &steps,
        &runtime_code,
        &prestate,
        contract,
        fork,
        params,
    )?;
    write_project(out_dir, &artifacts)?;
    Ok(out_dir.to_path_buf())
}

/// Synthesizes a Foundry PoC project and runs `forge test` with default [`PocgenParams`].
pub fn generate_poc(
    poc: &Poc,
    code_hex: &str,
    out_dir: &Path,
    fork: bool,
) -> Result<(PathBuf, String), PocgenError> {
    generate_poc_with(poc, code_hex, out_dir, fork, &PocgenParams::default())
}

/// Synthesizes a Foundry PoC project and optionally executes `forge test`.
pub fn generate_poc_with(
    poc: &Poc,
    code_hex: &str,
    out_dir: &Path,
    fork: bool,
    params: &PocgenParams,
) -> Result<(PathBuf, String), PocgenError> {
    let dir = synthesize_project(poc, code_hex, out_dir, fork, params)?;
    if !params.run_forge {
        return Ok((
            dir,
            format!(
                "synthesized Foundry PoC ({} step(s), fork={fork}); skipped forge test",
                poc.steps.len()
            ),
        ));
    }
    let summary = forge_test(&dir, fork, poc.fork.as_ref())?;
    Ok((dir, summary))
}

fn collect_tracked_tokens(poc: &Poc) -> Vec<[u8; 20]> {
    let mut out = Vec::new();
    for liq in &poc.econ_valuation.token_liquidations {
        if liq.token != [0u8; 20] && !out.contains(&liq.token) {
            out.push(liq.token);
        }
    }
    for call in &poc.trace_calls {
        if let Ok(addr) = hex_addr(&call.to) {
            if addr != [0u8; 20] && !out.contains(&addr) {
                out.push(addr);
            }
        }
    }
    out
}

fn build_mechanical_artifacts(
    poc: &Poc,
    steps: &[TxStep],
    runtime_code: &[u8],
    prestate: &[(U256, U256)],
    contract: [u8; 20],
    fork: bool,
    params: &PocgenParams,
) -> Result<ProjectArtifacts, PocgenError> {
    let deploy_etches = render_deploy_etches(&poc.deployments)?;
    let last_caller = steps.last().map(|s| s.caller).unwrap_or([0xaa; 20]);
    let coalition: Vec<[u8; 20]> = if poc.econ_valuation.coalition.is_empty() {
        vec![last_caller]
    } else {
        poc.econ_valuation.coalition.clone()
    };
    let tokens = collect_tracked_tokens(poc);

    // 1. Mechanical `src/Attacker.sol` sequence driver.
    let mut attacker_sol = String::new();
    let _ = writeln!(attacker_sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(attacker_sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(attacker_sol, "/// Mechanical committed-trace driver synthesized by loom-fuzz v0.4.");
    let _ = writeln!(attacker_sol, "contract Attacker {{");
    let _ = writeln!(attacker_sol, "    address public immutable primaryTarget;\n");
    let _ = writeln!(attacker_sol, "    constructor(address _primaryTarget) {{");
    let _ = writeln!(attacker_sol, "        primaryTarget = _primaryTarget;");
    let _ = writeln!(attacker_sol, "    }}\n");
    let _ = writeln!(attacker_sol, "    receive() external payable {{}}\n");
    let _ = writeln!(
        attacker_sol,
        "    function execStep(address target, bytes calldata data) external payable returns (bool ok, bytes memory ret) {{"
    );
    let _ = writeln!(
        attacker_sol,
        "        (ok, ret) = target.call{{value: msg.value}}(data);"
    );
    let _ = writeln!(attacker_sol, "    }}");
    let _ = writeln!(attacker_sol, "}}");

    // 2. Mechanical `test/PoC.t.sol` replaying `(W_0 -> W_T)` and asserting `\varphi_{econ}`.
    let mut test_sol = String::new();
    let _ = writeln!(test_sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(test_sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(test_sol, "import \"../src/Vm.sol\";");
    let _ = writeln!(test_sol, "import \"../src/Attacker.sol\";\n");
    let _ = writeln!(
        test_sol,
        "/// Mechanical Foundry replay & economic conservation verification test (`{}`).",
        poc.format
    );
    let _ = writeln!(test_sol, "/// Digest: {}", poc.digest);
    let _ = writeln!(test_sol, "/// Net Econ Delta (wei): {}", poc.econ_delta_wei);
    let _ = writeln!(test_sol, "contract PoCTest {{");
    let _ = writeln!(test_sol, "    Vm internal constant vm = Vm({VM_ADDRESS});");
    let _ = writeln!(
        test_sol,
        "    address internal constant PRIMARY_TARGET = {};",
        addr_expr(contract)
    );
    let _ = writeln!(test_sol, "    Attacker internal driver;");
    let _ = writeln!(
        test_sol,
        "    event AssetDelta(address indexed asset, string kind, uint256 beforeBal, uint256 afterBal);"
    );
    let _ = writeln!(
        test_sol,
        "    event StepExecuted(uint256 indexed idx, address indexed target, bool ok);\n"
    );

    let _ = writeln!(test_sol, "    function setUp() public {{");
    if !fork && !runtime_code.is_empty() {
        let _ = writeln!(
            test_sol,
            "        vm.etch(PRIMARY_TARGET, {});",
            hex_literal(runtime_code)
        );
    }
    if !deploy_etches.is_empty() {
        test_sol.push_str(&deploy_etches);
    }
    if !fork && !prestate.is_empty() {
        test_sol.push_str(&render_prestate_stores("PRIMARY_TARGET", prestate));
    }
    if let Some(f) = &poc.fork {
        if !fork && f.block_number > 0 {
            let _ = writeln!(test_sol, "        vm.roll({});", f.block_number);
        }
        if f.timestamp > 0 {
            let _ = writeln!(test_sol, "        vm.warp({});", f.timestamp);
        }
    }
    let mut dealt = Vec::new();
    for step in steps {
        let val = U256::from_be_bytes(step.value);
        if val > U256::ZERO && !dealt.contains(&step.caller) {
            dealt.push(step.caller);
            let _ = writeln!(
                test_sol,
                "        vm.deal({}, uint256({}) + 10 ether);",
                addr_expr(step.caller),
                u256_hex64(val),
            );
        }
    }
    if !fork && !params.local_victim_eth_wei.is_zero() {
        let _ = writeln!(
            test_sol,
            "        if (PRIMARY_TARGET.balance == 0) {{ vm.deal(PRIMARY_TARGET, uint256({})); }}",
            u256_hex64(params.local_victim_eth_wei),
        );
    }
    let _ = writeln!(test_sol, "        driver = new Attacker(PRIMARY_TARGET);");
    let _ = writeln!(test_sol, "    }}\n");

    let _ = writeln!(
        test_sol,
        "    function _coalitionEthBalance() internal view returns (uint256 total) {{"
    );
    for &m in &coalition {
        let _ = writeln!(test_sol, "        total += {}.balance;", addr_expr(m));
    }
    let _ = writeln!(test_sol, "    }}\n");

    let _ = writeln!(
        test_sol,
        "    function _erc20Balance(address asset, address who) internal view returns (bool ok, uint256 bal) {{"
    );
    let _ = writeln!(
        test_sol,
        "        (bool s, bytes memory r) = asset.staticcall{{gas: 100_000}}(abi.encodeWithSelector(0x70a08231, who));"
    );
    let _ = writeln!(
        test_sol,
        "        if (!s || r.length != 32) return (false, 0);"
    );
    let _ = writeln!(
        test_sol,
        "        return (true, abi.decode(r, (uint256)));"
    );
    let _ = writeln!(test_sol, "    }}\n");

    let _ = writeln!(
        test_sol,
        "    function _coalitionTokenBalance(address asset) internal view returns (bool ok, uint256 total) {{"
    );
    for &m in &coalition {
        let _ = writeln!(
            test_sol,
            "        {{ (bool s, uint256 b) = _erc20Balance(asset, {}); if (s) {{ ok = true; total += b; }} }}",
            addr_expr(m),
        );
    }
    let _ = writeln!(test_sol, "    }}\n");

    let _ = writeln!(test_sol, "    function testEconPoC() public {{");
    let _ = writeln!(test_sol, "        uint256 ethBefore = _coalitionEthBalance();");
    if !tokens.is_empty() {
        let _ = writeln!(
            test_sol,
            "        bool[] memory tokOk = new bool[]({});",
            tokens.len()
        );
        let _ = writeln!(
            test_sol,
            "        uint256[] memory tokBefore = new uint256[]({});",
            tokens.len()
        );
        for (i, &tok) in tokens.iter().enumerate() {
            let _ = writeln!(
                test_sol,
                "        (tokOk[{i}], tokBefore[{i}]) = _coalitionTokenBalance({});",
                addr_expr(tok),
            );
        }
    }

    for (idx, step) in steps.iter().enumerate() {
        let val = U256::from_be_bytes(step.value);
        let target_expr = if step.target == contract {
            "PRIMARY_TARGET".to_string()
        } else {
            addr_expr(step.target)
        };
        let _ = writeln!(test_sol, "        {{");
        test_sol.push_str(&render_step_env_advances("            ", step));
        let caller_expr = addr_expr(step.caller);
        let _ = writeln!(
            test_sol,
            "            vm.prank({caller_expr}, {caller_expr});"
        );
        if val == U256::ZERO {
            let _ = writeln!(
                test_sol,
                "            (bool ok, ) = {target_expr}.call({});",
                hex_literal(&step.calldata),
            );
        } else {
            let _ = writeln!(
                test_sol,
                "            (bool ok, ) = {target_expr}.call{{value: uint256({})}}({});",
                u256_hex64(val),
                hex_literal(&step.calldata),
            );
        }
        let _ = writeln!(
            test_sol,
            "            emit StepExecuted({idx}, {target_expr}, ok);"
        );
        let _ = writeln!(
            test_sol,
            "            require(ok, \"committed step {idx} reverted\");"
        );
        let _ = writeln!(test_sol, "        }}");
    }

    let _ = writeln!(test_sol, "        uint256 ethAfter = _coalitionEthBalance();");
    let _ = writeln!(test_sol, "        bool econProfited = ethAfter > ethBefore;");
    let _ = writeln!(test_sol, "        if (ethAfter > ethBefore) {{");
    let _ = writeln!(
        test_sol,
        "            emit AssetDelta(address(0), \"ETH\", ethBefore, ethAfter);"
    );
    let _ = writeln!(test_sol, "        }}");
    for (i, &tok) in tokens.iter().enumerate() {
        let _ = writeln!(test_sol, "        if (tokOk[{i}]) {{");
        let _ = writeln!(
            test_sol,
            "            (, uint256 balAfter) = _coalitionTokenBalance({});",
            addr_expr(tok),
        );
        let _ = writeln!(test_sol, "            if (balAfter > tokBefore[{i}]) {{");
        let _ = writeln!(test_sol, "                econProfited = true;");
        let _ = writeln!(
            test_sol,
            "                emit AssetDelta({}, \"ERC20\", tokBefore[{i}], balAfter);",
            addr_expr(tok),
        );
        let _ = writeln!(test_sol, "            }}");
        let _ = writeln!(test_sol, "        }}");
    }
    let _ = writeln!(
        test_sol,
        "        require(econProfited, \"econ conservation invariant phi_econ requires strictly positive coalition profit\");"
    );
    let _ = writeln!(test_sol, "    }}");
    let _ = writeln!(test_sol, "}}");

    let readme = format!(
        "# Loom Fuzz Mechanical Foundry PoC (`{}`)\n\n\
         - Digest: `{}`\n\
         - Primary Target: `{}`\n\
         - Committed Steps: `{}`\n\
         - Materialized Router/Callback Deployments: `{}`\n\
         - Net Econ Delta (wei): `{}`\n\
         - Evidence: {}\n",
        poc.format,
        poc.digest,
        poc.contract_addr,
        steps.len(),
        poc.deployments.len(),
        poc.econ_delta_wei,
        poc.evidence.summary,
    );

    Ok(ProjectArtifacts {
        foundry_toml: foundry_toml(fork),
        run_sh: Some(run_sh(poc, fork)),
        readme_md: readme,
        extra_src: vec![
            ("Vm.sol".into(), vm_sol()),
            ("Attacker.sol".into(), attacker_sol),
        ],
        extra_test: vec![("PoC.t.sol".into(), test_sol)],
    })
}
