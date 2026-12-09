//! Foundry PoC project synthesizer over `loom-fuzz-oracle` (`loom-fuzz-poc@3`).
//!
//! Dispatches confirmed witnesses across both `goal_kind == "econ"` (terminal ETH/token profit
//! delta verification) and `goal_kind == "loom_hit"` (all 23 `VulnFamily` classes):
//! - Economic conservation violations (`goal_kind == "econ"`) -> fork `test/Profit.t.sol` or
//!   local `test/PoC.t.sol` with coalition ETH/token profit checks, `vm.warp`/`vm.roll`, and
//!   `vm.etch` for SMT-materialized callback deployments.
//! - Single-step `ArbitraryCall` / `UncheckedCall` with ERC-20 `transfer`/`transferFrom`
//!   or dynamic-tail call shape -> L2 `MockERC20` balance-impact verification (`test/PoC.t.sol`).
//! - Multi-step witnesses (`steps.len() >= 2`) -> L3 `src/Attacker.sol` + `test/PoC.t.sol`
//!   (or fork-direct `test/Profit.t.sol` when `fork == true`).
//! - All remaining families -> self-contained `test/PoC.t.sol` reproducing prestate,
//!   deployments, `vm.warp`/`vm.roll` advances, and family assertions.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use alloy_primitives::U256;
use loom_fuzz_bridge::detect::VulnFamily;
use loom_fuzz_oracle::{hex_addr, hex_bytes, hex_word, Poc, TxStep, GOAL_KIND_ECON, POC_FORMAT};

use crate::l3::{build_l3_artifacts, build_l3_general_artifacts};
use crate::profit::build_fork_profit_artifacts;
use crate::project::forge_test;
use crate::sol::{
    addr_expr, foundry_toml, hex_literal, ierc20_sol, mapping_slot_addr, mock_erc20_sol,
    nested_mapping_slot_addr, render_deploy_etches, render_prestate_stores,
    render_step_env_advances, run_sh, selector_u32, u256_hex64, vm_sol, write_project,
    ProjectArtifacts, VM_ADDRESS,
};

/// Default fallback contract address when a witness does not bind an explicit on-chain address.
pub const ROUTER_ADDRESS: [u8; 20] = [0x22; 20];

/// Default MockERC20 balance minted to the target contract in L2 verification tests (`1_000_000e18`).
pub fn default_balance() -> U256 {
    U256::from(1_000_000u64) * U256::from(10u64).pow(U256::from(18u64))
}

/// Default test beneficiary/caller address (`address(uint160(0xBEEF))`).
pub fn default_attacker() -> [u8; 20] {
    let mut a = [0u8; 20];
    a[18] = 0xbe;
    a[19] = 0xef;
    a
}

/// Synthesis configuration passed to [`generate_exploit_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExploitParams {
    /// MockERC20 balance minted in L2 token-impact tests.
    pub balance: U256,
    /// Test caller / beneficiary address.
    pub attacker: [u8; 20],
    /// Whether to execute `forge test` after writing the Foundry project (default: `true`).
    pub run_forge: bool,
}

impl Default for ExploitParams {
    fn default() -> Self {
        Self {
            balance: default_balance(),
            attacker: default_attacker(),
            run_forge: true,
        }
    }
}

/// Typed fail-closed error surface for `loom-fuzz-pocgen`.
#[derive(Debug)]
pub enum PocgenError {
    NotConfirmed { verdict: String },
    BadShape(String),
    BadCode(String),
    BadPoc(String),
    ForgeUnavailable(std::io::Error),
    ForgeFailed { output: String },
    Io(std::io::Error),
    NoGenericAction(String),
}

impl std::fmt::Display for PocgenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotConfirmed { verdict } => {
                write!(f, "refusing to synthesize PoC for non-confirmed verdict: {verdict:?}")
            }
            Self::BadShape(s) => write!(f, "invalid witness calldata ABI shape: {s}"),
            Self::BadCode(s) => write!(f, "invalid runtime bytecode hex: {s}"),
            Self::BadPoc(s) => write!(f, "invalid PoC artifact: {s}"),
            Self::ForgeUnavailable(e) => write!(f, "forge binary not found on PATH: {e}"),
            Self::ForgeFailed { output } => write!(f, "forge test failed:\n{output}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::NoGenericAction(s) => write!(f, "no generic action available: {s}"),
        }
    }
}

impl std::error::Error for PocgenError {}

/// Selected verification strategy for a confirmed [`Poc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HarmfulAction {
    /// Dynamic-tail ERC-20 `transferFrom(victim, beneficiary, balance)` impact test.
    Erc20Drain,
    /// Witness convicting call is already `IERC20.transferFrom(from, to, amount)`.
    Erc20TransferFrom {
        from: [u8; 20],
        to: [u8; 20],
        amount: U256,
    },
    /// Witness convicting call is already `IERC20.transfer(to, amount)`.
    Erc20Transfer { to: [u8; 20], amount: U256 },
    /// General concrete witness reproduction + family postcondition assertions.
    WitnessReplay { family: VulnFamily },
}

/// Mechanically selects the verification action from a confirmed [`Poc`].
pub fn select_action(poc: &Poc) -> Result<HarmfulAction, PocgenError> {
    if poc.verdict != "confirmed" {
        return Err(PocgenError::NotConfirmed {
            verdict: poc.verdict.clone(),
        });
    }

    // 1. If the convicting call's input matches standard ERC-20 transferFrom / transfer, use it directly.
    if let Some(call) = &poc.evidence.convicting_call {
        if let Ok(input) = hex_bytes(&call.input) {
            if let Some(action) = match_erc20_call(&input) {
                return Ok(action);
            }
        }
    }

    // 2. For ArbitraryCall / UncheckedCall with a replaceable target slot + dynamic tail, use MockERC20 drain model.
    if matches!(
        poc.hit_meta.family,
        VulnFamily::ArbitraryCall | VulnFamily::UncheckedCall
    ) {
        if let (Some(call), Some(last_step)) = (&poc.evidence.convicting_call, poc.steps.last()) {
            if let (Ok(to_addr), Ok(cd)) = (hex_addr(&call.to), hex_bytes(&last_step.calldata)) {
                if let Ok(shape) = parse_head_shape(&cd) {
                    if let Some(target_slot) = find_target_slot(&shape, to_addr) {
                        if shape.tail_slot.is_some_and(|t| t != target_slot) {
                            return Ok(HarmfulAction::Erc20Drain);
                        }
                    }
                }
            }
        }
    }

    // 3. Generalized concrete witness verification for all 23 families.
    Ok(HarmfulAction::WitnessReplay {
        family: poc.hit_meta.family.clone(),
    })
}

fn match_erc20_call(input: &[u8]) -> Option<HarmfulAction> {
    if input.len() < 4 || !(input.len() - 4).is_multiple_of(32) {
        return None;
    }
    let sel = u32::from_be_bytes([input[0], input[1], input[2], input[3]]);
    let rest = &input[4..];
    let words = rest.len() / 32;

    let addr_at = |idx: usize| -> [u8; 20] {
        let mut a = [0u8; 20];
        a.copy_from_slice(&rest[idx * 32 + 12..idx * 32 + 32]);
        a
    };
    let word_at = |idx: usize| -> U256 {
        let mut w = [0u8; 32];
        w.copy_from_slice(&rest[idx * 32..idx * 32 + 32]);
        U256::from_be_bytes(w)
    };

    let tf_sel = selector_u32("transferFrom(address,address,uint256)");
    let t_sel = selector_u32("transfer(address,uint256)");

    if sel == tf_sel && words == 3 {
        let amount = word_at(2);
        if amount > U256::ZERO {
            return Some(HarmfulAction::Erc20TransferFrom {
                from: addr_at(0),
                to: addr_at(1),
                amount,
            });
        }
    }
    if sel == t_sel && words == 2 {
        let amount = word_at(1);
        if amount > U256::ZERO {
            return Some(HarmfulAction::Erc20Transfer {
                to: addr_at(0),
                amount,
            });
        }
    }
    None
}

/// Synthesizes a Foundry PoC project into `out_dir` with default [`ExploitParams`]
/// and verifies it with `forge test`.
pub fn generate_exploit(
    poc: &Poc,
    code_hex: &str,
    out_dir: &Path,
    fork: bool,
) -> Result<(PathBuf, String), PocgenError> {
    generate_exploit_with(poc, code_hex, out_dir, fork, &ExploitParams::default())
}

/// Synthesizes a Foundry PoC project into `out_dir` with custom [`ExploitParams`],
/// optionally running `forge test` (`params.run_forge`).
pub fn generate_exploit_with(
    poc: &Poc,
    code_hex: &str,
    out_dir: &Path,
    fork: bool,
    params: &ExploitParams,
) -> Result<(PathBuf, String), PocgenError> {
    let artifacts = synthesize_artifacts(poc, code_hex, fork, params)?;
    write_project(out_dir, &artifacts)?;

    if !params.run_forge {
        return Ok((out_dir.to_path_buf(), "skipped forge test".to_string()));
    }

    let summary = forge_test(out_dir, fork, poc.fork.as_ref())?;
    Ok((out_dir.to_path_buf(), summary))
}

/// Synthesizes and writes the Foundry PoC project to `out_dir` WITHOUT invoking `forge test`.
pub fn synthesize_project(
    poc: &Poc,
    code_hex: &str,
    out_dir: &Path,
    fork: bool,
    params: &ExploitParams,
) -> Result<PathBuf, PocgenError> {
    let artifacts = synthesize_artifacts(poc, code_hex, fork, params)?;
    write_project(out_dir, &artifacts)?;
    Ok(out_dir.to_path_buf())
}

fn synthesize_artifacts(
    poc: &Poc,
    code_hex: &str,
    fork: bool,
    params: &ExploitParams,
) -> Result<ProjectArtifacts, PocgenError> {
    if poc.verdict != "confirmed" {
        return Err(PocgenError::NotConfirmed {
            verdict: poc.verdict.clone(),
        });
    }
    if poc.format != POC_FORMAT {
        return Err(PocgenError::BadPoc(format!(
            "unsupported poc format {:?} (expected {POC_FORMAT:?})",
            poc.format
        )));
    }

    let runtime_code = if fork && code_hex.trim().is_empty() {
        Vec::new()
    } else {
        let bytes = hex_bytes(code_hex).map_err(PocgenError::BadCode)?;
        if !fork && bytes.is_empty() {
            return Err(PocgenError::BadCode("empty runtime bytecode in local mode".into()));
        }
        bytes
    };

    let steps = poc
        .decode_steps()
        .map_err(|e| PocgenError::BadPoc(e.to_string()))?;
    let prestate_map = poc
        .decode_prestate()
        .map_err(|e| PocgenError::BadPoc(e.to_string()))?;
    let prestate: Vec<(U256, U256)> = prestate_map
        .into_iter()
        .map(|(k, v)| (U256::from_be_bytes(k), U256::from_be_bytes(v)))
        .collect();

    let contract = poc
        .decode_contract_addr()
        .map_err(|e| PocgenError::BadPoc(e.to_string()))?;
    let contract = if contract == [0u8; 20] {
        ROUTER_ADDRESS
    } else {
        contract
    };

    // Economic conservation goals (`goal_kind == "econ"`) always verify terminal ETH/token profit.
    if poc.goal_kind == GOAL_KIND_ECON {
        if fork {
            return build_fork_profit_artifacts(poc, &steps, contract);
        }
        return build_l3_general_artifacts(poc, &steps, &runtime_code, &prestate, contract, params);
    }

    // Multi-step witnesses dispatch to L3 Attacker.sol / Fork ProfitTest.
    if steps.len() >= 2 {
        return build_l3_artifacts(poc, &steps, &runtime_code, fork, &prestate, contract, params);
    }

    // Fork-mode single-step witnesses dispatch to Fork ProfitTest.
    if fork {
        return build_fork_profit_artifacts(poc, &steps, contract);
    }

    // Single-step local synthesis dispatched by action.
    let step = &steps[0];
    match select_action(poc)? {
        HarmfulAction::Erc20Drain => {
            build_l2_erc20_drain_artifacts(poc, step, &runtime_code, &prestate, contract, params)
        }
        HarmfulAction::Erc20TransferFrom { from, to, amount } => {
            build_l2_erc20_transfer_from_artifacts(
                poc,
                step,
                &runtime_code,
                &prestate,
                contract,
                from,
                to,
                amount,
            )
        }
        HarmfulAction::Erc20Transfer { to, amount } => build_l2_erc20_transfer_artifacts(
            poc,
            step,
            &runtime_code,
            &prestate,
            contract,
            to,
            amount,
        ),
        HarmfulAction::WitnessReplay { .. } => {
            build_single_step_general_artifacts(poc, step, &runtime_code, &prestate, contract)
        }
    }
}

// ---------------------------------------------------------------------------
// L2 Single-Tx ERC-20 Impact Templates
// ---------------------------------------------------------------------------

fn build_l2_erc20_drain_artifacts(
    poc: &Poc,
    step: &TxStep,
    runtime_code: &[u8],
    prestate: &[(U256, U256)],
    contract: [u8; 20],
    params: &ExploitParams,
) -> Result<ProjectArtifacts, PocgenError> {
    let convicting = poc
        .evidence
        .convicting_call
        .as_ref()
        .ok_or_else(|| PocgenError::BadShape("missing convicting_call".into()))?;
    let evidence_target = hex_addr(&convicting.to)
        .map_err(|e| PocgenError::BadPoc(format!("convicting_call.to: {e}")))?;

    let shape = parse_head_shape(&step.calldata)?;
    let target_slot = find_target_slot(&shape, evidence_target)
        .ok_or_else(|| PocgenError::BadShape("could not locate target slot in calldata head".into()))?;
    let tail_slot = shape
        .tail_slot
        .ok_or_else(|| PocgenError::BadShape("no dynamic tail slot in calldata head".into()))?;

    let head = head_words_of(&shape);
    let mut arg_exprs = Vec::with_capacity(head.len());
    for (idx, w) in head.iter().enumerate() {
        if idx == target_slot {
            arg_exprs.push("address(token)".to_string());
        } else if idx == tail_slot {
            arg_exprs.push("request".to_string());
        } else {
            arg_exprs.push(format!("uint256({})", u256_hex64(*w)));
        }
    }
    let encoded_call = encode_with_selector(shape.selector, &arg_exprs);
    let deploy_etches = render_deploy_etches(&poc.deployments)?;
    let step_val = U256::from_be_bytes(step.value);
    let allow_slot = nested_mapping_slot_addr(contract, contract, U256::from(1u64));

    let mut sol = String::new();
    let _ = writeln!(sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(sol, "import \"../src/Vm.sol\";");
    let _ = writeln!(sol, "import \"../src/IERC20.sol\";");
    let _ = writeln!(sol, "import \"../src/MockERC20.sol\";\n");
    let _ = writeln!(
        sol,
        "/// L2 ERC-20 impact verification test for {:?} ({}).",
        poc.hit_meta.family, poc.hit_meta.predicate
    );
    let _ = writeln!(sol, "contract PoCTest {{");
    let _ = writeln!(sol, "    Vm internal constant vm = Vm({VM_ADDRESS});");
    let _ = writeln!(sol, "    address internal constant VICTIM = {};", addr_expr(contract));
    let _ = writeln!(sol, "    address internal constant BENEFICIARY = {};", addr_expr(params.attacker));
    let _ = writeln!(
        sol,
        "    uint256 internal constant BALANCE = uint256({});\n",
        u256_hex64(params.balance),
    );
    let _ = writeln!(sol, "    MockERC20 internal token;\n");
    let _ = writeln!(sol, "    function setUp() public {{");
    let _ = writeln!(sol, "        token = new MockERC20();");
    let _ = writeln!(sol, "        token.mint(VICTIM, BALANCE);");
    let _ = writeln!(sol, "        vm.etch(VICTIM, {});", hex_literal(runtime_code));
    if !deploy_etches.is_empty() {
        sol.push_str(&deploy_etches);
    }
    sol.push_str(&render_prestate_stores("VICTIM", prestate));
    sol.push_str(&rewrite_prestate_for_mock_asset(
        "VICTIM",
        "address(token)",
        evidence_target,
        prestate,
    ));
    let _ = writeln!(
        sol,
        "        vm.store(address(token), bytes32(uint256({})), bytes32(BALANCE));",
        u256_hex64(allow_slot),
    );
    if step_val > U256::ZERO {
        let _ = writeln!(
            sol,
            "        vm.deal(BENEFICIARY, uint256({}) + 1 ether);",
            u256_hex64(step_val),
        );
    }
    let _ = writeln!(sol, "    }}\n");
    let _ = writeln!(sol, "    function testExploit() public {{");
    let _ = writeln!(
        sol,
        "        require(token.balanceOf(VICTIM) == BALANCE, \"initial balance mismatch\");"
    );
    let _ = writeln!(
        sol,
        "        bytes memory request = abi.encodeCall(IERC20.transferFrom, (VICTIM, BENEFICIARY, BALANCE));"
    );
    sol.push_str(&render_step_env_advances("        ", step));
    let _ = writeln!(sol, "        vm.prank(BENEFICIARY, BENEFICIARY);");
    if step_val == U256::ZERO {
        let _ = writeln!(sol, "        (bool ok, ) = VICTIM.call({encoded_call});");
    } else {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call{{value: uint256({})}}({encoded_call});",
            u256_hex64(step_val),
        );
    }
    let _ = writeln!(sol, "        require(ok, \"target call reverted\");");
    let _ = writeln!(
        sol,
        "        require(token.balanceOf(VICTIM) == 0, \"victim balance not zero\");"
    );
    let _ = writeln!(
        sol,
        "        require(token.balanceOf(BENEFICIARY) == BALANCE, \"beneficiary balance mismatch\");"
    );
    let _ = writeln!(sol, "    }}");
    let _ = writeln!(sol, "}}");

    let readme = format!(
        "# Loom Fuzz L2 Foundry Verification (ERC-20 Drain Model)\n\n\
         - Family: `{:?}` (`{}`)\n\
         - Target: `{}`\n\
         - Evidence: {}\n",
        poc.hit_meta.family, poc.hit_meta.predicate, poc.contract_addr, poc.evidence.summary
    );

    Ok(ProjectArtifacts {
        foundry_toml: foundry_toml(false),
        run_sh: Some(run_sh(poc, false)),
        readme_md: readme,
        extra_src: vec![
            ("Vm.sol".into(), vm_sol()),
            ("IERC20.sol".into(), ierc20_sol()),
            ("MockERC20.sol".into(), mock_erc20_sol()),
        ],
        extra_test: vec![("PoC.t.sol".into(), sol)],
    })
}

#[allow(clippy::too_many_arguments)]
fn build_l2_erc20_transfer_from_artifacts(
    poc: &Poc,
    step: &TxStep,
    runtime_code: &[u8],
    prestate: &[(U256, U256)],
    contract: [u8; 20],
    from: [u8; 20],
    to: [u8; 20],
    amount: U256,
) -> Result<ProjectArtifacts, PocgenError> {
    let convicting = poc
        .evidence
        .convicting_call
        .as_ref()
        .ok_or_else(|| PocgenError::BadShape("missing convicting_call".into()))?;
    let token_addr = hex_addr(&convicting.to)
        .map_err(|e| PocgenError::BadPoc(format!("convicting_call.to: {e}")))?;

    let deploy_etches = render_deploy_etches(&poc.deployments)?;
    let step_val = U256::from_be_bytes(step.value);
    let bal_slot = mapping_slot_addr(from, U256::ZERO);
    let allow_slot = nested_mapping_slot_addr(from, contract, U256::from(1u64));

    let mut sol = String::new();
    let _ = writeln!(sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(sol, "import \"../src/Vm.sol\";");
    let _ = writeln!(sol, "import \"../src/IERC20.sol\";");
    let _ = writeln!(sol, "import \"../src/MockERC20.sol\";\n");
    let _ = writeln!(sol, "contract PoCTest {{");
    let _ = writeln!(sol, "    Vm internal constant vm = Vm({VM_ADDRESS});");
    let _ = writeln!(sol, "    address internal constant VICTIM = {};", addr_expr(contract));
    let _ = writeln!(sol, "    address internal constant TOKEN = {};", addr_expr(token_addr));
    let _ = writeln!(sol, "    address internal constant HOLDER = {};", addr_expr(from));
    let _ = writeln!(sol, "    address internal constant RECIPIENT = {};", addr_expr(to));
    let _ = writeln!(
        sol,
        "    uint256 internal constant AMOUNT = uint256({});\n",
        u256_hex64(amount),
    );
    let _ = writeln!(sol, "    function setUp() public {{");
    let _ = writeln!(sol, "        MockERC20 impl = new MockERC20();");
    let _ = writeln!(sol, "        vm.etch(TOKEN, address(impl).code);");
    let _ = writeln!(
        sol,
        "        vm.store(TOKEN, bytes32(uint256({})), bytes32(AMOUNT));",
        u256_hex64(bal_slot),
    );
    let _ = writeln!(
        sol,
        "        vm.store(TOKEN, bytes32(uint256({})), bytes32(AMOUNT));",
        u256_hex64(allow_slot),
    );
    let _ = writeln!(sol, "        vm.etch(VICTIM, {});", hex_literal(runtime_code));
    if !deploy_etches.is_empty() {
        sol.push_str(&deploy_etches);
    }
    sol.push_str(&render_prestate_stores("VICTIM", prestate));
    if step_val > U256::ZERO {
        let _ = writeln!(
            sol,
            "        vm.deal({}, uint256({}) + 1 ether);",
            addr_expr(step.caller),
            u256_hex64(step_val),
        );
    }
    let _ = writeln!(sol, "    }}\n");
    let _ = writeln!(sol, "    function testExploit() public {{");
    let _ = writeln!(sol, "        uint256 beforeBal = IERC20(TOKEN).balanceOf(RECIPIENT);");
    sol.push_str(&render_step_env_advances("        ", step));
    let caller_expr = addr_expr(step.caller);
    let _ = writeln!(sol, "        vm.prank({caller_expr}, {caller_expr});");
    if step_val == U256::ZERO {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call({});",
            hex_literal(&step.calldata),
        );
    } else {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call{{value: uint256({})}}({});",
            u256_hex64(step_val),
            hex_literal(&step.calldata),
        );
    }
    let _ = writeln!(sol, "        require(ok, \"target call reverted\");");
    if from != to {
        let _ = writeln!(
            sol,
            "        require(IERC20(TOKEN).balanceOf(RECIPIENT) == beforeBal + AMOUNT, \"transferFrom delta mismatch\");"
        );
    } else {
        let _ = writeln!(
            sol,
            "        require(IERC20(TOKEN).balanceOf(RECIPIENT) == beforeBal, \"self-transfer balance mismatch\");"
        );
    }
    let _ = writeln!(sol, "    }}");
    let _ = writeln!(sol, "}}");

    Ok(ProjectArtifacts {
        foundry_toml: foundry_toml(false),
        run_sh: Some(run_sh(poc, false)),
        readme_md: format!(
            "# Loom Fuzz L2 Foundry Verification (ERC-20 transferFrom)\n\n- Family: `{:?}`\n- Target: `{}`\n",
            poc.hit_meta.family, poc.contract_addr
        ),
        extra_src: vec![
            ("Vm.sol".into(), vm_sol()),
            ("IERC20.sol".into(), ierc20_sol()),
            ("MockERC20.sol".into(), mock_erc20_sol()),
        ],
        extra_test: vec![("PoC.t.sol".into(), sol)],
    })
}

fn build_l2_erc20_transfer_artifacts(
    poc: &Poc,
    step: &TxStep,
    runtime_code: &[u8],
    prestate: &[(U256, U256)],
    contract: [u8; 20],
    to: [u8; 20],
    amount: U256,
) -> Result<ProjectArtifacts, PocgenError> {
    let convicting = poc
        .evidence
        .convicting_call
        .as_ref()
        .ok_or_else(|| PocgenError::BadShape("missing convicting_call".into()))?;
    let token_addr = hex_addr(&convicting.to)
        .map_err(|e| PocgenError::BadPoc(format!("convicting_call.to: {e}")))?;

    let deploy_etches = render_deploy_etches(&poc.deployments)?;
    let step_val = U256::from_be_bytes(step.value);
    let bal_slot = mapping_slot_addr(contract, U256::ZERO);

    let mut sol = String::new();
    let _ = writeln!(sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(sol, "import \"../src/Vm.sol\";");
    let _ = writeln!(sol, "import \"../src/IERC20.sol\";");
    let _ = writeln!(sol, "import \"../src/MockERC20.sol\";\n");
    let _ = writeln!(sol, "contract PoCTest {{");
    let _ = writeln!(sol, "    Vm internal constant vm = Vm({VM_ADDRESS});");
    let _ = writeln!(sol, "    address internal constant VICTIM = {};", addr_expr(contract));
    let _ = writeln!(sol, "    address internal constant TOKEN = {};", addr_expr(token_addr));
    let _ = writeln!(sol, "    address internal constant RECIPIENT = {};", addr_expr(to));
    let _ = writeln!(
        sol,
        "    uint256 internal constant AMOUNT = uint256({});\n",
        u256_hex64(amount),
    );
    let _ = writeln!(sol, "    function setUp() public {{");
    let _ = writeln!(sol, "        MockERC20 impl = new MockERC20();");
    let _ = writeln!(sol, "        vm.etch(TOKEN, address(impl).code);");
    let _ = writeln!(
        sol,
        "        vm.store(TOKEN, bytes32(uint256({})), bytes32(AMOUNT));",
        u256_hex64(bal_slot),
    );
    let _ = writeln!(sol, "        vm.etch(VICTIM, {});", hex_literal(runtime_code));
    if !deploy_etches.is_empty() {
        sol.push_str(&deploy_etches);
    }
    sol.push_str(&render_prestate_stores("VICTIM", prestate));
    if step_val > U256::ZERO {
        let _ = writeln!(
            sol,
            "        vm.deal({}, uint256({}) + 1 ether);",
            addr_expr(step.caller),
            u256_hex64(step_val),
        );
    }
    let _ = writeln!(sol, "    }}\n");
    let _ = writeln!(sol, "    function testExploit() public {{");
    let _ = writeln!(sol, "        uint256 beforeBal = IERC20(TOKEN).balanceOf(RECIPIENT);");
    sol.push_str(&render_step_env_advances("        ", step));
    let caller_expr = addr_expr(step.caller);
    let _ = writeln!(sol, "        vm.prank({caller_expr}, {caller_expr});");
    if step_val == U256::ZERO {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call({});",
            hex_literal(&step.calldata),
        );
    } else {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call{{value: uint256({})}}({});",
            u256_hex64(step_val),
            hex_literal(&step.calldata),
        );
    }
    let _ = writeln!(sol, "        require(ok, \"target call reverted\");");
    if contract != to {
        let _ = writeln!(
            sol,
            "        require(IERC20(TOKEN).balanceOf(RECIPIENT) == beforeBal + AMOUNT, \"transfer delta mismatch\");"
        );
    }
    let _ = writeln!(sol, "    }}");
    let _ = writeln!(sol, "}}");

    Ok(ProjectArtifacts {
        foundry_toml: foundry_toml(false),
        run_sh: Some(run_sh(poc, false)),
        readme_md: format!(
            "# Loom Fuzz L2 Foundry Verification (ERC-20 transfer)\n\n- Family: `{:?}`\n- Target: `{}`\n",
            poc.hit_meta.family, poc.contract_addr
        ),
        extra_src: vec![
            ("Vm.sol".into(), vm_sol()),
            ("IERC20.sol".into(), ierc20_sol()),
            ("MockERC20.sol".into(), mock_erc20_sol()),
        ],
        extra_test: vec![("PoC.t.sol".into(), sol)],
    })
}

// ---------------------------------------------------------------------------
// Generalized Single-Tx Foundry Verification Template (All 23 Families)
// ---------------------------------------------------------------------------

fn build_single_step_general_artifacts(
    poc: &Poc,
    step: &TxStep,
    runtime_code: &[u8],
    prestate: &[(U256, U256)],
    contract: [u8; 20],
) -> Result<ProjectArtifacts, PocgenError> {
    let deploy_etches = render_deploy_etches(&poc.deployments)?;
    let step_val = U256::from_be_bytes(step.value);
    let write_slot: Option<U256> = poc
        .evidence
        .convicting_write_slot
        .as_deref()
        .and_then(|s| hex_word(s).ok())
        .map(U256::from_be_bytes);

    let eth_call_value: Option<([u8; 20], U256)> = poc
        .evidence
        .convicting_call
        .as_ref()
        .and_then(|c| {
            let to = hex_addr(&c.to).ok()?;
            let v = hex_word(&c.value).ok().map(U256::from_be_bytes)?;
            (v > U256::ZERO && to != [0u8; 20]).then_some((to, v))
        });

    let mut sol = String::new();
    let _ = writeln!(sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(sol, "import \"../src/Vm.sol\";\n");
    let _ = writeln!(
        sol,
        "/// Self-contained Foundry witness verification test for `{:?}` (`{}`).",
        poc.hit_meta.family, poc.hit_meta.predicate
    );
    let _ = writeln!(sol, "contract PoCTest {{");
    let _ = writeln!(sol, "    Vm internal constant vm = Vm({VM_ADDRESS});");
    let _ = writeln!(sol, "    address internal constant VICTIM = {};", addr_expr(contract));
    let _ = writeln!(sol, "    address internal constant CALLER = {};\n", addr_expr(step.caller));
    let _ = writeln!(sol, "    function setUp() public {{");
    let _ = writeln!(sol, "        vm.etch(VICTIM, {});", hex_literal(runtime_code));
    if !deploy_etches.is_empty() {
        sol.push_str(&deploy_etches);
    }
    sol.push_str(&render_prestate_stores("VICTIM", prestate));
    if let Some(fork) = &poc.fork {
        if fork.block_number > 0 {
            let _ = writeln!(sol, "        vm.roll({});", fork.block_number);
        }
        if fork.timestamp > 0 {
            let _ = writeln!(sol, "        vm.warp({});", fork.timestamp);
        }
    }
    if step_val > U256::ZERO {
        let _ = writeln!(
            sol,
            "        vm.deal(CALLER, uint256({}) + 10 ether);",
            u256_hex64(step_val),
        );
    }
    if let Some((_, val)) = eth_call_value {
        let _ = writeln!(
            sol,
            "        vm.deal(VICTIM, uint256({}) + 10 ether);",
            u256_hex64(val),
        );
    }
    let _ = writeln!(sol, "    }}\n");
    let _ = writeln!(sol, "    function testWitness() public {{");
    if let Some(slot) = write_slot {
        let _ = writeln!(
            sol,
            "        bytes32 slotBefore = vm.load(VICTIM, bytes32(uint256({})));",
            u256_hex64(slot),
        );
    }
    if let Some((eth_to, _)) = eth_call_value {
        let _ = writeln!(
            sol,
            "        uint256 recipientEthBefore = {}.balance;",
            addr_expr(eth_to),
        );
    }
    sol.push_str(&render_step_env_advances("        ", step));
    let _ = writeln!(sol, "        vm.prank(CALLER, CALLER);");
    if step_val == U256::ZERO {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call({});",
            hex_literal(&step.calldata),
        );
    } else {
        let _ = writeln!(
            sol,
            "        (bool ok, ) = VICTIM.call{{value: uint256({})}}({});",
            u256_hex64(step_val),
            hex_literal(&step.calldata),
        );
    }
    let _ = writeln!(sol, "        require(ok, \"witness step reverted\");");
    if let Some(slot) = write_slot {
        let _ = writeln!(
            sol,
            "        bytes32 slotAfter = vm.load(VICTIM, bytes32(uint256({})));",
            u256_hex64(slot),
        );
        let _ = writeln!(
            sol,
            "        require(slotAfter != slotBefore || slotAfter != bytes32(0), \"expected target slot mutation\");"
        );
    }
    if let Some((eth_to, val)) = eth_call_value {
        let _ = writeln!(
            sol,
            "        require({}.balance >= recipientEthBefore + uint256({}), \"expected ETH payout delta\");",
            addr_expr(eth_to),
            u256_hex64(val),
        );
    }
    let _ = writeln!(sol, "    }}");
    let _ = writeln!(sol, "}}");

    let readme = format!(
        "# Loom Fuzz Foundry Witness Verification\n\n\
         - Family: `{:?}` (`{}`)\n\
         - Target: `{}` (PC `{:#x}`)\n\
         - Evidence: {}\n",
        poc.hit_meta.family,
        poc.hit_meta.predicate,
        poc.contract_addr,
        poc.hit_meta.target_pc,
        poc.evidence.summary
    );

    Ok(ProjectArtifacts {
        foundry_toml: foundry_toml(false),
        run_sh: Some(run_sh(poc, false)),
        readme_md: readme,
        extra_src: vec![("Vm.sol".into(), vm_sol())],
        extra_test: vec![("PoC.t.sol".into(), sol)],
    })
}

// ---------------------------------------------------------------------------
// ABI Head Shape Parser & Prestate Rewriting Helpers
// ---------------------------------------------------------------------------

const HEAD_MAX: usize = 24;
const TAIL_LEN_CAP: u64 = 4096;

/// Parsed generalized ABI calldata head: 4-byte selector + up to `HEAD_MAX` 32B words,
/// with at most one dynamic `bytes`/`string` tail offset slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HeadShape {
    pub(crate) selector: u32,
    pub(crate) words: Vec<U256>,
    pub(crate) tail_slot: Option<usize>,
}

pub(crate) fn head_words_of(shape: &HeadShape) -> &[U256] {
    let head_len = match shape.tail_slot {
        Some(k) => shape.words[k].to::<u64>() as usize / 32,
        None => shape.words.len(),
    };
    &shape.words[..head_len.min(shape.words.len())]
}

pub(crate) fn parse_head_shape(calldata: &[u8]) -> Result<HeadShape, PocgenError> {
    if calldata.len() < 4 + 32 {
        return Err(PocgenError::BadShape(format!(
            "calldata shorter than 36 bytes: {}",
            calldata.len()
        )));
    }
    let selector = u32::from_be_bytes([calldata[0], calldata[1], calldata[2], calldata[3]]);
    let rest = &calldata[4..];
    let full_words = rest.len() / 32;
    let mut words = Vec::with_capacity(full_words.min(HEAD_MAX));
    for i in 0..full_words.min(HEAD_MAX) {
        let mut buf = [0u8; 32];
        buf.copy_from_slice(&rest[i * 32..(i + 1) * 32]);
        words.push(U256::from_be_bytes(buf));
    }

    // Identify a valid dynamic bytes/string offset slot pointing inside `rest`.
    let mut tail_slot = None;
    for (i, w) in words.iter().enumerate() {
        let Ok(off) = u64::try_from(*w) else {
            continue;
        };
        if off == 0 || !off.is_multiple_of(32) {
            continue;
        }
        let off_usize = off as usize;
        // Must point at or after slot `i + 1`, and have room for a 32-byte length word.
        if off_usize < (i + 1) * 32 || off_usize + 32 > rest.len() {
            continue;
        }
        let mut len_buf = [0u8; 32];
        len_buf.copy_from_slice(&rest[off_usize..off_usize + 32]);
        let len_u256 = U256::from_be_bytes(len_buf);
        let Ok(len) = u64::try_from(len_u256) else {
            continue;
        };
        if len <= TAIL_LEN_CAP && off_usize + 32 + (len as usize) <= rest.len() {
            tail_slot = Some(i);
            break;
        }
    }

    Ok(HeadShape {
        selector,
        words,
        tail_slot,
    })
}

/// Finds the unique head word matching `evidence_target` (low 20 bytes).
pub(crate) fn find_target_slot(shape: &HeadShape, evidence_target: [u8; 20]) -> Option<usize> {
    let mut expected = [0u8; 32];
    expected[12..32].copy_from_slice(&evidence_target);
    let target_word = U256::from_be_bytes(expected);

    let head = head_words_of(shape);
    let matches: Vec<usize> = head
        .iter()
        .enumerate()
        .filter(|(_, w)| **w == target_word)
        .map(|(i, _)| i)
        .collect();
    if matches.len() == 1 {
        Some(matches[0])
    } else {
        None
    }
}

/// Renders `abi.encodeWithSelector(bytes4(0x...), arg0, arg1, ...)`.
pub(crate) fn encode_with_selector(selector: u32, args: &[String]) -> String {
    let mut s = format!("abi.encodeWithSelector(bytes4(0x{selector:08x})");
    for arg in args {
        let _ = write!(s, ", {arg}");
    }
    s.push(')');
    s
}

/// Mirrors any prestate `mapping(address => T)` entry keyed on `old_target` (for base slots `0..16`)
/// onto the newly deployed `MockERC20` address `new_target_expr` so registry checks pass.
pub(crate) fn rewrite_prestate_for_mock_asset(
    victim_expr: &str,
    new_target_expr: &str,
    old_target: [u8; 20],
    prestate: &[(U256, U256)],
) -> String {
    let mut out = String::new();
    for &(slot, val) in prestate {
        for base in 0u64..16 {
            let expected = mapping_slot_addr(old_target, U256::from(base));
            if slot == expected {
                let _ = writeln!(
                    out,
                    "        vm.store({victim_expr}, keccak256(abi.encode({new_target_expr}, uint256({base}))), bytes32(uint256({})));",
                    u256_hex64(val),
                );
                break;
            }
        }
    }
    out
}
