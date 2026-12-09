//! Fork-mode balance/ownership delta verification test synthesis (`test/Profit.t.sol`).
//!
//! Collects candidate token/asset addresses touched in the recorded witness trace
//! (`poc.evidence.convicting_call` and `poc.trace_calls`), replays the recorded
//! steps in a local Foundry fork test, and probes standard ERC-20 (`balanceOf`),
//! ERC-721 (`ownerOf`), and native ETH balance deltas for the caller.

use std::fmt::Write as _;

use alloy_primitives::U256;
use loom_fuzz_oracle::{hex_addr, hex_bytes, Poc, PocCall, TxStep, GOAL_KIND_ECON};

use crate::sol::{
    addr_expr, hex_literal, ierc721_sol, render_deploy_etches, render_step_env_advances,
    u256_hex64, vm_sol, ProjectArtifacts, VM_ADDRESS,
};
use crate::sol::{foundry_toml, run_sh};
use crate::synth::PocgenError;

/// Collects deduplicated candidate contract addresses observed in the witness trace.
pub(crate) fn asset_inventory(poc: &Poc) -> Vec<[u8; 20]> {
    let mut out: Vec<[u8; 20]> = Vec::new();
    if let Some(val) = &poc.econ_valuation {
        for liq in &val.token_liquidations {
            if liq.token != [0u8; 20] && !out.contains(&liq.token) {
                out.push(liq.token);
            }
        }
    }
    let mut push = |c: &PocCall| {
        if let Ok(addr) = hex_addr(&c.to) {
            if addr != [0u8; 20] && !out.contains(&addr) {
                out.push(addr);
            }
        }
    };
    if let Some(c) = &poc.evidence.convicting_call {
        push(c);
    }
    for c in &poc.trace_calls {
        push(c);
    }
    out
}

/// Collects candidate ERC-721 `tokenId` words from trace calls targeting `asset`.
pub(crate) fn token_id_candidates(poc: &Poc, asset: [u8; 20]) -> Vec<U256> {
    let mut out = Vec::new();
    let mut scan = |c: &PocCall| {
        let Ok(to) = hex_addr(&c.to) else {
            return;
        };
        if to != asset {
            return;
        }
        let Ok(input) = hex_bytes(&c.input) else {
            return;
        };
        if input.len() < 36 {
            return;
        }
        for &chunk in input[4..].as_chunks::<32>().0 {
            let w = U256::from_be_bytes(chunk);
            if w != U256::ZERO && !out.contains(&w) {
                out.push(w);
                if out.len() >= 8 {
                    return;
                }
            }
        }
    };
    if let Some(c) = &poc.evidence.convicting_call {
        scan(c);
    }
    for c in &poc.trace_calls {
        scan(c);
    }
    out
}

/// Builds a self-contained Foundry fork-mode verification project (`test/Profit.t.sol`)
/// for multi-step or fork-direct witnesses.
pub(crate) fn build_fork_profit_artifacts(
    poc: &Poc,
    steps: &[TxStep],
    contract: [u8; 20],
) -> Result<ProjectArtifacts, PocgenError> {
    let assets = asset_inventory(poc);
    let last = steps.last().ok_or_else(|| {
        PocgenError::BadPoc("cannot generate fork verification test with zero steps".into())
    })?;
    let recipient = last.caller;
    let deploy_etches = render_deploy_etches(&poc.deployments)?;

    let mut sol = String::new();
    let _ = writeln!(sol, "// SPDX-License-Identifier: MIT");
    let _ = writeln!(sol, "pragma solidity ^0.8.19;\n");
    let _ = writeln!(sol, "import \"../src/Vm.sol\";");
    let _ = writeln!(sol, "import \"../src/IERC721.sol\";\n");
    let _ = writeln!(sol, "/// Fork-mode witness reproduction & asset-delta verification test.");
    let _ = writeln!(sol, "/// Family: {:?} | Predicate: {}", poc.hit_meta.family, poc.hit_meta.predicate);
    let _ = writeln!(sol, "contract ProfitTest {{");
    let _ = writeln!(sol, "    Vm internal constant vm = Vm({VM_ADDRESS});");
    let _ = writeln!(sol, "    address internal constant TARGET = {};", addr_expr(contract));
    let _ = writeln!(sol, "    address internal constant CALLER = {};", addr_expr(recipient));
    let _ = writeln!(sol, "    event AssetDelta(address indexed asset, string kind, uint256 beforeBal, uint256 afterBal);");
    let _ = writeln!(sol, "    event StepExecuted(uint256 indexed idx, bool ok);\n");

    let _ = writeln!(sol, "    function _erc20Balance(address asset, address who) internal view returns (bool ok, uint256 bal) {{");
    let _ = writeln!(sol, "        (bool s, bytes memory r) = asset.staticcall{{gas: 100_000}}(abi.encodeWithSelector(0x70a08231, who));");
    let _ = writeln!(sol, "        if (!s || r.length != 32) return (false, 0);");
    let _ = writeln!(sol, "        bal = abi.decode(r, (uint256));");
    let _ = writeln!(sol, "        return (true, bal);");
    let _ = writeln!(sol, "    }}\n");

    let _ = writeln!(sol, "    function _erc721Owner(address asset, uint256 tid) internal view returns (bool ok, address owner) {{");
    let _ = writeln!(sol, "        (bool s, bytes memory r) = asset.staticcall{{gas: 100_000}}(abi.encodeWithSelector(0x6352211e, tid));");
    let _ = writeln!(sol, "        if (!s || r.length != 32) return (false, address(0));");
    let _ = writeln!(sol, "        owner = abi.decode(r, (address));");
    let _ = writeln!(sol, "        return (true, owner);");
    let _ = writeln!(sol, "    }}\n");

    let _ = writeln!(sol, "    function setUp() public {{");
    if let Some(fork) = &poc.fork {
        if fork.timestamp > 0 {
            let _ = writeln!(sol, "        vm.warp({});", fork.timestamp);
        }
    }
    if !deploy_etches.is_empty() {
        sol.push_str(&deploy_etches);
    }
    // Ensure callers have sufficient ETH for any non-zero step values.
    let mut dealt = Vec::new();
    for step in steps {
        let val = U256::from_be_bytes(step.value);
        if val > U256::ZERO && !dealt.contains(&step.caller) {
            dealt.push(step.caller);
            let _ = writeln!(
                sol,
                "        vm.deal({}, {} + 10 ether);",
                addr_expr(step.caller),
                u256_hex64(val),
            );
        }
    }
    let _ = writeln!(sol, "    }}\n");

    // Flatten (asset, tokenId) pairs once so probes use fixed O(1) stack slots regardless of asset count.
    let mut nft_probes: Vec<([u8; 20], U256)> = Vec::new();
    for &asset in &assets {
        for tid in token_id_candidates(poc, asset) {
            nft_probes.push((asset, tid));
        }
    }

    let is_econ = poc.goal_kind == GOAL_KIND_ECON;
    let coalition: Vec<[u8; 20]> = poc
        .econ_valuation
        .as_ref()
        .filter(|v| !v.coalition.is_empty())
        .map(|v| v.coalition.clone())
        .unwrap_or_else(|| vec![recipient]);

    let _ = writeln!(sol, "    function _coalitionEthBalance() internal view returns (uint256 total) {{");
    for &member in &coalition {
        let _ = writeln!(sol, "        total += {}.balance;", addr_expr(member));
    }
    let _ = writeln!(sol, "    }}\n");

    let _ = writeln!(sol, "    function testWitnessFork() public {{");
    let _ = writeln!(sol, "        uint256 ethBefore = _coalitionEthBalance();");
    if !assets.is_empty() {
        let _ = writeln!(
            sol,
            "        bool[] memory erc20Ok = new bool[]({});",
            assets.len()
        );
        let _ = writeln!(
            sol,
            "        uint256[] memory erc20Before = new uint256[]({});",
            assets.len()
        );
        for (i, &asset) in assets.iter().enumerate() {
            let _ = writeln!(
                sol,
                "        (erc20Ok[{i}], erc20Before[{i}]) = _erc20Balance({}, CALLER);",
                addr_expr(asset),
            );
        }
    }
    if !nft_probes.is_empty() {
        let _ = writeln!(
            sol,
            "        bool[] memory nftOk = new bool[]({});",
            nft_probes.len()
        );
        let _ = writeln!(
            sol,
            "        address[] memory nftBefore = new address[]({});",
            nft_probes.len()
        );
        for (k, &(asset, tid)) in nft_probes.iter().enumerate() {
            let _ = writeln!(
                sol,
                "        (nftOk[{k}], nftBefore[{k}]) = _erc721Owner({}, uint256({}));",
                addr_expr(asset),
                u256_hex64(tid),
            );
        }
    }

    for (idx, step) in steps.iter().enumerate() {
        let val = U256::from_be_bytes(step.value);
        let _ = writeln!(sol, "        {{");
        sol.push_str(&render_step_env_advances("            ", step));
        let caller_expr = addr_expr(step.caller);
        let _ = writeln!(sol, "            vm.prank({caller_expr}, {caller_expr});");
        if val == U256::ZERO {
            let _ = writeln!(
                sol,
                "            (bool ok, ) = {}.call({});",
                addr_expr(step.target),
                hex_literal(&step.calldata),
            );
        } else {
            let _ = writeln!(
                sol,
                "            (bool ok, ) = {}.call{{value: uint256({})}}({});",
                addr_expr(step.target),
                u256_hex64(val),
                hex_literal(&step.calldata),
            );
        }
        let _ = writeln!(sol, "            emit StepExecuted({idx}, ok);");
        let _ = writeln!(sol, "            require(ok, \"step {idx} reverted\");");
        let _ = writeln!(sol, "        }}");
    }

    let _ = writeln!(sol, "        uint256 ethAfter = _coalitionEthBalance();");
    let _ = writeln!(sol, "        bool econProfited = ethAfter > ethBefore;");
    let _ = writeln!(sol, "        if (ethAfter > ethBefore) {{");
    let _ = writeln!(sol, "            emit AssetDelta(address(0), \"ETH\", ethBefore, ethAfter);");
    let _ = writeln!(sol, "        }}");

    for (i, &asset) in assets.iter().enumerate() {
        let _ = writeln!(sol, "        if (erc20Ok[{i}]) {{");
        let _ = writeln!(
            sol,
            "            (, uint256 balAfter) = _erc20Balance({}, CALLER);",
            addr_expr(asset),
        );
        let _ = writeln!(sol, "            if (balAfter > erc20Before[{i}]) {{");
        let _ = writeln!(sol, "                econProfited = true;");
        let _ = writeln!(sol, "            }}");
        let _ = writeln!(
            sol,
            "            emit AssetDelta({}, \"ERC20\", erc20Before[{i}], balAfter);",
            addr_expr(asset),
        );
        let _ = writeln!(sol, "        }}");
    }

    for (k, &(asset, tid)) in nft_probes.iter().enumerate() {
        let _ = writeln!(sol, "        if (nftOk[{k}]) {{");
        let _ = writeln!(
            sol,
            "            (, address ownerAfter) = _erc721Owner({}, uint256({}));",
            addr_expr(asset),
            u256_hex64(tid),
        );
        let _ = writeln!(
            sol,
            "            if (ownerAfter == CALLER && nftBefore[{k}] != CALLER) {{"
        );
        let _ = writeln!(sol, "                econProfited = true;");
        let _ = writeln!(
            sol,
            "                emit AssetDelta({}, \"ERC721\", 0, 1);",
            addr_expr(asset),
        );
        let _ = writeln!(sol, "            }}");
        let _ = writeln!(sol, "        }}");
    }

    if is_econ {
        let _ = writeln!(
            sol,
            "        require(econProfited, \"econ goal requires strictly positive ETH/token profit delta\");"
        );
    }

    let _ = writeln!(sol, "    }}");
    let _ = writeln!(sol, "}}");

    let mut readme = format!(
        "# Loom Fuzz Fork Verification Test\n\n\
         - Format: `{}`\n\
         - Goal: `{}`\n\
         - Family: `{:?}` (`{}`)\n\
         - Contract: `{}`\n\
         - Steps: `{}`\n\
         - Evidence: {}\n",
        poc.format,
        poc.goal_kind,
        poc.hit_meta.family,
        poc.hit_meta.predicate,
        poc.contract_addr,
        steps.len(),
        poc.evidence.summary,
    );
    if let Some(delta) = &poc.econ_delta_wei {
        let _ = writeln!(readme, "- Net Econ Delta (wei): `{delta}`");
    }
    if let Some(skel) = &poc.skeleton_lambda_evm {
        let _ = writeln!(readme, "\n## Skeleton (`lambda_evm`)\n```text\n{skel}\n```");
    }

    Ok(ProjectArtifacts {
        foundry_toml: foundry_toml(true),
        run_sh: Some(run_sh(poc, true)),
        readme_md: readme,
        extra_src: vec![
            ("Vm.sol".into(), vm_sol()),
            ("IERC721.sol".into(), ierc721_sol()),
        ],
        extra_test: vec![("Profit.t.sol".into(), sol)],
    })
}
