use std::collections::BTreeMap;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use loom_fuzz_oracle::{
    addr_hex, build_econ_poc, bytes_hex, EconValuation, PocBuildOptions, PocDeployment, PocFork,
    StepTrace, TxStep, WitnessTrace,
};
use loom_fuzz_pocgen::{generate_poc_with, synthesize_project, PocgenError, PocgenParams};

fn unique_tmp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("loom_pocgen_{tag}_{}_{}", std::process::id(), nanos))
}

/// Minimal EVM runtime bytecode that sends 0.5 ETH to CALLER on any call.
fn payout_runtime_code() -> Vec<u8> {
    let payout: u64 = 500_000_000_000_000_000;
    let mut code = vec![0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x67];
    code.extend_from_slice(&payout.to_be_bytes());
    code.extend_from_slice(&[0x33, 0x60, 0x00, 0xf1, 0x50, 0x00]);
    code
}

#[test]
fn synthesize_local_and_fork_projects_emit_clean_mechanical_layout() {
    let victim = [0x22u8; 20];
    let attacker = [0xaau8; 20];
    let router = [0xccu8; 20];
    let code = payout_runtime_code();

    let trace = WitnessTrace {
        contract_addr: victim,
        victim_code_addr: victim,
        steps: vec![StepTrace {
            step: TxStep {
                target: victim,
                caller: attacker,
                value: [0u8; 32],
                calldata: vec![0x11, 0x22, 0x33, 0x44],
                timestamp_delta: 60,
                block_delta: 2,
            },
            success: true,
            reverted: false,
            gas_used: 35_000,
            return_data: Vec::new(),
            target_frame_hit: true,
            hit_pcs_in_target_frame: Vec::new(),
            calls: Vec::new(),
            storage_writes: Vec::new(),
            logs: Vec::new(),
            storage_before: BTreeMap::new(),
            storage_after: BTreeMap::new(),
        }],
        prestate: BTreeMap::new(),
        codes: BTreeMap::new(),
        balances: BTreeMap::new(),
        block_number: 18_000_000,
        timestamp: 1_700_000_000,
    };

    let val = EconValuation {
        coalition: vec![attacker, router],
        initial_eth_wei: "0".into(),
        terminal_eth_wei: "500000000000000000".into(),
        token_liquidations: Vec::new(),
        gas_cost_wei: "1000000000000000".into(),
        net_delta_wei: "499000000000000000".into(),
        min_profit_wei: "0".into(),
    };

    let poc = build_econ_poc(
        &val,
        &trace,
        &PocBuildOptions {
            seed: 7,
            fork: Some(PocFork {
                rpc_url: "offline".into(),
                block_number: 18_000_000,
                timestamp: 1_700_000_000,
            }),
            deployments: vec![PocDeployment {
                address: addr_hex(router),
                runtime_hex: "0x00".into(),
            }],
            poc_filename: "poc.json".into(),
        },
    )
    .expect("build_econ_poc");

    let local_dir = unique_tmp_dir("local");
    let (_, summary) = generate_poc_with(
        &poc,
        &bytes_hex(&code),
        &local_dir,
        false,
        &PocgenParams {
            run_forge: false,
            ..PocgenParams::default()
        },
    )
    .expect("generate local PoC");
    assert!(summary.contains("synthesized Foundry PoC"));

    assert!(local_dir.join("foundry.toml").is_file());
    assert!(local_dir.join("run.sh").is_file());
    assert!(local_dir.join("src/Attacker.sol").is_file());
    assert!(local_dir.join("src/Vm.sol").is_file());
    assert!(local_dir.join("test/PoC.t.sol").is_file());

    let test_sol = fs::read_to_string(local_dir.join("test/PoC.t.sol")).unwrap();
    assert!(test_sol.contains("function testEconPoC() public"));
    assert!(test_sol.contains("vm.warp(block.timestamp + 60);"));
    assert!(test_sol.contains("vm.roll(block.number + 2);"));
    assert!(test_sol.contains("require(econProfited"));

    // Verify fork-mode synthesis too (no bytecode required).
    let fork_dir = unique_tmp_dir("fork");
    synthesize_project(&poc, "", &fork_dir, true, &PocgenParams::default())
        .expect("synthesize fork PoC");
    let fork_toml = fs::read_to_string(fork_dir.join("foundry.toml")).unwrap();
    assert!(fork_toml.contains("[profile.fork]"));
    assert!(fork_dir.join("test/PoC.t.sol").is_file());

    // Optional live `forge test` check on local_dir if `forge` is installed on PATH.
    match loom_fuzz_pocgen::forge_test(&local_dir, false, None) {
        Ok(out) => assert!(!out.is_empty()),
        Err(PocgenError::ForgeUnavailable(_)) => {}
        Err(e) => panic!("local forge test failed unexpectedly: {e}"),
    }

    let _ = fs::remove_dir_all(&local_dir);
    let _ = fs::remove_dir_all(&fork_dir);
}
