//! End-to-end single-binary CLI tests for `loom-fuzz` v0.4:
//! 1. `loom-fuzz fuzz` (Day-0 structural prior) on a 2-step unlock->drain vault.
//! 2. `loom-fuzz replay` on a verified `loom-fuzz-poc@4` JSON artifact.
//! 3. `loom-fuzz poc` (and alias `exploit`) synthesizing `Attacker.sol`, `PoC.t.sol`, `foundry.toml`, `run.sh`.
//! 4. `loom-fuzz concrete-check` zero-`.lep` fast concrete `revm` JSONL verifier.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use loom_fuzz_oracle::{
    addr_hex, build_econ_poc, bytes_hex, EconValuation, PocBuildOptions, StepTrace, TxStep,
    WitnessTrace, POC_FORMAT,
};

fn loom_fuzz_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_loom-fuzz"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "loom_cli_v04_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

/// Builds a minimal vault bytecode:
/// - `0x11111111`: sets `slot[0] = 1`
/// - `0x22222222`: requires `slot[0] == 1`, then transfers `0.5 ETH` to `CALLER`
fn build_unlock_payout_contract() -> Vec<u8> {
    let mut code = vec![
        0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c, // selector = CALLDATALOAD(0) >> 224
        0x80, 0x63, 0x11, 0x11, 0x11, 0x11, 0x14, 0x61, // DUP1; PUSH4 0x11111111; EQ; PUSH2
    ];
    let p_unlock = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
    code.extend_from_slice(&[0x63, 0x22, 0x22, 0x22, 0x22, 0x14, 0x61]);
    let p_drain = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI
    code.extend_from_slice(&[0x60, 0x00, 0x80, 0xfd]); // REVERT

    // unlock: SSTORE(0, 1); STOP
    let unlock_pc = code.len() as u16;
    code[p_unlock..p_unlock + 2].copy_from_slice(&unlock_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b, 0x60, 0x01, 0x60, 0x00, 0x55, 0x00]);

    // drain: require(SLOAD(0) == 1); transfer 0.5 ETH to CALLER; STOP
    let drain_pc = code.len() as u16;
    code[p_drain..p_drain + 2].copy_from_slice(&drain_pc.to_be_bytes());
    code.extend_from_slice(&[
        0x5b, 0x60, 0x00, 0x54, 0x60, 0x01, 0x14, 0x15, 0x61, // JUMPDEST; SLOAD(0)==1; ISZERO; PUSH2
    ]);
    let p_rev = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]); // JUMPI rev
    let payout: u64 = 500_000_000_000_000_000;
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x67]);
    code.extend_from_slice(&payout.to_be_bytes());
    code.extend_from_slice(&[0x33, 0x60, 0x00, 0xf1, 0x50, 0x00]);

    let rev_pc = code.len() as u16;
    code[p_rev..p_rev + 2].copy_from_slice(&rev_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x80, 0xfd]);
    code
}

#[test]
fn cli_fuzz_day0_runs_cleanly_on_local_bytecode() {
    let dir = temp_dir("fuzz_day0");
    let code = build_unlock_payout_contract();
    let code_path = dir.join("vault.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    let out = Command::new(loom_fuzz_bin())
        .args([
            "fuzz",
            "--code",
            code_path.to_str().unwrap(),
            "--episodes",
            "2",
            "--max-steps",
            "3",
            "--sim-budget",
            "4",
            "--no-tier1",
        ])
        .output()
        .expect("run loom-fuzz fuzz");
    assert!(
        out.status.success(),
        "loom-fuzz fuzz failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("fuzz output must be JSON");
    assert_eq!(json["mode"], "day0_structural_prior");
    assert!(json["hypergraph_nodes"].as_u64().unwrap() > 0);
    assert!(json["episodes_run"].as_u64().unwrap() >= 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_poc_and_exploit_alias_synthesize_foundry_project() {
    let dir = temp_dir("poc_synth");
    let victim = [0x22u8; 20];
    let attacker = [0xaau8; 20];
    let code = build_unlock_payout_contract();
    let code_path = dir.join("vault.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    let trace = WitnessTrace {
        contract_addr: victim,
        victim_code_addr: victim,
        steps: vec![
            StepTrace {
                step: TxStep {
                    target: victim,
                    caller: attacker,
                    value: [0u8; 32],
                    calldata: vec![0x11, 0x11, 0x11, 0x11],
                    timestamp_delta: 0,
                    block_delta: 0,
                },
                success: true,
                reverted: false,
                gas_used: 45_000,
                ..StepTrace::default()
            },
            StepTrace {
                step: TxStep {
                    target: victim,
                    caller: attacker,
                    value: [0u8; 32],
                    calldata: vec![0x22, 0x22, 0x22, 0x22],
                    timestamp_delta: 0,
                    block_delta: 0,
                },
                success: true,
                reverted: false,
                gas_used: 35_000,
                ..StepTrace::default()
            },
        ],
        prestate: BTreeMap::new(),
        codes: BTreeMap::new(),
        balances: BTreeMap::new(),
        block_number: 18_000_000,
        timestamp: 1_700_000_000,
    };

    let val = EconValuation {
        coalition: vec![attacker],
        initial_eth_wei: "1000000000000000000".into(),
        terminal_eth_wei: "1500000000000000000".into(),
        token_liquidations: Vec::new(),
        gas_cost_wei: "1600000000000000".into(),
        net_delta_wei: "498400000000000000".into(),
        min_profit_wei: "0".into(),
    };
    let poc = build_econ_poc(&val, &trace, &PocBuildOptions::default()).expect("build_econ_poc");
    assert_eq!(poc.format, POC_FORMAT);

    let poc_path = dir.join("poc.json");
    fs::write(&poc_path, serde_json::to_string_pretty(&poc).unwrap()).unwrap();

    // Test `loom-fuzz poc`
    let poc_dir = dir.join("foundry_poc");
    let out = Command::new(loom_fuzz_bin())
        .args([
            "poc",
            poc_path.to_str().unwrap(),
            "--code",
            code_path.to_str().unwrap(),
            "--out",
            poc_dir.to_str().unwrap(),
            "--no-forge",
        ])
        .output()
        .expect("run loom-fuzz poc");
    assert!(
        out.status.success(),
        "loom-fuzz poc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(poc_dir.join("src/Attacker.sol").is_file());
    assert!(poc_dir.join("test/PoC.t.sol").is_file());
    assert!(poc_dir.join("foundry.toml").is_file());
    assert!(poc_dir.join("run.sh").is_file());

    // Test alias `loom-fuzz exploit`
    let exp_dir = dir.join("foundry_exploit");
    let out2 = Command::new(loom_fuzz_bin())
        .args([
            "exploit",
            poc_path.to_str().unwrap(),
            "--code",
            code_path.to_str().unwrap(),
            "--out",
            exp_dir.to_str().unwrap(),
            "--no-forge",
        ])
        .output()
        .expect("run loom-fuzz exploit");
    assert!(
        out2.status.success(),
        "loom-fuzz exploit alias failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(exp_dir.join("test/PoC.t.sol").is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_concrete_check_jsonl_end_to_end() {
    let dir = temp_dir("concrete_check");
    let victim = [0x33u8; 20];
    let code = build_unlock_payout_contract();
    let code_path = dir.join("vault.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    let manifest_path = dir.join("manifest.json");
    let manifest = serde_json::json!({
        "contracts": [{
            "address": addr_hex(victim),
            "shard": "vault.hex",
            "role": "victim"
        }]
    });
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

    let mut child = Command::new(loom_fuzz_bin())
        .args(["concrete-check", "--manifest", manifest_path.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn concrete-check");

    let req = serde_json::json!({
        "id": "noop_test",
        "min_profit_wei": "0",
        "steps": [
            {"kind": "call", "target": addr_hex(victim), "calldata_hex": "0x11111111", "value_wei": "0"}
        ]
    });
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
    }
    let out = child.wait_with_output().expect("wait concrete-check");
    assert!(
        out.status.success(),
        "concrete-check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("concrete-check JSONL output");
    assert_eq!(line["id"], "noop_test");
    assert_eq!(line["reverted"], false);
    assert_eq!(line["profitable"], false);

    let _ = fs::remove_dir_all(&dir);
}
