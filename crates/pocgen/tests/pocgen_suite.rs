use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use alloy_primitives::U256;
use loom_fuzz_bridge::detect::VulnFamily;
use loom_fuzz_oracle::{
    addr_hex, bytes_hex, word_hex, CallKind, Poc, PocCall, PocEvidence, PocFork, PocHitMeta,
    PocStep, POC_FORMAT,
};
use loom_fuzz_pocgen::{
    generate_exploit, generate_exploit_with, select_action, synthesize_project, ExploitParams,
    HarmfulAction, PocgenError,
};
use tiny_keccak::{Hasher, Keccak};

fn fixture_hex(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(rel);
    fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .trim()
        .to_string()
}

fn temp_out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "loom_pocgen_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn selector_of(sig: &str) -> [u8; 4] {
    let mut h = Keccak::v256();
    h.update(sig.as_bytes());
    let mut out = [0u8; 32];
    h.finalize(&mut out);
    [out[0], out[1], out[2], out[3]]
}

fn mapping_slot_bytes(addr: [u8; 20], base_slot: u64) -> [u8; 32] {
    let mut preimage = [0u8; 64];
    preimage[12..32].copy_from_slice(&addr);
    preimage[32..64].copy_from_slice(&U256::from(base_slot).to_be_bytes::<32>());
    let mut h = Keccak::v256();
    h.update(&preimage);
    let mut out = [0u8; 32];
    h.finalize(&mut out);
    out
}

fn encode_word_addr(addr: [u8; 20]) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[12..32].copy_from_slice(&addr);
    w
}

fn encode_word_u64(v: u64) -> [u8; 32] {
    U256::from(v).to_be_bytes::<32>()
}

fn base_poc(
    family: VulnFamily,
    predicate: &str,
    contract: [u8; 20],
    steps: Vec<PocStep>,
    prestate: BTreeMap<String, String>,
    evidence: PocEvidence,
) -> Poc {
    Poc {
        format: POC_FORMAT.to_string(),
        digest: word_hex([0x11; 32]),
        verdict: "confirmed".to_string(),
        contract_addr: addr_hex(contract),
        victim_code_addr: addr_hex(contract),
        hit_meta: PocHitMeta {
            contract: 0,
            family,
            predicate: predicate.to_string(),
            func_display: "0x00000000".to_string(),
            selector: None,
            target_node: "n1@0x100".to_string(),
            target_pc: 0x100,
        },
        evidence,
        steps,
        prestate,
        fork: None,
        deployments: Vec::new(),
        entry: None,
        trace_calls: Vec::new(),
        seed: 1,
        max_runs: 100,
        time_budget_secs: 10,
        replay_cmd: String::new(),
    }
}

#[test]
fn l2_erc20_drain_trv_like_passes_forge_test() {
    let code_hex = fixture_hex("trv-like/TrvLikeRouter.bin-runtime");
    let contract = [0x22u8; 20];
    let witness_service = [0x44u8; 20];
    let caller = [0x99u8; 20];

    // forwardRequest(address service, bytes request)
    let mut calldata = selector_of("forwardRequest(address,bytes)").to_vec();
    calldata.extend_from_slice(&encode_word_addr(witness_service));
    calldata.extend_from_slice(&encode_word_u64(64)); // offset to bytes
    calldata.extend_from_slice(&encode_word_u64(4)); // length = 4
    let mut padded_body = [0u8; 32];
    padded_body[..4].copy_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd]);
    calldata.extend_from_slice(&padded_body);

    let mut prestate = BTreeMap::new();
    let reg_slot = mapping_slot_bytes(witness_service, 0);
    prestate.insert(word_hex(reg_slot), word_hex(encode_word_u64(1)));

    let convicting = PocCall {
        step_idx: 0,
        kind: CallKind::Call,
        from: addr_hex(contract),
        to: addr_hex(witness_service),
        code_addr: addr_hex(contract),
        pc: 0x180,
        value: word_hex([0u8; 32]),
        input: bytes_hex(&[0xaa, 0xbb, 0xcc, 0xdd]),
        success: true,
    };

    let poc = base_poc(
        VulnFamily::ArbitraryCall,
        "vuln_arbitrary_call_target",
        contract,
        vec![PocStep {
            target: addr_hex(contract),
            caller: addr_hex(caller),
            value: word_hex([0u8; 32]),
            calldata: bytes_hex(&calldata),
        }],
        prestate,
        PocEvidence {
            trigger_step: 0,
            target_pc: 0x180,
            summary: "arbitrary call to registered service".into(),
            convicting_call: Some(convicting),
            convicting_write_slot: None,
            evaluated_target: Some(addr_hex(witness_service)),
            guards_verified: 1,
            guards_skipped: 0,
        },
    );

    assert_eq!(select_action(&poc).unwrap(), HarmfulAction::Erc20Drain);

    let out = temp_out_dir("trv_l2");
    let (_, summary) = generate_exploit(&poc, &code_hex, &out, false)
        .expect("forge test must pass on synthesized TrvLikeRouter L2 PoC");
    assert!(
        summary.contains("PASS") || summary.contains("passed"),
        "expected PASS in forge summary, got:\n{summary}"
    );
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn l2_guard_boundary_preserves_constrained_words_and_passes_forge() {
    let code_hex = fixture_hex("guard-boundary/GuardBoundaryRouter.bin-runtime");
    let contract = [0x33u8; 20];
    let witness_service = [0x55u8; 20];
    let caller = [0x77u8; 20];

    // forwardRequest(address service, uint256 amount=42, uint256 nonce=0x42, bytes request)
    let mut calldata = selector_of("forwardRequest(address,uint256,uint256,bytes)").to_vec();
    calldata.extend_from_slice(&encode_word_addr(witness_service));
    calldata.extend_from_slice(&encode_word_u64(42));
    calldata.extend_from_slice(&encode_word_u64(0x42));
    calldata.extend_from_slice(&encode_word_u64(128)); // dynamic offset = 4 * 32
    calldata.extend_from_slice(&encode_word_u64(4));
    let mut body = [0u8; 32];
    body[..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    calldata.extend_from_slice(&body);

    let mut prestate = BTreeMap::new();
    prestate.insert(
        word_hex(mapping_slot_bytes(witness_service, 0)),
        word_hex(encode_word_u64(1)),
    );

    let convicting = PocCall {
        step_idx: 0,
        kind: CallKind::Call,
        from: addr_hex(contract),
        to: addr_hex(witness_service),
        code_addr: addr_hex(contract),
        pc: 0x18a,
        value: word_hex([0u8; 32]),
        input: bytes_hex(&[0x11, 0x22, 0x33, 0x44]),
        success: true,
    };

    let poc = base_poc(
        VulnFamily::UncheckedCall,
        "vuln_unchecked_call",
        contract,
        vec![PocStep {
            target: addr_hex(contract),
            caller: addr_hex(caller),
            value: word_hex([0u8; 32]),
            calldata: bytes_hex(&calldata),
        }],
        prestate,
        PocEvidence {
            trigger_step: 0,
            target_pc: 0x18a,
            summary: "guard-boundary call".into(),
            convicting_call: Some(convicting),
            convicting_write_slot: None,
            evaluated_target: Some(addr_hex(witness_service)),
            guards_verified: 3,
            guards_skipped: 0,
        },
    );

    let out = temp_out_dir("guard_boundary_l2");
    let (_, summary) = generate_exploit(&poc, &code_hex, &out, false)
        .expect("forge test must pass on GuardBoundaryRouter L2 PoC");
    assert!(
        summary.contains("PASS") || summary.contains("passed"),
        "expected PASS in forge summary, got:\n{summary}"
    );
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn l2_erc20_transfer_from_deputy_vault_passes_forge() {
    let code_hex = fixture_hex("simple/deputy-vault/DeputyVault.bin-runtime");
    let contract = [0x22u8; 20];
    let token = [0x66u8; 20];
    let holder = [0x77u8; 20];
    let operator = [0x88u8; 20];
    let recipient = [0x99u8; 20];
    let amount = 500u64;

    // DeputyVault.sol: operator is slot 0; claimTokens(address token, address from, address to, uint256 amount)
    // Verify selector by reading DeputyVault.sol or using standard transferFrom evidence.
    let vault_sol = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/simple/deputy-vault/DeputyVault.sol"),
    )
    .expect("read DeputyVault.sol");
    assert!(vault_sol.contains("claimTokens"));

    let mut calldata = selector_of("claimTokens(address,address,address,uint256)").to_vec();
    calldata.extend_from_slice(&encode_word_addr(token));
    calldata.extend_from_slice(&encode_word_addr(holder));
    calldata.extend_from_slice(&encode_word_addr(recipient));
    calldata.extend_from_slice(&encode_word_u64(amount));

    let mut tf_input = selector_of("transferFrom(address,address,uint256)").to_vec();
    tf_input.extend_from_slice(&encode_word_addr(holder));
    tf_input.extend_from_slice(&encode_word_addr(recipient));
    tf_input.extend_from_slice(&encode_word_u64(amount));

    // Set slot 0 (operator) = operator so msg.sender == operator passes.
    let mut prestate = BTreeMap::new();
    prestate.insert(word_hex([0u8; 32]), word_hex(encode_word_addr(operator)));

    let convicting = PocCall {
        step_idx: 0,
        kind: CallKind::Call,
        from: addr_hex(contract),
        to: addr_hex(token),
        code_addr: addr_hex(contract),
        pc: 0x194,
        value: word_hex([0u8; 32]),
        input: bytes_hex(&tf_input),
        success: true,
    };

    let poc = base_poc(
        VulnFamily::ArbitraryCall,
        "vuln_arbitrary_call_target",
        contract,
        vec![PocStep {
            target: addr_hex(contract),
            caller: addr_hex(operator),
            value: word_hex([0u8; 32]),
            calldata: bytes_hex(&calldata),
        }],
        prestate,
        PocEvidence {
            trigger_step: 0,
            target_pc: 0x194,
            summary: "deputy transferFrom".into(),
            convicting_call: Some(convicting),
            convicting_write_slot: None,
            evaluated_target: Some(addr_hex(token)),
            guards_verified: 1,
            guards_skipped: 0,
        },
    );

    assert!(matches!(
        select_action(&poc).unwrap(),
        HarmfulAction::Erc20TransferFrom { from, to, .. } if from == holder && to == recipient
    ));

    let out = temp_out_dir("deputy_vault_l2");
    let (_, summary) = generate_exploit(&poc, &code_hex, &out, false)
        .expect("forge test must pass on DeputyVault ERC20 transferFrom PoC");
    assert!(summary.contains("PASS") || summary.contains("passed"));
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn generalized_access_control_and_l3_multistep_pass_forge() {
    let code_hex = fixture_hex("trv-like/TrvLikeRouter.bin-runtime");
    let contract = [0x22u8; 20];
    let admin = [0xaa; 20];
    let service = [0xbb; 20];

    // Step 0: registerService(service) as admin (writes mapping slot 0[service] = 1).
    let mut reg_cd = selector_of("registerService(address)").to_vec();
    reg_cd.extend_from_slice(&encode_word_addr(service));
    let write_slot = mapping_slot_bytes(service, 0);

    // Prestate: admin (slot 1) = admin
    let mut prestate = BTreeMap::new();
    prestate.insert(word_hex(encode_word_u64(1)), word_hex(encode_word_addr(admin)));

    // 1. Single-step AccessControl PoC with convicting_write_slot assertion.
    let ac_poc = base_poc(
        VulnFamily::AccessControl,
        "vuln_access_control",
        contract,
        vec![PocStep {
            target: addr_hex(contract),
            caller: addr_hex(admin),
            value: word_hex([0u8; 32]),
            calldata: bytes_hex(&reg_cd),
        }],
        prestate.clone(),
        PocEvidence {
            trigger_step: 0,
            target_pc: 0x26c,
            summary: "state write to serviceRegistry".into(),
            convicting_call: None,
            convicting_write_slot: Some(word_hex(write_slot)),
            evaluated_target: None,
            guards_verified: 1,
            guards_skipped: 0,
        },
    );
    assert_eq!(
        select_action(&ac_poc).unwrap(),
        HarmfulAction::WitnessReplay {
            family: VulnFamily::AccessControl
        }
    );

    let out_ac = temp_out_dir("access_control_gen");
    let (_, summary_ac) = generate_exploit(&ac_poc, &code_hex, &out_ac, false)
        .expect("forge test must pass on generalized AccessControl PoC");
    assert!(summary_ac.contains("PASS") || summary_ac.contains("passed"));
    let _ = fs::remove_dir_all(&out_ac);

    // 2. Multi-step L3 sequence: [registerService(service), forwardRequest(service, 0x)]
    let mut fwd_cd = selector_of("forwardRequest(address,bytes)").to_vec();
    fwd_cd.extend_from_slice(&encode_word_addr(service));
    fwd_cd.extend_from_slice(&encode_word_u64(64));
    fwd_cd.extend_from_slice(&encode_word_u64(0));

    let l3_poc = base_poc(
        VulnFamily::Reentrancy,
        "vuln_reentrancy_cei",
        contract,
        vec![
            PocStep {
                target: addr_hex(contract),
                caller: addr_hex(admin),
                value: word_hex([0u8; 32]),
                calldata: bytes_hex(&reg_cd),
            },
            PocStep {
                target: addr_hex(contract),
                caller: addr_hex([0xcc; 20]),
                value: word_hex([0u8; 32]),
                calldata: bytes_hex(&fwd_cd),
            },
        ],
        prestate,
        PocEvidence {
            trigger_step: 1,
            target_pc: 0x180,
            summary: "two-step register + forward".into(),
            convicting_call: None,
            convicting_write_slot: Some(word_hex(write_slot)),
            evaluated_target: None,
            guards_verified: 1,
            guards_skipped: 0,
        },
    );

    let out_l3 = temp_out_dir("multistep_l3");
    let (_, summary_l3) = generate_exploit(&l3_poc, &code_hex, &out_l3, false)
        .expect("forge test must pass on L3 multi-step Attacker.sol PoC");
    assert!(out_l3.join("src/Attacker.sol").is_file());
    assert!(summary_l3.contains("PASS") || summary_l3.contains("passed"));
    let _ = fs::remove_dir_all(&out_l3);
}

#[test]
fn fork_profit_test_renders_clean_run_sh_with_no_proxy_and_compiles() {
    let contract = [0x22u8; 20];
    let token = [0x44u8; 20];
    let caller = [0x99u8; 20];

    let mut poc = base_poc(
        VulnFamily::OwnFundsPayment,
        "vuln_own_funds_payment",
        contract,
        vec![PocStep {
            target: addr_hex(contract),
            caller: addr_hex(caller),
            value: word_hex([0u8; 32]),
            calldata: bytes_hex(&[0xde, 0xad, 0xbe, 0xef]),
        }],
        BTreeMap::new(),
        PocEvidence {
            trigger_step: 0,
            target_pc: 0x200,
            summary: "fork own funds payout".into(),
            convicting_call: Some(PocCall {
                step_idx: 0,
                kind: CallKind::Call,
                from: addr_hex(contract),
                to: addr_hex(token),
                code_addr: addr_hex(contract),
                pc: 0x200,
                value: word_hex([0u8; 32]),
                input: bytes_hex(&[0x70, 0xa0, 0x82, 0x31]),
                success: true,
            }),
            convicting_write_slot: None,
            evaluated_target: Some(addr_hex(token)),
            guards_verified: 0,
            guards_skipped: 0,
        },
    );
    poc.fork = Some(PocFork {
        rpc_url: "http://127.0.0.1:8545".into(),
        block_number: 19_000_000,
        timestamp: 1_700_000_000,
    });
    // Stress-test many assets & tokenIds to ensure Profit.t.sol never hits Solc "Stack too deep".
    for i in 1u8..=12 {
        let mut a = [0u8; 20];
        a[19] = i;
        let mut inp = vec![0xaa, 0xbb, 0xcc, 0xdd];
        inp.extend_from_slice(&encode_word_u64(u64::from(i) * 10));
        inp.extend_from_slice(&encode_word_u64(u64::from(i) * 10 + 1));
        poc.trace_calls.push(PocCall {
            step_idx: 0,
            kind: CallKind::Call,
            from: addr_hex(contract),
            to: addr_hex(a),
            code_addr: addr_hex(contract),
            pc: 0x200,
            value: word_hex([0u8; 32]),
            input: bytes_hex(&inp),
            success: true,
        });
    }

    let out = temp_out_dir("fork_profit");
    let params = ExploitParams {
        run_forge: false,
        ..ExploitParams::default()
    };
    synthesize_project(&poc, "", &out, true, &params).expect("synthesize fork ProfitTest");

    let run_script = fs::read_to_string(out.join("run.sh")).expect("read run.sh");
    assert!(run_script.contains("NO_PROXY"));
    assert!(run_script.contains("127.0.0.1,localhost"));
    assert!(run_script.contains("--fork-block-number 19000000"));
    assert!(run_script.contains("anvil --host 127.0.0.1"));
    assert!(run_script.contains("--fork-header \"Authorization: Bearer $KEY\""));
    assert!(out.join("test/Profit.t.sol").is_file());

    // Verify generated Solidity compiles cleanly via `forge build` (no network needed).
    let status = std::process::Command::new("forge")
        .arg("build")
        .current_dir(&out)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .status()
        .expect("invoke forge build");
    assert!(status.success(), "generated Profit.t.sol must compile with forge build");
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn fail_closed_on_unconfirmed_or_bad_format() {
    let contract = [0x22u8; 20];
    let mut poc = base_poc(
        VulnFamily::ArbitraryCall,
        "vuln_arbitrary_call_target",
        contract,
        vec![],
        BTreeMap::new(),
        PocEvidence {
            trigger_step: 0,
            target_pc: 0x100,
            summary: String::new(),
            convicting_call: None,
            convicting_write_slot: None,
            evaluated_target: None,
            guards_verified: 0,
            guards_skipped: 0,
        },
    );
    poc.verdict = "unreachable".into();
    let out = temp_out_dir("fail_closed");

    let err = generate_exploit_with(
        &poc,
        "0x6000",
        &out,
        false,
        &ExploitParams {
            run_forge: false,
            ..ExploitParams::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, PocgenError::NotConfirmed { .. }));

    poc.verdict = "confirmed".into();
    poc.format = "loom-fuzz-poc@1".into();
    let err2 = synthesize_project(&poc, "0x6000", &out, false, &ExploitParams::default())
        .unwrap_err();
    assert!(matches!(err2, PocgenError::BadPoc(_)));

    let _ = fs::remove_dir_all(&out);
}
