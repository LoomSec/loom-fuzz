use std::collections::BTreeMap;
use std::path::PathBuf;

use loom_fuzz_bridge::detect::{detect_bundle, DetectOptions, GuardConstraint, Hit, TargetSite, VulnFamily};
use loom_fuzz_bridge::eval::word_from_address;
use loom_fuzz_bridge::loader::AnalysisBundle;
use loom_fuzz_bridge::loom_evm::term::model::{BinaryOp, Term};
use loom_fuzz_bridge::loom_evm::term::InputKind;
use loom_fuzz_bridge::loom_evm::word::Word;
use loom_fuzz_oracle::{
    build_econ_poc, build_poc, build_report, compute_coverage, judge, judge_econ, judge_with,
    quick_check, quick_check_with, Budgets, CallEvent, CallKind, EconValuation, HitEntry,
    JudgeContext, OracleError, Poc, PocBuildOptions, PocDeployment, PocFork, StepTrace,
    StorageWrite, ThroughputStats, TokenLiquidation, TxStep, WitnessTrace, GOAL_KIND_ECON,
    POC_FORMAT, REPORT_FORMAT,
};

const CONTRACT: [u8; 20] = [0xAA; 20];
const IMPL_ADDR: [u8; 20] = [0xBB; 20];
const CALLER: [u8; 20] = [0xCC; 20];
const ATTACKER_TARGET: [u8; 20] = [0xDE; 20];
const PRIVILEGED: [u8; 20] = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14];

fn make_hit(family: VulnFamily, predicate: &str, pc: u32) -> Hit {
    Hit {
        contract: 0,
        address: CONTRACT,
        selector: Some([0x12, 0x34, 0x56, 0x78]),
        func_display: "0x12345678".to_string(),
        family,
        predicate: predicate.to_string(),
        target: TargetSite {
            node_id: Some(1),
            raw_node: format!("n1@0x{pc:x}"),
            pc,
            op: Some("call".to_string()),
            effect_kind: None,
            effect_args: BTreeMap::new(),
        },
        secondary_sites: Vec::new(),
        dominating_guards: Vec::new(),
        explain_guards: Vec::new(),
        raw_row: Vec::new(),
    }
}

fn addr_word(addr: [u8; 20]) -> [u8; 32] {
    word_from_address(addr).0
}

fn make_calldata(sel: [u8; 4], words: &[[u8; 32]]) -> Vec<u8> {
    let mut out = sel.to_vec();
    for w in words {
        out.extend_from_slice(w);
    }
    out
}

fn base_step(calldata: Vec<u8>, target_pc: u32) -> StepTrace {
    StepTrace {
        step: TxStep {
            target: CONTRACT,
            caller: CALLER,
            value: [0u8; 32],
            calldata,
            timestamp_delta: 0,
            block_delta: 0,
        },
        success: true,
        reverted: false,
        gas_used: 50_000,
        return_data: Vec::new(),
        target_frame_hit: true,
        hit_pcs_in_target_frame: vec![0, 10, target_pc],
        calls: Vec::new(),
        storage_writes: Vec::new(),
        logs: Vec::new(),
        storage_before: BTreeMap::new(),
        storage_after: BTreeMap::new(),
    }
}

fn base_trace(steps: Vec<StepTrace>) -> WitnessTrace {
    WitnessTrace {
        contract_addr: CONTRACT,
        victim_code_addr: CONTRACT,
        steps,
        prestate: BTreeMap::new(),
        codes: BTreeMap::new(),
        balances: BTreeMap::new(),
        block_number: 18_000_000,
        timestamp: 1_700_000_000,
    }
}

fn call_event(kind: CallKind, pc: u32, to: [u8; 20], input: Vec<u8>) -> CallEvent {
    CallEvent {
        step_idx: 0,
        depth: 1,
        from: CONTRACT,
        to,
        code_addr: CONTRACT,
        kind,
        pc,
        selector: input.get(..4).and_then(|s| s.try_into().ok()),
        value: [0u8; 32],
        input,
        output: Vec::new(),
        success: true,
    }
}

// =========================================================================
// 1. Core Bug Fixes from Audit #6
// =========================================================================

#[test]
fn reverted_trigger_step_is_never_confirmed() {
    let mut hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    hit.target
        .effect_args
        .insert("target".into(), Term::CalldataWord { offset: 4 });

    let mut step = base_step(make_calldata([0x12, 0x34, 0x56, 0x78], &[addr_word(ATTACKER_TARGET)]), 0x180);
    step.calls.push(call_event(CallKind::Call, 0x180, ATTACKER_TARGET, vec![0xaa, 0xbb, 0xcc, 0xdd]));
    step.success = false;
    step.reverted = true;

    let trace = base_trace(vec![step]);
    let report = judge(&hit, &trace);
    assert!(report.verdict.is_unreachable(), "reverted tx must not confirm: {:?}", report.verdict);
    assert!(report.verdict.reason().contains("reverted"));
    assert!(!quick_check(&hit, &trace));
}

#[test]
fn staticcall_is_never_convicted_for_state_changing_families() {
    let mut hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    hit.target
        .effect_args
        .insert("target".into(), Term::CalldataWord { offset: 4 });

    let mut step = base_step(make_calldata([0x12, 0x34, 0x56, 0x78], &[addr_word(ATTACKER_TARGET)]), 0x180);
    step.calls.push(call_event(CallKind::StaticCall, 0x180, ATTACKER_TARGET, vec![0x70, 0xa0, 0x82, 0x31]));

    let trace = base_trace(vec![step]);
    assert!(judge(&hit, &trace).verdict.is_unreachable());

    // Also rejected for OwnFundsPayment, ArbitraryDelegatecall, UncheckedCall.
    for (fam, pred) in [
        (VulnFamily::ArbitraryDelegatecall, "vuln_arbitrary_delegatecall"),
        (VulnFamily::OwnFundsPayment, "vuln_own_funds_payment"),
        (VulnFamily::UncheckedCall, "vuln_unchecked_call"),
    ] {
        let h = make_hit(fam, pred, 0x180);
        assert!(judge(&h, &trace).verdict.is_unreachable());
    }
}

#[test]
fn exact_pc_and_code_addr_required_proxy_delegatecall_works() {
    let mut hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    hit.target
        .effect_args
        .insert("target".into(), Term::CalldataWord { offset: 4 });

    let cd = make_calldata([0x12, 0x34, 0x56, 0x78], &[addr_word(ATTACKER_TARGET)]);

    // (a) Higher PC (0x200 > 0x180) must NOT match (fixes loose `pc >= min_pc` bug).
    let mut bad_pc_step = base_step(cd.clone(), 0x180);
    bad_pc_step.calls.push(call_event(CallKind::Call, 0x200, ATTACKER_TARGET, vec![0x11, 0x22, 0x33, 0x44]));
    assert!(judge(&hit, &base_trace(vec![bad_pc_step])).verdict.is_unreachable());

    // (b) Foreign code_addr at same numeric PC 0x180 must NOT match.
    let mut foreign_step = base_step(cd.clone(), 0x180);
    let mut foreign_call = call_event(CallKind::Call, 0x180, ATTACKER_TARGET, vec![0x11, 0x22, 0x33, 0x44]);
    foreign_call.code_addr = [0x99; 20];
    foreign_step.calls.push(foreign_call);
    assert!(judge(&hit, &base_trace(vec![foreign_step])).verdict.is_unreachable());

    // (c) Proxy DELEGATECALL -> Impl: contract_addr=CONTRACT, victim_code_addr=IMPL_ADDR,
    //     call.from=CONTRACT, call.code_addr=IMPL_ADDR -> MUST Confirm!
    let mut proxy_step = base_step(cd, 0x180);
    let mut impl_call = call_event(CallKind::Call, 0x180, ATTACKER_TARGET, vec![0x11, 0x22, 0x33, 0x44]);
    impl_call.from = CONTRACT;
    impl_call.code_addr = IMPL_ADDR;
    proxy_step.calls.push(impl_call);

    let mut proxy_trace = base_trace(vec![proxy_step]);
    proxy_trace.victim_code_addr = IMPL_ADDR;

    let report = judge(&hit, &proxy_trace);
    assert!(report.verdict.is_confirmed(), "proxy->impl delegatecall should confirm: {:?}", report.verdict);
    assert!(quick_check(&hit, &proxy_trace));
}

#[test]
fn degenerate_targets_and_zero_words_are_rejected() {
    let mut hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    hit.target
        .effect_args
        .insert("target".into(), Term::CalldataWord { offset: 4 });

    // (a) Zero address target even when calldata word is 0 -> rejected!
    let mut zero_step = base_step(make_calldata([0x12, 0x34, 0x56, 0x78], &[[0u8; 32]]), 0x180);
    zero_step.calls.push(call_event(CallKind::Call, 0x180, [0u8; 20], vec![0xaa, 0xbb, 0xcc, 0xdd]));
    assert!(judge(&hit, &base_trace(vec![zero_step])).verdict.is_unreachable());

    // (b) Precompile address 0x04 -> rejected!
    let mut precompile = [0u8; 20];
    precompile[19] = 0x04;
    let mut pre_step = base_step(make_calldata([0x12, 0x34, 0x56, 0x78], &[addr_word(precompile)]), 0x180);
    pre_step.calls.push(call_event(CallKind::Call, 0x180, precompile, vec![0xaa, 0xbb, 0xcc, 0xdd]));
    assert!(judge(&hit, &base_trace(vec![pre_step])).verdict.is_unreachable());

    // (c) All-zero 32B word in calldata appearing in call.input (fixed target) -> rejected!
    let fixed_target = [0x77; 20];
    let hit_payload = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    let mut zero_word_step = base_step(make_calldata([0x12, 0x34, 0x56, 0x78], &[[0u8; 32]]), 0x180);
    let mut benign_input = vec![0x09, 0x5e, 0xa7, 0xb3]; // approve(0x77.., 0)
    benign_input.extend_from_slice(&addr_word(fixed_target));
    benign_input.extend_from_slice(&[0u8; 32]);
    zero_word_step.calls.push(call_event(CallKind::Call, 0x180, fixed_target, benign_input));
    assert!(
        judge(&hit_payload, &base_trace(vec![zero_word_step])).verdict.is_unreachable(),
        "all-zero 32B calldata word must never trigger payload match"
    );
}

#[test]
fn bridge_eval_fixes_calldataload_right_padding_and_real_contract_address() {
    // Test 1: real contract_addr is bound to `Term::Env(Address)` (NOT broken hardcoded [19]=0x22).
    let mut hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    hit.dominating_guards.push(GuardConstraint {
        guard_id: 1,
        pc: 0x40,
        cond: Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::Env {
                kind: InputKind::Address,
                index: None,
            }),
            right: Box::new(Term::Const {
                value: word_from_address(CONTRACT),
            }),
        },
        polarity: true,
        rendered: "address == CONTRACT".into(),
    });
    // Test 2: short calldata tail right-padding (EVM CALLDATALOAD semantics).
    // calldata = 4B selector + 4B [0xDE, 0xAD, 0xBE, 0xEF] -> CalldataWord(4) == 0xdeadbeef0000...00
    let mut expected_word = [0u8; 32];
    expected_word[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    hit.dominating_guards.push(GuardConstraint {
        guard_id: 2,
        pc: 0x50,
        cond: Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::CalldataWord { offset: 4 }),
            right: Box::new(Term::Const {
                value: Word(expected_word),
            }),
        },
        polarity: true,
        rendered: "calldataload(4) == 0xdeadbeef00...00".into(),
    });

    let mut cd = vec![0x12, 0x34, 0x56, 0x78];
    cd.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let mut step = base_step(cd, 0x180);
    step.calls.push(call_event(
        CallKind::Call,
        0x180,
        ATTACKER_TARGET,
        vec![0xDE, 0xAD, 0xBE, 0xEF],
    ));

    let trace = base_trace(vec![step]);
    let report = judge(&hit, &trace);
    assert!(report.verdict.is_confirmed(), "right-padded CALLDATALOAD & real contract_addr must pass: {:?}", report.verdict);
    assert_eq!(report.verdict.evidence().unwrap().guards_verified, 2);

    // If contract_addr disagrees with dominating guard -> rejected!
    let mut wrong_addr_trace = trace;
    wrong_addr_trace.contract_addr = [0x55; 20];
    let bad = judge(&hit, &wrong_addr_trace);
    assert!(bad.verdict.is_unreachable());
    assert!(bad.verdict.reason().contains("evaluated false"));
}

// =========================================================================
// 2. Multi-Family Concrete Checkers
// =========================================================================

#[test]
fn arbitrary_delegatecall_checker() {
    let mut hit = make_hit(VulnFamily::ArbitraryDelegatecall, "vuln_arbitrary_delegatecall", 0x32c);
    hit.target
        .effect_args
        .insert("target".into(), Term::CalldataWord { offset: 4 });

    let cd = make_calldata([0x12, 0x34, 0x56, 0x78], &[addr_word(ATTACKER_TARGET)]);

    // Regular CALL does not confirm ArbitraryDelegatecall.
    let mut regular = base_step(cd.clone(), 0x32c);
    regular.calls.push(call_event(CallKind::Call, 0x32c, ATTACKER_TARGET, vec![1, 2, 3, 4]));
    assert!(judge(&hit, &base_trace(vec![regular])).verdict.is_unreachable());

    // DELEGATECALL to attacker target confirms.
    let mut dstep = base_step(cd, 0x32c);
    dstep.calls.push(call_event(CallKind::DelegateCall, 0x32c, ATTACKER_TARGET, vec![1, 2, 3, 4]));
    let r = judge(&hit, &base_trace(vec![dstep]));
    assert!(r.verdict.is_confirmed());
}

#[test]
fn access_control_checker_respects_privileged_callers_and_mutations() {
    let hit = make_hit(VulnFamily::AccessControl, "vuln_access_control", 0x24a);
    let mut step = base_step(vec![0x7c, 0xb6, 0x47, 0x59], 0x24a);
    step.storage_writes.push(StorageWrite {
        step_idx: 0,
        contract: CONTRACT,
        slot: [0x01; 32],
        old_value: [0x00; 32],
        new_value: [0xFF; 32],
        pc: 0x24a,
    });
    let trace = base_trace(vec![step]);

    // Unprivileged caller -> Confirmed.
    let ctx_ok = JudgeContext {
        privileged_addrs: &[PRIVILEGED],
        ..Default::default()
    };
    assert!(judge_with(&hit, &trace, &ctx_ok).verdict.is_confirmed());

    // Privileged caller -> Rejected.
    let ctx_priv = JudgeContext {
        privileged_addrs: &[CALLER],
        ..Default::default()
    };
    assert!(judge_with(&hit, &trace, &ctx_priv).verdict.is_unreachable());
}

#[test]
fn reentrancy_checker_confirms_reentry_and_cei_violation() {
    let mut hit = make_hit(VulnFamily::Reentrancy, "vuln_reentrancy_cei", 0x177);
    hit.secondary_sites.push(TargetSite {
        node_id: Some(2),
        raw_node: "n2@0x190".into(),
        pc: 0x190,
        op: Some("sstore".into()),
        effect_kind: None,
        effect_args: BTreeMap::new(),
    });

    // (a) Concrete callback reentry into CONTRACT at depth 2.
    let mut step = base_step(vec![0x2e, 0x1a, 0x7d, 0x4d], 0x177);
    step.calls.push(call_event(CallKind::Call, 0x177, ATTACKER_TARGET, Vec::new()));
    let mut reentry_call = call_event(CallKind::Call, 0x10, CONTRACT, vec![0x2e, 0x1a, 0x7d, 0x4d]);
    reentry_call.depth = 2;
    reentry_call.from = ATTACKER_TARGET;
    reentry_call.code_addr = ATTACKER_TARGET;
    step.calls.push(reentry_call);
    assert!(judge(&hit, &base_trace(vec![step])).verdict.is_confirmed());

    // (b) Concrete CEI write at secondary PC 0x190 after external call to attacker.
    let mut cei_step = base_step(vec![0x2e, 0x1a, 0x7d, 0x4d], 0x177);
    cei_step.calls.push(call_event(CallKind::Call, 0x177, CALLER, Vec::new()));
    cei_step.storage_writes.push(StorageWrite {
        step_idx: 0,
        contract: CONTRACT,
        slot: [0x02; 32],
        old_value: [0x10; 32],
        new_value: [0x00; 32],
        pc: 0x190,
    });
    assert!(judge(&hit, &base_trace(vec![cei_step])).verdict.is_confirmed());

    // (c) External call with no reentry and no state write -> Rejected.
    let mut clean_step = base_step(vec![0x2e, 0x1a, 0x7d, 0x4d], 0x177);
    clean_step.calls.push(call_event(CallKind::Call, 0x177, CALLER, Vec::new()));
    assert!(judge(&hit, &base_trace(vec![clean_step])).verdict.is_unreachable());
}

#[test]
fn unchecked_call_own_funds_double_update_and_signature_replay() {
    // UncheckedCall: failed subcall in succeeding outer tx.
    let hit_uc = make_hit(VulnFamily::UncheckedCall, "vuln_unchecked_call", 0x180);
    let mut uc_step = base_step(vec![0x12, 0x34, 0x56, 0x78], 0x180);
    let mut failed_sub = call_event(CallKind::Call, 0x180, [0x44; 20], vec![1, 2, 3, 4]);
    failed_sub.success = false;
    uc_step.calls.push(failed_sub);
    assert!(judge(&hit_uc, &base_trace(vec![uc_step])).verdict.is_confirmed());

    // OwnFundsPayment: non-zero ETH value confirms; 0 ETH without ERC20 transfer rejects.
    let hit_own = make_hit(VulnFamily::OwnFundsPayment, "vuln_own_funds_payment", 0x220);
    let mut own_zero = base_step(vec![0x12, 0x34, 0x56, 0x78], 0x220);
    own_zero.calls.push(call_event(CallKind::Call, 0x220, CALLER, Vec::new()));
    assert!(judge(&hit_own, &base_trace(vec![own_zero])).verdict.is_unreachable());

    let mut own_eth = base_step(vec![0x12, 0x34, 0x56, 0x78], 0x220);
    let mut pay_call = call_event(CallKind::Call, 0x220, CALLER, Vec::new());
    pay_call.value[31] = 1;
    own_eth.calls.push(pay_call);
    assert!(judge(&hit_own, &base_trace(vec![own_eth])).verdict.is_confirmed());

    // DoubleStateUpdate: same slot written twice.
    let hit_dup = make_hit(VulnFamily::DoubleStateUpdate, "vuln_double_state_update", 0x300);
    let mut dup_step = base_step(vec![0xa9, 0x05, 0x9c, 0xbb], 0x300);
    dup_step.storage_writes.push(StorageWrite {
        step_idx: 0,
        contract: CONTRACT,
        slot: [0x09; 32],
        old_value: [0x00; 32],
        new_value: [0x01; 32],
        pc: 0x300,
    });
    assert!(judge(&hit_dup, &base_trace(vec![dup_step.clone()])).verdict.is_unreachable());
    dup_step.storage_writes.push(StorageWrite {
        step_idx: 0,
        contract: CONTRACT,
        slot: [0x09; 32],
        old_value: [0x01; 32],
        new_value: [0x02; 32],
        pc: 0x310,
    });
    assert!(judge(&hit_dup, &base_trace(vec![dup_step])).verdict.is_confirmed());

    // SignatureValidation (vuln_signature_replay): requires >= 2 succeeding replay steps.
    let hit_sig = make_hit(VulnFamily::SignatureValidation, "vuln_signature_replay", 0x400);
    let mut sig_step = base_step(vec![0xeb, 0x50, 0x2d, 0x45, 0x99], 0x400);
    sig_step.storage_writes.push(StorageWrite {
        step_idx: 0,
        contract: CONTRACT,
        slot: [0x05; 32],
        old_value: [0x00; 32],
        new_value: [0x01; 32],
        pc: 0x400,
    });
    assert!(judge(&hit_sig, &base_trace(vec![sig_step.clone()])).verdict.is_unreachable());
    assert!(judge(&hit_sig, &base_trace(vec![sig_step.clone(), sig_step])).verdict.is_confirmed());
}

#[test]
fn truncated_execution_returns_inconclusive_and_blocks_poc() {
    let hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x180);
    let trace = base_trace(vec![base_step(vec![0x12, 0x34, 0x56, 0x78], 0x180)]);
    let ctx = JudgeContext {
        truncated: true,
        ..Default::default()
    };
    let report = judge_with(&hit, &trace, &ctx);
    assert!(report.verdict.is_inconclusive());
    assert!(!quick_check_with(&hit, &trace, &ctx));
    assert!(matches!(
        build_poc(&report, &PocBuildOptions::default()),
        Err(OracleError::NotConfirmed { .. })
    ));
}

// =========================================================================
// 3. End-to-End Integration with Real `loom-fuzz-bridge` Fixtures + Poc/Report
// =========================================================================

fn fixture_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("fixtures")
        .join(rel)
}

#[test]
fn end_to_end_bridge_deputy_vault_hit_confirms_and_roundtrips_poc_and_report() {
    let bundle = AnalysisBundle::from_runtime_hex_file(&fixture_path(
        "simple/deputy-vault/DeputyVault.bin-runtime",
    ))
    .expect("load DeputyVault via loom-fuzz-bridge");

    let opts = DetectOptions {
        families: vec![VulnFamily::ArbitraryCall],
        ..DetectOptions::default()
    };
    let det = detect_bundle(&bundle, &opts).expect("detect DeputyVault");
    assert_eq!(det.hits.len(), 1, "DeputyVault should have 1 ArbitraryCall hit");
    let hit = &det.hits[0];
    let graph = bundle.contracts[0].program.graph();

    // Synthesize a concrete non-reverting trace hitting DeputyVault.claimTokens(token, from, to, amount)
    let sel = hit.selector.expect("claimTokens selector");
    let token_addr = ATTACKER_TARGET;
    let mut amount_word = [0u8; 32];
    amount_word[31] = 100;
    let cd = make_calldata(
        sel,
        &[
            addr_word(token_addr),
            addr_word([0x55; 20]),
            addr_word(CALLER),
            amount_word,
        ],
    );

    let mut transfer_from_input = vec![0x23, 0xb8, 0x72, 0xdd];
    transfer_from_input.extend_from_slice(&addr_word([0x55; 20]));
    transfer_from_input.extend_from_slice(&addr_word(CALLER));
    transfer_from_input.extend_from_slice(&amount_word);

    let mut step = base_step(cd, hit.target.pc);
    // Satisfy `msg.sender == operator` (slot 0 == CALLER) so dominating guards verify cleanly!
    step.storage_before
        .insert((CONTRACT, [0u8; 32]), addr_word(CALLER));
    step.calls.push(call_event(
        CallKind::Call,
        hit.target.pc,
        token_addr,
        transfer_from_input,
    ));

    let mut trace = base_trace(vec![step]);
    trace.prestate.insert([0u8; 32], addr_word(CALLER));

    let ctx = JudgeContext {
        graph: Some(graph),
        ..Default::default()
    };
    let report = judge_with(hit, &trace, &ctx);
    assert!(
        report.verdict.is_confirmed(),
        "real DeputyVault hit should confirm: {:?}",
        report.verdict
    );

    // Build & JSON-roundtrip Poc.
    let poc = build_poc(
        &report,
        &PocBuildOptions {
            seed: 42,
            max_runs: 1000,
            time_budget_secs: 60,
            fork: Some(PocFork {
                rpc_url: "http://127.0.0.1:8545".into(),
                block_number: 18_000_000,
                timestamp: 1_700_000_000,
            }),
            deployments: vec![PocDeployment {
                address: "0x000000000000000000000000000000000000c0de".into(),
                runtime_hex: "0x3360005260206000f3".into(),
            }],
            entry: Some(CONTRACT),
            poc_filename: "poc-deputy.json".into(),
            ..PocBuildOptions::default()
        },
    )
    .expect("build_poc");
    assert_eq!(poc.format, POC_FORMAT);
    let json = serde_json::to_string_pretty(&poc).expect("serialize poc");
    let decoded: Poc = serde_json::from_str(&json).expect("deserialize poc");
    assert_eq!(decoded, poc);
    assert_eq!(decoded.decode_steps().unwrap().len(), 1);
    assert_eq!(decoded.decode_contract_addr().unwrap(), CONTRACT);
    assert_eq!(decoded.decode_prestate().unwrap().len(), 1);

    // Build & verify FuzzReport.
    let cov = compute_coverage([&report], 100);
    assert_eq!(cov.visited_pcs, 3);
    let entry = HitEntry::from_report(&report, 7, Some("poc-deputy.json".into()));
    let fuzz_report = build_report(
        42,
        Budgets {
            max_runs: 1000,
            time_budget_secs: 60,
            gas_per_tx: 1_000_000,
            max_steps: 4,
            jobs: 8,
        },
        vec![entry],
        cov,
        ThroughputStats {
            total_runs: 1000,
            elapsed_ms: 50,
            execs_per_sec: 0.0,
            corpus_size: 12,
            static_pruned_hits: 0,
        },
    );
    assert_eq!(fuzz_report.format, REPORT_FORMAT);
    assert_eq!(fuzz_report.counts.confirmed, 1);
    assert!((fuzz_report.throughput.execs_per_sec - 20_000.0).abs() < 1e-6);
    assert!(serde_json::to_string(&fuzz_report).is_ok());
}

#[test]
fn end_to_end_bridge_trv_like_unchecked_call_and_multistep_lock_expiry() {
    // Real TrvLikeRouter via loom-fuzz-bridge (`loom-evm v0.21.0`) -> bare-calldata forwarding hit on forwardRequest(0x90ce82d4).
    const TRV_BARE_FORWARD_LQ: &str = r#"
    .include "../generic/auth.lq"
    .decl vuln_arbitrary_call_target(c:contract, f:func, i:node, t:expr).
    vuln_arbitrary_call_target(c, f, i, t) :-
        public_entry(f, c),
        state_changing_call(f, i),
        effect_arg(f, i, "target", t),
        effect_arg(f, i, "input", data),
        subterm(f, data, cd), source(f, cd, "calldata"),
        not bytes_at(f, data, 0, 4, _),
        not caller_checked(f, i).
    .query vuln_arbitrary_call_target.
    "#;
    let bundle = AnalysisBundle::from_runtime_hex_file(&fixture_path(
        "trv-like/TrvLikeRouter.bin-runtime",
    ))
    .expect("load TrvLikeRouter");
    let det = detect_bundle(
        &bundle,
        &DetectOptions {
            families: Vec::new(),
            custom_pack_sources: vec![("trv_bare_forward.lq".into(), TRV_BARE_FORWARD_LQ.into())],
            ..DetectOptions::default()
        },
    )
    .expect("detect TrvLikeRouter");
    assert_eq!(det.hits.len(), 1);
    let hit = &det.hits[0];
    let graph = bundle.contracts[0].program.graph();

    let sel = hit.selector.expect("forwardRequest selector");
    let mut ptr = [0u8; 32];
    ptr[31] = 0x40;
    let mut len_w = [0u8; 32];
    len_w[31] = 4;
    let mut payload_w = [0u8; 32];
    payload_w[..4].copy_from_slice(b"loom");
    let cd = make_calldata(sel, &[addr_word(ATTACKER_TARGET), ptr, len_w, payload_w]);

    let mut step = base_step(cd, hit.target.pc);
    step.calls.push(call_event(
        CallKind::Call,
        hit.target.pc,
        ATTACKER_TARGET,
        b"loom".to_vec(),
    ));
    let mut trace = base_trace(vec![step]);
    let ctx = JudgeContext {
        graph: Some(graph),
        ..Default::default()
    };
    // Without serviceRegistry[ATTACKER_TARGET] == true in storage, the keccak mapping guard fails!
    let without_reg = judge_with(hit, &trace, &ctx);
    assert!(
        without_reg.verdict.is_unreachable(),
        "missing keccak mapping slot should fail guard check"
    );

    // Populate keccak256(abi.encode(ATTACKER_TARGET, 0)) -> 1 (true) in prestate.
    let mut slot_preimage = [0u8; 64];
    slot_preimage[12..32].copy_from_slice(&ATTACKER_TARGET);
    let mut hasher = tiny_keccak::Keccak::v256();
    tiny_keccak::Hasher::update(&mut hasher, &slot_preimage);
    let mut reg_slot = [0u8; 32];
    tiny_keccak::Hasher::finalize(hasher, &mut reg_slot);
    let mut one = [0u8; 32];
    one[31] = 1;
    trace.prestate.insert(reg_slot, one);

    let report = judge_with(hit, &trace, &ctx);
    assert!(
        report.verdict.is_confirmed(),
        "trv-like forwardRequest UncheckedCall should confirm with serviceRegistry slot set: {:?}",
        report.verdict
    );

    // Multi-step LockExpiry: step 0 setup (different PC), step 1 triggers lock expiry at 0x500.
    let lock_hit = make_hit(VulnFamily::LockExpiry, "vuln_stale_lock_expiry", 0x500);
    let setup_step = StepTrace {
        step: TxStep {
            target: CONTRACT,
            caller: CALLER,
            value: [0u8; 32],
            calldata: vec![0xaa, 0xaa, 0xaa, 0xaa],
            timestamp_delta: 0,
            block_delta: 0,
        },
        success: true,
        reverted: false,
        gas_used: 30_000,
        return_data: Vec::new(),
        target_frame_hit: false,
        hit_pcs_in_target_frame: vec![],
        calls: Vec::new(),
        storage_writes: Vec::new(),
        logs: Vec::new(),
        storage_before: BTreeMap::new(),
        storage_after: BTreeMap::new(),
    };
    let mut trigger_step = base_step(vec![0x3c, 0x5d, 0x9c, 0xb5], 0x500);
    trigger_step.storage_writes.push(StorageWrite {
        step_idx: 1,
        contract: CONTRACT,
        slot: [0x03; 32],
        old_value: [0x01; 32],
        new_value: [0x00; 32],
        pc: 0x500,
    });
    let multi_trace = base_trace(vec![setup_step, trigger_step]);
    let lock_report = judge(&lock_hit, &multi_trace);
    assert!(lock_report.verdict.is_confirmed());
    assert_eq!(lock_report.verdict.evidence().unwrap().trigger_step, 1);
}

#[test]
fn bug1_unknown_reads_missing_skips_unpopulated_fork_guards_and_verifies_populated_codes() {
    use loom_fuzz_bridge::loom_evm::term::model::StorageChain;

    // Simulates vvisr-rewards / anyswap-fork dominating guard:
    //   nonzero(code_size(storage(0, 0x2)))
    let mut hit = make_hit(VulnFamily::ArbitraryCall, "vuln_arbitrary_call_target", 0x5c9);
    hit.target
        .effect_args
        .insert("target".into(), Term::CalldataWord { offset: 4 });
    let slot2 = Word::from_u64(2);
    hit.dominating_guards.push(GuardConstraint {
        guard_id: 1,
        pc: 0x5a0,
        cond: Term::CodeSize {
            version: Box::new(StorageChain::Zero),
            address: Box::new(Term::Storage {
                version: 0,
                slot: Box::new(Term::Const { value: slot2 }),
            }),
        },
        polarity: true,
        rendered: "nonzero(code_size(storage(0, 0x2)))".into(),
    });

    let cd = make_calldata([0x12, 0x34, 0x56, 0x78], &[addr_word(ATTACKER_TARGET)]);
    let mut step = base_step(cd, 0x5c9);
    step.calls.push(call_event(
        CallKind::Call,
        0x5c9,
        ATTACKER_TARGET,
        vec![0xaa, 0xbb, 0xcc, 0xdd],
    ));
    let mut trace = base_trace(vec![step]);

    // 1. Default strict synthetic mode (unknown_reads_missing=false): missing slot2 -> 0 -> code_size(0)=0 -> false -> Unreachable.
    let strict_rep = judge(&hit, &trace);
    assert!(
        strict_rep.verdict.is_unreachable(),
        "strict synthetic mode should reject missing guard state: {:?}",
        strict_rep.verdict
    );

    // 2. Fork/revm mode (unknown_reads_missing=true): unpopulated slot2/codes yields MissingValue -> guard skipped -> Confirmed!
    let fork_ctx = JudgeContext {
        unknown_reads_missing: true,
        ..Default::default()
    };
    let fork_rep = judge_with(&hit, &trace, &fork_ctx);
    assert!(
        fork_rep.verdict.is_confirmed(),
        "unknown_reads_missing=true must not falsely reject non-reverting revm witness: {:?}",
        fork_rep.verdict
    );
    assert_eq!(fork_rep.verdict.evidence().unwrap().guards_skipped, 1);

    // 3. When both slot2 AND target code ARE populated in trace, guard is concretely verified!
    let token_addr = [0x42u8; 20];
    trace.steps[0]
        .storage_before
        .insert((CONTRACT, slot2.0), addr_word(token_addr));
    trace.codes.insert(token_addr, vec![0x60, 0x00, 0x60, 0x00, 0xf3]);
    let verified_rep = judge_with(&hit, &trace, &fork_ctx);
    assert!(verified_rep.verdict.is_confirmed());
    assert_eq!(verified_rep.verdict.evidence().unwrap().guards_verified, 1);
    assert_eq!(verified_rep.verdict.evidence().unwrap().guards_skipped, 0);
}

#[test]
fn econ_oracle_verifies_liquidated_profit_and_rejects_fake_tokens_or_reverts() {
    let token = [0x61u8; 20];
    let pool = [0x71u8; 20];

    let mut step = base_step(vec![0xde, 0xad, 0xbe, 0xef], 0x40);
    step.step = step.step.with_env_deltas(3600, 12);
    let trace = base_trace(vec![step]);

    // 1. Valid economic profit: initial 1 ETH, terminal 0.8 ETH, liquidated 0.5 ETH, gas 0.01 ETH => net = 0.29 ETH > 0.01 ETH.
    let val = EconValuation {
        coalition: vec![CALLER],
        initial_eth_wei: "1000000000000000000".into(),
        terminal_eth_wei: "800000000000000000".into(),
        token_liquidations: vec![TokenLiquidation {
            token,
            amount: "500000000000000000000".into(),
            eth_out_wei: "500000000000000000".into(),
            pool,
        }],
        gas_cost_wei: "10000000000000000".into(),
        net_delta_wei: "290000000000000000".into(),
        min_profit_wei: "10000000000000000".into(),
    };
    let verdict = judge_econ(&val, &trace);
    assert!(
        verdict.is_confirmed(),
        "valid liquidated profit must confirm: {verdict:?}"
    );

    // 2. Build loom-fuzz-poc@3 directly for econ goal, verify warp/roll & JSON roundtrip.
    let poc = build_econ_poc(
        &val,
        &trace,
        &PocBuildOptions {
            skeleton_lambda_evm: Some("warp(3600); roll(12); call(c0, 0xdeadbeef, [], value=0)".into()),
            deployments: vec![PocDeployment {
                address: "0x000000000000000000000000000000000000c0de".into(),
                runtime_hex: "0x604260005260206000f3".into(),
            }],
            ..PocBuildOptions::default()
        },
    )
    .expect("build_econ_poc");
    assert_eq!(poc.format, POC_FORMAT);
    assert_eq!(poc.format, "loom-fuzz-poc@3");
    assert_eq!(poc.goal_kind, GOAL_KIND_ECON);
    assert_eq!(poc.econ_delta_wei.as_deref(), Some("290000000000000000"));
    assert_eq!(poc.steps[0].timestamp_delta, 3600);
    assert_eq!(poc.steps[0].block_delta, 12);

    let json = serde_json::to_string(&poc).unwrap();
    let mut roundtrip: Poc = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, poc);
    let decoded_steps = roundtrip.decode_steps().unwrap();
    assert_eq!(decoded_steps[0].timestamp_delta, 3600);
    assert_eq!(decoded_steps[0].block_delta, 12);

    // 3. Strictly reject legacy loom-fuzz-poc@2 format (zero legacy compat shim!).
    roundtrip.format = "loom-fuzz-poc@2".into();
    assert!(matches!(
        roundtrip.decode_steps(),
        Err(OracleError::UnsupportedFormat { .. })
    ));

    // 4. Fail-closed: reverted step must be rejected.
    let mut rev_trace = trace.clone();
    rev_trace.steps[0].success = false;
    rev_trace.steps[0].reverted = true;
    assert!(judge_econ(&val, &rev_trace).is_unreachable());

    // 5. Fail-closed: unliquidated / zero-pool fake token must be rejected.
    let mut fake_pool = val.clone();
    fake_pool.token_liquidations[0].pool = [0u8; 20];
    assert!(judge_econ(&fake_pool, &trace).is_unreachable());

    // 6. Fail-closed: forged net_delta_wei mismatch must be rejected.
    let mut forged = val.clone();
    forged.net_delta_wei = "9999999999999999999".into();
    assert!(judge_econ(&forged, &trace).is_unreachable());

    // 7. Fail-closed: profit <= min_profit_wei must be rejected.
    let mut low = val.clone();
    low.min_profit_wei = "290000000000000000".into();
    assert!(judge_econ(&low, &trace).is_unreachable());
}

