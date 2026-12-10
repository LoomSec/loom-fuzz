use std::collections::BTreeMap;

use loom_fuzz_oracle::{
    addr_hex, build_econ_poc, judge_econ, witness_digest, CallEvent, CallKind, EconValuation,
    OracleError, Poc, PocBuildOptions, PocDeployment, PocFork, StepTrace, TokenLiquidation, TxStep,
    WitnessTrace, POC_FORMAT,
};

fn sample_trace(reverted: bool) -> WitnessTrace {
    let victim = [0x22u8; 20];
    let attacker = [0xaau8; 20];
    let mut step = StepTrace {
        step: TxStep {
            target: victim,
            caller: attacker,
            value: [0u8; 32],
            calldata: vec![0x3c, 0xcf, 0xd6, 0x0b],
            timestamp_delta: 0,
            block_delta: 0,
        },
        success: !reverted,
        reverted,
        gas_used: 45_000,
        return_data: Vec::new(),
        target_frame_hit: true,
        hit_pcs_in_target_frame: Vec::new(),
        calls: vec![CallEvent {
            step_idx: 0,
            depth: 1,
            from: attacker,
            to: victim,
            code_addr: victim,
            kind: CallKind::Call,
            pc: 0,
            selector: Some([0x3c, 0xcf, 0xd6, 0x0b]),
            value: [0u8; 32],
            input: vec![0x3c, 0xcf, 0xd6, 0x0b],
            output: Vec::new(),
            success: !reverted,
        }],
        storage_writes: Vec::new(),
        logs: Vec::new(),
        storage_before: BTreeMap::new(),
        storage_after: BTreeMap::new(),
    };
    step.step.timestamp_delta = 12;
    WitnessTrace {
        contract_addr: victim,
        victim_code_addr: victim,
        steps: vec![step],
        prestate: BTreeMap::new(),
        codes: BTreeMap::new(),
        balances: BTreeMap::new(),
        block_number: 18_000_000,
        timestamp: 1_700_000_000,
    }
}

fn sample_valuation(net_delta: &str, min_profit: &str) -> EconValuation {
    EconValuation {
        coalition: vec![[0xaau8; 20]],
        initial_eth_wei: "1000000000000000000".into(),
        terminal_eth_wei: "1500000000000000000".into(),
        token_liquidations: vec![TokenLiquidation {
            token: [0xc0u8; 20],
            amount: "1000000".into(),
            eth_out_wei: "200000000000000000".into(),
            pool: [0xd0u8; 20],
        }],
        gas_cost_wei: "1000000000000000".into(),
        net_delta_wei: net_delta.into(),
        min_profit_wei: min_profit.into(),
    }
}

#[test]
fn judge_econ_confirms_strict_conservation_violation_and_builds_poc_v4() {
    let trace = sample_trace(false);
    // (1.5e18 + 0.2e18) - (1.0e18 + 0.001e18) = 0.699e18
    let val = sample_valuation("699000000000000000", "10000000000000000");

    let verdict = judge_econ(&val, &trace);
    assert!(verdict.is_confirmed(), "expected confirmed: {verdict:?}");

    let poc = build_econ_poc(
        &val,
        &trace,
        &PocBuildOptions {
            seed: 42,
            fork: Some(PocFork {
                rpc_url: "offline".into(),
                block_number: 18_000_000,
                timestamp: 1_700_000_000,
            }),
            deployments: vec![PocDeployment {
                address: addr_hex([0xcbu8; 20]),
                runtime_hex: "0x00".into(),
            }],
            poc_filename: "poc.json".into(),
        },
    )
    .expect("build_econ_poc");

    assert_eq!(poc.format, POC_FORMAT);
    assert_eq!(poc.format, "loom-fuzz-poc@4");
    assert_eq!(poc.digest, witness_digest(&trace));
    assert_eq!(poc.econ_delta_wei, "699000000000000000");
    assert_eq!(poc.steps.len(), 1);
    assert_eq!(poc.steps[0].timestamp_delta, 12);

    let json = serde_json::to_string_pretty(&poc).expect("serialize poc");
    let decoded: Poc = serde_json::from_str(&json).expect("deserialize poc");
    assert_eq!(decoded, poc);
    let steps = decoded.decode_steps().expect("decode_steps");
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].target, [0x22u8; 20]);
}

#[test]
fn judge_econ_rejects_reverted_fake_token_mismatch_and_non_positive() {
    // 1. Reverted step -> Unreachable
    let rev_trace = sample_trace(true);
    let val = sample_valuation("699000000000000000", "0");
    assert!(judge_econ(&val, &rev_trace).is_unreachable());

    // 2. Claimed net_delta mismatch -> Unreachable
    let ok_trace = sample_trace(false);
    let bad_delta = sample_valuation("999999999999999999", "0");
    assert!(judge_econ(&bad_delta, &ok_trace).is_unreachable());

    // 3. Degenerate pool (fake unliquidated token) -> Unreachable
    let mut fake_tok = val.clone();
    fake_tok.token_liquidations[0].pool = [0u8; 20];
    assert!(judge_econ(&fake_tok, &ok_trace).is_unreachable());

    // 4. Non-positive net_delta -> Unreachable
    let mut zero_profit = EconValuation {
        coalition: vec![[0xaau8; 20]],
        initial_eth_wei: "1000".into(),
        terminal_eth_wei: "1000".into(),
        token_liquidations: vec![],
        gas_cost_wei: "100".into(),
        net_delta_wei: "-100".into(),
        min_profit_wei: "0".into(),
    };
    assert!(judge_econ(&zero_profit, &ok_trace).is_unreachable());
    zero_profit.gas_cost_wei = "0".into();
    zero_profit.net_delta_wei = "0".into();
    assert!(judge_econ(&zero_profit, &ok_trace).is_unreachable());

    // 5. Unsupported format error on decode_steps
    let mut poc = build_econ_poc(&val, &ok_trace, &PocBuildOptions::default()).unwrap();
    poc.format = "loom-fuzz-poc@3".into();
    assert!(matches!(
        poc.decode_steps(),
        Err(OracleError::UnsupportedFormat { .. })
    ));
}
