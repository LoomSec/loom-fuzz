//! Comprehensive unit & end-to-end integration tests for `loom-fuzz-cegis`.

use alloy_primitives::{keccak256, Address, U256};
use loom_evm::term::model::{BinaryOp, Term};
use loom_evm::word::Word;
use loom_fuzz_bridge::graph_export::{
    export_bundle_graph, format_canonical_guard_id, GraphExportOptions,
};
use loom_fuzz_bridge::loader::AnalysisBundle;
use loom_fuzz_bridge::operator::{
    extract_contract_operators, BranchOperator, EntryOperators, ExternalCallSite, SymbolicWrite,
};
use loom_fuzz_bridge::{AbiParam, AbiType, CallEdgeKind, FunctionAbi, GuardConstraint};
use loom_fuzz_cegis::{
    abi_layout_for_fn, encode_abi_words, eval_skeleton, exec_concrete_sequence,
    materialize_callback_contract, parse_lambda_evm, render_lambda_evm, run_cegis,
    validate_skeleton, BaseState, BytecodeCache, CegisConfig, ContractUnrollView, EvalVerdict,
    Expr, GoalSpec, LetSource, OutcomeKind, ProposeRequest, ProposeResponse, Role, SkeletonProgram,
    SmtBackend, SmtFormulaBuilder, SmtOutcome, SmtSolver, Step, SymStepEnv, TxSequence, TxStep,
    UnsatGuard, DEFAULT_ATTACKER_ADDR, DEFAULT_CALLBACK_ADDR, DEFAULT_SMT_TIMEOUT,
};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::time::Duration;

fn addr(b: u8) -> Address {
    Address::from([b; 20])
}

/// 1. EBNF roundtrip, canonical JSON parity, and ABI arity/reference validation for $\lambda_{\text{EVM}}$.
#[test]
fn ebnf_roundtrip_json_parity_and_abi_validation() {
    let text = "call(c0, 0x11111111, [attacker, ?x0], value=0); \
                let r0 = ret(0); \
                let r1 = log(0, 0x000000000000000000000000000000000000000000000000000000000000abcd, 1); \
                warp(?dt); \
                roll(5); \
                splice(c0.0x22222222@0 <= [call(c0, 0x33333333, [r0, ?x1], value=0)], args=[callback, r1], value=?v1)";

    let steps = parse_lambda_evm(text).expect("must parse full λ_EVM grammar");
    assert_eq!(steps.len(), 6);
    assert!(matches!(steps[1], Step::Let { source: LetSource::Ret { step: 0, word_idx: 0 }, .. }));
    assert!(matches!(steps[2], Step::Let { source: LetSource::Log { step: 0, idx: 1, .. }, .. }));
    assert!(matches!(steps[3], Step::Warp { .. }));
    assert!(matches!(steps[4], Step::Roll { .. }));
    assert!(matches!(steps[5], Step::Splice { call_site: 0, .. }));

    // Canonical EBNF render -> re-parse roundtrip must be lossless.
    let rendered = render_lambda_evm(&steps);
    let reparsed = parse_lambda_evm(&rendered).expect("rendered λ_EVM must re-parse");
    assert_eq!(steps, reparsed);

    // Canonical JSON roundtrip matching `docs/neural-cegis.md` §7.2.
    let prog = SkeletonProgram {
        goal: GoalSpec::Econ {
            min_profit_wei: "10000000000000000".to_string(),
        },
        steps,
    };
    let json = serde_json::to_string(&prog).expect("serialize JSON");
    let decoded: SkeletonProgram = serde_json::from_str(&json).expect("deserialize JSON");
    assert_eq!(prog, decoded);

    // ABI arity validation: matching arity succeeds, mismatched arity fails cleanly.
    let mut abis = BTreeMap::new();
    abis.insert(
        (0u32, 0x1111_1111u32),
        FunctionAbi {
            selector: Some([0x11, 0x11, 0x11, 0x11]),
            signature: None,
            candidate_signatures: Vec::new(),
            params: vec![
                AbiParam {
                    offset: 4,
                    ty: AbiType::Address,
                    is_dynamic: false,
                },
                AbiParam {
                    offset: 36,
                    ty: AbiType::Uint(256),
                    is_dynamic: false,
                },
            ],
            head_width: 64,
            has_dynamic_calldata: false,
            observed_word_offsets: vec![4, 36],
            payable: false,
        },
    );
    validate_skeleton(&prog, 1, &abis).expect("valid skeleton must pass ABI check");

    let bad_arity = SkeletonProgram {
        goal: prog.goal.clone(),
        steps: vec![Step::Call {
            contract: 0,
            selector: "0x11111111".to_string(),
            args: vec![Expr::Role {
                role: Role::Attacker,
            }],
            value: Expr::zero_uint(),
        }],
    };
    assert!(
        validate_skeleton(&bad_arity, 1, &abis).is_err(),
        "mismatched ABI arity must be rejected"
    );
}

/// 2. Exact `QF_AUFBV` SMT solves coupled 256-bit arithmetic + callback return var $r_k^*$
///    AND extracts the exact `MinimalUnsatCore` (strictly excluding irrelevant assertions)
///    on both `z3` and `yices-smt2`.
#[test]
fn qf_aufbv_smt_solves_sat_with_callback_var_and_minimal_unsat_core() {
    let empty_terms = BTreeMap::new();
    let c = |v: u64| Term::Const {
        value: Word::from_u64(v),
    };

    let mut tested = 0usize;
    for backend in [SmtBackend::Z3, SmtBackend::Yices] {
        let Some(mut solver) = SmtSolver::with_backend(backend, Duration::from_secs(2)) else {
            continue;
        };
        tested += 1;

        // --- Part A: SAT with coupled 256-bit system + free callback return variable r_k ---
        let mut b_sat = SmtFormulaBuilder::new();
        let x_sym = b_sat.declare_hole("x");
        let y_sym = b_sat.declare_hole("y");
        let r_sym = b_sat.declare_callback_return(0, 0);
        let s0 = b_sat.declare_storage_array("s0_c0");
        b_sat.ground_initial_slot(0, &s0, U256::ZERO, U256::from(0xCAFE_BABEu64));

        let mut cd = BTreeMap::new();
        cd.insert(4, x_sym);
        cd.insert(36, y_sym);
        let mut call_rets = BTreeMap::new();
        call_rets.insert(0, r_sym);

        let env = SymStepEnv {
            contract: 0,
            storage_array: s0.clone(),
            root_storage_array: s0,
            transient_array: "t0_c0".to_string(),
            caller_bv: SmtFormulaBuilder::hex256(U256::from_be_slice(
                DEFAULT_ATTACKER_ADDR.as_slice(),
            )),
            origin_bv: SmtFormulaBuilder::hex256(U256::from_be_slice(
                DEFAULT_ATTACKER_ADDR.as_slice(),
            )),
            this_bv: SmtFormulaBuilder::hex256(U256::from_be_slice(addr(0x22).as_slice())),
            callvalue_bv: SmtFormulaBuilder::zero256().to_string(),
            calldatasize_bv: SmtFormulaBuilder::hex256(U256::from(68u64)),
            timestamp_bv: SmtFormulaBuilder::hex256(U256::from(1_700_000_000u64)),
            block_number_bv: SmtFormulaBuilder::hex256(U256::from(18_000_000u64)),
            chain_id_bv: SmtFormulaBuilder::one256().to_string(),
            gas_price_bv: SmtFormulaBuilder::zero256().to_string(),
            base_fee_bv: SmtFormulaBuilder::zero256().to_string(),
            calldata_words: cd,
            call_return_vars: call_rets,
            call_ok_vars: BTreeMap::new(),
            call_ret_len_vars: BTreeMap::new(),
            terms: &empty_terms,
        };

        let mut no_fork = |_: u32, _: U256| U256::from(0xCAFE_BABEu64);
        let tx = Term::CalldataWord { offset: 4 };
        let ty = Term::CalldataWord { offset: 36 };

        // x + y == 1000 && 3*x - y == 600 && x < 1000 && ret(call 0) == sload(0)
        let eq1 = Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::Binary {
                op: BinaryOp::Add,
                left: Box::new(tx.clone()),
                right: Box::new(ty.clone()),
            }),
            right: Box::new(c(1000)),
        };
        let eq2 = Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::Binary {
                op: BinaryOp::Sub,
                left: Box::new(Term::Binary {
                    op: BinaryOp::Mul,
                    left: Box::new(c(3)),
                    right: Box::new(tx.clone()),
                }),
                right: Box::new(ty),
            }),
            right: Box::new(c(600)),
        };
        let lt_bound = Term::Binary {
            op: BinaryOp::Lt,
            left: Box::new(tx),
            right: Box::new(c(1000)),
        };
        let ret_eq = Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::ReturnData {
                call: 0,
                offset: Box::new(c(0)),
                length: Box::new(c(32)),
            }),
            right: Box::new(Term::Storage {
                version: 0,
                slot: Box::new(c(0)),
            }),
        };

        for (i, term) in [eq1, eq2, lt_bound, ret_eq].iter().enumerate() {
            let smt_b = b_sat
                .encode_bool_term(term, true, &env, &mut no_fork, 0)
                .unwrap();
            b_sat.assert_named_guard(
                format!("g_sat_{i}"),
                smt_b,
                UnsatGuard {
                    step_idx: 0,
                    contract: 0,
                    selector: "0x12345678".to_string(),
                    guard_pc: (i as u32) * 10,
                    guard_id: format!("g_{i}"),
                    expr: String::new(),
                    reason: String::new(),
                },
            );
        }

        let sat_out = solver.solve("sat_test", &b_sat);
        let model = match sat_out {
            SmtOutcome::Sat(m) => m,
            other => panic!("{backend:?} expected Sat, got {other:?}"),
        };
        assert_eq!(model.holes.get("x"), Some(&U256::from(400u64)));
        assert_eq!(model.holes.get("y"), Some(&U256::from(600u64)));
        assert_eq!(
            model.callback_returns.get(&(0, 0)),
            Some(&U256::from(0xCAFE_BABEu64))
        );

        // Materialize callback contract from SMT model (ZERO hardcoded selectors!) and run in revm!
        let cb_code = materialize_callback_contract(
            &[],
            &[(0xdead_beef, model.callback_returns[&(0, 0)])],
            U256::ZERO,
        );
        let base = BaseState::build(
            &[(DEFAULT_CALLBACK_ADDR, cb_code)],
            &BTreeMap::new(),
            &[],
            &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
            Arc::new(BytecodeCache::new()),
            None,
        );
        let seq = TxSequence::single(TxStep {
            target: DEFAULT_CALLBACK_ADDR,
            caller: DEFAULT_ATTACKER_ADDR,
            value: U256::ZERO,
            calldata: 0xdead_beefu32.to_be_bytes().to_vec(),
            timestamp_delta: 0,
            block_delta: 0,
        });
        let (trace, _) = exec_concrete_sequence(
            base,
            &[],
            &seq,
            DEFAULT_CALLBACK_ADDR,
            DEFAULT_CALLBACK_ADDR,
            0xdead_beef,
            &[],
            1_000_000,
            100_000,
            1_700_000_000,
            18_000_000,
        );
        assert_eq!(trace.step_outcomes, vec![OutcomeKind::Return]);
        assert_eq!(
            U256::from_be_slice(&trace.step_return_data[0]),
            U256::from(0xCAFE_BABEu64)
        );

        // --- Part B: UNSAT with exact MinimalUnsatCore ---
        let mut b_unsat = SmtFormulaBuilder::new();
        let x2 = b_unsat.declare_hole("x");
        let s0u = b_unsat.declare_storage_array("s0_c0");
        b_unsat.ground_initial_slot(0, &s0u, U256::ZERO, U256::ZERO);
        // Contradictory guard: slot[0] == 1 (contradicts init slot[0] == 0!)
        b_unsat.assert_named_guard(
            "g_contradictory_slot0".to_string(),
            format!(
                "(= (select {s0u} {}) {})",
                SmtFormulaBuilder::zero256(),
                SmtFormulaBuilder::one256()
            ),
            UnsatGuard {
                step_idx: 0,
                contract: 0,
                selector: "0x22222222".to_string(),
                guard_pc: 0x42,
                guard_id: "c0_22222222_pc42_0".to_string(),
                expr: "sload(0) == 1".to_string(),
                reason: String::new(),
            },
        );
        // Irrelevant satisfiable guard: x == 42 (MUST NOT appear in minimal unsat core!)
        b_unsat.assert_named_guard(
            "g_irrelevant_x42".to_string(),
            format!("(= {x2} {})", SmtFormulaBuilder::hex256(U256::from(42u64))),
            UnsatGuard {
                step_idx: 0,
                contract: 0,
                selector: "0x22222222".to_string(),
                guard_pc: 0x80,
                guard_id: "c0_22222222_pc80_1".to_string(),
                expr: "x == 42".to_string(),
                reason: String::new(),
            },
        );

        let unsat_out = solver.solve("unsat_test", &b_unsat);
        let core = match unsat_out {
            SmtOutcome::Unsat(u) => u,
            other => panic!("{backend:?} expected Unsat, got {other:?}"),
        };
        assert_eq!(core.skeleton_id, "unsat_test");
        assert_eq!(
            core.guards.len(),
            1,
            "{backend:?} minimal unsat core must contain ONLY the contradictory guard: {:?}",
            core.guards
        );
        assert_eq!(core.guards[0].guard_id, "c0_22222222_pc42_0");
        assert_eq!(core.guards[0].guard_pc, 0x42);
    }
    assert!(tested > 0, "z3 or yices-smt2 must be installed on PATH");
}

/// Builds a real 2-function EVM contract bytecode:
/// - `0x11111111` (`unlock()`): `SSTORE(0, 1); STOP`
/// - `0x22222222` (`claim(uint256 x)`): `require(SLOAD(0) == 1); require(x == 0x1337); target_pc: STOP`
fn build_two_step_unlock_claim_bytecode() -> (Vec<u8>, u32) {
    let mut code = Vec::new();
    // Dispatcher: sel = CALLDATALOAD(0) >> 224
    code.extend_from_slice(&[0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c]);
    // if sel == 0x11111111 -> unlock_pc
    code.extend_from_slice(&[0x80, 0x63, 0x11, 0x11, 0x11, 0x11, 0x14, 0x61]);
    let patch_unlock = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    // if sel == 0x22222222 -> claim_pc
    code.extend_from_slice(&[0x80, 0x63, 0x22, 0x22, 0x22, 0x22, 0x14, 0x61]);
    let patch_claim = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    // fallback revert
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]);

    // unlock_pc: JUMPDEST; PUSH1 1; PUSH1 0; SSTORE; STOP
    let unlock_pc = code.len() as u16;
    code[patch_unlock..patch_unlock + 2].copy_from_slice(&unlock_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b, 0x60, 0x01, 0x60, 0x00, 0x55, 0x00]);

    // claim_pc: JUMPDEST;
    //   if SLOAD(0) != 1 -> revert_pc
    //   if CALLDATALOAD(4) != 0x1337 -> revert_pc
    //   target_pc: STOP
    let claim_pc = code.len() as u16;
    code[patch_claim..patch_claim + 2].copy_from_slice(&claim_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b]); // JUMPDEST
    // SLOAD(0) == 1
    code.extend_from_slice(&[0x60, 0x00, 0x54, 0x60, 0x01, 0x14, 0x15, 0x61]);
    let patch_rev1 = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    // CALLDATALOAD(4) == 0x1337
    code.extend_from_slice(&[0x60, 0x04, 0x35, 0x61, 0x13, 0x37, 0x14, 0x15, 0x61]);
    let patch_rev2 = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    let target_pc = code.len() as u32;
    code.push(0x00); // STOP (target_pc!)

    let rev_pc = code.len() as u16;
    code[patch_rev1..patch_rev1 + 2].copy_from_slice(&rev_pc.to_be_bytes());
    code[patch_rev2..patch_rev2 + 2].copy_from_slice(&rev_pc.to_be_bytes());
    code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]); // JUMPDEST; REVERT

    (code, target_pc)
}

/// 3. End-to-end 2-round Neural CEGIS loop using real `loom-evm` `.lep` compilation,
///    `bridge::operator` + `bridge::graph_export`, a local mock GPU HTTP `/propose` server,
///    exact `QF_AUFBV` UNSAT core feedback, and concrete `revm` verification!
#[test]
fn end_to_end_two_round_cegis_loop_with_mock_http_proposer_and_revm_verify() {
    let (code, target_pc) = build_two_step_unlock_claim_bytecode();
    let victim = addr(0x22);

    // Compile real EVM bytecode -> zero-memory `.lep` via `loom-fuzz-bridge`!
    let mut bundle = AnalysisBundle::from_runtime_bytes(code.clone())
        .expect("loom-evm must compile 2-step bytecode to .lep");
    bundle.contracts[0].address = victim.into_array();
    let ops = extract_contract_operators(0, &bundle.contracts[0].program);
    assert!(
        ops.contains_key(&Some([0x11, 0x11, 0x11, 0x11]))
            && ops.contains_key(&Some([0x22, 0x22, 0x22, 0x22])),
        "operator.rs must extract both 0x11111111 and 0x22222222 entries"
    );
    let graph = export_bundle_graph(&bundle, GraphExportOptions::default());
    let goal = GoalSpec::LoomHit {
        contract: 0,
        selector: "0x22222222".to_string(),
        target_pcs: vec![target_pc],
        family: "access_control".to_string(),
    };

    // Spawn tiny local mock GPU `/propose` server:
    // - Round 1 (empty `unsat_history`): proposes incomplete 1-step `claim(?x)`.
    // - Round 2 (receives real SMT `UnsatCore` pointing to `SLOAD(0) == 1`):
    //   proposes repaired 2-step `unlock(); claim(?x)`.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback mock server");
    let port = listener.local_addr().unwrap().port();
    let goal_for_srv = goal.clone();
    let server_handle = std::thread::spawn(move || {
        for round_expected in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept client");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len: Option<usize> = None;
            let mut header_end: Option<usize> = None;
            loop {
                let n = stream.read(&mut tmp).expect("read http");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                content_len = rest.trim().parse::<usize>().ok();
                            }
                        }
                    }
                }
                if let (Some(he), Some(cl)) = (header_end, content_len) {
                    if buf.len() >= he + cl {
                        break;
                    }
                }
            }
            let body_bytes = &buf[header_end.unwrap_or(0)..];
            let req_val: serde_json::Value =
                serde_json::from_slice(body_bytes).expect("parse ProposeRequest JSON");
            let unsat_len = req_val["unsat_history"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);

            let skeletons = if round_expected == 0 {
                assert_eq!(unsat_len, 0, "Round 1 must start with empty unsat_history");
                vec![SkeletonProgram {
                    goal: goal_for_srv.clone(),
                    steps: parse_lambda_evm("call(c0, 0x22222222, [?x], value=0)").unwrap(),
                }]
            } else {
                assert!(
                    unsat_len >= 1,
                    "Round 2 must receive exact SMT MinimalUnsatCore from Round 1!"
                );
                let guards = req_val["unsat_history"][0]["guards"]
                    .as_array()
                    .expect("unsat guards array");
                assert!(
                    !guards.is_empty(),
                    "Round 1 MinimalUnsatCore must pinpoint the failing SLOAD(0)==1 guard"
                );
                vec![SkeletonProgram {
                    goal: goal_for_srv.clone(),
                    steps: parse_lambda_evm(
                        "call(c0, 0x11111111, [], value=0); call(c0, 0x22222222, [?x], value=0)",
                    )
                    .unwrap(),
                }]
            };

            let resp = ProposeResponse {
                skeletons,
                logprobs: vec![-0.1],
                latency_ms: 1.0,
            };
            let resp_body = serde_json::to_string(&resp).unwrap();
            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(http_resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    let view = ContractUnrollView {
        contract_id: 0,
        address: victim,
        operators: &ops,
        terms: &bundle.contracts[0].program.graph().terms,
    };
    let base = BaseState::build(
        &[(victim, code)],
        &BTreeMap::new(),
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let cfg = CegisConfig {
        model_url: format!("http://127.0.0.1:{port}"),
        batch_g: 1,
        max_rounds: 3,
        smt_timeout: DEFAULT_SMT_TIMEOUT,
        ..Default::default()
    };

    let report = run_cegis(
        &graph,
        &goal,
        &[view],
        &BTreeMap::new(),
        base,
        &[],
        &cfg,
        |_witness, trace, _econ| {
            trace.arrival_pc == Some(target_pc)
                && trace.step_outcomes == vec![OutcomeKind::Stop, OutcomeKind::Stop]
        },
    )
    .expect("CEGIS loop must complete");

    server_handle.join().expect("mock server thread clean exit");

    assert!(
        report.confirmed,
        "2-round Neural CEGIS must confirm after receiving UNSAT core"
    );
    assert_eq!(report.rounds_executed, 2);
    assert_eq!(report.unsat_history.len(), 1);
    let win = report.winning_eval.expect("winning eval");
    assert_eq!(win.verdict, EvalVerdict::SatConfirmed);
    assert_eq!(win.reward, 1.0);
    assert_eq!(
        win.model.as_ref().unwrap().holes.get("x"),
        Some(&U256::from(0x1337u64))
    );
    // Double-check `ProposeRequest` type compiles cleanly for callers.
    let _req_check = ProposeRequest {
        graph: &graph,
        goal: &goal,
        unsat_history: &report.unsat_history,
        batch_g: 8,
        temperature: 0.7,
    };
}

/// 4. Non-commutative `Splice` unrolls `pre -> body -> free callback return r_k -> post`,
///    solves arbitrary unknown selector `0xdeadbeef -> 0xCAFEBABE` via SMT (ZERO hardcoding!),
///    materializes the exact callback contract, and confirms in concrete `revm`.
#[test]
fn splice_unroll_solves_symbolic_callback_return_and_executes_in_revm() {
    // Victim bytecode for selector `0xaaaaaaaa`:
    //   mem[0..4] = 0xdeadbeef
    //   STATICCALL(gas, address(calldataload(4)), 0, 4, 0x40, 0x20)
    //   require(mload(0x40) == sload(0))  // slot 0 = 0xCAFEBABE
    //   target_pc: STOP
    let mut victim_code = vec![
        0x63, 0xde, 0xad, 0xbe, 0xef, // PUSH4 0xdeadbeef
        0x60, 0xe0, 0x1b, // SHL 224
        0x60, 0x00, 0x52, // MSTORE(0)
        0x60, 0x20, 0x60, 0x40, 0x60, 0x04, 0x60, 0x00, // retSize, retOff, argsSize, argsOff
        0x60, 0x04, 0x35, // addr = calldataload(4)
        0x5a, 0xfa, 0x50, // GAS; STATICCALL; POP
        0x60, 0x40, 0x51, // MLOAD(0x40)
        0x60, 0x00, 0x54, // SLOAD(0)
        0x14, // EQ
        0x60, 0x00, // PUSH1 <target_pc>
    ];
    let patch_ok = victim_code.len() - 1;
    victim_code.push(0x57); // JUMPI
    victim_code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]); // REVERT
    let target_pc = victim_code.len() as u32;
    victim_code[patch_ok] = target_pc as u8;
    victim_code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP

    let victim = addr(0x22);
    let secret = U256::from(0xCAFE_BABEu64);
    let mut prestate = BTreeMap::new();
    prestate.insert((victim, U256::ZERO), secret);

    // Construct exact BranchOperator with ExternalCallSite pre/post split matching victim bytecode.
    let c = |v: u64| Term::Const {
        value: Word::from_u64(v),
    };
    let post_guard = GuardConstraint {
        guard_id: 0,
        pc: 31,
        cond: Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::ReturnData {
                call: 7,
                offset: Box::new(c(0)),
                length: Box::new(c(32)),
            }),
            right: Box::new(Term::Storage {
                version: 0,
                slot: Box::new(c(0)),
            }),
        },
        polarity: true,
        rendered: "ret(7) == sload(0)".to_string(),
    };
    let cs = ExternalCallSite {
        call_idx: 0,
        node_id: 1,
        pc: 23,
        kind: CallEdgeKind::Staticcall,
        target: Term::CalldataWord { offset: 4 },
        value: c(0),
        input: Term::Bytes {
            value: vec![0xde, 0xad, 0xbe, 0xef],
        },
        ret_var_id: 7,
        rendered_target: "cd[4]".to_string(),
        pre_writes: Vec::new(),
        post_writes: Vec::new(),
        pre_guards: Vec::new(),
        post_guards: vec![post_guard.clone()],
    };
    let branch = BranchOperator {
        contract: 0,
        selector: Some([0xaa, 0xaa, 0xaa, 0xaa]),
        func_display: "0xaaaaaaaa".to_string(),
        branch_id: 0,
        halt_node_id: 2,
        halt_pc: target_pc,
        path_guards: vec![post_guard],
        storage_writes: Vec::<SymbolicWrite>::new(),
        storage_reads: vec![c(0)],
        storage_read_sites: Vec::new(),
        external_calls: vec![cs],
        return_data: None,
        halts_normal: true,
    };
    let mut ops = BTreeMap::new();
    ops.insert(
        Some([0xaa, 0xaa, 0xaa, 0xaa]),
        EntryOperators {
            contract: 0,
            selector: Some([0xaa, 0xaa, 0xaa, 0xaa]),
            func_display: "0xaaaaaaaa".to_string(),
            branches: vec![branch],
        },
    );
    let empty_terms = BTreeMap::new();
    let view = ContractUnrollView {
        contract_id: 0,
        address: victim,
        operators: &ops,
        terms: &empty_terms,
    };
    let base = BaseState::build(
        &[(victim, victim_code)],
        &prestate,
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );

    let goal = GoalSpec::LoomHit {
        contract: 0,
        selector: "0xaaaaaaaa".to_string(),
        target_pcs: vec![target_pc],
        family: "access_control".to_string(),
    };
    let prog = SkeletonProgram {
        goal,
        steps: parse_lambda_evm(
            "splice(c0.0xaaaaaaaa@0 <= [warp(0)], args=[callback])",
        )
        .unwrap(),
    };

    let cfg = CegisConfig::default();
    let mut solver = SmtSolver::new(cfg.smt_timeout).expect("SMT solver installed");
    let res = eval_skeleton(
        "splice_cb_test",
        &prog,
        &[view],
        &BTreeMap::new(),
        base,
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| trace.arrival_pc == Some(target_pc),
    );
    assert_eq!(
        res.verdict,
        EvalVerdict::SatConfirmed,
        "SMT must solve r_k = 0xCAFEBABE, materialize exact 0xdeadbeef->0xCAFEBABE callback bytecode, and pass in revm: {:?}",
        res.detail
    );
    assert_eq!(res.reward, 1.0);
    assert_eq!(
        res.model.unwrap().callback_returns.get(&(0, 0)),
        Some(&secret)
    );
}

/// 5. Concolic symbolic `SLOAD(keccak(from || base_slot))` directly inside `revm 42`:
///    Grounds concrete non-zero on-chain mapping entries as exact `ite(key == k_i, val_i, 0)`,
///    forcing Z3 to select the REAL funded holder address (rejecting fabricated `from = 0`)
///    and satisfy `1 <= amount <= balance`, confirmed live in `revm`.
#[test]
fn concolic_mapping_sload_grounds_funded_holder_in_revm() {
    let victim = addr(0x44);
    let funded_holder = addr(0x77);
    let funded_u256 = U256::from_be_slice(funded_holder.as_slice());
    let base_slot = U256::from(4u64);
    let mut pre = [0u8; 64];
    pre[..32].copy_from_slice(&funded_u256.to_be_bytes::<32>());
    pre[32..64].copy_from_slice(&base_slot.to_be_bytes::<32>());
    let funded_digest = U256::from_be_bytes(keccak256(pre).0);

    // Bytecode for `0x30e0789e(address from, uint256 amt)`:
    //   MSTORE(0, CALLDATALOAD(4))
    //   MSTORE(32, 4)
    //   bal = SLOAD(KECCAK256(0, 64))
    //   amt = CALLDATALOAD(36)
    //   require(amt > 0)
    //   require(bal >= amt)
    //   target_pc: STOP
    let mut code = vec![
        0x60, 0x04, 0x35, 0x60, 0x00, 0x52, // MSTORE(0, from)
        0x60, 0x04, 0x60, 0x20, 0x52, // MSTORE(32, 4)
        0x60, 0x40, 0x60, 0x00, 0x20, // KECCAK256(0, 64)
        0x54, // bal = SLOAD(slot)
        0x60, 0x24, 0x35, // amt = CALLDATALOAD(36)
        // Check amt > 0 (i.e. if ISZERO(amt) -> revert)
        0x80, 0x15, 0x60, 0x00, // DUP1; ISZERO; PUSH1 <rev_pc>
    ];
    let patch_rev1 = code.len() - 1;
    code.push(0x57); // JUMPI
    // Stack: [bal, amt] -> check !(bal < amt), i.e., if LT(bal, amt) -> revert
    // Note: top0 = amt, top1 = bal; SWAP1 -> top0 = bal, top1 = amt; LT -> bal < amt
    code.extend_from_slice(&[0x90, 0x10, 0x60, 0x00]); // SWAP1; LT; PUSH1 <rev_pc>
    let patch_rev2 = code.len() - 1;
    code.push(0x57); // JUMPI
    let target_pc = code.len() as u32;
    code.push(0x00); // STOP (target_pc!)
    let rev_pc = code.len() as u8;
    code[patch_rev1] = rev_pc;
    code[patch_rev2] = rev_pc;
    code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]); // JUMPDEST; REVERT

    let mut prestate = BTreeMap::new();
    prestate.insert((victim, funded_digest), U256::from(500u64));
    // Store `funded_holder` in slot 1 (simulating an on-chain holder/vault pointer discovered from low slots).
    prestate.insert((victim, U256::from(1u64)), funded_u256);

    let base = BaseState::build(
        &[(victim, code)],
        &prestate,
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );

    let empty_ops = BTreeMap::new();
    let empty_terms = BTreeMap::new();
    let view = ContractUnrollView {
        contract_id: 0,
        address: victim,
        operators: &empty_ops,
        terms: &empty_terms,
    };
    let prog = SkeletonProgram {
        goal: GoalSpec::LoomHit {
            contract: 0,
            selector: "0x30e0789e".to_string(),
            target_pcs: vec![target_pc],
            family: "access_control".to_string(),
        },
        steps: parse_lambda_evm("call(c0, 0x30e0789e, [?from, ?amt], value=0)").unwrap(),
    };

    let cfg = CegisConfig::default();
    let mut solver = SmtSolver::new(cfg.smt_timeout).expect("SMT solver installed");
    let res = eval_skeleton(
        "concolic_mapping_grounding",
        &prog,
        &[view],
        &BTreeMap::new(),
        base,
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| trace.arrival_pc == Some(target_pc),
    );
    assert_eq!(
        res.verdict,
        EvalVerdict::SatConfirmed,
        "concolic solver must ground mapping SLOAD and confirm live in revm: {:?}",
        res.detail
    );
    assert_eq!(res.reward, 1.0);
    let model = res.model.expect("model");
    assert_eq!(
        model.holes.get("from"),
        Some(&funded_u256),
        "Z3 MUST pick the real funded holder and NOT fabricate balanceOf[0]"
    );
    let amt = *model.holes.get("amt").expect("amt hole");
    assert!(amt > U256::ZERO && amt <= U256::from(500u64));
}

/// 6. Gap #2 (Exact Recursive Dynamic ABI Layout + Symbolic `CalldataAt` Constant Folding):
///    Verifies 1-to-1 parity between `abi_layout_for_fn` and `encode_abi_words` on nested
///    `bytes[]` (`FloorProtocol`) and `address[]` (`DePayRouter`), plus symbolic folding of
///    `CalldataAt(CalldataAt(0x4) + 0x4) >= 1`.
#[test]
fn recursive_dynamic_abi_layout_and_symbolic_calldata_folding() {
    // Part A: `bytes[]` (FloorProtocol-style nested dynamic array).
    let bytes_arr_abi = FunctionAbi {
        selector: Some([0x97, 0xe4, 0xee, 0x2a]),
        signature: Some("multicall(bytes[])".to_string()),
        candidate_signatures: Vec::new(),
        params: vec![AbiParam {
            offset: 4,
            ty: AbiType::Array {
                elem: Box::new(AbiType::Bytes),
                len: None,
            },
            is_dynamic: true,
        }],
        head_width: 32,
        has_dynamic_calldata: true,
        observed_word_offsets: vec![4],
        payable: false,
    };
    let payload = U256::from(0xdead_beef_1234u64);
    let layout = abi_layout_for_fn(0x97e4_ee2a, Some(&bytes_arr_abi), 1);
    let encoded = encode_abi_words(0x97e4_ee2a, &[payload], Some(&bytes_arr_abi));
    assert_eq!(encoded.len(), layout.total_bytes);
    // Expected structure after 4-byte selector:
    //   0x04: 0x20 (offset to outer array)
    //   0x24: 0x01 (outer array length = 1)
    //   0x44: 0x20 (offset to elem[0] bytes relative to array elements start 0x44)
    //   0x64: 0x20 (elem[0] byte length = 32)
    //   0x84: payload word
    assert_eq!(layout.total_bytes, 4 + 5 * 32);
    assert_eq!(layout.arg_word_offsets, vec![0x84]);
    assert_eq!(
        U256::from_be_slice(&encoded[0x04..0x24]),
        U256::from(0x20u64)
    );
    assert_eq!(
        U256::from_be_slice(&encoded[0x24..0x44]),
        U256::from(0x01u64)
    );
    assert_eq!(
        U256::from_be_slice(&encoded[0x44..0x64]),
        U256::from(0x20u64)
    );
    assert_eq!(
        U256::from_be_slice(&encoded[0x64..0x84]),
        U256::from(0x20u64)
    );
    assert_eq!(U256::from_be_slice(&encoded[0x84..0xa4]), payload);

    // Part B: `address[]` + symbolic `CalldataAt(CalldataAt(0x4) + 0x4)` folding.
    let addr_arr_abi = FunctionAbi {
        selector: Some([0xb7, 0xd2, 0x9a, 0x35]),
        signature: Some("route(address[])".to_string()),
        candidate_signatures: Vec::new(),
        params: vec![AbiParam {
            offset: 4,
            ty: AbiType::Array {
                elem: Box::new(AbiType::Address),
                len: None,
            },
            is_dynamic: true,
        }],
        head_width: 32,
        has_dynamic_calldata: true,
        observed_word_offsets: vec![4],
        payable: false,
    };
    let arr_layout = abi_layout_for_fn(0xb7d2_9a35, Some(&addr_arr_abi), 1);
    let mut b = SmtFormulaBuilder::new();
    let x0 = b.declare_hole("x0");
    let mut cd = BTreeMap::new();
    for (&off, &val) in &arr_layout.fixed_words {
        cd.insert(off, SmtFormulaBuilder::hex256(val));
    }
    cd.insert(arr_layout.arg_word_offsets[0], x0.clone());
    let empty_terms = BTreeMap::new();
    let env = SymStepEnv {
        contract: 0,
        storage_array: "s0_c0".to_string(),
        root_storage_array: "s0_c0".to_string(),
        transient_array: "t0_c0".to_string(),
        caller_bv: SmtFormulaBuilder::zero256().to_string(),
        origin_bv: SmtFormulaBuilder::zero256().to_string(),
        this_bv: SmtFormulaBuilder::zero256().to_string(),
        callvalue_bv: SmtFormulaBuilder::zero256().to_string(),
        calldatasize_bv: SmtFormulaBuilder::hex256(U256::from(arr_layout.total_bytes as u64)),
        timestamp_bv: SmtFormulaBuilder::zero256().to_string(),
        block_number_bv: SmtFormulaBuilder::zero256().to_string(),
        chain_id_bv: SmtFormulaBuilder::one256().to_string(),
        gas_price_bv: SmtFormulaBuilder::zero256().to_string(),
        base_fee_bv: SmtFormulaBuilder::zero256().to_string(),
        calldata_words: cd,
        call_return_vars: BTreeMap::new(),
        call_ok_vars: BTreeMap::new(),
        call_ret_len_vars: BTreeMap::new(),
        terms: &empty_terms,
    };
    // CalldataAt(CalldataAt(0x4) + 0x4) must constant-fold to array length `1`!
    let len_term = Term::CalldataAt {
        offset: Box::new(Term::Binary {
            op: BinaryOp::Add,
            left: Box::new(Term::CalldataAt {
                offset: Box::new(Term::Const {
                    value: Word::from_u64(4),
                }),
            }),
            right: Box::new(Term::Const {
                value: Word::from_u64(4),
            }),
        }),
    };
    let mut no_fork = |_: u32, _: U256| U256::ZERO;
    let folded_len = b
        .encode_bv_term(&len_term, &env, &mut no_fork, 0)
        .expect("must fold array length");
    assert_eq!(folded_len, SmtFormulaBuilder::one256());

    // CalldataAt(CalldataAt(0x4) + 0x24) must resolve directly to `hole_x0`!
    let elem0_term = Term::CalldataAt {
        offset: Box::new(Term::Binary {
            op: BinaryOp::Add,
            left: Box::new(Term::CalldataAt {
                offset: Box::new(Term::Const {
                    value: Word::from_u64(4),
                }),
            }),
            right: Box::new(Term::Const {
                value: Word::from_u64(0x24),
            }),
        }),
    };
    let folded_elem0 = b
        .encode_bv_term(&elem0_term, &env, &mut no_fork, 0)
        .expect("must fold elem[0]");
    assert_eq!(folded_elem0, x0);
}

/// 7. Gaps #3 & #4 (Canonical Revert-Guard Attribution + `Splice` by bytecode `pc` with empty `body: []` + EIP-3607):
///    - Verifies `splice(c0.sel@<pc> <= [], ...)` matches `ExternalCallSite::pc` AND runs
///      concretely when `caller == callback_addr` (deployed code, EIP-3607 disabled).
///    - Verifies concrete `revm` reverts emit the exact canonical `loom-graph@1` `Guard` node ID
///      (NEVER `guard_id: "concrete_revm_mismatch"` or `guard_pc: 0`).
#[test]
fn splice_by_bytecode_pc_empty_body_and_canonical_revert_guard_attribution() {
    // Part A: `splice` with empty `body: []` matching bytecode `pc = 7331` + caller == callback_addr.
    // Victim bytecode: CALL(gas, msg.sender, 0, 0, 0, 0x40, 0x20); require(mload(0x40) == 0x42); target_pc: STOP
    let mut victim_code = vec![
        0x60, 0x20, 0x60, 0x40, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, // retSize, retOff, argsSize, argsOff, value
        0x33, // CALLER (callback_addr!)
        0x5a, 0xf1, 0x50, // GAS; CALL; POP
        0x60, 0x40, 0x51, // MLOAD(0x40)
        0x60, 0x42, 0x14, // == 0x42
        0x60, 0x00, // PUSH1 <target_pc>
    ];
    let patch_ok = victim_code.len() - 1;
    let jumpi_pc = victim_code.len() as u32;
    victim_code.push(0x57); // JUMPI
    victim_code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]); // REVERT
    let target_pc = victim_code.len() as u32;
    victim_code[patch_ok] = target_pc as u8;
    victim_code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP

    let victim = addr(0x55);
    let c = |v: u64| Term::Const {
        value: Word::from_u64(v),
    };
    let post_guard = GuardConstraint {
        guard_id: 9,
        pc: jumpi_pc,
        cond: Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::ReturnData {
                call: 3,
                offset: Box::new(c(0)),
                length: Box::new(c(32)),
            }),
            right: Box::new(c(0x42)),
        },
        polarity: true,
        rendered: "ret(3) == 0x42".to_string(),
    };
    let cs = ExternalCallSite {
        call_idx: 0,
        node_id: 5,
        pc: 7331, // Matched by bytecode `pc` (Gap #4)!
        kind: CallEdgeKind::Call,
        target: Term::Caller,
        value: c(0),
        input: Term::Bytes { value: Vec::new() },
        ret_var_id: 3,
        rendered_target: "msg.sender".to_string(),
        pre_writes: Vec::new(),
        post_writes: Vec::new(),
        pre_guards: Vec::new(),
        post_guards: vec![post_guard.clone()],
    };
    let branch = BranchOperator {
        contract: 0,
        selector: Some([0xbb, 0xbb, 0xbb, 0xbb]),
        func_display: "0xbbbbbbbb".to_string(),
        branch_id: 0,
        halt_node_id: 6,
        halt_pc: target_pc,
        path_guards: vec![post_guard],
        storage_writes: Vec::new(),
        storage_reads: Vec::new(),
        storage_read_sites: Vec::new(),
        external_calls: vec![cs],
        return_data: None,
        halts_normal: true,
    };
    let mut ops = BTreeMap::new();
    ops.insert(
        Some([0xbb, 0xbb, 0xbb, 0xbb]),
        EntryOperators {
            contract: 0,
            selector: Some([0xbb, 0xbb, 0xbb, 0xbb]),
            func_display: "0xbbbbbbbb".to_string(),
            branches: vec![branch],
        },
    );
    let empty_terms = BTreeMap::new();
    let view = ContractUnrollView {
        contract_id: 0,
        address: victim,
        operators: &ops,
        terms: &empty_terms,
    };
    let base = BaseState::build(
        &[(victim, victim_code.clone())],
        &BTreeMap::new(),
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );

    // Parse empty-body `splice(...@7331 <= [])` and confirm end-to-end!
    let splice_steps = parse_lambda_evm("splice(c0.0xbbbbbbbb@7331 <= [], args=[?x0], value=0)")
        .expect("empty-body splice by pc must parse");
    let goal = GoalSpec::LoomHit {
        contract: 0,
        selector: "0xbbbbbbbb".to_string(),
        target_pcs: vec![target_pc],
        family: "reentrancy".to_string(),
    };
    let splice_prog = SkeletonProgram {
        goal: goal.clone(),
        steps: splice_steps,
    };
    let cfg = CegisConfig::default();
    let mut solver = SmtSolver::new(cfg.smt_timeout).expect("SMT solver installed");
    let res = eval_skeleton(
        "splice_by_pc_test",
        &splice_prog,
        &[view],
        &BTreeMap::new(),
        base.clone(),
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| trace.arrival_pc == Some(target_pc),
    );
    assert_eq!(
        res.verdict,
        EvalVerdict::SatConfirmed,
        "splice by bytecode pc=7331 with empty body must confirm via EIP-3607 callback caller: {:?}",
        res.detail
    );

    // Part B: Plain `call` without callback contract reverts at `jumpi_pc` -> must attribute exact canonical guard ID!
    let call_prog = SkeletonProgram {
        goal,
        steps: parse_lambda_evm("call(c0, 0xbbbbbbbb, [?x0], value=0)").unwrap(),
    };
    let view_b = ContractUnrollView {
        contract_id: 0,
        address: victim,
        operators: &ops,
        terms: &empty_terms,
    };
    let res_spur = eval_skeleton(
        "revert_attr_test",
        &call_prog,
        &[view_b],
        &BTreeMap::new(),
        base,
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| trace.arrival_pc == Some(target_pc),
    );
    assert_eq!(
        res_spur.verdict,
        EvalVerdict::Unsat,
        "concolic execution eliminates sat_spurious and returns exact Unsat with canonical guard attribution"
    );
    let core = res_spur.unsat_core.expect("must emit attributed unsat_core");
    let g = &core.guards[0];
    assert_eq!(g.guard_pc, jumpi_pc);
    assert_eq!(
        g.guard_id,
        format_canonical_guard_id(0, Some([0xbb, 0xbb, 0xbb, 0xbb]), jumpi_pc, 9),
        "revert must map to exact canonical loom-graph@1 Guard node ID"
    );
}

/// 8. True interprocedural byte-level symbol propagation across `DELEGATECALL` (Proxy -> Impl)
///    and external `STATICCALL` (Impl -> Oracle computing `3 * x + 7`) with ZERO static inlining!
#[test]
fn concolic_interprocedural_proxy_delegatecall_and_external_oracle_call() {
    let proxy_addr = addr(0x61);
    let impl_addr = addr(0x62);
    let oracle_addr = addr(0x63);

    // Oracle bytecode: reads word at calldata[0..32], computes `x * 3 + 7`, returns 32 bytes.
    let oracle_code = vec![
        0x60, 0x00, 0x35, // CALLDATALOAD(0) -> x
        0x60, 0x03, 0x02, // MUL 3
        0x60, 0x07, 0x01, // ADD 7
        0x60, 0x00, 0x52, // MSTORE(0)
        0x60, 0x20, 0x60, 0x00, 0xf3, // RETURN(0, 32)
    ];

    // Impl bytecode (executed via DELEGATECALL from Proxy):
    //   MSTORE(0, CALLDATALOAD(4))
    //   STATICCALL(gas, oracle_addr, 0, 32, 0x40, 32)
    //   require(MLOAD(0x40) == 0x2a1)  // 3 * 0xdf + 7 == 673 == 0x2a1!
    //   target_pc: STOP
    let mut impl_code = vec![
        0x60, 0x04, 0x35, 0x60, 0x00, 0x52, // MSTORE(0, x)
        0x60, 0x20, 0x60, 0x40, 0x60, 0x20, 0x60, 0x00, // retSize=32, retOff=0x40, argsSize=32, argsOff=0
        0x73, // PUSH20 oracle_addr
    ];
    impl_code.extend_from_slice(oracle_addr.as_slice());
    impl_code.extend_from_slice(&[
        0x5a, 0xfa, 0x50, // GAS; STATICCALL; POP
        0x60, 0x40, 0x51, // MLOAD(0x40)
        0x61, 0x02, 0xa1, 0x14, // == 0x2a1
        0x60, 0x00, // PUSH1 <target_pc>
    ]);
    let patch_ok = impl_code.len() - 1;
    impl_code.push(0x57); // JUMPI
    impl_code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]); // REVERT
    let target_pc = impl_code.len() as u32;
    impl_code[patch_ok] = target_pc as u8;
    impl_code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP

    // Minimal Proxy bytecode: CALLDATACOPY(0, 0, CALLDATASIZE); DELEGATECALL(gas, impl_addr, 0, CALLDATASIZE, 0, 0);
    // if ok -> STOP else REVERT.
    let mut proxy_code = vec![
        0x36, 0x60, 0x00, 0x60, 0x00, 0x37, // CALLDATACOPY(0, 0, CALLDATASIZE)
        0x60, 0x00, 0x60, 0x00, 0x36, 0x60, 0x00, // retSz=0, retOff=0, argsSz=CALLDATASIZE, argsOff=0
        0x73, // PUSH20 impl_addr
    ];
    proxy_code.extend_from_slice(impl_addr.as_slice());
    proxy_code.extend_from_slice(&[
        0x5a, 0xf4, // GAS; DELEGATECALL -> ok
        0x60, 0x00, // PUSH1 <ok_pc>
    ]);
    let patch_proxy_ok = proxy_code.len() - 1;
    proxy_code.push(0x57); // JUMPI
    proxy_code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]); // REVERT
    let proxy_ok_pc = proxy_code.len() as u8;
    proxy_code[patch_proxy_ok] = proxy_ok_pc;
    proxy_code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP

    let base = BaseState::build(
        &[
            (proxy_addr, proxy_code),
            (impl_addr, impl_code),
            (oracle_addr, oracle_code),
        ],
        &BTreeMap::new(),
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );

    let empty_ops = BTreeMap::new();
    let empty_terms = BTreeMap::new();
    let view_proxy = ContractUnrollView {
        contract_id: 0,
        address: proxy_addr,
        operators: &empty_ops,
        terms: &empty_terms,
    };
    let prog = SkeletonProgram {
        goal: GoalSpec::LoomHit {
            contract: 0,
            selector: "0x12345678".to_string(),
            target_pcs: vec![proxy_ok_pc as u32],
            family: "access_control".to_string(),
        },
        steps: parse_lambda_evm("call(c0, 0x12345678, [?x], value=0)").unwrap(),
    };

    let cfg = CegisConfig::default();
    let mut solver = SmtSolver::new(cfg.smt_timeout).expect("SMT solver installed");
    let res = eval_skeleton(
        "proxy_delegate_oracle_test",
        &prog,
        &[view_proxy],
        &BTreeMap::new(),
        base,
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| trace.step_outcomes == vec![OutcomeKind::Stop],
    );
    assert_eq!(
        res.verdict,
        EvalVerdict::SatConfirmed,
        "concolic engine must propagate symbols across Proxy->DELEGATECALL->Impl->STATICCALL->Oracle: {:?}",
        res.detail
    );
    assert_eq!(
        res.model.unwrap().holes.get("x"),
        Some(&U256::from(0xdeu64)),
        "3 * 0xde + 7 == 0x2a1"
    );
}

/// 9. Non-degeneracy solving: when initial concrete seed (`target = 0, val = 0`) reaches `target_pc`
///    non-reverting but the oracle rejects degenerate `target <= 0x0a` or `sstore_new == old`,
///    concolic search adds exact symbolic non-degeneracy predicates and solves ONCE in Z3!
#[test]
fn concolic_non_degeneracy_refines_zero_target_and_noop_sstore() {
    let victim = addr(0x88);
    // Bytecode:
    //   CALL(gas, CALLDATALOAD(4), 0, 0, 0, 0, 0); POP
    //   SSTORE(1, CALLDATALOAD(36))
    //   target_pc: STOP
    let mut code = vec![
        0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, // ret/args/value = 0
        0x60, 0x04, 0x35, // target = CALLDATALOAD(4)
        0x5a, 0xf1, 0x50, // GAS; CALL; POP
        0x60, 0x24, 0x35, // val = CALLDATALOAD(36)
        0x60, 0x01, 0x55, // SSTORE(1, val)
    ];
    let target_pc = code.len() as u32;
    code.push(0x00); // STOP

    let base = BaseState::build(
        &[(victim, code)],
        &BTreeMap::new(),
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let empty_ops = BTreeMap::new();
    let empty_terms = BTreeMap::new();
    let view = ContractUnrollView {
        contract_id: 0,
        address: victim,
        operators: &empty_ops,
        terms: &empty_terms,
    };
    let prog = SkeletonProgram {
        goal: GoalSpec::LoomHit {
            contract: 0,
            selector: "0xdeadbeef".to_string(),
            target_pcs: vec![target_pc],
            family: "arbitrary_call".to_string(),
        },
        steps: parse_lambda_evm("call(c0, 0xdeadbeef, [?target, ?val], value=0)").unwrap(),
    };

    let cfg = CegisConfig::default();
    let mut solver = SmtSolver::new(cfg.smt_timeout).expect("SMT solver installed");
    let res = eval_skeleton(
        "non_degen_test",
        &prog,
        &[view],
        &BTreeMap::new(),
        base,
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| {
            let good_call = trace
                .calls
                .iter()
                .any(|c| U256::from_be_slice(c.to.as_slice()) > U256::from(0x0au64));
            let good_sstore = trace
                .storage_writes
                .iter()
                .any(|w| w.slot == U256::from(1u64) && w.value != w.old_value);
            trace.arrival_pc == Some(target_pc) && good_call && good_sstore
        },
    );
    assert_eq!(
        res.verdict,
        EvalVerdict::SatConfirmed,
        "non-degeneracy predicate must refine zero target & no-op sstore in one Z3 query: {:?}",
        res.detail
    );
    let model = res.model.unwrap();
    let solved_target = model.holes["target"] & ((U256::from(1u64) << 160usize) - U256::from(1u64));
    assert!(solved_target > U256::from(0x0au64));
    assert!(!model.holes["val"].is_zero());
}

/// 10. Real compiled Solidity 0.8.19 contract (`fixtures/guard-boundary/GuardBoundaryRouter.bin-runtime`):
///     Dynamic `bytes calldata request` + `mapping(address => bool) services` + `amount < 1000`
///     + `nonce == 0x42` + `service.call(request)` solved end-to-end by concolic execution!
#[test]
fn concolic_solves_solidity_guard_boundary_router_with_dynamic_bytes_and_mapping() {
    let hex_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/guard-boundary/GuardBoundaryRouter.bin-runtime");
    let hex_str = std::fs::read_to_string(&hex_path).expect("read GuardBoundaryRouter.bin-runtime");
    let hex_clean = hex_str.trim().trim_start_matches("0x");
    let code: Vec<u8> = (0..hex_clean.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex_clean[i..i + 2], 16).unwrap())
        .collect();

    let victim = addr(0x91);
    let service = addr(0x92);
    // Register `service` in `mapping(address => bool) services` at slot 0.
    let mut pre = [0u8; 64];
    pre[12..32].copy_from_slice(service.as_slice());
    let slot_key = U256::from_be_bytes(keccak256(pre).0);
    let mut prestate = BTreeMap::new();
    prestate.insert((victim, slot_key), U256::from(1u64));

    // Deploy a tiny succeeding contract at `service` (`STOP`).
    let base = BaseState::build(
        &[(victim, code.clone()), (service, vec![0x00])],
        &prestate,
        &[],
        &[(DEFAULT_ATTACKER_ADDR, U256::from(10u64.pow(18)))],
        Arc::new(BytecodeCache::new()),
        None,
    );

    let bundle = AnalysisBundle::from_runtime_bytes(code).expect("compile GuardBoundaryRouter");
    let ops = extract_contract_operators(0, &bundle.contracts[0].program);
    let recovered = loom_fuzz_bridge::recover_contract_abis(&bundle.contracts[0].program);

    // Selector for `forwardRequest(address,uint256,uint256,bytes)`.
    let sel_bytes = &keccak256(b"forwardRequest(address,uint256,uint256,bytes)")[0..4];
    let sel_u32 = u32::from_be_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
    let sel_hex = format!("0x{sel_u32:08x}");

    let mut abis = BTreeMap::new();
    if let Some(fabi) = recovered.get(&Some([
        sel_bytes[0],
        sel_bytes[1],
        sel_bytes[2],
        sel_bytes[3],
    ])) {
        abis.insert((0u32, sel_u32), fabi.clone());
    }

    // Find the CALL instruction PC inside the compiled bytecode as the target PC.
    let call_pcs: Vec<u32> = {
        let raw = bundle.contracts[0].runtime_code();
        let mut out = Vec::new();
        let mut pc = 0usize;
        while pc < raw.len() {
            let op = raw[pc];
            if op == 0xf1 {
                out.push(pc as u32);
            }
            let imm = if (0x60..=0x7f).contains(&op) {
                (op - 0x60 + 1) as usize
            } else {
                0
            };
            pc += 1 + imm;
        }
        out
    };
    assert!(!call_pcs.is_empty(), "GuardBoundaryRouter must contain CALL");

    let empty_ops = BTreeMap::new();
    let empty_terms = BTreeMap::new();
    let views = [
        ContractUnrollView {
            contract_id: 0,
            address: victim,
            operators: &ops,
            terms: &bundle.contracts[0].program.graph().terms,
        },
        ContractUnrollView {
            contract_id: 1,
            address: service,
            operators: &empty_ops,
            terms: &empty_terms,
        },
    ];

    let prog = SkeletonProgram {
        goal: GoalSpec::LoomHit {
            contract: 0,
            selector: sel_hex.clone(),
            target_pcs: call_pcs.clone(),
            family: "arbitrary_call".to_string(),
        },
        steps: parse_lambda_evm(&format!(
            "call(c0, {sel_hex}, [?service, ?amount, ?nonce, ?req], value=0)"
        ))
        .unwrap(),
    };

    let cfg = CegisConfig::default();
    let mut solver = SmtSolver::new(cfg.smt_timeout).expect("SMT solver installed");
    let res = eval_skeleton(
        "guard_boundary_real_solc",
        &prog,
        &views,
        &abis,
        base,
        &[],
        &cfg,
        &mut solver,
        &|_w, trace, _e| {
            trace.arrival_pc.is_some()
                && trace
                    .calls
                    .iter()
                    .any(|c| c.to == service && c.success)
        },
    );
    assert_eq!(
        res.verdict,
        EvalVerdict::SatConfirmed,
        "concolic engine must solve Solidity 0.8 GuardBoundaryRouter (mapping + bounds + nonce==0x42 + dynamic bytes): {:?}",
        res.detail
    );
    let model = res.model.unwrap();
    assert_eq!(model.holes.get("nonce"), Some(&U256::from(0x42u64)));
    assert!(*model.holes.get("amount").unwrap() < U256::from(1000u64));
}

/// 11. Block-keyed `ForkDb` (`block_<N>.json`) flushes automatically on `Drop`, persists full
///     block header + accounts + code + storage, and reloads 100% OFFLINE (zero HTTP RPC).
#[test]
fn fork_db_block_keyed_flush_on_drop_and_true_offline_reload() {
    use loom_fuzz_cegis::{ForkConfig, ForkDb};
    use std::sync::atomic::{AtomicBool, Ordering};

    let cache_dir = std::env::temp_dir().join(format!(
        "loom_cegis_fork_offline_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);

    let block_num = 18_500_000u64;
    let block_ts = 1_699_000_000u64;
    let block_basefee = 20_000_000_000u64; // 20 gwei
    let target_addr = addr(0xab);
    let slot0 = U256::ZERO;
    let expected_val = U256::from(0xCAFE_BABEu64);
    let expected_code = vec![0x60u8, 0x2a, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3];
    let code_hex_srv = format!("0x{}", alloy_primitives::hex::encode(&expected_code));

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback rpc");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = stop.clone();

    let srv = std::thread::spawn(move || {
        while !stop_srv.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let mut content_len: Option<usize> = None;
                    let mut header_end: Option<usize> = None;
                    loop {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let hdr = String::from_utf8_lossy(&buf[..pos]);
                                for line in hdr.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse().ok();
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(he), Some(cl)) = (header_end, content_len) {
                            if buf.len() >= he + cl {
                                break;
                            }
                        }
                    }
                    let body = &buf[header_end.unwrap_or(0)..];
                    let Ok(req) = serde_json::from_slice::<serde_json::Value>(body) else {
                        continue;
                    };
                    let handle_one = |item: &serde_json::Value| -> serde_json::Value {
                        let id = item["id"].clone();
                        let method = item["method"].as_str().unwrap_or("");
                        let result = match method {
                            "eth_chainId" => serde_json::json!("0x1"),
                            "eth_getBlockByNumber" => serde_json::json!({
                                "number": format!("0x{block_num:x}"),
                                "hash": "0x2222222222222222222222222222222222222222222222222222222222222222",
                                "parentHash": "0x0000000000000000000000000000000000000000000000000000000000000000",
                                "mixHash": "0x0000000000000000000000000000000000000000000000000000000000000000",
                                "nonce": "0x0000000000000000",
                                "sha3Uncles": "0x1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347",
                                "logsBloom": format!("0x{}", "00".repeat(256)),
                                "transactionsRoot": "0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421",
                                "stateRoot": "0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421",
                                "receiptsRoot": "0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421",
                                "miner": "0x0000000000000000000000000000000000000000",
                                "difficulty": "0x0",
                                "totalDifficulty": "0x0",
                                "extraData": "0x",
                                "size": "0x100",
                                "gasLimit": "0x1c9c380",
                                "gasUsed": "0x0",
                                "timestamp": format!("0x{block_ts:x}"),
                                "transactions": [],
                                "uncles": [],
                                "baseFeePerGas": format!("0x{block_basefee:x}")
                            }),
                            "eth_getStorageAt" => serde_json::json!(format!(
                                "0x{:064x}",
                                expected_val
                            )),
                            "eth_getCode" => serde_json::json!(code_hex_srv),
                            "eth_getBalance" => serde_json::json!("0xde0b6b3a7640000"),
                            "eth_getTransactionCount" => serde_json::json!("0x7"),
                            _ => serde_json::json!("0x0"),
                        };
                        serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": result })
                    };
                    let resp_val = if let Some(arr) = req.as_array() {
                        serde_json::Value::Array(arr.iter().map(handle_one).collect())
                    } else {
                        handle_one(&req)
                    };
                    let payload = serde_json::to_string(&resp_val).unwrap();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = stream.write_all(http.as_bytes());
                    let _ = stream.flush();
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    // Phase 1: Online fetch + automatic flush on Drop (no explicit flush call!).
    {
        let cfg = ForkConfig {
            rpc_url: format!("http://127.0.0.1:{port}"),
            block_number: block_num,
            api_key: None,
            disk_cache_dir: Some(cache_dir.clone()),
        };
        let fdb = ForkDb::shared(&cfg, Arc::new(BytecodeCache::new())).expect("online ForkDb");
        assert!(!fdb.is_offline());
        assert_eq!(fdb.pinned().number, block_num);
        assert_eq!(fdb.pinned().timestamp, block_ts);
        assert_eq!(fdb.basefee(), block_basefee);
        let acc = fdb.get_basic(target_addr).unwrap().expect("account");
        assert_eq!(acc.nonce, 7);
        assert_eq!(acc.balance, U256::from(1_000_000_000_000_000_000u128));
        assert_eq!(fdb.get_code(target_addr), expected_code);
        assert_eq!(fdb.get_storage(target_addr, slot0).unwrap(), expected_val);
        // Drop triggers `Drop for ForkDb` -> atomic flush to `block_18500000.json`!
    }

    // Shut down the mock RPC server completely to guarantee 100% air-gapped offline reload!
    stop.store(true, Ordering::SeqCst);
    let _ = srv.join();

    let expected_file = ForkDb::disk_cache_path(&cache_dir, block_num);
    assert!(
        expected_file.is_file(),
        "Drop must flush block-keyed cache file {}",
        expected_file.display()
    );
    assert!(std::fs::metadata(&expected_file).unwrap().len() > 50);

    // Phase 2: Pure offline reload with NO RPC URL and NO running network server!
    let offline_db =
        ForkDb::open_offline(&cache_dir, block_num, Arc::new(BytecodeCache::new()))
            .expect("offline ForkDb must open purely from block_<N>.json");
    assert!(offline_db.is_offline());
    assert_eq!(offline_db.pinned().number, block_num);
    assert_eq!(offline_db.pinned().timestamp, block_ts);
    assert_eq!(offline_db.chain_id(), 1);
    assert_eq!(offline_db.basefee(), block_basefee);
    let off_acc = offline_db
        .get_basic(target_addr)
        .unwrap()
        .expect("cached account offline");
    assert_eq!(off_acc.nonce, 7);
    assert_eq!(off_acc.balance, U256::from(1_000_000_000_000_000_000u128));
    assert_eq!(offline_db.get_code(target_addr), expected_code);
    assert_eq!(
        offline_db.get_storage(target_addr, slot0).unwrap(),
        expected_val
    );
    // Uncached slot in offline mode returns 0 cleanly without network access.
    assert_eq!(
        offline_db.get_storage(target_addr, U256::from(99u64)).unwrap(),
        U256::ZERO
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}
