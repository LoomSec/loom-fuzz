//! Comprehensive unit & integration tests for `loom-fuzz-engine`.

use alloy_primitives::{keccak256, Address, Bytes, U256};
use loom_evm::term::model::{BinaryOp, Term, UnaryOp};
use loom_evm::word::Word;
use loom_fuzz_engine::guide::{
    build_fast_guidance_from_bytecode, parse_keccak_slot_preimage, RawDepGraph,
};
use loom_fuzz_engine::inspect::{branch_distance, CmpOp, TaintInspector};
use loom_fuzz_engine::mutate::{encode_call, parse_signature, AbiValue, RingPool};
use loom_fuzz_engine::sched::runner::WorkerVm;
use loom_fuzz_engine::solve::{
    check_bounds_feasible, inv_mod_2_256, solve_gradient, solve_guard_term, solve_mul_mod_2_256,
    Assignment, BranchEval, ConcolicEnv,
};
use loom_fuzz_engine::{
    exec_diagnostic_sequence, from_bridge_hit, run_campaign, BaseState, BytecodeCache, EngineConfig,
    OracleDecision, SlotRoot, TargetSpec, TxSequence, TxStep, FALLBACK_SELECTOR,
};
use revm::context::{CfgEnv, Context, TxEnv};
use revm::primitives::hardfork::SpecId;
use revm::primitives::TxKind;
use revm::{InspectCommitEvm, MainBuilder, MainContext};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

fn addr(b: u8) -> Address {
    Address::from([b; 20])
}

/// 1. Continuous 256-bit `BranchDist` strict monotonicity across all EVM comparisons.
#[test]
fn branch_distance_is_strictly_monotonic_and_bounded() {
    // EQ(a, b) wanting true: closer values have strictly smaller distance.
    let target = U256::from(1_000_000u64);
    let d0 = branch_distance(CmpOp::Eq, target, target, true);
    let d1 = branch_distance(CmpOp::Eq, target + U256::from(1u64), target, true);
    let d2 = branch_distance(CmpOp::Eq, target + U256::from(100u64), target, true);
    let d3 = branch_distance(CmpOp::Eq, target + U256::from(1_000_000_000u64), target, true);
    let d4 = branch_distance(CmpOp::Eq, U256::MAX, target, true);
    assert_eq!(d0, 0.0);
    assert!(d0 < d1 && d1 < d2 && d2 < d3 && d3 < d4 && d4 < 1.0);

    // LT(a, b) wanting true (a < b): satisfied = 0, unsatisfied grows monotonically.
    let b = U256::from(1000u64);
    assert_eq!(branch_distance(CmpOp::Lt, U256::from(999u64), b, true), 0.0);
    let lt_eq = branch_distance(CmpOp::Lt, b, b, true);
    let lt_near = branch_distance(CmpOp::Lt, b + U256::from(5u64), b, true);
    let lt_far = branch_distance(CmpOp::Lt, b + U256::from(1_000_000u64), b, true);
    assert!(0.0 < lt_eq && lt_eq < lt_near && lt_near < lt_far && lt_far < 1.0);

    // SLT(a, b) with negative two's complement (-5 < 10 -> true; 10 < -5 -> false).
    let neg5 = U256::ZERO.wrapping_sub(U256::from(5u64));
    let pos10 = U256::from(10u64);
    assert_eq!(branch_distance(CmpOp::SLt, neg5, pos10, true), 0.0);
    assert!(branch_distance(CmpOp::SLt, pos10, neg5, true) > 0.0);
    assert_eq!(branch_distance(CmpOp::SGt, pos10, neg5, true), 0.0);
    assert!(branch_distance(CmpOp::SGt, neg5, pos10, true) > 0.0);

    // ISZERO(x).
    assert_eq!(branch_distance(CmpOp::IsZero, U256::ZERO, U256::ZERO, true), 0.0);
    assert!(branch_distance(CmpOp::IsZero, U256::from(1u64), U256::ZERO, true) > 0.0);
    assert_eq!(branch_distance(CmpOp::IsZero, U256::from(1u64), U256::ZERO, false), 0.0);
    assert!(branch_distance(CmpOp::IsZero, U256::ZERO, U256::ZERO, false) > 0.0);
}

/// Test 2: `FastInspector` frame & selector disambiguation.
///
/// Two functions share the exact same target PC (internal helper tail), simulating TeamFinance's
/// `lockToken` vs `migrate` PC 8143 cross-function collision. Calling the wrong selector MUST NOT
/// trigger `reached == true`!
#[test]
fn fast_inspector_eliminates_cross_function_pc_collisions() {
    // Bytecode: both selector 0x11111111 and 0x22222222 execute PC 0 (STOP at PC 0).
    // Even simpler: PC 0 = JUMPDEST, PC 1 = STOP. Target PC = 1, hit_selector = 0x22222222.
    let code = vec![0x5b, 0x00];
    let victim = addr(0x22);
    let guidance = Arc::new(build_fast_guidance_from_bytecode(
        &code,
        victim,
        victim,
        0x2222_2222,
        &[1],
    ));
    let base = BaseState::build(
        victim,
        victim,
        &code,
        &BTreeMap::new(),
        &[],
        &[addr(0x33)],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let mut vm = WorkerVm::new(base, guidance, 1_000_000, 100_000, 1_700_000_000, 18_000_000);

    // Wrong selector reaches PC 1, MUST NOT count as arrival!
    let wrong_step = TxStep {
        target: victim,
        caller: addr(0x33),
        value: U256::ZERO,
        calldata: 0x1111_1111u32.to_be_bytes().to_vec(),
    };
    let out_wrong = vm.exec_fast_step(None, &wrong_step);
    assert!(
        !out_wrong.reached,
        "wrong selector must not trigger cross-function false arrival"
    );

    // Correct selector reaches PC 1 -> MUST count as arrival!
    let right_step = TxStep {
        target: victim,
        caller: addr(0x33),
        value: U256::ZERO,
        calldata: 0x2222_2222u32.to_be_bytes().to_vec(),
    };
    let out_right = vm.exec_fast_step(None, &right_step);
    assert!(out_right.reached);
    assert_eq!(out_right.arrival_pc, Some(1));
}

/// 3. `KECCAK256` preimage recording & mapping-slot inversion.
#[test]
fn keccak256_preimage_and_mapping_slot_inversion() {
    // Bytecode: MSTORE(0, CALLDATALOAD(4)); MSTORE(32, 7); SHA3(0, 64); SLOAD; POP; STOP.
    let code = vec![
        0x60, 0x04, 0x35, // PUSH1 4; CALLDATALOAD
        0x60, 0x00, 0x52, // PUSH1 0; MSTORE
        0x60, 0x07, // PUSH1 7 (base slot)
        0x60, 0x20, 0x52, // PUSH1 32; MSTORE
        0x60, 0x40, 0x60, 0x00, 0x20, // PUSH1 64; PUSH1 0; KECCAK256
        0x54, 0x50, 0x00, // SLOAD; POP; STOP
    ];
    let victim = addr(0x22);
    let guidance = Arc::new(build_fast_guidance_from_bytecode(
        &code,
        victim,
        victim,
        FALLBACK_SELECTOR,
        &[17],
    ));
    let base = BaseState::build(
        victim,
        victim,
        &code,
        &BTreeMap::new(),
        &[],
        &[addr(0x33)],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let mut vm = WorkerVm::new(base, guidance, 1_000_000, 100_000, 1_700_000_000, 18_000_000);

    let mut step = TxStep {
        target: victim,
        caller: addr(0x33),
        value: U256::ZERO,
        calldata: vec![0xaa, 0xbb, 0xcc, 0xdd],
    };
    step.set_arg_word(0, U256::from(15328u64));
    let _ = vm.exec_fast_step(None, &step);

    assert_eq!(vm.inspector().keccak_preimages.len(), 1);
    let kp = &vm.inspector().keccak_preimages[0];
    let expected_digest = keccak256(&kp.preimage);
    assert_eq!(kp.digest, expected_digest);

    let (root, key) = parse_keccak_slot_preimage(&kp.preimage).expect("64B mapping preimage");
    assert_eq!(root, SlotRoot::Mapping(U256::from(7u64)));
    assert_eq!(key, Some(U256::from(15328u64)));
}

/// 4. `TaintInspector` tracks exact calldata word + `msg.value` flow into a frontier `JUMPI`.
#[test]
fn taint_inspector_identifies_exact_guard_input_words() {
    // Bytecode:
    //   0: PUSH1 36 (offset of arg word 1); CALLDATALOAD
    //   3: PUSH2 0x1337; EQ
    //   7: PUSH1 11; JUMPI
    //   9: PUSH1 0; PUSH1 0; REVERT
    //  14: JUMPDEST; STOP
    let code = vec![
        0x60, 0x24, 0x35, // 0..3: CALLDATALOAD(36) = arg word 1
        0x61, 0x13, 0x37, // 3..6: PUSH2 0x1337
        0x14, // 6: EQ
        0x60, 0x0e, // 7..9: PUSH1 14
        0x57, // 9: JUMPI
        0x60, 0x00, 0x60, 0x00, 0xfd, // 10..15: REVERT (wait: JUMPDEST is at 15!)
    ];
    let mut code = code;
    code[8] = 15; // JUMPDEST target PC = 15
    code.push(0x5b); // 15: JUMPDEST
    code.push(0x00); // 16: STOP

    let victim = addr(0x22);
    let guidance = Arc::new(build_fast_guidance_from_bytecode(
        &code,
        victim,
        victim,
        FALLBACK_SELECTOR,
        &[16],
    ));
    let base = BaseState::build(
        victim,
        victim,
        &code,
        &BTreeMap::new(),
        &[],
        &[addr(0x33)],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let mut db = loom_fuzz_engine::WorkerDb::new(base);
    db.ensure_caller_funded(addr(0x33));
    let ctx = Context::mainnet()
        .with_db(db)
        .modify_cfg_chained(|c: &mut CfgEnv| {
            c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
            c.disable_nonce_check = true;
            c.disable_balance_check = true;
        });
    let mut evm = ctx.build_mainnet_with_inspector(TaintInspector::new(guidance, 100_000));

    let mut step = TxStep {
        target: victim,
        caller: addr(0x33),
        value: U256::ZERO,
        calldata: vec![0xaa, 0xbb, 0xcc, 0xdd],
    };
    step.set_arg_word(0, U256::from(999u64));
    step.set_arg_word(1, U256::from(1u64)); // fails 0x1337 check

    let tx = TxEnv::builder()
        .caller(step.caller)
        .kind(TxKind::Call(step.target))
        .data(Bytes::copy_from_slice(&step.calldata))
        .gas_limit(1_000_000)
        .build()
        .unwrap();
    let _ = evm.inspect_tx_commit(tx);

    assert_eq!(evm.inspector.tainted_branches.len(), 1);
    let tb = &evm.inspector.tainted_branches[0];
    assert_eq!(tb.pc, 9);
    assert_eq!(tb.op, CmpOp::Eq);
    // Word 1 (and NOT word 0!) must be tainted!
    assert_eq!(tb.taint.tainted_arg_words().as_slice(), &[1]);
    assert!(!tb.taint.includes_msg_value());
}

/// 5. Stage A algebraic solver: Hensel mod-2^256 inverse, affine equation, bitmask, CalldataAt, ReducedProduct UNSAT.
#[test]
fn stage_a_algebraic_solver_and_hensel_inverse() {
    // Hensel inverse mod 2^256 for an arbitrary large odd multiplier.
    let a = U256::from(0xdead_beef_cafe_babfu64);
    let inv = inv_mod_2_256(a).expect("odd number is invertible mod 2^256");
    assert_eq!(a.wrapping_mul(inv), U256::from(1u64));

    // Affine: (7 * calldata_word(4) + 13) == 713  =>  x == 100.
    let x_term = Term::CalldataWord { offset: 4 };
    let mul = Term::Binary {
        op: BinaryOp::Mul,
        left: Box::new(x_term),
        right: Box::new(Term::Const {
            value: Word::from_u64(7),
        }),
    };
    let add = Term::Binary {
        op: BinaryOp::Add,
        left: Box::new(mul),
        right: Box::new(Term::Const {
            value: Word::from_u64(13),
        }),
    };
    let eq = Term::Binary {
        op: BinaryOp::Eq,
        left: Box::new(add),
        right: Box::new(Term::Const {
            value: Word::from_u64(713),
        }),
    };
    let env = ConcolicEnv {
        caller: addr(0x33),
        this_addr: addr(0x22),
        callvalue: U256::ZERO,
        calldata: vec![0; 68],
        timestamp: U256::from(1_700_000_000u64),
        block_number: U256::from(18_000_000u64),
        storage: Default::default(),
    };
    let solved = solve_guard_term(&eq, true, &BTreeMap::new(), &env);
    assert!(solved.contains(&Assignment::CalldataWord {
        offset: 4,
        value: U256::from(100u64),
    }));

    // Even multiplier 4 * x == 400 -> x = 100 (mod 2^254).
    let x_even = solve_mul_mod_2_256(U256::from(4u64), U256::from(400u64)).unwrap();
    assert_eq!(x_even.wrapping_mul(U256::from(4u64)), U256::from(400u64));

    // Bit-packed field with CalldataAt + IsZero inversion: !(((cd[36] >> 16) & 0xff) != 0xab).
    let shifted = Term::Binary {
        op: BinaryOp::Shr,
        left: Box::new(Term::CalldataAt {
            offset: Box::new(Term::Const {
                value: Word::from_u64(36),
            }),
        }),
        right: Box::new(Term::Const {
            value: Word::from_u64(16),
        }),
    };
    let masked = Term::Binary {
        op: BinaryOp::And,
        left: Box::new(shifted),
        right: Box::new(Term::Const {
            value: Word::from_u64(0xff),
        }),
    };
    let cond = Term::Unary {
        op: UnaryOp::IsZero,
        value: Box::new(Term::Binary {
            op: BinaryOp::Ne,
            left: Box::new(masked),
            right: Box::new(Term::Const {
                value: Word::from_u64(0xab),
            }),
        }),
    };
    let solved_mask = solve_guard_term(&cond, true, &BTreeMap::new(), &env);
    assert!(solved_mask.contains(&Assignment::CalldataWord {
        offset: 36,
        value: U256::from(0xab0000u64),
    }));

    // ReducedProduct UNSAT check: x in [10, 20] AND x in [30, 40] -> false!
    assert!(!check_bounds_feasible(&[
        (1, Some(U256::from(10u64)), Some(U256::from(20u64))),
        (1, Some(U256::from(30u64)), Some(U256::from(40u64))),
    ]));
    assert!(check_bounds_feasible(&[
        (1, Some(U256::from(10u64)), Some(U256::from(50u64))),
        (1, Some(U256::from(30u64)), Some(U256::from(40u64))),
    ]));
}

/// 6. Stage B Angora-style coordinate descent / discrete secant solves an affine predicate in <15 evals.
#[test]
fn stage_b_gradient_solves_affine_branch_in_few_evals() {
    // Hidden equation: 3 * arg0 + 50 == 12_345_677  =>  arg0 == 4_115_209 (exact integer root).
    let target_rhs = U256::from(12_345_677u64);
    let mut base_step = TxStep {
        target: addr(0x22),
        caller: addr(0x33),
        value: U256::ZERO,
        calldata: vec![0xde, 0xad, 0xbe, 0xef],
    };
    base_step.set_arg_word(0, U256::from(10u64));

    let eval_eq = |s: &TxStep| -> Option<BranchEval> {
        let lhs = s.arg_word(0).wrapping_mul(U256::from(3u64)).wrapping_add(U256::from(50u64));
        let dist = branch_distance(CmpOp::Eq, lhs, target_rhs, true);
        Some(BranchEval {
            flipped: lhs == target_rhs,
            dist,
            operands: Some((CmpOp::Eq, lhs, target_rhs, true)),
        })
    };

    let init_lhs = U256::from(80u64);
    let branch = loom_fuzz_engine::inspect::TaintedBranch {
        pc: 42,
        op: CmpOp::Eq,
        a: init_lhs,
        b: target_rhs,
        want_true: true,
        dist: branch_distance(CmpOp::Eq, init_lhs, target_rhs, true),
        taint: loom_fuzz_engine::inspect::TaintSet::from_calldata(4, 32),
    };

    let mut eval_count = 0usize;
    let res = solve_gradient(&base_step, &branch, &[], 24, |cand| {
        eval_count += 1;
        eval_eq(cand)
    });
    let (solved, flipped) = res.expect("gradient solver must find solution");
    assert!(flipped, "gradient solver must flip the branch");
    assert_eq!(solved.arg_word(0), U256::from(4_115_209u64));
    assert!(eval_count <= 20, "expected <= 20 evals, got {eval_count}");
}

/// 7. Exact Solidity ABI encoding for nested dynamic tuples & arrays (LiFi `SwapData[]` shape)
///    and non-freezing `RingPool`.
#[test]
fn abi_nested_tuple_encoding_and_ring_pool() {
    let sig = "swapViaBridge((address,uint256,bytes)[],address)";
    let schema = parse_signature(0x01c0_a31a, sig).expect("parse nested tuple sig");
    assert_eq!(schema.params.len(), 2);

    let swap_tuple = AbiValue::Tuple(vec![
        AbiValue::Address(addr(0xaa)),
        AbiValue::Uint(256, U256::from(500u64)),
        AbiValue::Bytes(vec![0x23, 0xb8, 0x72, 0xdd]),
    ]);
    let arr = AbiValue::Array(
        swap_tuple.abi_type(),
        vec![swap_tuple],
    );
    let encoded = encode_call(0x01c0_a31a, &[arr, AbiValue::Address(addr(0xbb))]);
    assert_eq!(&encoded[0..4], &0x01c0_a31au32.to_be_bytes());
    // Head has 2 words (offset=64, receiver=0xbb..bb).
    assert_eq!(U256::from_be_slice(&encoded[4..36]), U256::from(64u64));
    assert_eq!(&encoded[48..68], addr(0xbb).as_slice());
    // Array length == 1 at offset 64 (byte 68..100).
    assert_eq!(U256::from_be_slice(&encoded[68..100]), U256::from(1u64));

    // RingPool must NEVER freeze at capacity — fresh items evict oldest!
    let mut pool = RingPool::with_capacity(4);
    for i in 0..10u64 {
        pool.insert(i);
    }
    assert_eq!(pool.len(), 4);
    assert!(pool.as_slice().contains(&9));
    assert!(!pool.as_slice().contains(&0));
}

/// Test 8: End-to-end CoW `StateSnapshot` multi-tx stateful campaign + live oracle filtering +
/// single-core determinism + multi-core execution.
///
/// Builds a miniature 2-step contract:
/// - `0x11111111` (`setup`): requires `msg.value == 0.5 ETH`, writes `storage[0] = 0xCAFE`, returns `0xCAFE`.
/// - `0x22222222` (`trigger(uint256 key, address target)`): requires `storage[0] == 0xCAFE` AND `key == 0xCAFE`, then performs `CALL(target, ...)`.
///
/// Live oracle rejects degenerate `CALL(0x0)` (like LiFi!) and confirms ONLY `target != 0x0`!
#[test]
fn multi_step_cow_campaign_solves_stateful_2tx_with_live_oracle_and_determinism() {
    // Hand-assembled clean EVM bytecode:
    // Dispatcher:
    //   PUSH1 0; CALLDATALOAD; PUSH1 224; SHR; DUP1
    //   PUSH4 0x11111111; EQ; PUSH2 <setup_pc>; JUMPI
    //   PUSH4 0x22222222; EQ; PUSH2 <trig_pc>; JUMPI
    //   PUSH1 0; PUSH1 0; REVERT
    // setup_pc:
    //   JUMPDEST
    //   CALLVALUE; PUSH8 500_000_000_000_000_000; EQ; PUSH2 <setup_ok>; JUMPI
    //   PUSH1 0; PUSH1 0; REVERT
    // setup_ok:
    //   JUMPDEST; PUSH2 0xCAFE; PUSH1 0; SSTORE
    //   PUSH2 0xCAFE; PUSH1 0; MSTORE; PUSH1 32; PUSH1 0; RETURN
    // trig_pc:
    //   JUMPDEST
    //   PUSH1 0; SLOAD; PUSH2 0xCAFE; EQ; PUSH2 <trig_s1>; JUMPI
    //   PUSH1 0; PUSH1 0; REVERT
    // trig_s1:
    //   JUMPDEST
    //   PUSH1 4; CALLDATALOAD; PUSH2 0xCAFE; EQ; PUSH2 <trig_hit>; JUMPI
    //   PUSH1 0; PUSH1 0; REVERT
    // trig_hit:
    //   JUMPDEST
    //   PUSH1 0; PUSH1 0; PUSH1 0; PUSH1 0; PUSH1 0; PUSH1 36; CALLDATALOAD; GAS; CALL; POP; STOP
    let mut code = Vec::new();
    // Dispatcher:
    code.extend_from_slice(&[0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c, 0x80]);
    code.extend_from_slice(&[0x63, 0x11, 0x11, 0x11, 0x11, 0x14, 0x61]);
    let patch_setup = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    code.extend_from_slice(&[0x63, 0x22, 0x22, 0x22, 0x22, 0x14, 0x61]);
    let patch_trig = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]);

    let setup_pc = code.len() as u16;
    code.push(0x5b); // JUMPDEST
    // CALLVALUE == 0.5 ETH (0x06f05b59d3b20000)
    code.push(0x34); // CALLVALUE
    code.extend_from_slice(&[0x67, 0x06, 0xf0, 0x5b, 0x59, 0xd3, 0xb2, 0x00, 0x00]);
    code.extend_from_slice(&[0x14, 0x61]);
    let patch_setup_ok = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57]);
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]);

    let setup_ok_pc = code.len() as u16;
    code.extend_from_slice(&[
        0x5b, // JUMPDEST
        0x61, 0xca, 0xfe, 0x60, 0x00, 0x55, // SSTORE(0, 0xCAFE)
        0x61, 0xca, 0xfe, 0x60, 0x00, 0x52, // MSTORE(0, 0xCAFE)
        0x60, 0x20, 0x60, 0x00, 0xf3, // RETURN(0, 32)
    ]);

    let trig_pc = code.len() as u16;
    code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x54, 0x61, 0xca, 0xfe, 0x14, 0x61]);
    let patch_trig_s1 = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57, 0x60, 0x00, 0x60, 0x00, 0xfd]);

    let trig_s1_pc = code.len() as u16;
    code.extend_from_slice(&[0x5b, 0x60, 0x04, 0x35, 0x61, 0xca, 0xfe, 0x14, 0x61]);
    let patch_trig_hit = code.len();
    code.extend_from_slice(&[0x00, 0x00, 0x57, 0x60, 0x00, 0x60, 0x00, 0xfd]);

    let trig_hit_pc = code.len() as u16;
    code.push(0x5b); // JUMPDEST
    code.extend_from_slice(&[
        0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00,
        0x60, 0x24, 0x35, // CALLDATALOAD(36) = target
        0x5a, // GAS
    ]);
    let call_pc = code.len() as u32;
    code.extend_from_slice(&[0xf1, 0x50, 0x00]); // CALL; POP; STOP

    code[patch_setup..patch_setup + 2].copy_from_slice(&setup_pc.to_be_bytes());
    code[patch_trig..patch_trig + 2].copy_from_slice(&trig_pc.to_be_bytes());
    code[patch_setup_ok..patch_setup_ok + 2].copy_from_slice(&setup_ok_pc.to_be_bytes());
    code[patch_trig_s1..patch_trig_s1 + 2].copy_from_slice(&trig_s1_pc.to_be_bytes());
    code[patch_trig_hit..patch_trig_hit + 2].copy_from_slice(&trig_hit_pc.to_be_bytes());

    let victim = addr(0x22);
    let mut raw_graph = RawDepGraph::new();
    raw_graph.add_write(0x1111_1111, SlotRoot::Scalar(U256::ZERO));
    raw_graph.add_read(0x2222_2222, SlotRoot::Scalar(U256::ZERO));

    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::from(code),
        selector: 0x2222_2222,
        target_pcs: vec![call_pc],
        static_dict: Vec::new(),
        callers: vec![addr(0x33)],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };

    let cfg = EngineConfig {
        seed: 42,
        max_runs: 10_000,
        time_budget: Duration::from_secs(10),
        max_steps: 2,
        jobs: 1,
        epoch_size: 64,
        solver_stall_threshold: 16,
        ..Default::default()
    };

    let live_oracle = |_seq: &TxSequence, trace: &loom_fuzz_engine::DiagnosticTrace| {
        if trace.calls.iter().any(|c| c.to != Address::ZERO) {
            OracleDecision::Confirmed
        } else {
            OracleDecision::DegenerateArrival
        }
    };

    // Run 1 (deterministic single-core):
    let r1 = run_campaign(
        &cfg,
        &target,
        None,
        &raw_graph,
        &[SlotRoot::Scalar(U256::ZERO)],
        &[],
        live_oracle,
    );
    assert!(
        r1.confirmed,
        "2-step stateful CoW campaign must solve setup(0.5ETH)->trigger(0xCAFE, non-zero) autonomously! (runs={}, best_fit={}, snaps={})",
        r1.runs_completed,
        r1.best_fitness,
        r1.snapshots_created
    );
    let seq1 = r1.best_sequence.clone().unwrap();
    assert_eq!(seq1.steps.len(), 2, "must produce exact 2-step sequence");
    assert_eq!(seq1.steps[0].selector(), 0x1111_1111);
    assert_eq!(seq1.steps[1].selector(), 0x2222_2222);

    // Run 2 (same seed, jobs=1): MUST be bit-for-bit identical!
    let r2 = run_campaign(
        &cfg,
        &target,
        None,
        &raw_graph,
        &[SlotRoot::Scalar(U256::ZERO)],
        &[],
        live_oracle,
    );
    assert_eq!(r1.runs_to_confirm, r2.runs_to_confirm);
    assert_eq!(r1.best_sequence, r2.best_sequence);

    // Replay verification via `exec_diagnostic_sequence`:
    let base = BaseState::build(
        victim,
        victim,
        &target.victim_code,
        &BTreeMap::new(),
        &[],
        &[addr(0x33)],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let replay_trace = exec_diagnostic_sequence(base, &cfg, &target, &seq1);
    assert_eq!(replay_trace.arrival_step, Some(1));
    assert!(replay_trace.calls.iter().any(|c| c.to != Address::ZERO));

    // Multi-core run (`jobs = 4`): must also solve cleanly!
    let mut cfg_mc = cfg.clone();
    cfg_mc.jobs = 4;
    let r_mc = run_campaign(
        &cfg_mc,
        &target,
        None,
        &raw_graph,
        &[SlotRoot::Scalar(U256::ZERO)],
        &[],
        live_oracle,
    );
    assert!(r_mc.confirmed, "multi-core campaign must confirm cleanly");
}

/// 9. Bridge integration test: `loom-fuzz-bridge` -> `from_bridge_hit` -> `loom-fuzz-engine`
///    on real Solidity fixture `fixtures/guard-boundary`.
#[test]
fn bridge_to_engine_integration_on_guard_boundary() {
    let hex_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/guard-boundary/GuardBoundaryRouter.bin-runtime");
    let bundle = loom_fuzz_bridge::AnalysisBundle::from_runtime_hex_file(&hex_path)
        .expect("load guard-boundary bytecode");
    let opts = loom_fuzz_bridge::DetectOptions {
        families: vec![loom_fuzz_bridge::VulnFamily::UncheckedCall],
        ..Default::default()
    };
    let analysis =
        loom_fuzz_bridge::FuzzAnalysis::analyze(bundle, &opts).expect("analyze guard-boundary");
    assert!(
        !analysis.detection.hits.is_empty(),
        "guard-boundary should produce an UncheckedCall hit"
    );

    let input = from_bridge_hit(&analysis, 0, vec![addr(0x33)], None).expect("build engine input");
    assert!(input.feasible, "guard-boundary hit must be statically feasible");
    assert!(!input.initial_seeds.is_empty(), "ReducedProduct must emit deterministic initial seeds");

    // Prestate: set `serviceRegistry[0x11..11] = 1` (mapping slot 0) so the guard can be reached.
    let mut preimage = [0u8; 64];
    preimage[12..32].copy_from_slice(addr(0x11).as_slice());
    let reg_slot = U256::from_be_bytes(keccak256(preimage).0);
    let mut prestate = BTreeMap::new();
    prestate.insert(reg_slot, U256::from(1u64));

    let mut target = input.target;
    target.static_dict.push(U256::from_be_slice(addr(0x11).as_slice()));
    let hints_count = input
        .guidance
        .frontier_hints
        .iter()
        .filter(|&&h| h != 0)
        .count();
    let seed_lens: Vec<usize> = input
        .initial_seeds
        .iter()
        .map(|s| s.steps[0].calldata.len())
        .collect();
    let schemas_dbg = format!("{:?}", target.schemas);

    let cfg = EngineConfig {
        seed: 7,
        max_runs: 2_000,
        time_budget: Duration::from_secs(5),
        max_steps: 1,
        jobs: 1,
        prestate,
        ..Default::default()
    };

    let report = run_campaign(
        &cfg,
        &target,
        Some(input.guidance),
        &input.raw_graph,
        &input.guard_slots,
        &input.initial_seeds,
        |_seq, trace| {
            if trace.arrival_step.is_some() {
                OracleDecision::Confirmed
            } else {
                OracleDecision::DegenerateArrival
            }
        },
    );
    assert!(
        report.confirmed,
        "bridge+engine must confirm guard-boundary quickly (runs={}, best_fit={}, hints={}, seed_lens={:?}, target_pcs={:?}, sel=0x{:08x}, schemas={}, best_seq={:?})",
        report.runs_completed,
        report.best_fitness,
        hints_count,
        seed_lens,
        target.target_pcs,
        target.selector,
        schemas_dbg,
        report.best_sequence.as_ref().map(|s| alloy_primitives::hex::encode(&s.steps[0].calldata))
    );
}

/// 10. Throughput & scalability smoke test (1-core vs 4-core on `GuardBoundaryRouter` unreachable budget).
#[test]
fn throughput_smoke_single_and_multicore() {
    let hex_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/guard-boundary/GuardBoundaryRouter.bin-runtime");
    let raw_hex = std::fs::read_to_string(&hex_path).expect("read hex");
    let code = alloy_primitives::hex::decode(raw_hex.trim().trim_start_matches("0x"))
        .expect("decode hex");
    let victim = addr(0x22);
    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::from(code),
        selector: 0xb5d8_edc6,
        target_pcs: vec![394],
        static_dict: Vec::new(),
        callers: vec![addr(0x33)],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };
    let raw_graph = RawDepGraph::new();

    let cfg_1 = EngineConfig {
        seed: 99,
        max_runs: 4_000,
        time_budget: Duration::from_secs(10),
        max_steps: 1,
        jobs: 1,
        epoch_size: 256,
        solver_stall_threshold: 10_000, // pure fast-loop throughput measurement
        ..Default::default()
    };
    let r1 = run_campaign(&cfg_1, &target, None, &raw_graph, &[], &[], |_, _| {
        OracleDecision::DegenerateArrival
    });

    let mut cfg_4 = cfg_1.clone();
    cfg_4.jobs = 4;
    cfg_4.max_runs = 16_000;
    let r4 = run_campaign(&cfg_4, &target, None, &raw_graph, &[], &[], |_, _| {
        OracleDecision::DegenerateArrival
    });

    eprintln!(
        "[throughput] 1-core: {:.0} exec/s ({} runs in {:?}) | 4-core: {:.0} exec/s ({} runs in {:?})",
        r1.execs_per_sec, r1.runs_completed, r1.elapsed,
        r4.execs_per_sec, r4.runs_completed, r4.elapsed
    );
    assert_eq!(r1.runs_completed, 4_000);
    assert_eq!(r4.runs_completed, 16_000);
    assert!(r4.execs_per_sec > r1.execs_per_sec);
    assert!(!r1.visited_pcs.is_empty(), "campaign must report non-empty visited_pcs");
    assert!(r1.total_blocks > 0);
}

/// Test 11: `responder_runtime_sender` returns `tx.origin` (`ORIGIN`, `0x32`) through an
/// intermediary victim contract (fixing `vvisr-rewards` `IVisor(from).owner() == msg.sender`),
/// AND `DiagnosticInspector` captures real pre-`SSTORE` `old_value`, `storage_reads`,
/// `touched_codes`, and `visited_pcs`.
#[test]
fn responder_origin_and_diagnostic_old_value_reads_codes() {
    let victim = addr(0x22);
    let responder = addr(0x99);
    let attacker = addr(0x33);

    // Victim bytecode:
    //   1) STATICCALL(responder, 0, 0, 0, 0, 32) -> mem[0..32] = responder return (ORIGIN)
    //   2) MLOAD(0) == CALLER -> if equal, SLOAD(slot 5), SSTORE(slot 5, 0xBEEF), STOP else REVERT.
    let mut code = Vec::new();
    code.extend_from_slice(&[
        0x60, 0x20, // retSize = 32
        0x60, 0x00, // retOffset = 0
        0x60, 0x00, // argSize = 0
        0x60, 0x00, // argOffset = 0
        0x73, // PUSH20 responder
    ]);
    code.extend_from_slice(responder.as_slice());
    code.extend_from_slice(&[
        0x5a, // GAS
        0xfa, // STATICCALL
        0x50, // POP ok
        0x60, 0x00, 0x51, // MLOAD(0)
        0x33, // CALLER
        0x14, // EQ
        0x60, 0x00, // placeholder JUMPDEST
        0x57, // JUMPI
        0x60, 0x00, 0x60, 0x00, 0xfd, // REVERT
    ]);
    let patch_idx = code.len() - 7;
    let ok_pc = code.len() as u8;
    code[patch_idx] = ok_pc;
    code.extend_from_slice(&[
        0x5b, // JUMPDEST
        0x60, 0x05, 0x54, // SLOAD(5)
        0x50, // POP
        0x61, 0xbe, 0xef, 0x60, 0x05, 0x55, // SSTORE(5, 0xBEEF)
        0x00, // STOP
    ]);

    let resp_code = loom_fuzz_engine::responder_runtime_sender();
    assert_eq!(resp_code[0], 0x32, "responder_runtime_sender must use ORIGIN (0x32)");

    let mut prestate = BTreeMap::new();
    prestate.insert(U256::from(5u64), U256::from(0x1234u64));

    let deployments = vec![loom_fuzz_engine::Deployment {
        address: responder,
        runtime: Bytes::from(resp_code.clone()),
        balance: U256::ZERO,
    }];
    let base = BaseState::build(
        victim,
        victim,
        &code,
        &prestate,
        &deployments,
        &[attacker],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let cfg = EngineConfig {
        prestate,
        deployments,
        ..Default::default()
    };
    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::from(code),
        selector: FALLBACK_SELECTOR,
        target_pcs: vec![u32::from(ok_pc)],
        static_dict: Vec::new(),
        callers: vec![attacker],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };
    let seq = TxSequence::single(TxStep {
        target: victim,
        caller: attacker,
        value: U256::ZERO,
        calldata: vec![0xaa, 0xbb, 0xcc, 0xdd],
    });
    let trace = exec_diagnostic_sequence(base, &cfg, &target, &seq);

    assert_eq!(trace.step_outcomes, vec![loom_fuzz_engine::OutcomeKind::Stop]);
    assert_eq!(trace.arrival_step, Some(0));
    // Verify real pre-SSTORE old_value (0x1234 -> 0xBEEF)!
    assert_eq!(trace.storage_writes.len(), 1);
    assert_eq!(trace.storage_writes[0].slot, U256::from(5u64));
    assert_eq!(trace.storage_writes[0].old_value, U256::from(0x1234u64));
    assert_eq!(trace.storage_writes[0].value, U256::from(0xBEEFu64));
    // Verify SLOAD storage_reads captured!
    assert_eq!(trace.storage_reads.len(), 1);
    assert_eq!(trace.storage_reads[0].slot, U256::from(5u64));
    assert_eq!(trace.storage_reads[0].value, U256::from(0x1234u64));
    // Verify touched_codes captured both victim and responder!
    assert!(trace.touched_codes.contains_key(&victim));
    assert_eq!(trace.touched_codes.get(&responder), Some(&resp_code));
    assert!(!trace.visited_pcs.is_empty());
}

/// Test 12: Schema-aware address mutation in `fork_mode` never invents random 20-byte addresses.
#[test]
fn fork_mode_address_mutation_stays_in_known_pool() {
    let known = vec![addr(0x11), addr(0x22), addr(0x33)];
    let mut pools = loom_fuzz_engine::DynamicPools::new(
        vec![U256::from(42u64)],
        vec![U256::from(99u64)],
        known.clone(),
        vec![addr(0x33)],
        1_700_000_000,
    );
    pools.fork_mode = true;

    let mut schemas = BTreeMap::new();
    let schema = parse_signature(0xa905_9cbb, "transfer(address,uint256)").unwrap();
    schemas.insert(0xa905_9cbb, schema);

    let mut parent = TxStep {
        target: addr(0x22),
        caller: addr(0x33),
        value: U256::ZERO,
        calldata: 0xa905_9cbbu32.to_be_bytes().to_vec(),
    };
    parent.set_arg_word(0, U256::from_be_slice(addr(0x11).as_slice()));
    parent.set_arg_word(1, U256::from(100u64));

    let mut rng = loom_fuzz_engine::rng::Rng::new(123);
    for _ in 0..200 {
        let child = loom_fuzz_engine::mutate::mutate_step(
            &parent,
            &mut rng,
            &pools,
            &schemas,
            Some(1u64), // focus on word 0 (address)
            &[],
        );
        let w0 = child.arg_word(0);
        let b = w0.to_be_bytes::<32>();
        let a = Address::from_slice(&b[12..32]);
        assert!(
            known.contains(&a),
            "fork_mode address mutation produced unknown address {a:?}"
        );
    }
}

/// Test 13: Storage packed-address & `eth_getLogs` mining + exact mapping domain inversion.
#[test]
fn mining_and_exact_mapping_domain_inversion() {
    // 1. Standard right-aligned address AND packed `bool + address` (shifted left 1 byte).
    let real_addr = Address::from([
        0xde, 0xad, 0xbe, 0xef, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc,
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa,
    ]);
    let right_aligned = U256::from_be_slice(real_addr.as_slice());
    assert_eq!(
        loom_fuzz_engine::vm::extract_addresses_from_storage_word(right_aligned),
        vec![real_addr]
    );
    let mut packed_bytes = [0u8; 32];
    packed_bytes[11..31].copy_from_slice(real_addr.as_slice());
    packed_bytes[31] = 1; // bool initialized = true
    let packed_word = U256::from_be_bytes(packed_bytes);
    assert!(
        loom_fuzz_engine::vm::extract_addresses_from_storage_word(packed_word)
            .contains(&real_addr)
    );

    // 2. Parse `eth_getLogs` JSON (indexed Transfer address + data amount).
    let logs = serde_json::json!([
        {
            "topics": [
                "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef",
                format!("0x000000000000000000000000{}", alloy_primitives::hex::encode(real_addr.as_slice())),
            ],
            "data": "0x0000000000000000000000000000000000000000000000000000000000003be0"
        }
    ]);
    let mut mined_addrs = Vec::new();
    let mut mined_words = Vec::new();
    loom_fuzz_engine::vm::parse_eth_logs_json(&logs, &mut mined_addrs, &mut mined_words, 16);
    assert_eq!(mined_addrs, vec![real_addr]);
    assert_eq!(mined_words, vec![U256::from(0x3be0u64)]); // 15328

    // 3. Exact mapping domain inversion: only `real_addr` has non-zero balance at base slot 4.
    let base_slot = U256::from(4u64);
    let target_slot = loom_fuzz_engine::solve::solidity_mapping_slot(right_aligned, base_slot);
    let cands = vec![
        U256::from_be_slice(addr(0x11).as_slice()),
        right_aligned,
        U256::from_be_slice(addr(0x44).as_slice()),
    ];
    let verified = loom_fuzz_engine::solve::invert_mapping_domain(
        addr(0x22),
        base_slot,
        &cands,
        10,
        |_victim, slot| {
            if slot == target_slot {
                U256::from(1_000_000u64)
            } else {
                U256::ZERO
            }
        },
    );
    assert_eq!(verified, vec![(right_aligned, U256::from(1_000_000u64))]);
}

/// Test 14: Exact closed-form Uniswap V2 constant-product inverse + strict Solidity 0.8 ABI masking.
#[test]
fn closed_form_amm_inverse_and_solidity_abi_masking() {
    // Reserves: 100 ETH, 200,000 tokens; want 1,000 tokens out.
    let r_in = U256::from(100_000_000_000_000_000_000u128);
    let r_out = U256::from(200_000_000_000_000_000_000_000u128);
    let want_out = U256::from(1_000_000_000_000_000_000_000u128);
    let dx = loom_fuzz_engine::sched::univ2_amount_in_exact(r_in, r_out, want_out)
        .expect("closed-form inverse");
    // Verify forward Uniswap V2 output formula yields >= want_out!
    let dx_fee = dx * U256::from(997u64);
    let actual_out = (dx_fee * r_out) / (r_in * U256::from(1000u64) + dx_fee);
    assert!(actual_out >= want_out, "closed-form inverse must guarantee actual_out >= want_out");

    // Verify strict Solidity 0.8 ABI masking (`int24`, `uint64`, `bool`).
    let neg_one_24 = loom_fuzz_engine::mutate::abi::sign_extend_u256(U256::from(0xff_ffffu64), 24);
    assert_eq!(neg_one_24, U256::MAX); // -1 in 256-bit two's complement!
    let pos_24 = loom_fuzz_engine::mutate::abi::sign_extend_u256(U256::from(0x7f_ffffu64), 24);
    assert_eq!(pos_24, U256::from(0x7f_ffffu64));
    assert_eq!(
        loom_fuzz_engine::mutate::abi::mask_word_for_abi_type(
            U256::MAX,
            &loom_fuzz_engine::AbiType::Uint(64)
        ),
        U256::from(u64::MAX)
    );
    assert_eq!(
        loom_fuzz_engine::mutate::abi::mask_word_for_abi_type(
            U256::from(0xdeadbeefu64),
            &loom_fuzz_engine::AbiType::Bool
        ),
        U256::from(1u64)
    );
}

/// Test 15: Programmable `callback_driver_runtime` re-enters victim exactly once (depth guard)
/// and returns protocol magic words for `onERC721Received` and `onFlashLoan`.
#[test]
fn callback_driver_reenters_once_and_returns_magic() {
    let victim = addr(0x22);
    let driver = addr(0x77);
    let attacker = addr(0x33);

    // Victim bytecode:
    //   slot[0] = slot[0] + 1  (reentrancy counter!)
    //   CALL(gas, driver, 0, 0, 0, 0, 0)  (triggers callback back into victim!)
    //   STOP
    let mut victim_code = Vec::new();
    victim_code.extend_from_slice(&[
        0x60, 0x00, 0x54, // SLOAD(0)
        0x60, 0x01, 0x01, // ADD 1
        0x60, 0x00, 0x55, // SSTORE(0, count+1)
        0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, // ret/arg/value = 0
        0x73, // PUSH20 driver
    ]);
    victim_code.extend_from_slice(driver.as_slice());
    victim_code.extend_from_slice(&[0x5a, 0xf1, 0x50, 0x00]); // GAS; CALL; POP; STOP

    let driver_code = loom_fuzz_engine::callback_driver_runtime(victim, &[0xde, 0xad, 0xbe, 0xef]);
    let deployments = vec![loom_fuzz_engine::Deployment {
        address: driver,
        runtime: Bytes::from(driver_code),
        balance: U256::ZERO,
    }];
    let base = BaseState::build(
        victim,
        victim,
        &victim_code,
        &BTreeMap::new(),
        &deployments,
        &[attacker],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let cfg = EngineConfig {
        deployments,
        ..Default::default()
    };
    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::from(victim_code),
        selector: FALLBACK_SELECTOR,
        target_pcs: vec![0],
        static_dict: Vec::new(),
        callers: vec![attacker],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };

    // 1. Calling victim triggers driver -> re-enters victim -> hits depth guard -> stops cleanly at count == 2!
    let seq = TxSequence::single(TxStep {
        target: victim,
        caller: attacker,
        value: U256::ZERO,
        calldata: vec![0xaa, 0xbb, 0xcc, 0xdd],
    });
    let trace = exec_diagnostic_sequence(base.clone(), &cfg, &target, &seq);
    assert_eq!(trace.step_outcomes, vec![loom_fuzz_engine::OutcomeKind::Stop]);
    let victim_writes: Vec<U256> = trace
        .storage_writes
        .iter()
        .filter(|w| w.contract == victim && w.slot == U256::ZERO)
        .map(|w| w.value)
        .collect();
    assert_eq!(
        victim_writes,
        vec![U256::from(1u64), U256::from(2u64)],
        "callback driver must re-enter victim exactly once and halt recursion"
    );

    // 2. Direct call with `onERC721Received` selector (0x150b7a02) returns 0x150b7a02 << 224!
    let erc721_seq = TxSequence::single(TxStep {
        target: driver,
        caller: attacker,
        value: U256::ZERO,
        calldata: 0x150b_7a02u32.to_be_bytes().to_vec(),
    });
    let t_erc721 = exec_diagnostic_sequence(base.clone(), &cfg, &target, &erc721_seq);
    assert_eq!(&t_erc721.step_return_data[0][..4], &[0x15, 0x0b, 0x7a, 0x02]);

    // 3. Direct call with EIP-3156 `onFlashLoan` selector (0x23e30c8b) returns EIP-3156 magic!
    let fl_seq = TxSequence::single(TxStep {
        target: driver,
        caller: attacker,
        value: U256::ZERO,
        calldata: 0x23e3_0c8bu32.to_be_bytes().to_vec(),
    });
    let t_fl = exec_diagnostic_sequence(base, &cfg, &target, &fl_seq);
    assert_eq!(
        t_fl.step_return_data[0],
        keccak256(b"ERC3156FlashBorrower.onFlashLoan").as_slice()
    );
}

/// 16. Bidirectional ICFG potential guides a contract that reaches `target_pc` and then hits
///     a post-target `require(x + 1 == 0x1338)` (so `x == 0x1337`, absent from bytecode!) before `RETURN`.
#[test]
fn bidirectional_icfg_potential_solves_post_target_require() {
    let mut code = vec![
        0x5b, // 0: JUMPDEST (target_pc = 0)
        0x60, 0x04, 0x35, // CALLDATALOAD(4) = x
        0x60, 0x01, 0x01, // x + 1
        0x61, 0x13, 0x38, // PUSH2 0x1338
        0x14, // EQ
        0x60, 0x00, // PUSH1 <patch_ret_pc>
    ];
    let patch_ret = code.len() - 1;
    let jumpi_pc = code.len();
    code.push(0x57); // JUMPI
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]); // REVERT
    let ret_pc = code.len();
    code[patch_ret] = ret_pc as u8;
    code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xf3]); // JUMPDEST; RETURN(0,0)

    let victim = addr(0x22);
    let attacker = addr(0x33);
    let guidance = Arc::new(build_fast_guidance_from_bytecode(
        &code,
        victim,
        victim,
        FALLBACK_SELECTOR,
        &[0],
    ));

    // Verify bidirectional suffix distance & post-target branch hint!
    assert!(
        guidance.post_distance(0).is_finite(),
        "target PC must have finite suffix distance to RETURN"
    );
    assert_eq!(
        guidance.post_frontier_hints[jumpi_pc],
        loom_fuzz_engine::inspect::HINT_WANT_TAKEN
    );

    // Verify strict Lyapunov potential ordering:
    // non-reverting (x=0x1337) < reverted closer (x=0x1336) < reverted farther (x=0) < 1000.0
    let base = BaseState::build(
        victim,
        victim,
        &code,
        &BTreeMap::new(),
        &[],
        &[attacker],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let mut vm = WorkerVm::new(base, guidance.clone(), 1_000_000, 100_000, 1_700_000_000, 18_000_000);
    let mk = |v: u64| {
        let mut s = TxStep {
            target: victim,
            caller: attacker,
            value: U256::ZERO,
            calldata: vec![0xaa, 0xbb, 0xcc, 0xdd],
        };
        s.set_arg_word(0, U256::from(v));
        s
    };
    let out_far = vm.exec_fast_step(None, &mk(0));
    let out_near = vm.exec_fast_step(None, &mk(0x1336));
    let out_win = vm.exec_fast_step(None, &mk(0x1337));
    assert!(out_far.reached && !out_far.outcome.is_success());
    assert!(out_near.reached && !out_near.outcome.is_success());
    assert!(out_win.reached && out_win.outcome.is_success());
    assert!(
        out_win.fitness < out_near.fitness
            && out_near.fitness < out_far.fitness
            && out_far.fitness < 1000.0,
        "Lyapunov potential must strictly decrease toward non-reverting RETURN: win={} near={} far={}",
        out_win.fitness,
        out_near.fitness,
        out_far.fitness
    );

    // Run full campaign requiring non-reverting Return!
    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::from(code),
        selector: FALLBACK_SELECTOR,
        target_pcs: vec![0],
        static_dict: Vec::new(),
        callers: vec![attacker],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };
    let cfg = EngineConfig {
        seed: 7,
        max_runs: 5_000,
        time_budget: Duration::from_secs(5),
        solver_stall_threshold: 8,
        ..Default::default()
    };
    let report = run_campaign(
        &cfg,
        &target,
        Some(guidance),
        &RawDepGraph::new(),
        &[],
        &[],
        |_seq, diag| {
            if diag.step_outcomes.last() == Some(&loom_fuzz_engine::OutcomeKind::Return) {
                OracleDecision::Confirmed
            } else {
                OracleDecision::DegenerateArrival
            }
        },
    );
    assert!(
        report.confirmed,
        "bidirectional ICFG + post-target Stage B must solve post-target require(x + 1 == 0x1338)"
    );
    let win_step = &report.best_sequence.as_ref().unwrap().steps[0];
    assert_eq!(win_step.arg_word(0), U256::from(0x1337u64));
}

/// 17. Cross-call return-value taint & universal concolic stub synthesis automatically discovers
///     an arbitrary unknown selector `0xdeadbeef` whose return value must equal secret storage word
///     `0xCAFEBABE` (zero hardcoding!) and confirms the target non-reverting.
#[test]
fn concolic_return_stub_discovers_unknown_selector_without_hardcoding() {
    // Victim bytecode:
    //   mem[0..4] = 0xdeadbeef (arbitrary unknown selector!)
    //   STATICCALL(gas, address(calldataload(4)), 0, 4, 0x40, 0x20)
    //   require(mload(0x40) == sload(0))   // slot 0 = 0xCAFEBABE
    //   target_pc: JUMPDEST; RETURN(0, 0)
    let mut code = vec![
        0x63, 0xde, 0xad, 0xbe, 0xef, // PUSH4 0xdeadbeef
        0x60, 0xe0, 0x1b, // PUSH1 224; SHL
        0x60, 0x00, 0x52, // MSTORE(0)
        0x60, 0x20, // retSize = 32
        0x60, 0x40, // retOffset = 0x40
        0x60, 0x04, // argsSize = 4
        0x60, 0x00, // argsOffset = 0
        0x60, 0x04, 0x35, // addr = calldataload(4)
        0x5a, 0xfa, 0x50, // GAS; STATICCALL; POP
        0x60, 0x40, 0x51, // MLOAD(0x40)
        0x60, 0x00, 0x54, // SLOAD(0)
        0x14, // EQ
        0x60, 0x00, // PUSH1 <ok_pc>
    ];
    let patch_ok = code.len() - 1;
    code.push(0x57); // JUMPI
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]); // REVERT
    let ok_pc = code.len();
    code[patch_ok] = ok_pc as u8;
    code.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xf3]); // JUMPDEST; RETURN(0,0)

    let victim = addr(0x22);
    let attacker = addr(0x33);
    let stub = addr(0x55);
    let secret = U256::from(0xCAFE_BABEu64);

    let mut prestate = BTreeMap::new();
    prestate.insert(U256::ZERO, secret);

    let deployments = vec![loom_fuzz_engine::Deployment {
        address: stub,
        // Starts as a dumb generic responder returning `tx.origin` — knows NOTHING about `0xdeadbeef` or `0xCAFEBABE`!
        runtime: Bytes::from(loom_fuzz_engine::responder_runtime_sender()),
        balance: U256::ZERO,
    }];

    let target = TargetSpec {
        victim_address: victim,
        victim_code_address: victim,
        victim_code: Bytes::from(code.clone()),
        selector: 0x1234_5678,
        target_pcs: vec![ok_pc as u32],
        static_dict: Vec::new(),
        callers: vec![attacker],
        schemas: BTreeMap::new(),
        guard_terms: Vec::new(),
    };
    let cfg = EngineConfig {
        seed: 19,
        max_runs: 4_000,
        time_budget: Duration::from_secs(5),
        solver_stall_threshold: 8,
        prestate,
        deployments: deployments.clone(),
        ..Default::default()
    };

    // 1. Directly verify `DiagnosticInspector` captures `ReturnValueConstraint` for `0xdeadbeef -> 0xCAFEBABE`.
    let base_check = BaseState::build(
        victim,
        victim,
        &code,
        &cfg.prestate,
        &deployments,
        &[attacker],
        Arc::new(BytecodeCache::new()),
        None,
    );
    let mut probe = TxStep {
        target: victim,
        caller: attacker,
        value: U256::ZERO,
        calldata: 0x1234_5678u32.to_be_bytes().to_vec(),
    };
    probe.set_arg_word(0, U256::from_be_slice(stub.as_slice()));
    let diag = exec_diagnostic_sequence(base_check, &cfg, &target, &TxSequence::single(probe.clone()));
    assert_eq!(diag.step_outcomes, vec![loom_fuzz_engine::OutcomeKind::Revert]);
    assert!(
        diag.return_constraints.iter().any(|rc| {
            rc.callee == stub
                && rc.selector == 0xdead_beef
                && rc.opcode == 0x14
                && rc.expected == secret
        }),
        "DiagnosticInspector must capture return-value EQ constraint for 0xdeadbeef -> 0xCAFEBABE: {:?}",
        diag.return_constraints
    );

    // 2. Run campaign: engine must learn `0xdeadbeef -> 0xCAFEBABE`, upgrade `stub` via `concolic_stub_runtime`,
    //    and confirm the target non-reverting!
    let report = run_campaign(
        &cfg,
        &target,
        None,
        &RawDepGraph::new(),
        &[],
        &[TxSequence::single(probe)],
        |_seq, d| {
            if d.arrival_pc.is_some()
                && d.step_outcomes.last() == Some(&loom_fuzz_engine::OutcomeKind::Return)
            {
                OracleDecision::Confirmed
            } else {
                OracleDecision::DegenerateArrival
            }
        },
    );
    assert!(
        report.confirmed,
        "universal concolic stub synthesis must learn 0xdeadbeef -> 0xCAFEBABE and pass the guard"
    );
    assert!(
        report
            .synthesized_deployments
            .iter()
            .any(|d| d.address == stub),
        "report must export synthesized concolic stub deployment for replay"
    );
}

/// 18. Stage C incremental `QF_BV` SMT solver solves a coupled 2-variable 256-bit system
///     (`x + y == 1000 && 3*x - y == 600 && (x & 0xff) == 144`) via live `yices-smt2` and `z3`,
///     and isolates consecutive incremental `(push 1)/(pop 1)` queries cleanly.
#[test]
fn stage_c_smt_solves_coupled_2var_256bit_system() {
    use loom_fuzz_engine::{SmtBackend, SmtConstraint, SmtSolver, DEFAULT_SMT_TIMEOUT};

    let x = Term::CalldataWord { offset: 4 };
    let y = Term::CalldataWord { offset: 36 };
    let c_const = |v: u64| Term::Const {
        value: Word::from_u64(v),
    };

    // x + y == 1000
    let eq1 = Term::Binary {
        op: BinaryOp::Eq,
        left: Box::new(Term::Binary {
            op: BinaryOp::Add,
            left: Box::new(x.clone()),
            right: Box::new(y.clone()),
        }),
        right: Box::new(c_const(1000)),
    };
    // 3*x - y == 600
    let eq2 = Term::Binary {
        op: BinaryOp::Eq,
        left: Box::new(Term::Binary {
            op: BinaryOp::Sub,
            left: Box::new(Term::Binary {
                op: BinaryOp::Mul,
                left: Box::new(c_const(3)),
                right: Box::new(x.clone()),
            }),
            right: Box::new(y.clone()),
        }),
        right: Box::new(c_const(600)),
    };
    // (x & 0xff) == 144
    let eq3 = Term::Binary {
        op: BinaryOp::Eq,
        left: Box::new(Term::Binary {
            op: BinaryOp::And,
            left: Box::new(x.clone()),
            right: Box::new(c_const(0xff)),
        }),
        right: Box::new(c_const(144)),
    };

    let constraints = [
        SmtConstraint {
            cond: &eq1,
            want_true: true,
        },
        SmtConstraint {
            cond: &eq2,
            want_true: true,
        },
        SmtConstraint {
            cond: &eq3,
            want_true: true,
        },
    ];
    let env = ConcolicEnv {
        caller: addr(0x33),
        this_addr: addr(0x22),
        callvalue: U256::ZERO,
        calldata: vec![0; 68],
        timestamp: U256::from(1_700_000_000u64),
        block_number: U256::from(18_000_000u64),
        storage: Default::default(),
    };

    let mut tested_any = false;
    for (backend, timeout) in [
        (SmtBackend::Yices, DEFAULT_SMT_TIMEOUT),
        (SmtBackend::Z3, Duration::from_millis(500)),
    ] {
        let Some(mut solver) = SmtSolver::with_backend(backend, timeout) else {
            continue;
        };
        tested_any = true;
        let sol = solver
            .solve_terms(&constraints, &BTreeMap::new(), &env)
            .expect("coupled 2-var system must be SAT");
        let x_val = sol
            .iter()
            .find_map(|a| match *a {
                Assignment::CalldataWord { offset: 4, value } => Some(value),
                _ => None,
            })
            .expect("x assignment");
        let y_val = sol
            .iter()
            .find_map(|a| match *a {
                Assignment::CalldataWord { offset: 36, value } => Some(value),
                _ => None,
            })
            .expect("y assignment");
        assert_eq!(
            x_val.wrapping_add(y_val),
            U256::from(1000u64),
            "{backend:?} must satisfy x + y == 1000 (mod 2^256)"
        );
        assert_eq!(
            U256::from(3u64).wrapping_mul(x_val).wrapping_sub(y_val),
            U256::from(600u64),
            "{backend:?} must satisfy 3*x - y == 600 (mod 2^256)"
        );
        assert_eq!(
            x_val & U256::from(0xffu64),
            U256::from(144u64),
            "{backend:?} must satisfy (x & 0xff) == 144"
        );

        // Second incremental query on the SAME persistent process (verifies push/pop isolation!):
        // x - y == 50 && x + y == 150 && x < 1000  =>  unique solution x = 100, y = 50!
        let q2_a = Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::Binary {
                op: BinaryOp::Sub,
                left: Box::new(x.clone()),
                right: Box::new(y.clone()),
            }),
            right: Box::new(c_const(50)),
        };
        let q2_b = Term::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Term::Binary {
                op: BinaryOp::Add,
                left: Box::new(x.clone()),
                right: Box::new(y.clone()),
            }),
            right: Box::new(c_const(150)),
        };
        let q2_c = Term::Binary {
            op: BinaryOp::Lt,
            left: Box::new(x.clone()),
            right: Box::new(c_const(1000)),
        };
        let sol2 = solver
            .solve_terms(
                &[
                    SmtConstraint {
                        cond: &q2_a,
                        want_true: true,
                    },
                    SmtConstraint {
                        cond: &q2_b,
                        want_true: true,
                    },
                    SmtConstraint {
                        cond: &q2_c,
                        want_true: true,
                    },
                ],
                &BTreeMap::new(),
                &env,
            )
            .expect("second incremental query must be SAT");
        assert!(sol2.contains(&Assignment::CalldataWord {
            offset: 4,
            value: U256::from(100u64),
        }));
        assert!(sol2.contains(&Assignment::CalldataWord {
            offset: 36,
            value: U256::from(50u64),
        }));
    }
    assert!(
        tested_any,
        "at least one of yices-smt2 or z3 must be installed for Stage C SMT test"
    );
}

/// 19. Interleaved multi-target UCB1 bandit scheduler confirms an easy Target #2 even when
///     Target #1 is an impossible stall, within a tiny `total_time_budget`, streaming confirmation
///     immediately via `on_confirmed`.
#[test]
fn multi_target_bandit_confirms_easy_target_despite_impossible_stall() {
    use loom_fuzz_engine::{run_multi_target_campaign, EngineInput, MultiTargetConfig};
    use std::time::Instant;

    let victim = addr(0x22);
    let attacker = addr(0x33);

    // Target 0: IMPOSSIBLE stall (`PUSH1 0; PUSH1 9; JUMPI; PUSH1 0; PUSH1 0; REVERT; JUMPDEST; STOP`).
    let mut impossible_code = vec![0x60, 0x00, 0x60, 0x00, 0x57, 0x60, 0x00, 0x60, 0x00, 0xfd];
    let imp_target_pc = impossible_code.len();
    impossible_code[3] = imp_target_pc as u8;
    impossible_code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP
    let imp_guidance = Arc::new(build_fast_guidance_from_bytecode(
        &impossible_code,
        victim,
        victim,
        0x1111_1111,
        &[imp_target_pc as u32],
    ));
    let target0 = EngineInput {
        target: TargetSpec {
            victim_address: victim,
            victim_code_address: victim,
            victim_code: Bytes::from(impossible_code),
            selector: 0x1111_1111,
            target_pcs: vec![imp_target_pc as u32],
            static_dict: Vec::new(),
            callers: vec![attacker],
            schemas: BTreeMap::new(),
            guard_terms: Vec::new(),
        },
        guidance: imp_guidance,
        raw_graph: RawDepGraph::new(),
        guard_slots: Vec::new(),
        initial_seeds: Vec::new(),
        feasible: true,
    };

    // Target 1: Easy exploitable (`CALLDATALOAD(4) == 0x4242 -> STOP`).
    let mut easy_code = vec![0x60, 0x04, 0x35, 0x61, 0x42, 0x42, 0x14, 0x60, 0x00, 0x57];
    easy_code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0xfd]);
    let easy_target_pc = easy_code.len();
    easy_code[8] = easy_target_pc as u8;
    easy_code.extend_from_slice(&[0x5b, 0x00]); // JUMPDEST; STOP
    let easy_guidance = Arc::new(build_fast_guidance_from_bytecode(
        &easy_code,
        victim,
        victim,
        0x2222_2222,
        &[easy_target_pc as u32],
    ));
    let target1 = EngineInput {
        target: TargetSpec {
            victim_address: victim,
            victim_code_address: victim,
            victim_code: Bytes::from(easy_code),
            selector: 0x2222_2222,
            target_pcs: vec![easy_target_pc as u32],
            static_dict: Vec::new(),
            callers: vec![attacker],
            schemas: BTreeMap::new(),
            guard_terms: Vec::new(),
        },
        guidance: easy_guidance,
        raw_graph: RawDepGraph::new(),
        guard_slots: Vec::new(),
        initial_seeds: Vec::new(),
        feasible: true,
    };

    let cfg = MultiTargetConfig {
        base_config: EngineConfig {
            seed: 99,
            jobs: 1,
            epoch_size: 64,
            ..Default::default()
        },
        total_time_budget: Duration::from_millis(600),
        slice_duration: Duration::from_millis(80),
        max_runs_per_target: 50_000,
        ucb_c: 1.2,
        skip_infeasible: true,
    };

    let started = Instant::now();
    let mut confirmed_events: Vec<(usize, Duration)> = Vec::new();
    let reports = run_multi_target_campaign(
        vec![target0, target1],
        cfg,
        |_idx, _seq, diag| {
            if diag.arrival_pc.is_some()
                && diag.step_outcomes.last().is_some_and(|o| o.is_success())
            {
                OracleDecision::Confirmed
            } else {
                OracleDecision::DegenerateArrival
            }
        },
        |idx, rep| {
            assert!(rep.confirmed);
            confirmed_events.push((idx, started.elapsed()));
        },
    );

    assert_eq!(reports.len(), 2);
    assert!(!reports[0].confirmed, "impossible Target 0 must not confirm");
    assert!(
        reports[1].confirmed,
        "interleaved bandit must confirm easy Target 1 despite impossible Target 0"
    );
    assert_eq!(confirmed_events.len(), 1);
    assert_eq!(confirmed_events[0].0, 1);
    assert!(
        confirmed_events[0].1 < Duration::from_millis(500),
        "Target 1 should confirm rapidly on its first slice, took {:?}",
        confirmed_events[0].1
    );
}
