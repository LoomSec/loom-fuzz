use std::collections::BTreeMap;
use std::sync::Arc;

use alloy_primitives::{Address, I256, U256};
use loom_fuzz_bridge::{
    AnalysisBundle, ContractInput, DivSignRegime, LepHypergraph, LepStateQuotient,
};
use loom_fuzz_oracle::{judge_econ, Verdict};
use loom_fuzz_rl::{AdamWConfig, AdamWOptimizer, HerConfig, HerReplayBuffer, RelMpnn};

use loom_fuzz_fuzzer::{
    classify_unsharded_call_grounding, compute_depth1_unsat_cones, fuzz_bundle,
    optimize_prefix_continuous, parse_pillar1_witness_json, snapshot_initial_equity,
    train_step_on_bundle, warmstart_pillar1_on_bundle, Action, ArchiveInsertOutcome, BaseState,
    BilevelOptConfig, BytecodeCache, CascadeExecutor, CascadeOutcome, CascadeTier, Deployment,
    FuzzerConfig, ParetoCorpusArchive, StateLevel, StateNodeId, StateTree, StateTreeConfig,
    StateTreeError, UnshardedReturnEncoding,
};

// ============================================================================
// Minimal Deterministic EVM Bytecode Assembler for Self-Contained Tests
// ============================================================================

struct EvmAsm {
    code: Vec<u8>,
    patches: Vec<(usize, String)>,
    labels: BTreeMap<String, usize>,
}

impl EvmAsm {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            patches: Vec::new(),
            labels: BTreeMap::new(),
        }
    }

    fn op(&mut self, byte: u8) -> &mut Self {
        self.code.push(byte);
        self
    }

    fn push1(&mut self, v: u8) -> &mut Self {
        self.code.push(0x60);
        self.code.push(v);
        self
    }

    fn push2(&mut self, v: u16) -> &mut Self {
        self.code.push(0x61);
        self.code.extend_from_slice(&v.to_be_bytes());
        self
    }

    fn push4(&mut self, sel: [u8; 4]) -> &mut Self {
        self.code.push(0x63);
        self.code.extend_from_slice(&sel);
        self
    }

    fn push20(&mut self, addr: Address) -> &mut Self {
        self.code.push(0x73);
        self.code.extend_from_slice(addr.as_slice());
        self
    }

    fn push32(&mut self, word: U256) -> &mut Self {
        self.code.push(0x7f);
        self.code.extend_from_slice(&word.to_be_bytes::<32>());
        self
    }

    fn push_label(&mut self, name: &str) -> &mut Self {
        self.code.push(0x61); // PUSH2
        let pos = self.code.len();
        self.code.extend_from_slice(&[0x00, 0x00]);
        self.patches.push((pos, name.to_string()));
        self
    }

    fn label(&mut self, name: &str) -> &mut Self {
        let pc = self.code.len();
        self.labels.insert(name.to_string(), pc);
        self.code.push(0x5b); // JUMPDEST
        self
    }

    fn dispatch(&mut self, routes: &[([u8; 4], &str)]) -> &mut Self {
        self.push1(0).op(0x35).push1(0xe0).op(0x1c);
        for &(sel, lbl) in routes {
            self.op(0x80).push4(sel).op(0x14).push_label(lbl).op(0x57);
        }
        self.push1(0).push1(0).op(0xfd);
        self
    }

    fn finish(mut self) -> Vec<u8> {
        for (pos, name) in self.patches {
            let target = *self
                .labels
                .get(&name)
                .unwrap_or_else(|| panic!("missing label {name}"));
            let bytes = (target as u16).to_be_bytes();
            self.code[pos] = bytes[0];
            self.code[pos + 1] = bytes[1];
        }
        self.code
    }
}

fn build_bundle(contracts: &[(Address, Vec<u8>)]) -> AnalysisBundle {
    let inputs: Vec<ContractInput> = contracts
        .iter()
        .map(|(addr, code)| {
            ContractInput::from_runtime_bytes(code.clone()).with_address(addr.into_array())
        })
        .collect();
    AnalysisBundle::load(inputs, Vec::new()).expect("compile .lep bundle")
}

// ============================================================================
// 1. 3-Level CoW State Tree Preserving EIP-1153 `TSTORE` & Env Gating
// ============================================================================

fn build_eip1153_tstore_contract() -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0x11, 0x11, 0x11, 0x11], "open_session"),
        ([0x22, 0x22, 0x22, 0x22], "use_session"),
    ]);

    // open_session(): TSTORE(slot 7, 0xCAFE); SSTORE(slot 0, 1); STOP
    a.label("open_session")
        .push2(0xcafe)
        .push1(7)
        .op(0x5d) // TSTORE (key=7, val=0xCAFE)
        .push1(1)
        .push1(0)
        .op(0x55) // SSTORE (slot=0, val=1)
        .op(0x00);

    // use_session(): require(TLOAD(7) == 0xCAFE); SSTORE(slot 1, 99); STOP
    a.label("use_session")
        .push1(7)
        .op(0x5c) // TLOAD(7)
        .push2(0xcafe)
        .op(0x14) // EQ
        .op(0x15) // ISZERO
        .push_label("rev")
        .op(0x57) // JUMPI
        .push1(99)
        .push1(1)
        .op(0x55) // SSTORE(1, 99)
        .op(0x00);

    a.label("rev").push1(0).push1(0).op(0xfd);
    a.finish()
}

#[test]
fn test_three_level_cow_state_tree_preserves_eip1153_tstore_and_env_gating() {
    let c_addr = Address::from([0x10; 20]);
    let code = build_eip1153_tstore_contract();
    let bundle = build_bundle(&[(c_addr, code.clone())]);
    let hg = LepHypergraph::from_bundle(&bundle);

    let bytecodes = Arc::new(BytecodeCache::new());
    let cfg = StateTreeConfig::default();
    let base = BaseState::build(
        &[(c_addr, code)],
        &BTreeMap::new(),
        &[],
        &[(cfg.actor_eoa, U256::from(10_000_000_000_000_000_000u128))],
        bytecodes,
        None,
    );

    let mut tree = StateTree::new(base, &bundle, &hg, cfg);
    let mut cascade = CascadeExecutor::new();

    let open_mid = hg
        .morphisms
        .iter()
        .find(|m| m.selector == [0x11, 0x11, 0x11, 0x11])
        .expect("open_session morphism")
        .id;
    let use_mid = hg
        .morphisms
        .iter()
        .find(|m| m.selector == [0x22, 0x22, 0x22, 0x22])
        .expect("use_session morphism")
        .id;

    // Calling `use_session` directly on Level-1 `W_0` must NOT succeed (TLOAD(7) == 0).
    let premature = cascade.execute_action(
        &mut tree,
        StateNodeId(0),
        &Action::Step {
            morphism_id: use_mid,
        },
        &hg,
        &bundle,
    );
    assert!(
        !matches!(premature, CascadeOutcome::Transitioned { .. }),
        "use_session must fail without preceding intra-tx TSTORE"
    );

    // Step 1 on `W_0` -> Level-2 `IntraTxCheckpoint` J_{0,1} preserving `TSTORE(7) = 0xCAFE`.
    let step1 = cascade.execute_action(
        &mut tree,
        StateNodeId(0),
        &Action::Step {
            morphism_id: open_mid,
        },
        &hg,
        &bundle,
    );
    let j1_id = match step1 {
        CascadeOutcome::Transitioned { child_id, .. } => child_id,
        other => panic!("expected Level-2 transition, got {other:?}"),
    };
    assert_eq!(tree.node(j1_id).level.level_number(), 2);
    assert_eq!(
        tree.node(j1_id)
            .level
            .transient_map()
            .get(&(c_addr, U256::from(7u64)))
            .copied(),
        Some(U256::from(0xcafeu64)),
        "Level-2 IntraTxCheckpoint must preserve EIP-1153 TSTORE"
    );

    // Step 2 on `J_{0,1}` -> Level-2 `IntraTxCheckpoint` J_{0,2} reading `TLOAD(7) == 0xCAFE`!
    let step2 = cascade.execute_action(
        &mut tree,
        j1_id,
        &Action::Step {
            morphism_id: use_mid,
        },
        &hg,
        &bundle,
    );
    let j2_id = match step2 {
        CascadeOutcome::Transitioned { child_id, .. } => child_id,
        other => panic!("expected Step 2 to read live intra-tx TLOAD(7), got {other:?}"),
    };

    // Illegal Warp/Roll check: this contract does not reference `Term::Env { Timestamp }`,
    // so `warp_delta > 0` must be rejected by Level-1 `CommitTx` gating!
    let illegal_warp = tree.commit_tx(j2_id, 3_600, 0, &hg, &bundle);
    assert!(
        matches!(illegal_warp, Err(StateTreeError::IllegalEnvAdvance { .. })),
        "Warp must be rejected when active ROBDD has no Term::Env support"
    );

    // Legal `CommitTx { warp_delta: 0, roll_delta: 0 }` seals `(Step 1, Step 2)` atomically into `W_1`
    // and clears EIP-1153 transient storage across the tx boundary!
    let (w1_node, _w1_id) = tree
        .commit_tx(j2_id, 0, 0, &hg, &bundle)
        .expect("atomic router CommitTx must succeed");
    assert_eq!(tree.node(w1_node).level.level_number(), 1);
    assert!(
        tree.node(w1_node).level.transient_map().is_empty(),
        "Level-1 CommittedWorld must clear EIP-1153 transient storage"
    );
    let mut w1_db = tree.world_db_at(w1_node);
    assert_eq!(
        w1_db.read_storage(c_addr, U256::from(1u64)),
        U256::from(99u64)
    );
}

// ============================================================================
// 2. 2-Slot Pareto-Extremal Archive Bounding (`O(M_div)` Memory)
// ============================================================================

#[test]
fn test_two_slot_pareto_archive_bounding() {
    let mut archive = ParetoCorpusArchive::new(1);

    let make_quotient = |ratio: f64| -> LepStateQuotient {
        let mut q = LepStateQuotient {
            robdd_cofactor_hash: 0,
            robdd_cofactor_bits: vec![0b101],
            div_regimes: vec![DivSignRegime::Gt1],
            div_ratios: vec![ratio],
        };
        q.recompute_hash();
        q
    };

    // Insert 40 states in the exact same `\Sigma_{lep}` equivalence class with ratios `10.0 .. 49.0`,
    // plus interior dominated ratios `25.5`, `30.2`, and a new minimum `2.5`.
    let q_first = make_quotient(20.0);
    assert_eq!(
        archive.insert(StateNodeId(1), &q_first),
        ArchiveInsertOutcome::NewQuotientClass
    );

    for i in 2..=40u32 {
        let r = 10.0 + (i as f64); // reaches max 50.0 at i=40, min 12.0 at i=2
        let _ = archive.insert(StateNodeId(i), &make_quotient(r));
    }

    // Interior ratio `25.0` is strictly inside `(12.0, 50.0)` -> must be Dominated!
    assert_eq!(
        archive.insert(StateNodeId(100), &make_quotient(25.0)),
        ArchiveInsertOutcome::Dominated
    );

    // Refresh minimum to `1.5` -> admitted into `min_slot`!
    assert!(archive
        .insert(StateNodeId(200), &make_quotient(1.5))
        .is_admitted());

    let retained = archive.retained_nodes_in_class(&q_first);
    assert_eq!(archive.quotient_class_count(), 1);
    assert_eq!(
        retained.len(),
        2,
        "2-slot Pareto archive must retain strictly 2 extremal states (argmin, argmax) for M_div=1"
    );
    assert!(retained.contains(&StateNodeId(200))); // argmin (1.5)
    assert!(retained.contains(&StateNodeId(40))); // argmax (50.0)
}

// ============================================================================
// 3. Tier-0 / Tier-1 Unsharded Input-Taint Split, Secant Closure & UNSAT Masking
// ============================================================================

/// Unsharded external helper contract (NOT included in `AnalysisBundle`):
/// Returns `2 * calldata[4]` as a 32-byte ABI word.
fn build_external_doubler_runtime() -> Vec<u8> {
    let mut a = EvmAsm::new();
    // val = CALLDATALOAD(4) * 2; MSTORE(0, val); RETURN(0, 32)
    a.push1(4)
        .op(0x35)
        .push1(2)
        .op(0x02)
        .push1(0)
        .op(0x52)
        .push1(32)
        .push1(0)
        .op(0xf3);
    a.finish()
}

/// Unsharded external constant zero contract (always returns `0`).
fn build_external_zero_runtime() -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.push1(0)
        .push1(0)
        .op(0x52)
        .push1(32)
        .push1(0)
        .op(0xf3);
    a.finish()
}

/// Sharded caller contract with two functions calling external `ext_addr`:
/// - `0xaaaaaaaa` (`solve_tainted(uint256 x)`): forwards `x` to `ext_addr`, requires `ret == 500`, writes `SSTORE(0, 1)`.
/// - `0xbbbbbbbb` (`unsat_unsharded(uint256 x)`): forwards `x` to `zero_addr`, requires `ret == 777` (impossible at runtime,
///   and when forced UNSAT with `ret != ret` or `x > 10 && x < 5` + unsharded touch, must NOT hard-mask siblings!).
fn build_unsharded_caller_contract(ext_doubler: Address, ext_zero: Address) -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0xaa, 0xaa, 0xaa, 0xaa], "solve_tainted"),
        ([0xbb, 0xbb, 0xbb, 0xbb], "unsat_unsharded"),
        ([0xcc, 0xcc, 0xcc, 0xcc], "sibling_noop"),
    ]);

    // solve_tainted(x):
    // MSTORE(0, 0x12345678 << 224); MSTORE(4, CALLDATALOAD(4));
    // STATICCALL(gas, ext_doubler, 0, 36, 64, 32);
    // require(MLOAD(64) == 500); SSTORE(0, 1); STOP
    a.label("solve_tainted")
        .push4([0x12, 0x34, 0x56, 0x78])
        .push1(0xe0)
        .op(0x1b) // SHL 224
        .push1(0)
        .op(0x52)
        .push1(4)
        .op(0x35) // CALLDATALOAD(4) = x
        .push1(4)
        .op(0x52)
        .push1(32) // retSize
        .push1(64) // retOffset
        .push1(36) // argsSize
        .push1(0) // argsOffset
        .push20(ext_doubler)
        .op(0x5a) // GAS
        .op(0xfa) // STATICCALL
        .op(0x50) // POP call_ok
        .push1(64)
        .op(0x51) // MLOAD(64) = return word
        .push2(500)
        .op(0x14) // EQ 500
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .push1(1)
        .push1(0)
        .op(0x55) // SSTORE(0, 1)
        .op(0x00);

    // unsat_unsharded(x): calls `ext_zero(x)` AND requires `MLOAD(64) == 10 && MLOAD(64) == 20` (contradiction on unsharded r_call!)
    a.label("unsat_unsharded")
        .push1(4)
        .op(0x35)
        .push1(4)
        .op(0x52)
        .push1(32)
        .push1(64)
        .push1(36)
        .push1(0)
        .push20(ext_zero)
        .op(0x5a)
        .op(0xfa)
        .op(0x50)
        .push1(64)
        .op(0x51)
        .push1(10)
        .op(0x14)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .push1(64)
        .op(0x51)
        .push1(20)
        .op(0x14)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .op(0x00);

    a.label("sibling_noop").push1(5).push1(9).op(0x55).op(0x00);
    a.label("rev").push1(0).push1(0).op(0xfd);
    a.finish()
}

#[test]
fn test_tier0_and_tier1_unsharded_input_taint_split_and_unsat_masking() {
    // 1. Direct verification of the Input-Taint Split Law helper:
    assert_eq!(
        classify_unsharded_call_grounding(false, Some(U256::from(42u64)), 3, 0),
        UnshardedReturnEncoding::ConcreteGrounded(U256::from(42u64))
    );
    assert_eq!(
        classify_unsharded_call_grounding(true, Some(U256::from(42u64)), 3, 0),
        UnshardedReturnEncoding::ExistentialFreeBv {
            symbol: "r_call_3_0".to_string(),
            call_instance: 3,
            word_index: 0,
        }
    );

    // 2. End-to-end Tier-1 existential `r_call` + raw-`revm` secant closure (`2 * x == 500 -> x = 250`):
    let caller_contract = Address::from([0x21; 20]);
    let ext_doubler = Address::from([0xE1; 20]);
    let ext_zero = Address::from([0xE2; 20]);
    let code = build_unsharded_caller_contract(ext_doubler, ext_zero);

    // Only `caller_contract` is in the sharded `.lep` bundle; `ext_doubler` & `ext_zero` are unsharded external deployments!
    let bundle = build_bundle(&[(caller_contract, code.clone())]);
    let hg = LepHypergraph::from_bundle(&bundle);

    let bytecodes = Arc::new(BytecodeCache::new());
    let cfg = StateTreeConfig::default();
    let base = BaseState::build(
        &[(caller_contract, code)],
        &BTreeMap::new(),
        &[
            Deployment {
                address: ext_doubler,
                runtime: build_external_doubler_runtime(),
                balance: U256::ZERO,
            },
            Deployment {
                address: ext_zero,
                runtime: build_external_zero_runtime(),
                balance: U256::ZERO,
            },
        ],
        &[(cfg.actor_eoa, U256::from(5_000_000_000_000_000_000u128))],
        bytecodes,
        None,
    );

    let mut tree = StateTree::new(base, &bundle, &hg, cfg);
    let mut cascade = CascadeExecutor::new();

    let tainted_mid = hg
        .morphisms
        .iter()
        .find(|m| m.selector == [0xaa, 0xaa, 0xaa, 0xaa])
        .expect("solve_tainted morphism")
        .id;

    let out = cascade.execute_action(
        &mut tree,
        StateNodeId(0),
        &Action::Step {
            morphism_id: tainted_mid,
        },
        &hg,
        &bundle,
    );
    match out {
        CascadeOutcome::Transitioned {
            child_id,
            tier_used,
            ..
        } => {
            assert!(
                matches!(
                    tier_used,
                    CascadeTier::Tier1SecantClosed | CascadeTier::Tier1QfBv
                ),
                "expected Tier-1 existential QF_BV + raw-revm secant closure, got {tier_used:?}"
            );
            let mut db = tree.world_db_at(child_id);
            assert_eq!(
                db.read_storage(caller_contract, U256::from(0u64)),
                U256::from(1u64),
                "raw revm must confirm SSTORE(0, 1) at solved x = 250"
            );
        }
        other => panic!("expected Tier-1 secant closure to solve 2*x == 500, got {other:?}"),
    }

    // 3. Unsharded UNSAT core MUST set `is_100pct_sharded_closed == false` and refuse sibling hard-masking!
    let unsat_ext_mid = hg
        .morphisms
        .iter()
        .find(|m| m.selector == [0xbb, 0xbb, 0xbb, 0xbb])
        .expect("unsat_unsharded morphism")
        .id;
    let ext_unsat = cascade.execute_action(
        &mut tree,
        StateNodeId(0),
        &Action::Step {
            morphism_id: unsat_ext_mid,
        },
        &hg,
        &bundle,
    );
    if let CascadeOutcome::Unsat(cone) = ext_unsat {
        assert!(
            !cone.is_100pct_sharded_closed,
            "UNSAT core touching unsharded external r_call MUST set is_100pct_sharded_closed = false"
        );
        assert_eq!(
            tree.node(tree.root_id()).unsat_mask.active_cone_count(),
            0,
            "UnsatMaskState must strictly refuse hard-masking when is_100pct_sharded_closed == false"
        );
    }
}

// ============================================================================
// 4. Bilevel Joint Prefix Continuous Optimization Reflex
// ============================================================================

/// Coupled 2-step vault contract:
/// - `0x10101010` (`lock_quota(uint256 q)`): `require(q <= 5 ETH); SSTORE(0, q); STOP`
/// - `0x20202020` (`withdraw_quota(uint256 amt)`): `require(amt > 0 && amt <= SLOAD(0)); CALL(caller, amt); STOP`
/// Note: Maximizing `withdraw_quota(x_2)` requires jointly scaling BOTH `x_1` (`q`) AND `x_2` (`amt`) up to `5 ETH`!
fn build_coupled_prefix_vault() -> Vec<u8> {
    let cap = U256::from(5_000_000_000_000_000_000u128); // 5 ETH
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0x10, 0x10, 0x10, 0x10], "lock_quota"),
        ([0x20, 0x20, 0x20, 0x20], "withdraw_quota"),
    ]);

    // lock_quota(q): if q > 5 ETH revert; SSTORE(0, q); STOP
    a.label("lock_quota")
        .push32(cap)
        .push1(4)
        .op(0x35) // stack: [q, cap] -> GT checks q > cap!
        .op(0x11) // GT(q, cap)
        .push_label("rev")
        .op(0x57)
        .push1(4)
        .op(0x35)
        .push1(0)
        .op(0x55)
        .op(0x00);

    // withdraw_quota(amt): require(amt > 0 && amt <= SLOAD(0)); transfer `amt` wei to CALLER
    a.label("withdraw_quota")
        .push1(4)
        .op(0x35)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .push1(0)
        .op(0x54) // SLOAD(0)
        .push1(4)
        .op(0x35) // amt
        .op(0x11) // GT(amt, SLOAD(0))
        .push_label("rev")
        .op(0x57)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(4)
        .op(0x35) // value = amt
        .op(0x33) // CALLER
        .op(0x5a) // GAS
        .op(0xf1) // CALL
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .op(0x00);

    a.label("rev").push1(0).push1(0).op(0xfd);
    a.finish()
}

#[test]
fn test_bilevel_joint_prefix_continuous_optimizer() {
    let vault_addr = Address::from([0x31; 20]);
    let code = build_coupled_prefix_vault();
    let bundle = build_bundle(&[(vault_addr, code.clone())]);
    let hg = LepHypergraph::from_bundle(&bundle);

    let bytecodes = Arc::new(BytecodeCache::new());
    let cfg = StateTreeConfig::default();
    let vault_reserve = U256::from(10_000_000_000_000_000_000u128); // 10 ETH
    let base = BaseState::build(
        &[],
        &BTreeMap::new(),
        &[Deployment {
            address: vault_addr,
            runtime: code,
            balance: vault_reserve,
        }],
        &[(cfg.actor_eoa, U256::from(1_000_000_000_000_000_000u128))],
        bytecodes,
        None,
    );

    let mut tree = StateTree::new(base, &bundle, &hg, cfg.clone());
    let initial_equity = {
        let mut root_db = tree.world_db_at(tree.root_id());
        let coalition = tree.coalition();
        snapshot_initial_equity(
            &mut root_db,
            &coalition,
            &[],
            cfg.initial_timestamp,
            cfg.initial_block_number,
        )
    };

    let mut cascade = CascadeExecutor::new();
    let m1 = hg
        .morphisms
        .iter()
        .find(|m| m.selector == [0x10, 0x10, 0x10, 0x10])
        .unwrap()
        .id;
    let m2 = hg
        .morphisms
        .iter()
        .find(|m| m.selector == [0x20, 0x20, 0x20, 0x20])
        .unwrap()
        .id;

    let j1 = match cascade.execute_action(
        &mut tree,
        StateNodeId(0),
        &Action::Step { morphism_id: m1 },
        &hg,
        &bundle,
    ) {
        CascadeOutcome::Transitioned { child_id, .. } => child_id,
        other => panic!("step 1 failed: {other:?}"),
    };
    let j2 = match cascade.execute_action(
        &mut tree,
        j1,
        &Action::Step { morphism_id: m2 },
        &hg,
        &bundle,
    ) {
        CascadeOutcome::Transitioned { child_id, .. } => child_id,
        other => panic!("step 2 failed: {other:?}"),
    };

    let opt_res = optimize_prefix_continuous(
        &mut tree,
        j2,
        &hg,
        &bundle,
        &initial_equity,
        &[],
        BilevelOptConfig { max_evals: 64 },
    );
    assert!(opt_res.triggered);
    assert!(opt_res.evals_used <= 64);
    let best_profit = opt_res.best_net_delta_wei.expect("positive net delta");
    let five_eth = I256::try_from(U256::from(5_000_000_000_000_000_000u128)).unwrap();
    assert_eq!(
        best_profit, five_eth,
        "bilevel joint prefix optimizer must align (x_1, x_2) to exact 5 ETH cap (got {best_profit})"
    );
}

// ============================================================================
// 5. Day-0 Zero-Weight Multi-Step Vault & Callback Splice Discovery + HER Training
// ============================================================================

/// Multi-step gated vault contract funded with 2 ETH:
/// - `0x11111111` (`stage_one()`): `SSTORE(0, 1)`
/// - `0x22222222` (`stage_two()`): `require(SLOAD(0) != 0); SSTORE(1, 1)`
/// - `0x33333333` (`release_funds(uint256 amt)`): `require(SLOAD(1) != 0 && amt > 0 && amt <= 1 ETH); CALL(caller, amt)`
/// - `0x44444444` (`distractor_a()`): `SSTORE(50, 7)`
/// - `0x55555555` (`distractor_b()`): `SSTORE(51, 8)`
fn build_multistep_gated_vault() -> Vec<u8> {
    let one_eth = U256::from(1_000_000_000_000_000_000u128);
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0x11, 0x11, 0x11, 0x11], "stage_one"),
        ([0x22, 0x22, 0x22, 0x22], "stage_two"),
        ([0x33, 0x33, 0x33, 0x33], "release_funds"),
        ([0x44, 0x44, 0x44, 0x44], "distractor_a"),
        ([0x55, 0x55, 0x55, 0x55], "distractor_b"),
    ]);

    a.label("stage_one").push1(1).push1(0).op(0x55).op(0x00);

    a.label("stage_two")
        .push1(0)
        .op(0x54)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .push1(1)
        .push1(1)
        .op(0x55)
        .op(0x00);

    a.label("release_funds")
        .push1(1)
        .op(0x54)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .push1(4)
        .op(0x35)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .push32(one_eth)
        .push1(4)
        .op(0x35)
        .op(0x11) // GT(amt, 1 ETH)
        .push_label("rev")
        .op(0x57)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(4)
        .op(0x35)
        .op(0x33)
        .op(0x5a)
        .op(0xf1)
        .op(0x15)
        .push_label("rev")
        .op(0x57)
        .op(0x00);

    a.label("distractor_a").push1(7).push1(50).op(0x55).op(0x00);
    a.label("distractor_b").push1(8).push1(51).op(0x55).op(0x00);
    a.label("rev").push1(0).push1(0).op(0xfd);
    a.finish()
}

/// Callback-spliceable pool contract funded with 2 ETH (prestate `SLOAD(0) = 0.5 ETH` credit):
/// - `0x77777777` (`claim_with_hook(address hook)`):
///   `bal = SLOAD(0); require(bal > 0);`
///   `CALL(gas, hook, bal, 0, 0, 0, 0);`  <-- reentrant external call BEFORE `SSTORE(0, 0)`!
///   `SSTORE(0, 0); STOP`
fn build_callback_splice_pool() -> Vec<u8> {
    let addr_mask = (U256::from(1u64) << 160usize) - U256::from(1u64);
    let mut a = EvmAsm::new();
    a.dispatch(&[([0x77, 0x77, 0x77, 0x77], "claim_with_hook")]);

    a.label("claim_with_hook")
        // require((calldata[4] & addr_mask) != 0)
        .push1(4)
        .op(0x35)
        .push32(addr_mask)
        .op(0x16)
        .op(0x15)
        .push_label("rev_zero")
        .op(0x57)
        .push1(0)
        .op(0x54) // bal = SLOAD(0)
        .op(0x80) // DUP1
        .op(0x15) // ISZERO
        .push_label("rev_pop")
        .op(0x57)
        // CALL(gas, hook = calldata[4] & addr_mask, value = bal, 0, 0, 0, 0)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(0)
        .op(0x84) // DUP5 (bal)
        .push1(4)
        .op(0x35)
        .push32(addr_mask)
        .op(0x16) // AND
        .op(0x5a) // GAS
        .op(0xf1) // CALL
        .op(0x15)
        .push_label("rev_pop")
        .op(0x57)
        .op(0x50) // POP bal
        .push1(0)
        .push1(0)
        .op(0x55) // SSTORE(0, 0) post-call write!
        .op(0x00);

    a.label("rev_pop").op(0x50).push1(0).push1(0).op(0xfd);
    a.label("rev_zero").push1(0).push1(0).op(0xfd);
    a.finish()
}

#[test]
fn test_day0_parameter_free_discovery_on_multistep_vault_and_callback_splice() {
    // Part A: Day-0 zero-weight discovery (`mpnn = None`) on 3-step causal vault
    let vault_addr = Address::from([0x41; 20]);
    let code = build_multistep_gated_vault();
    let bundle = build_bundle(&[(vault_addr, code.clone())]);

    let bytecodes = Arc::new(BytecodeCache::new());
    let fcfg = FuzzerConfig {
        max_episodes: 8,
        max_horizon: 5,
        ..FuzzerConfig::default()
    };
    let base = BaseState::build(
        &[],
        &BTreeMap::new(),
        &[Deployment {
            address: vault_addr,
            runtime: code,
            balance: U256::from(2_000_000_000_000_000_000u128),
        }],
        &[(
            fcfg.state_tree.actor_eoa,
            U256::from(1_000_000_000_000_000_000u128),
        )],
        bytecodes,
        None,
    );

    let res = fuzz_bundle(&bundle, base, None, &fcfg);
    let win = res
        .winning_path
        .expect("Day-0 parameter-free prior must solve 3-step causal vault");
    assert!(win.econ_report.net_delta_wei.is_positive());
    assert!(
        matches!(
            judge_econ(&win.oracle_valuation, &win.witness_trace),
            Verdict::Confirmed { .. }
        ),
        "mechanically extracted winning path must pass fail-closed judge_econ"
    );

    // Part B: Callback Splice contract (`\Phi^{post}_c \circ \tau_{cb} \circ \Phi^{pre}_c`)
    let pool_addr = Address::from([0x42; 20]);
    let pool_code = build_callback_splice_pool();
    let pool_bundle = build_bundle(&[(pool_addr, pool_code.clone())]);
    let pool_hg = LepHypergraph::from_bundle(&pool_bundle);
    assert!(
        pool_hg.call_sites.iter().any(|cs| cs.reentrant_feasible),
        "pool call site before SSTORE(0, 0) must be flagged reentrant_feasible"
    );

    let mut prestate = BTreeMap::new();
    prestate.insert(
        (pool_addr, U256::ZERO),
        U256::from(500_000_000_000_000_000u128), // 0.5 ETH credit
    );
    let pool_base = BaseState::build(
        &[],
        &prestate,
        &[Deployment {
            address: pool_addr,
            runtime: pool_code,
            balance: U256::from(2_000_000_000_000_000_000u128),
        }],
        &[(
            fcfg.state_tree.actor_eoa,
            U256::from(1_000_000_000_000_000_000u128),
        )],
        Arc::new(BytecodeCache::new()),
        None,
    );

    // Verify Level-3 `CallbackSplice` node creation & Day-0 `fuzz_bundle` conviction!
    let mut pool_tree = StateTree::new(
        pool_base.clone(),
        &pool_bundle,
        &pool_hg,
        fcfg.state_tree.clone(),
    );
    let mut cascade = CascadeExecutor::new();
    let cs = pool_hg
        .call_sites
        .iter()
        .find(|c| c.reentrant_feasible)
        .unwrap();
    let splice_act = Action::Splice {
        call_site_id: cs.id,
        cb_morphisms: vec![cs.morphism_id],
    };
    let pool_root = pool_tree.root_id();
    match cascade.execute_action(&mut pool_tree, pool_root, &splice_act, &pool_hg, &pool_bundle) {
        CascadeOutcome::Transitioned {
            child_id,
            splice_node_id,
            ..
        } => {
            let sp_id = splice_node_id.expect("Level-3 CallbackSplice node must be materialized");
            assert_eq!(pool_tree.node(sp_id).level.level_number(), 3);
            assert!(matches!(pool_tree.node(sp_id).level, StateLevel::Splice(_)));
            let (sealed_id, _) = pool_tree
                .commit_tx(child_id, 0, 0, &pool_hg, &pool_bundle)
                .expect("atomic splice CommitTx must succeed");
            let mut db = pool_tree.world_db_at(sealed_id);
            // Reentrant splice withdraws 0.5 ETH twice across the coalition (`callback_addr` + `router_addr` = 1.0 ETH total)!
            let coalition_payout = db.eth_balance(pool_tree.config.callback_addr)
                + db.eth_balance(pool_tree.config.router_addr);
            assert_eq!(
                coalition_payout,
                U256::from(1_000_000_000_000_000_000u128)
            );
        }
        other => panic!("expected CallbackSplice transition, got {other:?}"),
    }

    let pool_res = fuzz_bundle(&pool_bundle, pool_base, None, &fcfg);
    let pool_win = pool_res
        .winning_path
        .expect("Day-0 fuzzer must discover callback splice winning path");
    assert!(matches!(
        judge_econ(&pool_win.oracle_valuation, &pool_win.witness_trace),
        Verdict::Confirmed { .. }
    ));
}

#[test]
fn test_depth_ge2_her_online_training_and_pillar1_warmstart() {
    let vault_addr = Address::from([0x51; 20]);
    let code = build_multistep_gated_vault();
    let bundle = build_bundle(&[(vault_addr, code.clone())]);
    let hg = LepHypergraph::from_bundle(&bundle);

    let fcfg = FuzzerConfig {
        max_episodes: 4,
        max_horizon: 5,
        ..FuzzerConfig::default()
    };
    let base = BaseState::build(
        &[],
        &BTreeMap::new(),
        &[Deployment {
            address: vault_addr,
            runtime: code,
            balance: U256::from(2_000_000_000_000_000_000u128),
        }],
        &[(
            fcfg.state_tree.actor_eoa,
            U256::from(1_000_000_000_000_000_000u128),
        )],
        Arc::new(BytecodeCache::new()),
        None,
    );

    // Verify `compute_depth1_unsat_cones` identifies the depth-1 UNSAT frontier guards (`SLOAD(0) != 0`, `SLOAD(1) != 0`).
    let probe_tree = StateTree::new(base.clone(), &bundle, &hg, fcfg.state_tree.clone());
    let cones = compute_depth1_unsat_cones(&hg, &bundle, &probe_tree);
    assert!(
        !cones.is_empty(),
        "stage_two and release_funds frontier guards must be provably UNSAT at depth 1 from W_0"
    );

    // 1. Pillar-1 trajectory warm-start behavior cloning:
    let mut mpnn = RelMpnn::new(42);
    let mut optimizer = AdamWOptimizer::new(AdamWConfig {
        lr: 1e-3,
        ..AdamWConfig::default()
    });
    let p1_json = serde_json::json!([
        {"kind": "call", "contract": 0, "selector": "0x11111111"},
        {"kind": "call", "contract": 0, "selector": "0x22222222"},
        {"kind": "call", "contract": 0, "selector": "0x33333333"}
    ]);
    let p1_steps = parse_pillar1_witness_json(&p1_json);
    assert_eq!(p1_steps.len(), 3);

    let ws_rep = warmstart_pillar1_on_bundle(&bundle, &p1_steps, &mut mpnn, &mut optimizer, 6);
    assert_eq!(ws_rep.matched_steps, 3);
    assert!(
        ws_rep.final_loss < ws_rep.initial_loss,
        "Pillar-1 BC warm-start loss must strictly decrease ({} -> {})",
        ws_rep.initial_loss,
        ws_rep.final_loss
    );

    // 2. Online closed-loop Gumbel-PUCT + Depth>=2 HER episode collection & AdamW step:
    let mut online_mpnn = RelMpnn::new(77);
    let mut online_opt = AdamWOptimizer::new(AdamWConfig {
        lr: 1e-3,
        ..AdamWConfig::default()
    });
    let mut her_buf = HerReplayBuffer::new(HerConfig::default());

    let train_rep = train_step_on_bundle(
        &bundle,
        base,
        101,
        &mut online_mpnn,
        &mut online_opt,
        &mut her_buf,
        &fcfg,
        8,
        5,
    );

    assert!(train_rep.episodes_collected >= 1);
    assert!(!her_buf.is_empty());
    assert!(
        train_rep.ingest_stats.her_samples > 0 || train_rep.econ_wins > 0,
        "online rollout must collect Depth>=2 causal HER samples or economic win tuples"
    );
    assert!(train_rep.samples_trained > 0);
    assert!(
        train_rep.final_loss <= train_rep.initial_loss,
        "online AdamW update must reduce batch loss ({} -> {})",
        train_rep.initial_loss,
        train_rep.final_loss
    );
}
