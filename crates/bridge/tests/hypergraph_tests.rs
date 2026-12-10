use std::path::Path;

use alloy_primitives::U256;
use loom_evm::reason::rounding::RoundingDir;
use loom_fuzz_bridge::{
    saturate_tier0_domains, AnalysisBundle, CausalGoal, ConcreteStateSnapshot, ContractInput,
    DivSignRegime, LepHypergraph, LepStateQuotient, SlotFamilyKind, HYPERGRAPH_FEATURE_DIM,
    NODE_TYPE_CALL_SITE, NODE_TYPE_FRONTIER_GUARD, NODE_TYPE_MORPHISM, NODE_TYPE_SLOT_FAMILY,
    UNREACHABLE_HOP,
};

// ---------------------------------------------------------------------------
// Minimal EVM Runtime Bytecode Assembler Helpers (for deterministic unit tests)
// ---------------------------------------------------------------------------

struct EvmAsm {
    code: Vec<u8>,
    patches: Vec<(usize, String)>,
    labels: std::collections::BTreeMap<String, usize>,
}

impl EvmAsm {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            patches: Vec::new(),
            labels: std::collections::BTreeMap::new(),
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

    /// Standard 4-byte selector dispatcher: pushes `calldataload(0) >> 224` and dispatches.
    fn dispatch(&mut self, routes: &[([u8; 4], &str)]) -> &mut Self {
        // PUSH1 0, CALLDATALOAD, PUSH1 224, SHR
        self.push1(0).op(0x35).push1(0xe0).op(0x1c);
        for &(sel, lbl) in routes {
            // DUP1, PUSH4 sel, EQ, PUSH2 lbl, JUMPI
            self.op(0x80).push4(sel).op(0x14).push_label(lbl).op(0x57);
        }
        // Revert default: PUSH1 0, PUSH1 0, REVERT
        self.push1(0).push1(0).op(0xfd);
        self
    }
}

/// Builds a 4-function multi-step causal-chain contract:
/// - `0x11111111` (`arm`): `SSTORE(0, 1); STOP`
/// - `0x22222222` (`fund`): `require(SLOAD(0) != 0); SSTORE(1, calldata[4]); STOP`
/// - `0x33333333` (`drain`): `require(SLOAD(1) != 0); CALL(gas, caller, 1000, 0, 0, 0, 0); STOP`
/// - `0x44444444` (`unrelated`): `SSTORE(99, 42); STOP`
fn build_causal_chain_bytecode() -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0x11, 0x11, 0x11, 0x11], "arm"),
        ([0x22, 0x22, 0x22, 0x22], "fund"),
        ([0x33, 0x33, 0x33, 0x33], "drain"),
        ([0x44, 0x44, 0x44, 0x44], "unrelated"),
    ]);

    // arm: SSTORE(0, 1); STOP
    a.label("arm").push1(1).push1(0).op(0x55).op(0x00);

    // fund: if SLOAD(0) == 0 revert; SSTORE(1, calldataload(4)); STOP
    a.label("fund")
        .push1(0)
        .op(0x54) // SLOAD(0)
        .op(0x15) // ISZERO
        .push_label("revert_blk")
        .op(0x57) // JUMPI
        .push1(4)
        .op(0x35) // CALLDATALOAD(4)
        .push1(1)
        .op(0x55) // SSTORE(1, x)
        .op(0x00);

    // drain: if SLOAD(1) == 0 revert; CALL(gas, caller, 1000, 0, 0, 0, 0); STOP
    a.label("drain")
        .push1(1)
        .op(0x54) // SLOAD(1)
        .op(0x15) // ISZERO
        .push_label("revert_blk")
        .op(0x57) // JUMPI
        .push1(0) // retSize
        .push1(0) // retOffset
        .push1(0) // argSize
        .push1(0) // argOffset
        .push2(1000) // value = 1000 wei
        .op(0x33) // CALLER
        .op(0x5a) // GAS
        .op(0xf1) // CALL
        .op(0x50) // POP
        .op(0x00); // STOP

    // unrelated: SSTORE(99, 42); STOP
    a.label("unrelated").push1(42).push1(99).op(0x55).op(0x00);

    // revert_blk: REVERT(0, 0)
    a.label("revert_blk").push1(0).push1(0).op(0xfd);

    a.finish()
}

/// Builds a vault-like arithmetic contract with:
/// - `0x55555555` (`convert`):
///   `require(SLOAD(0) == 1);`
///   `require(x > 0);`
///   `require(x <= SLOAD(1));`
///   `q_floor = (x * SLOAD(2)) / SLOAD(3);`
///   `q_ceil  = ((x * SLOAD(2)) + (SLOAD(3) - 1)) / SLOAD(3);`
///   `SSTORE(10, q_floor); SSTORE(11, q_ceil); STOP`
/// - `0x66666666` (`bind_key`):
///   `require(calldata[4] == SLOAD(4)); STOP`
fn build_div_and_tier0_bytecode() -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0x55, 0x55, 0x55, 0x55], "convert"),
        ([0x66, 0x66, 0x66, 0x66], "bind_key"),
    ]);

    a.label("convert")
        // require(SLOAD(0) == 1) -> if SLOAD(0) != 1 revert
        .push1(0)
        .op(0x54)
        .push1(1)
        .op(0x14) // EQ
        .op(0x15) // ISZERO
        .push_label("rev")
        .op(0x57)
        // require(x > 0) -> if x == 0 revert
        .push1(4)
        .op(0x35) // x = calldataload(4)
        .op(0x15) // ISZERO
        .push_label("rev")
        .op(0x57)
        // require(x <= SLOAD(1)) -> if SLOAD(1) < x revert  (LT(SLOAD(1), x) => top=SLOAD(1), second=x)
        .push1(4)
        .op(0x35) // x
        .push1(1)
        .op(0x54) // SLOAD(1)
        .op(0x10) // LT(SLOAD(1), x)
        .push_label("rev")
        .op(0x57)
        // q_floor = (x * SLOAD(2)) / SLOAD(3)
        // EVM DIV pops a (top), b (second) -> a / b. So push b=SLOAD(3), then a=x*SLOAD(2).
        .push1(3)
        .op(0x54) // den = SLOAD(3)
        .push1(2)
        .op(0x54) // SLOAD(2)
        .push1(4)
        .op(0x35) // x
        .op(0x02) // MUL -> x * SLOAD(2)
        .op(0x04) // DIV -> (x * SLOAD(2)) / SLOAD(3)
        .push1(10)
        .op(0x55) // SSTORE(10, q_floor)
        // q_ceil = ((x * SLOAD(2)) + (SLOAD(3) - 1)) / SLOAD(3)
        .push1(3)
        .op(0x54) // den = SLOAD(3)
        .push1(1)
        .push1(3)
        .op(0x54)
        .op(0x03) // SUB(SLOAD(3), 1)
        .push1(2)
        .op(0x54)
        .push1(4)
        .op(0x35)
        .op(0x02) // x * SLOAD(2)
        .op(0x01) // ADD
        .op(0x04) // DIV
        .push1(11)
        .op(0x55) // SSTORE(11, q_ceil)
        .op(0x00); // STOP

    // bind_key: require(calldata[4] == SLOAD(4)); STOP
    a.label("bind_key")
        .push1(4)
        .op(0x35) // x
        .push1(4)
        .op(0x54) // SLOAD(4)
        .op(0x14) // EQ
        .op(0x15) // ISZERO
        .push_label("rev")
        .op(0x57)
        .op(0x00);

    a.label("rev").push1(0).push1(0).op(0xfd);
    a.finish()
}

/// Builds a reentrancy + torn-return contract (unprotected):
/// - `0x77777777` (`withdraw_to(address)`): CALL(gas, calldata[4], 100 wei, 0..0), then SSTORE(0, 0)
/// - `0x88888888` (`get_val()`): MSTORE(0, SLOAD(0)); RETURN(0, 32)
fn build_reentrant_torn_bytecode() -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.dispatch(&[
        ([0x77, 0x77, 0x77, 0x77], "withdraw_to"),
        ([0x88, 0x88, 0x88, 0x88], "get_val"),
    ]);

    a.label("withdraw_to")
        .push1(0) // retSize
        .push1(0) // retOff
        .push1(0) // argSize
        .push1(0) // argOff
        .push1(100) // value = 100
        .push1(4)
        .op(0x35) // target = calldata[4] (x-tainted!)
        .op(0x5a) // GAS
        .op(0xf1) // CALL
        .op(0x50) // POP
        .push1(0)
        .push1(0)
        .op(0x55) // post-call SSTORE(0, 0)
        .op(0x00);

    a.label("get_val")
        .push1(0)
        .op(0x54) // SLOAD(0)
        .push1(0)
        .op(0x52) // MSTORE(0, val)
        .push1(32)
        .push1(0)
        .op(0xf3); // RETURN(0, 32)

    a.finish()
}

/// Builds an EIP-1153 `TSTORE`/`TLOAD`-locked contract:
/// - `0x99999999` (`locked_call`):
///   `require(TLOAD(0) == 0); TSTORE(0, 1); CALL(gas, caller, 100, 0..0); TSTORE(0, 0); STOP`
fn build_tstore_locked_bytecode() -> Vec<u8> {
    let mut a = EvmAsm::new();
    a.dispatch(&[([0x99, 0x99, 0x99, 0x99], "locked_call")]);

    a.label("locked_call")
        .push1(0)
        .op(0x5c) // TLOAD(0)
        .push_label("rev")
        .op(0x57) // if TLOAD(0) != 0 revert
        .push1(1)
        .push1(0)
        .op(0x5d) // TSTORE(0, 1)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(0)
        .push1(100)
        .op(0x33) // CALLER
        .op(0x5a) // GAS
        .op(0xf1) // CALL
        .op(0x50)
        .push1(0)
        .push1(0)
        .op(0x5d) // TSTORE(0, 0)
        .op(0x00);

    a.label("rev").push1(0).push1(0).op(0xfd);
    a.finish()
}

#[test]
fn hypergraph_causal_chain_bfs_and_static_features() {
    let code = build_causal_chain_bytecode();
    let bundle = AnalysisBundle::from_runtime_bytes(code).expect("analyze causal chain bytecode");
    let hg = LepHypergraph::from_bundle(&bundle);

    assert_eq!(hg.contract_count, 1);
    assert!(
        hg.morphisms.len() >= 4,
        "expected >=4 morphisms, got {}",
        hg.morphisms.len()
    );

    let find_m = |sel: [u8; 4]| -> usize {
        hg.morphisms
            .iter()
            .position(|m| m.selector == sel)
            .unwrap_or_else(|| panic!("missing morphism for selector {sel:02x?}"))
    };

    let m_arm = find_m([0x11, 0x11, 0x11, 0x11]);
    let m_fund = find_m([0x22, 0x22, 0x22, 0x22]);
    let m_drain = find_m([0x33, 0x33, 0x33, 0x33]);
    let m_unrel = find_m([0x44, 0x44, 0x44, 0x44]);

    assert!(hg.morphisms[m_drain].touches_value_or_balance);
    assert!(!hg.morphisms[m_arm].touches_value_or_balance);
    assert!(!hg.morphisms[m_fund].touches_value_or_balance);
    assert!(!hg.morphisms[m_unrel].touches_value_or_balance);

    // Day-0 parameter-free reverse multi-source BFS on CausalGoal::Econ:
    // drain (0) <-writes slot 1- fund (1) <-writes slot 0- arm (2); unrelated -> UNREACHABLE_HOP.
    let econ_dists = hg.shortest_causal_hop_distances(&CausalGoal::Econ);
    assert_eq!(econ_dists.len(), hg.morphisms.len());
    assert_eq!(econ_dists[m_drain], 0, "drain must be at hop 0");
    assert_eq!(econ_dists[m_fund], 1, "fund writes slot 1 read by drain -> hop 1");
    assert_eq!(econ_dists[m_arm], 2, "arm writes slot 0 read by fund -> hop 2");
    assert_eq!(
        econ_dists[m_unrel], UNREACHABLE_HOP,
        "unrelated morphism must be unreachable"
    );

    // CausalGoal::Guard targeting drain's storage-reading frontier guard.
    let drain_guard = hg.morphisms[m_drain]
        .frontier_guards
        .iter()
        .copied()
        .find(|&gid| !hg.frontier_guards[gid as usize].read_slots.is_empty())
        .expect("drain should have a storage-reading frontier guard");
    let guard_dists = hg.shortest_causal_hop_distances(&CausalGoal::Guard(drain_guard));
    assert_eq!(guard_dists[m_fund], 1, "fund directly unlocks drain guard");
    assert_eq!(guard_dists[m_arm], 2, "arm is 2 hops from drain guard");
    assert_eq!(guard_dists[m_unrel], UNREACHABLE_HOP);

    // Verify compile-once static_node_features shape and invariants.
    let (node_types, features, edges) = hg.static_node_features();
    let total = hg.total_nodes();
    assert_eq!(node_types.len(), total);
    assert_eq!(features.len(), total);
    for (i, &nt) in node_types.iter().enumerate() {
        assert!(nt <= NODE_TYPE_FRONTIER_GUARD);
        assert_eq!(features[i].len(), HYPERGRAPH_FEATURE_DIM);
        assert!(features[i].iter().all(|v| v.is_finite()));
        assert_eq!(features[i][nt as usize], 1.0);
    }
    assert!(!edges.is_empty());
    for &(src, dst, rel) in &edges {
        assert!((src as usize) < total);
        assert!((dst as usize) < total);
        assert!(rel < 6, "edge relation {rel} out of [0, 6)");
    }
    // Check type counts match arenas.
    assert_eq!(
        node_types.iter().filter(|&&t| t == NODE_TYPE_MORPHISM).count(),
        hg.morphisms.len()
    );
    assert_eq!(
        node_types
            .iter()
            .filter(|&&t| t == NODE_TYPE_SLOT_FAMILY)
            .count(),
        hg.slot_families.len()
    );
    assert_eq!(
        node_types
            .iter()
            .filter(|&&t| t == NODE_TYPE_CALL_SITE)
            .count(),
        hg.call_sites.len()
    );
    assert_eq!(
        node_types
            .iter()
            .filter(|&&t| t == NODE_TYPE_FRONTIER_GUARD)
            .count(),
        hg.frontier_guards.len()
    );
}

#[test]
fn lep_state_quotient_incremental_parity_div_regimes_and_tier0_saturation() {
    let code = build_div_and_tier0_bytecode();
    let bundle = AnalysisBundle::from_runtime_bytes(code).expect("analyze div/tier0 bytecode");
    let hg = LepHypergraph::from_bundle(&bundle);

    // Verify Floor and Ceil DivTermSpecs were both classified by `loom_evm::reason::rounding`.
    let has_floor = hg
        .div_terms
        .iter()
        .any(|d| d.rounding_dir == RoundingDir::Floor);
    let has_ceil = hg
        .div_terms
        .iter()
        .any(|d| d.rounding_dir == RoundingDir::Ceil);
    assert!(
        has_floor,
        "expected Floor DivTermSpec in {:?}",
        hg.div_terms
    );
    assert!(has_ceil, "expected Ceil DivTermSpec in {:?}", hg.div_terms);

    let floor_idx = hg
        .div_terms
        .iter()
        .position(|d| d.rounding_dir == RoundingDir::Floor)
        .unwrap();

    // Test all 4 DivSignRegime transitions (Zero -> Lt1 -> Eq1 -> Gt1) and verify
    // incremental `update_incremental` matches `evaluate_full` bit-for-bit!
    let mut state = ConcreteStateSnapshot::default();
    state.set_storage(0, U256::from(0u64), U256::from(0u64));
    state.set_storage(0, U256::from(1u64), U256::from(500u64));
    state.set_storage(0, U256::from(2u64), U256::from(0u64));
    state.set_storage(0, U256::from(3u64), U256::from(200u64));

    let q0 = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
    assert_eq!(q0.div_regimes[floor_idx], DivSignRegime::Zero);
    assert_eq!(q0.div_ratios[floor_idx], 0.0);

    // Mutate slot 0 -> 1 (unlocks guard) and slot 2 -> 100 (100 / 200 = 0.5 -> Lt1).
    state.set_storage(0, U256::from(0u64), U256::from(1u64));
    state.set_storage(0, U256::from(2u64), U256::from(100u64));
    let (q1_inc, summary1) = q0.update_incremental(
        &hg,
        &bundle,
        &state,
        &[
            (0, U256::from(0u64), false),
            (0, U256::from(2u64), false),
        ],
    );
    let q1_full = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
    assert_eq!(q1_inc, q1_full, "incremental must match full evaluation bit-for-bit");
    assert!(!summary1.flipped_guards.is_empty(), "unlocking slot 0 must flip guard");
    assert_ne!(q0.robdd_cofactor_hash, q1_inc.robdd_cofactor_hash);
    assert_eq!(q1_inc.div_regimes[floor_idx], DivSignRegime::Lt1);
    assert!((q1_inc.div_ratios[floor_idx] - 0.5).abs() < 1e-9);

    // Mutate slot 2 -> 200 (200 / 200 = 1.0 -> Eq1).
    state.set_storage(0, U256::from(2u64), U256::from(200u64));
    let (q2_inc, summary2) =
        q1_inc.update_incremental(&hg, &bundle, &state, &[(0, U256::from(2u64), false)]);
    let q2_full = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
    assert_eq!(q2_inc, q2_full);
    assert!(summary2.changed_divs.contains(&(floor_idx as u32)));
    assert_eq!(q2_inc.div_regimes[floor_idx], DivSignRegime::Eq1);
    assert!((q2_inc.div_ratios[floor_idx] - 1.0).abs() < 1e-9);

    // Mutate slot 2 -> 500 (500 / 200 = 2.5 -> Gt1).
    state.set_storage(0, U256::from(2u64), U256::from(500u64));
    let (q3_inc, _) =
        q2_inc.update_incremental(&hg, &bundle, &state, &[(0, U256::from(2u64), false)]);
    let q3_full = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
    assert_eq!(q3_inc, q3_full);
    assert_eq!(q3_inc.div_regimes[floor_idx], DivSignRegime::Gt1);
    assert!((q3_inc.div_ratios[floor_idx] - 2.5).abs() < 1e-9);

    // Tier-0 saturation on `convert` (0x55555555):
    let m_convert = hg
        .morphisms
        .iter()
        .position(|m| m.selector == [0x55, 0x55, 0x55, 0x55])
        .expect("convert morphism") as u32;

    // 1. When slot 0 == 0 -> UNSAT!
    let mut unsat_state = state.clone();
    unsat_state.set_storage(0, U256::from(0u64), U256::from(0u64));
    let dom_unsat = saturate_tier0_domains(&hg, &bundle, m_convert, &unsat_state, &[]);
    assert!(dom_unsat.is_unsat, "slot 0 == 0 must prove UNSAT in Tier-0");
    assert!(dom_unsat.kink_seeds.is_empty());

    // 2. When slot 0 == 1, slot 1 == 500, slot 3 (den) == 200 -> SAT with [1, 500] and den±1 kinks!
    let dom_sat = saturate_tier0_domains(&hg, &bundle, m_convert, &state, &[]);
    assert!(!dom_sat.is_unsat, "slot 0 == 1 must be SAT in Tier-0");
    assert!(!dom_sat.param_bounds.is_empty());
    let p0 = &dom_sat.param_bounds[0];
    assert_eq!(p0.min, U256::from(1u64), "x > 0 -> min == 1");
    assert_eq!(p0.max, U256::from(500u64), "x <= SLOAD(1)=500 -> max == 500");

    let seed_x0: Vec<U256> = dom_sat.kink_seeds.iter().map(|v| v[0]).collect();
    assert!(
        seed_x0.contains(&U256::from(199u64))
            && seed_x0.contains(&U256::from(200u64))
            && seed_x0.contains(&U256::from(201u64)),
        "expected RoundingDir kink coordinates (den-1=199, den=200, den+1=201) in {seed_x0:?}"
    );

    // 3. `DstClosure` register unification on `bind_key` (0x66666666):
    let m_bind = hg
        .morphisms
        .iter()
        .position(|m| m.selector == [0x66, 0x66, 0x66, 0x66])
        .expect("bind_key morphism") as u32;
    let secret = U256::from(0xdead_beef_u64);
    state.set_storage(0, U256::from(4u64), secret);
    let dom_bind = saturate_tier0_domains(&hg, &bundle, m_bind, &state, &[(7, secret)]);
    assert!(!dom_bind.is_unsat);
    assert_eq!(dom_bind.param_bounds[0].exact, Some(secret));
    assert!(
        dom_bind.register_bindings.contains(&(0, 7)),
        "expected DstClosure register binding (0, 7), got {:?}",
        dom_bind.register_bindings
    );
}

#[test]
fn call_site_reentrancy_torn_return_tstore_and_x_taint() {
    // 1. Unprotected call with post-call SSTORE(0, 0) & view returning SLOAD(0).
    let code_vuln = build_reentrant_torn_bytecode();
    let bundle_vuln = AnalysisBundle::from_runtime_bytes(code_vuln).expect("analyze reentrant");
    let hg_vuln = LepHypergraph::from_bundle(&bundle_vuln);

    assert_eq!(hg_vuln.call_sites.len(), 1);
    let cs = &hg_vuln.call_sites[0];
    assert!(!cs.is_sharded_target);
    assert!(cs.args_x_tainted, "call target comes from calldata[4] -> x-tainted");
    assert!(cs.reentrant_feasible, "no pre-call lock -> reentrant_feasible");
    assert!(cs.torn_return, "post-call write to slot 0 read by get_val -> torn_return");
    assert!(
        cs.post_writes
            .iter()
            .any(|sf| hg_vuln.slot_families[sf.0 as usize].kind == SlotFamilyKind::Scalar(U256::ZERO)),
        "expected post_writes to contain Scalar(0)"
    );

    // 2. EIP-1153 TSTORE/TLOAD reentrancy lock.
    let code_locked = build_tstore_locked_bytecode();
    let bundle_locked =
        AnalysisBundle::from_runtime_bytes(code_locked).expect("analyze tstore locked");
    let hg_locked = LepHypergraph::from_bundle(&bundle_locked);

    assert!(
        hg_locked
            .slot_families
            .iter()
            .any(|sf| sf.kind == SlotFamilyKind::Transient(U256::ZERO)),
        "expected SlotFamilyKind::Transient(0) in {:?}",
        hg_locked.slot_families
    );
    assert_eq!(hg_locked.call_sites.len(), 1);
    assert!(
        !hg_locked.call_sites[0].reentrant_feasible,
        "TSTORE(0, 1) before CALL must refute TLOAD(0) == 0 -> reentrant_feasible == false"
    );
}

#[test]
fn trv_like_fixture_hypergraph_and_tier0() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/trv-like/TrvLikeRouter.bin-runtime");
    if !path.exists() {
        return;
    }
    let bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load TrvLikeRouter");
    let hg = LepHypergraph::from_bundle(&bundle);
    assert!(!hg.morphisms.is_empty());
    assert!(!hg.call_sites.is_empty());

    let (types, feats, edges) = hg.static_node_features();
    assert_eq!(types.len(), hg.total_nodes());
    assert_eq!(feats.len(), hg.total_nodes());
    assert!(!edges.is_empty());

    let dists = hg.shortest_causal_hop_distances(&CausalGoal::Econ);
    assert_eq!(dists.len(), hg.morphisms.len());
    assert!(dists.iter().any(|&d| d == 0));

    let state = ConcreteStateSnapshot::default();
    let q = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
    assert_eq!(q.div_regimes.len(), hg.div_terms.len());
    assert_eq!(q.div_ratios.len(), hg.div_terms.len());

    for m in &hg.morphisms {
        let dom = saturate_tier0_domains(&hg, &bundle, m.id, &state, &[]);
        assert_eq!(dom.morphism_id, m.id);
    }
}

#[test]
fn real_corpus_lep_shards_smoke_and_incremental_parity() {
    let lep_dir = Path::new("/home/stl/loom/harvest/v04_corpus/lep_cache");
    if !lep_dir.is_dir() {
        eprintln!("skipping real shard test: {} absent", lep_dir.display());
        return;
    }

    let mut lep_paths: Vec<_> = std::fs::read_dir(lep_dir)
        .expect("read lep_cache")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("lep"))
        .collect();
    lep_paths.sort();

    if lep_paths.is_empty() {
        eprintln!("skipping real shard test: no .lep files found");
        return;
    }

    let mut tested = 0usize;
    for path in lep_paths.into_iter().take(5) {
        let Ok(bundle) = AnalysisBundle::load_with_lep_cache(
            vec![ContractInput::from_lep_path(&path)],
            Vec::new(),
            Some(lep_dir),
        ) else {
            continue;
        };
        let hg = LepHypergraph::from_bundle(&bundle);
        assert_eq!(hg.contract_count, 1);

        // 1. Static features invariant check.
        let (node_types, features, edges) = hg.static_node_features();
        let total = hg.total_nodes();
        assert_eq!(node_types.len(), total);
        assert_eq!(features.len(), total);
        assert!(features.iter().all(|row| row.iter().all(|v| v.is_finite())));
        assert!(edges
            .iter()
            .all(|&(s, d, r)| (s as usize) < total && (d as usize) < total && r < 6));

        // 2. Day-0 BFS runs cleanly.
        let econ_dists = hg.shortest_causal_hop_distances(&CausalGoal::Econ);
        assert_eq!(econ_dists.len(), hg.morphisms.len());

        // 3. Full vs incremental LepStateQuotient parity under concrete storage mutations.
        let mut state = ConcreteStateSnapshot::default();
        let q0 = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
        assert_eq!(q0.div_regimes.len(), hg.div_terms.len());

        let mut dirty = Vec::new();
        for sf in hg.slot_families.iter().take(8) {
            match sf.kind {
                SlotFamilyKind::Scalar(slot) => {
                    state.set_storage(0, slot, U256::from(1000u64));
                    dirty.push((0u32, slot, false));
                }
                SlotFamilyKind::Transient(slot) => {
                    state.set_transient(0, slot, U256::from(1u64));
                    dirty.push((0u32, slot, true));
                }
                _ => {}
            }
        }
        let (q1_inc, _) = q0.update_incremental(&hg, &bundle, &state, &dirty);
        let q1_full = LepStateQuotient::evaluate_full(&hg, &bundle, &state);
        assert_eq!(
            q1_inc, q1_full,
            "incremental parity mismatch on shard {}",
            path.display()
        );

        // 4. Tier-0 ReducedProduct saturation runs cleanly across sample morphisms.
        for m in hg.morphisms.iter().take(8) {
            let dom = saturate_tier0_domains(&hg, &bundle, m.id, &state, &[]);
            assert_eq!(dom.morphism_id, m.id);
        }

        tested += 1;
    }

    assert!(tested > 0, "expected to test at least 1 real .lep shard");
}
