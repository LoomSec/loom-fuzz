use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use loom_evm::ep::model::EffectKind;
use loom_evm::term::model::{BinaryOp, CopySource, MemoryChain, StorageChain, Term, UnaryOp};
use loom_evm::word::Word;
use loom_fuzz_bridge::{
    analyze_guards_with_reduced_product, analyze_hit_feasibility, build_intercontract_callgraph,
    decompile_entry_abi, detect_bundle, discover_topology, eval_bytes, eval_guard, eval_word,
    export_bundle_graph, extract_contract_dictionary, extract_contract_operators,
    extract_hit_guard_slots, parse_abi_signature, parse_eip1167_target, reachable_entries,
    recover_contract_abis, word_from_address, AbiType, AnalysisBundle, BridgeError, CallEdgeKind,
    ConcreteCallResponse, ConcreteEnv, ContractInput, DetectOptions, DiscoverySource,
    ExportEdgeKind, ExportNodeKind, FuzzAnalysis, GraphExportOptions, GuardConstraint, HitFilter,
    RawDepGraph, SlotRoot, StateFetcher, TopologyConfig, VulnFamily, EIP1967_BEACON_SLOT,
    EIP1967_IMPL_SLOT, GRAPH_EXPORT_SCHEMA, NODE_FEATURE_DIM, SEL_FACET_ADDRESSES,
    SEL_IMPLEMENTATION,
};
use tiny_keccak::{Hasher, Keccak};

fn fixture_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(rel)
}

fn selector_of(sig: &str) -> [u8; 4] {
    let mut h = Keccak::v256();
    h.update(sig.as_bytes());
    let mut out = [0u8; 32];
    h.finalize(&mut out);
    [out[0], out[1], out[2], out[3]]
}

#[test]
fn load_raw_bytecode_and_lep_roundtrip_parity() {
    let path = fixture_path("trv-like/TrvLikeRouter.bin-runtime");
    let raw_bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load raw bytecode");
    assert_eq!(raw_bundle.contracts.len(), 1);
    let unit = &raw_bundle.contracts[0];
    assert!(!unit.runtime_code().is_empty());
    assert!(!unit.cfg.as_ref().expect("cold cfg").functions.is_empty());
    assert!(!unit.icfg.functions.is_empty());
    assert!(!unit.icfg.jumpdests.is_empty());

    // Round-trip through deterministic LOOMEP (.lep) binary shard.
    let lep_bytes = unit.to_lep_bytes().expect("write .lep shard");
    assert_eq!(&lep_bytes[..8], b"LOOMEP\0\0");

    let lep_bundle = AnalysisBundle::from_lep_bytes(lep_bytes).expect("read .lep shard");
    let lep_unit = &lep_bundle.contracts[0];
    assert_eq!(unit.codehash, lep_unit.codehash);
    assert_eq!(unit.runtime_code(), lep_unit.runtime_code());
    assert_eq!(
        unit.program.entries().keys().collect::<Vec<_>>(),
        lep_unit.program.entries().keys().collect::<Vec<_>>()
    );
    assert_eq!(unit.icfg, lep_unit.icfg);
}

/// LoomQL pack expressing the TRV bare-calldata forwarding class against `loom-evm v0.21.0`
/// (`public_entry` + `state_changing_call` + dynamic calldata input without fixed 4-byte selector
/// + no `caller_checked` guard). Note: `loom-evm v0.21.0` `FeasiblePostDom` soundly recognizes
/// `require(ok)` on `TrvLikeRouter` and `GuardBoundaryRouter`, eliminating `v0.20`'s `UncheckedCall` FP.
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

#[test]
fn trv_like_detection_raw_dep_and_abi() {
    let path = fixture_path("trv-like/TrvLikeRouter.bin-runtime");
    let bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load trv-like");

    // 1. Run LoomQL detection across built-in packs + TRV bare-calldata forwarding query.
    // In `loom-evm v0.21.0`, `FeasiblePostDom` recognizes `require(ok)` (0 `UncheckedCall` FP),
    // while `TRV_BARE_FORWARD_LQ` pinpoints `forwardRequest` as `VulnFamily::ArbitraryCall`.
    let mut opts = DetectOptions::with_families(vec![
        VulnFamily::UncheckedCall,
        VulnFamily::ArbitraryCall,
        VulnFamily::AccessControl,
    ]);
    opts.custom_pack_sources
        .push(("trv_bare_forward.lq".into(), TRV_BARE_FORWARD_LQ.into()));
    let analysis = FuzzAnalysis::analyze(bundle, &opts).expect("FuzzAnalysis::analyze");

    let fwd_sel = selector_of("forwardRequest(address,bytes)");
    let reg_sel = selector_of("registerService(address)");

    assert!(
        !analysis
            .detection
            .hits
            .iter()
            .any(|h| h.family == VulnFamily::UncheckedCall),
        "loom-evm v0.21.0 FeasiblePostDom must not emit UncheckedCall FP on require(ok)"
    );

    let call_hits: Vec<_> = analysis
        .detection
        .hits
        .iter()
        .filter(|h| h.family == VulnFamily::ArbitraryCall && h.selector == Some(fwd_sel))
        .collect();
    assert!(
        !call_hits.is_empty(),
        "expected ArbitraryCall hit on forwardRequest, got hits: {:?}",
        analysis.detection.hits
    );
    let hit = call_hits[0];
    assert!(hit.target.pc > 0, "target PC must be non-zero");
    assert_eq!(hit.target.effect_kind, Some(EffectKind::Call));
    assert!(
        hit.target.effect_args.contains_key("target"),
        "Call effect must expose target term"
    );
    assert!(
        !hit.dominating_guards.is_empty(),
        "forwardRequest Call must have structured dominating guards"
    );

    // 2. Verify RawDepGraph: registerService writes mapping(slot 0), forwardRequest reads mapping(slot 0) in guard!
    let guard_slots = extract_hit_guard_slots(&analysis.bundle.contracts[0].program, hit);
    assert!(
        guard_slots
            .iter()
            .any(|s| matches!(s, SlotRoot::Mapping { root, depth: 1, .. } if *root == Word::ZERO.0)),
        "expected mapping slot 0 in forwardRequest guard_slots, got: {guard_slots:?}"
    );
    let slice = analysis
        .raw_deps
        .backward_slice(0, Some(fwd_sel), &guard_slots, 2);
    assert!(
        slice.contains(&Some(reg_sel)),
        "backward RAW slice for forwardRequest must find registerService ({reg_sel:02x?}), got: {slice:?}"
    );

    // 3. Verify ABI recovery: forwardRequest is payable, registerService is non-payable.
    let abis = &analysis.abis[0];
    let fwd_abi = abis.get(&Some(fwd_sel)).expect("forwardRequest ABI");
    assert!(fwd_abi.payable, "forwardRequest is payable");
    assert!(fwd_abi.head_width >= 64, "forwardRequest has 2 head words");

    let reg_abi = abis.get(&Some(reg_sel)).expect("registerService ABI");
    assert!(!reg_abi.payable, "registerService is non-payable");
    assert!(reg_abi.head_width >= 32);
}

#[test]
fn guard_boundary_reduced_product_seeding_and_dictionary() {
    let path = fixture_path("guard-boundary/GuardBoundaryRouter.bin-runtime");
    let bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load guard-boundary");
    let mut opts = DetectOptions::with_families(Vec::new());
    opts.custom_pack_sources
        .push(("trv_bare_forward.lq".into(), TRV_BARE_FORWARD_LQ.into()));
    let report = detect_bundle(&bundle, &opts).expect("detect guard-boundary");

    let fwd_sel = selector_of("forwardRequest(address,uint256,uint256,bytes)");
    let hit = report
        .hits
        .iter()
        .find(|h| h.selector == Some(fwd_sel))
        .expect("expected ArbitraryCall hit on GuardBoundaryRouter::forwardRequest");

    let abis = recover_contract_abis(&bundle.contracts[0].program);
    let plan = analyze_hit_feasibility(
        &bundle.contracts[0].program,
        hit,
        abis.get(&Some(fwd_sel)),
    );
    assert!(plan.feasible, "GuardBoundaryRouter::forwardRequest must be feasible");

    // `nonce == 0x42` is calldata word at offset 68 (4 + 32*2).
    let nonce_c = plan
        .word_constraints
        .get(&68)
        .expect("expected ReducedProduct constraint on nonce at offset 68");
    assert_eq!(
        nonce_c.exact,
        Some(Word::from_u64(0x42).0),
        "nonce must be solved exactly to 0x42"
    );

    // `amount < 1000` is calldata word at offset 36 (4 + 32*1) -> max <= 999.
    let amount_c = plan
        .word_constraints
        .get(&36)
        .expect("expected ReducedProduct constraint on amount at offset 36");
    assert!(
        Word(amount_c.max) <= Word::from_u64(999),
        "amount upper bound must be <= 999, got {:?}",
        Word(amount_c.max)
    );

    // Initial synthesized calldata must embed selector, amount < 1000, and nonce == 0x42!
    assert!(!plan.initial_calldata.is_empty());
    let seed0 = &plan.initial_calldata[0];
    assert_eq!(&seed0[..4], &fwd_sel);
    assert!(seed0.len() >= 100);
    let mut seed_amount = [0u8; 32];
    seed_amount.copy_from_slice(&seed0[36..68]);
    assert!(Word(seed_amount) < Word::from_u64(1000));
    let mut seed_nonce = [0u8; 32];
    seed_nonce.copy_from_slice(&seed0[68..100]);
    assert_eq!(Word(seed_nonce), Word::from_u64(0x42));

    // Contract dictionary must contain 0x42 and 1000.
    let dict = extract_contract_dictionary(&bundle.contracts[0].program);
    assert!(dict.words.contains(&Word::from_u64(0x42).0));
    assert!(dict.words.contains(&Word::from_u64(1000).0));
    assert!(dict.selectors.contains(&fwd_sel));
}

#[test]
fn reduced_product_prunes_unsat_guard_conjunctions() {
    let empty_graph = loom_evm::ep::graph::Graph::default();
    let x = Term::CalldataWord { offset: 4 };

    // Contradiction 1: x == 5 && x == 6
    let guards_eq_conflict = vec![
        GuardConstraint {
            guard_id: 1,
            pc: 10,
            cond: Term::binary(BinaryOp::Eq, x.clone(), Term::word(5)),
            polarity: true,
            rendered: "x == 5".into(),
        },
        GuardConstraint {
            guard_id: 2,
            pc: 20,
            cond: Term::binary(BinaryOp::Eq, x.clone(), Term::word(6)),
            polarity: true,
            rendered: "x == 6".into(),
        },
    ];
    let plan1 = analyze_guards_with_reduced_product(&empty_graph, None, &guards_eq_conflict, None);
    assert!(!plan1.feasible, "x == 5 && x == 6 must be pruned as UNSAT");
    assert!(plan1.initial_calldata.is_empty());

    // Contradiction 2: x < 10 && x >= 10
    let guards_range_conflict = vec![
        GuardConstraint {
            guard_id: 3,
            pc: 30,
            cond: Term::binary(BinaryOp::Lt, x.clone(), Term::word(10)),
            polarity: true,
            rendered: "x < 10".into(),
        },
        GuardConstraint {
            guard_id: 4,
            pc: 40,
            cond: Term::binary(BinaryOp::Ge, x.clone(), Term::word(10)),
            polarity: true,
            rendered: "x >= 10".into(),
        },
    ];
    let plan2 =
        analyze_guards_with_reduced_product(&empty_graph, None, &guards_range_conflict, None);
    assert!(!plan2.feasible, "x < 10 && x >= 10 must be pruned as UNSAT");

    // Contradiction 3: x == 0x42 && !(x == 0x42)
    let guards_neq_conflict = vec![
        GuardConstraint {
            guard_id: 5,
            pc: 50,
            cond: Term::binary(BinaryOp::Eq, x.clone(), Term::word(0x42)),
            polarity: true,
            rendered: "x == 0x42".into(),
        },
        GuardConstraint {
            guard_id: 6,
            pc: 60,
            cond: Term::binary(BinaryOp::Eq, x, Term::word(0x42)),
            polarity: false,
            rendered: "x != 0x42".into(),
        },
    ];
    let plan3 = analyze_guards_with_reduced_product(&empty_graph, None, &guards_neq_conflict, None);
    assert!(!plan3.feasible, "x == 0x42 && x != 0x42 must be pruned as UNSAT");
}

#[test]
fn sigdb_and_abi_signature_parsing() {
    // Embedded sigdb lookup for ERC-20 transfer(address,uint256) = 0xa9059cbb.
    let db = loom_evm::sigdb::default_db();
    let fns = db.functions(0xa905_9cbb);
    assert!(
        fns.contains(&"transfer(address,uint256)"),
        "embedded sigdb should resolve 0xa9059cbb, got: {fns:?}"
    );

    // Complex nested tuple/array signature parsing.
    let parsed = parse_abi_signature("swap(address,uint256,(address,bytes)[],bytes32[2])")
        .expect("parse complex signature");
    assert_eq!(parsed.len(), 4);
    assert_eq!(parsed[0], AbiType::Address);
    assert_eq!(parsed[1], AbiType::Uint(256));
    assert!(parsed[2].is_dynamic());
    assert!(!parsed[3].is_dynamic());
    assert_eq!(parsed[3].head_words(), 2);
}

#[test]
fn multi_contract_bundle_and_negative_control() {
    let minibank = fixture_path("simple/minibank/MiniBank.bin-runtime");
    let deputy = fixture_path("simple/deputy-vault/DeputyVault.bin-runtime");

    let addr0 = [0x11u8; 20];
    let addr1 = [0x22u8; 20];
    let bundle = AnalysisBundle::load(
        vec![
            ContractInput::from_runtime_hex_path(&minibank)
                .with_address(addr0)
                .with_role("minibank"),
            ContractInput::from_runtime_hex_path(&deputy)
                .with_address(addr1)
                .with_role("deputy_vault"),
        ],
        vec![(1, 0)],
    )
    .expect("load multi-contract bundle");

    assert_eq!(bundle.contracts.len(), 2);
    assert_eq!(bundle.contracts[0].address, addr0);
    assert_eq!(bundle.contracts[1].address, addr1);
    assert_eq!(bundle.links, vec![(1, 0)]);

    // MiniBank should have 0 ArbitraryCall hits, while DeputyVault (contract 1) has ArbitraryCall hits.
    let opts = DetectOptions::with_families(vec![VulnFamily::ArbitraryCall]);
    let report = detect_bundle(&bundle, &opts).expect("detect multi-contract");
    assert!(
        !report.hits.iter().any(|h| h.contract == 0),
        "MiniBank negative control should have 0 ArbitraryCall hits"
    );
    assert!(
        report.hits.iter().any(|h| h.contract == 1),
        "DeputyVault (contract 1) should have ArbitraryCall hits"
    );
}

#[test]
fn all_23_packs_execute_cleanly_in_process() {
    let trv_path = fixture_path("trv-like/TrvLikeRouter.bin-runtime");
    let dep_path = fixture_path("simple/deputy-vault/DeputyVault.bin-runtime");
    let bundle = AnalysisBundle::load(
        vec![
            ContractInput::from_runtime_hex_path(&trv_path)
                .with_address([0x11u8; 20])
                .with_role("trv_router"),
            ContractInput::from_runtime_hex_path(&dep_path)
                .with_address([0x22u8; 20])
                .with_role("deputy_vault"),
        ],
        Vec::new(),
    )
    .expect("load trv-like + deputy-vault");
    let report = detect_bundle(&bundle, &DetectOptions::default()).expect("run all 23 packs");
    assert!(!report.truncated);
    assert!(
        !report
            .hits
            .iter()
            .any(|h| h.contract == 0 && h.family == VulnFamily::UncheckedCall),
        "loom-evm v0.21.0 FeasiblePostDom must not flag require(ok) on TrvLikeRouter as UncheckedCall"
    );
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.contract == 1 && h.family == VulnFamily::ArbitraryCall),
        "all-23 pack run must include ArbitraryCall hit on DeputyVault"
    );
}

#[test]
fn concrete_term_evaluator_covers_storage_memory_keccak_and_returndata() {
    let caller_addr = [0xaa; 20];
    let mut calldata = vec![0xde, 0xad, 0xbe, 0xef];
    calldata.extend_from_slice(&Word::from_u64(0x42).0);

    let mut env = ConcreteEnv::default()
        .with_calldata(calldata)
        .with_caller(caller_addr)
        .with_call_value(Word::from_u64(500));

    // Pre-populate storage for mapping(base = 0, key = caller) -> 1.
    let mut preimage = [0u8; 64];
    preimage[..32].copy_from_slice(&word_from_address(caller_addr).0);
    preimage[32..64].copy_from_slice(&Word::ZERO.0);
    let mut h = Keccak::v256();
    h.update(&preimage);
    let mut mapping_slot = [0u8; 32];
    h.finalize(&mut mapping_slot);
    env.storage.insert(Word(mapping_slot), Word::from_u64(1));

    env.call_responses.insert(
        7,
        ConcreteCallResponse {
            ok: true,
            data: Word::from_u64(0x1337).0.to_vec(),
            created_address: None,
        },
    );

    // 1. Evaluate `Term::Mapping` + `Term::StorageRead` over StorageChain::Zero.
    let mapped_read = Term::StorageRead {
        chain: Box::new(StorageChain::Zero),
        slot: Box::new(Term::Mapping {
            base: Box::new(Term::word(0)),
            key: Box::new(Term::Caller),
        }),
    };
    assert_eq!(eval_word(&mapped_read, &env).unwrap(), Word::from_u64(1));

    // 2. Evaluate StorageChain::Write overlay (read-over-write).
    let overlaid_read = Term::StorageRead {
        chain: Box::new(StorageChain::Write {
            parent: Box::new(StorageChain::Zero),
            slot: Term::word(99),
            value: Term::CalldataWord { offset: 4 },
        }),
        slot: Box::new(Term::word(99)),
    };
    assert_eq!(eval_word(&overlaid_read, &env).unwrap(), Word::from_u64(0x42));

    // 3. Evaluate MemoryChain::Copy (from Calldata) + MemoryRead.
    let mem_read = Term::MemoryRead {
        chain: Box::new(MemoryChain::Copy {
            parent: Box::new(MemoryChain::Zero),
            destination: Term::word(0x80),
            length: Term::word(4),
            source: CopySource::Calldata {
                offset: Term::word(0),
            },
        }),
        address: Box::new(Term::word(0x80)),
        length: Box::new(Term::word(4)),
    };
    assert_eq!(eval_bytes(&mem_read, &env).unwrap(), vec![0xde, 0xad, 0xbe, 0xef]);

    // 4. Evaluate ReturnData & CallOk.
    let rd = Term::ReturnData {
        call: 7,
        offset: Box::new(Term::word(0)),
        length: Box::new(Term::word(32)),
    };
    assert_eq!(eval_bytes(&rd, &env).unwrap(), Word::from_u64(0x1337).0.to_vec());
    assert_eq!(eval_word(&Term::CallOk { call: 7 }, &env).unwrap(), Word::from_u64(1));

    // 5. Evaluate guard with polarity + IsZero.
    let guard_term = Term::Unary {
        op: UnaryOp::IsZero,
        value: Box::new(Term::binary(
            BinaryOp::Eq,
            Term::CalldataWord { offset: 4 },
            Term::word(0x42),
        )),
    };
    // IsZero(0x42 == 0x42) == 0 -> polarity false holds!
    assert!(eval_guard(&guard_term, false, &env).unwrap());
    assert!(!eval_guard(&guard_term, true, &env).unwrap());
}

#[test]
fn concrete_env_unknown_reads_missing_returns_missing_value() {
    use loom_evm::term::eval::EvalError;

    let target_addr = [0xab; 20];
    let target_word = word_from_address(target_addr);
    let code_size_guard = Term::Unary {
        op: UnaryOp::NonZero,
        value: Box::new(Term::CodeSize {
            version: Box::new(StorageChain::Zero),
            address: Box::new(Term::Const { value: target_word }),
        }),
    };
    let storage_term = Term::Storage {
        version: 0,
        slot: Box::new(Term::word(2)),
    };
    let balance_term = Term::Balance {
        version: Box::new(StorageChain::Zero),
        address: Box::new(Term::Const { value: target_word }),
    };

    // Default (`unknown_reads_missing == false`): missing entries evaluate to zero.
    let default_env = ConcreteEnv::default();
    assert!(!default_env.unknown_reads_missing);
    assert!(!eval_guard(&code_size_guard, true, &default_env).unwrap());
    assert_eq!(eval_word(&storage_term, &default_env).unwrap(), Word::ZERO);

    // With `unknown_reads_missing == true`: unpopulated code/storage/balance return MissingValue.
    let mut strict_env = ConcreteEnv::default().with_unknown_reads_missing(true);
    assert!(matches!(
        eval_guard(&code_size_guard, true, &strict_env),
        Err(EvalError::MissingValue(_))
    ));
    assert!(matches!(
        eval_word(&storage_term, &strict_env),
        Err(EvalError::MissingValue(_))
    ));
    assert!(matches!(
        eval_word(&balance_term, &strict_env),
        Err(EvalError::MissingValue(_))
    ));

    // Once populated, `nonzero(code_size(addr))` evaluates cleanly to Ok(true)!
    strict_env.codes.insert(target_word, vec![0x60, 0x00, 0x00]);
    strict_env.storage.insert(Word::from_u64(2), Word::from_u64(7));
    strict_env.balances.insert(target_word, Word::from_u64(1000));
    assert!(eval_guard(&code_size_guard, true, &strict_env).unwrap());
    assert_eq!(eval_word(&storage_term, &strict_env).unwrap(), Word::from_u64(7));
    assert_eq!(eval_word(&balance_term, &strict_env).unwrap(), Word::from_u64(1000));
}

#[test]
fn slot_root_parsing_and_aliasing() {
    let s0 = SlotRoot::parse_family_key("s:0x0").expect("scalar");
    let m0 = SlotRoot::parse_family_key("h:1:0:0x0").expect("mapping field 0");
    let m_any = SlotRoot::parse_family_key("h:1:*:0x0").expect("mapping wildcard");
    let m1 = SlotRoot::parse_family_key("h:1:1:0x0").expect("mapping field 1");

    assert!(!s0.may_alias(&m0));
    assert!(m0.may_alias(&m_any));
    assert!(!m0.may_alias(&m1));
    assert!(m1.may_alias(&m_any));

    // Empty RawDepGraph sanity check
    let empty_raw = RawDepGraph::default();
    assert!(empty_raw.writers_for_slot(0, &s0).is_empty());

    // Keep unused import check clean
    let _ = BTreeMap::<u32, u32>::new();
}

#[test]
fn deployment_manifest_loads_lep_and_links() {
    let trv_hex = fixture_path("trv-like/TrvLikeRouter.bin-runtime");
    let deputy_hex = fixture_path("simple/deputy-vault/DeputyVault.bin-runtime");

    let trv_bundle = AnalysisBundle::from_runtime_hex_file(&trv_hex).expect("build trv");
    let dep_bundle = AnalysisBundle::from_runtime_hex_file(&deputy_hex).expect("build deputy");

    let tmp_dir = std::env::temp_dir().join(format!(
        "loom_bridge_manifest_test_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
    let trv_lep = tmp_dir.join("trv.lep");
    let dep_lep = tmp_dir.join("deputy.lep");
    std::fs::write(&trv_lep, trv_bundle.contracts[0].to_lep_bytes().unwrap()).unwrap();
    std::fs::write(&dep_lep, dep_bundle.contracts[0].to_lep_bytes().unwrap()).unwrap();

    let manifest_path = tmp_dir.join("manifest.json");
    let manifest_json = serde_json::json!({
        "contracts": [
            { "address": "0x1111111111111111111111111111111111111111", "shard": "trv.lep", "role": "router" },
            { "address": "0x2222222222222222222222222222222222222222", "shard": "deputy.lep", "role": "vault" }
        ],
        "links": [
            { "from": "0x1111111111111111111111111111111111111111", "to": "0x2222222222222222222222222222222222222222" }
        ]
    });
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest_json).unwrap(),
    )
    .unwrap();

    let loaded = AnalysisBundle::from_manifest_file(&manifest_path).expect("load manifest");
    assert_eq!(loaded.contracts.len(), 2);
    assert_eq!(loaded.contracts[0].address, [0x11u8; 20]);
    assert_eq!(loaded.contracts[0].role, "router");
    assert_eq!(loaded.contracts[1].address, [0x22u8; 20]);
    assert_eq!(loaded.contracts[1].role, "vault");
    assert_eq!(loaded.links, vec![(0, 1)]);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn abi_decompiler_recovers_civfund_strict_types_without_sigdb() {
    let shard = Path::new(
        "/crypto/LoomSec/loom-evm/experiments/defihacklabs/shards/cases/2023-07_Civfund_exp/shards/b7/bc/b7bc89d46edf583a285a1032e355c35ea4098fde7e93f14228241605f469e50e.lep",
    );
    if !shard.exists() {
        eprintln!("skipping civfund test: shard not found at {}", shard.display());
        return;
    }

    let bundle = AnalysisBundle::from_lep_file(shard).expect("load civfund lep");
    let abi = decompile_entry_abi(
        &bundle.contracts[0].program,
        "0x5ffe72b7",
        Some([0x5f, 0xfe, 0x72, 0xb7]),
    );
    let tys: Vec<AbiType> = abi.params.iter().map(|p| p.ty.clone()).collect();
    eprintln!("Civfund 0x5ffe72b7 decompiled ABI: {tys:?}");

    assert_eq!(
        tys,
        vec![
            AbiType::Bool,
            AbiType::Bool,
            AbiType::Bool,
            AbiType::Address,
            AbiType::Int(24),
            AbiType::Int(24),
            AbiType::Uint(128),
        ],
        "expected exact Civfund scalar types without SigDb"
    );
    assert!(!abi.has_dynamic_calldata);
    assert_eq!(abi.head_width, 7 * 32);
}

#[test]
fn abi_decompiler_recovers_ruggedart_nested_dynamic_tuple_without_sigdb() {
    let shard = Path::new(
        "/crypto/LoomSec/loom-evm/experiments/defihacklabs/shards/cases/2024-02_RuggedArt_exp/shards/58/b0/58b0197cb87bc61c29ec05b53751c4e3336a409bb5de42a612bafded12a8f0dc.lep",
    );
    if !shard.exists() {
        eprintln!("skipping ruggedart test: shard not found at {}", shard.display());
        return;
    }

    let bundle = AnalysisBundle::from_lep_file(shard).expect("load ruggedart lep");
    let abi = decompile_entry_abi(
        &bundle.contracts[0].program,
        "0x3a2b7b98",
        Some([0x3a, 0x2b, 0x7b, 0x98]),
    );
    let tys: Vec<AbiType> = abi.params.iter().map(|p| p.ty.clone()).collect();
    eprintln!("RuggedArt 0x3a2b7b98 decompiled ABI: {tys:?}");

    assert_eq!(tys.len(), 2, "expected 2 top-level params, got {tys:?}");
    assert!(abi.has_dynamic_calldata);
    assert_eq!(abi.head_width, 64);
    assert_eq!(
        tys[0],
        AbiType::Array {
            elem: Box::new(AbiType::Uint(256)),
            len: None,
        },
        "param 0 should decompile as uint256[]"
    );
    assert_eq!(
        tys[1],
        AbiType::Tuple(vec![
            AbiType::Bytes,
            AbiType::Array {
                elem: Box::new(AbiType::Bytes),
                len: None,
            },
            AbiType::Uint(256),
        ]),
        "param 1 should decompile as (bytes,bytes[],uint256)"
    );
}

#[test]
fn abi_decompiler_recovers_lifi_cbridge_facet_without_sigdb() {
    let path = fixture_path("real-world/lifi-diamond/lifi-cbridge-facet.bin-runtime");
    let bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load lifi cbridge facet");
    let abi = decompile_entry_abi(
        &bundle.contracts[0].program,
        "0x01c0a31a",
        Some([0x01, 0xc0, 0xa3, 0x1a]),
    );
    let tys: Vec<AbiType> = abi.params.iter().map(|p| p.ty.clone()).collect();
    eprintln!("LiFi CBridge 0x01c0a31a decompiled ABI: {tys:?}");

    // Canonical wire-level ABI of LiFi CBridgeFacet.swapAndStartBridgeTokensViaCBridge (NOT in SigDb!):
    //   param 0: LiFiData dynamic tuple (8 fields)
    //   param 1: SwapData[] dynamic array
    //   params 2..8: static CBridgeData struct inlined flat into 6 head words:
    //                (address receiver, address token, uint256 amount, uint64 dstChainId, uint64 nonce, uint32 maxSlippage)
    assert_eq!(
        tys.len(),
        8,
        "expected 8 wire-level head params (2 dynamic + 6 inlined static CBridgeData words), got {tys:?}"
    );
    assert!(abi.has_dynamic_calldata);
    assert!(
        matches!(&tys[0], AbiType::Tuple(fields) if fields.len() == 8),
        "param 0 should decompile as 8-field LiFiData dynamic tuple, got {:?}",
        tys[0]
    );
    assert!(
        matches!(&tys[1], AbiType::Array { len: None, .. }),
        "param 1 should decompile as SwapData[] dynamic array, got {:?}",
        tys[1]
    );
    assert_eq!(
        &tys[2..8],
        &[
            AbiType::Address,
            AbiType::Address,
            AbiType::Uint(256),
            AbiType::Uint(64),
            AbiType::Uint(64),
            AbiType::Uint(32),
        ],
        "inlined static CBridgeData struct should recover exact (address,address,uint256,uint64,uint64,uint32) types"
    );
}

#[test]
fn analyze_filtered_finishes_fast_on_conic_exp() {
    let shard = Path::new(
        "/crypto/LoomSec/loom-evm/experiments/defihacklabs/shards/cases/2023-07_Conic_exp/shards/dc/bd/dcbd4e0d3dad5ca6c4b40b5991c2110bd53789bab14df970c81f17c67462afd0.lep",
    );
    if !shard.exists() {
        eprintln!("skipping conic_exp test: shard not found at {}", shard.display());
        return;
    }

    let bundle = AnalysisBundle::from_lep_file(shard).expect("load conic_exp lep");
    let sel = [0x43, 0xa0, 0xd0, 0x66];
    let opts = DetectOptions::with_families(vec![VulnFamily::Reentrancy]);
    let filter = HitFilter {
        selectors: Some([sel].into_iter().collect()),
        families: Some([VulnFamily::Reentrancy].into_iter().collect()),
        deduplicate: true,
        skip_uncallable_helpers: true,
        call_graph_closure: true,
    };

    let t0 = Instant::now();
    let analysis = FuzzAnalysis::analyze_filtered(bundle, &opts, &filter)
        .expect("analyze_filtered conic_exp");
    let elapsed = t0.elapsed();
    eprintln!(
        "Conic_exp analyze_filtered(0x43a0d066, Reentrancy): {} hits, {} seed_plans, {} abis in {:.3}s",
        analysis.detection.hits.len(),
        analysis.seed_plans.len(),
        analysis.abis[0].len(),
        elapsed.as_secs_f64()
    );

    assert!(
        elapsed.as_secs_f64() < 2.0,
        "analyze_filtered on Conic_exp must complete in < 2.0s, took {:.3}s",
        elapsed.as_secs_f64()
    );
    assert!(
        !analysis.detection.hits.is_empty(),
        "Conic_exp 0x43a0d066 must still report Reentrancy hit(s)"
    );
    let mut unique_keys = BTreeSet::new();
    for hit in &analysis.detection.hits {
        assert_eq!(hit.family, VulnFamily::Reentrancy);
        assert_eq!(hit.selector, Some(sel));
        assert!(
            unique_keys.insert((hit.contract, hit.family.clone(), hit.selector, hit.target.pc)),
            "deduplicated hits must be unique by (contract, family, selector, pc)"
        );
    }
    assert_eq!(analysis.seed_plans.len(), analysis.detection.hits.len());
}

#[test]
fn intercontract_callgraph_closure_proxy_delegatecall_and_router_call() {
    // Part A: Real proxy -> impl DELEGATECALL (TeamFinanceLockToken)
    let proxy_path = fixture_path("real-world/teamfinance-locktoken/TeamFinanceLockToken.bin-runtime");
    let impl_path = fixture_path("real-world/teamfinance-locktoken/TeamFinanceLockToken-impl.bin-runtime");
    let tf_bundle = AnalysisBundle::load(
        vec![
            ContractInput::from_runtime_hex_path(&proxy_path)
                .with_address([0x10; 20])
                .with_role("proxy"),
            ContractInput::from_runtime_hex_path(&impl_path)
                .with_address([0x20; 20])
                .with_role("impl"),
        ],
        vec![(0, 1)],
    )
    .expect("load teamfinance proxy+impl");

    // Pick a real selector from impl's entry table.
    let impl_sel = tf_bundle.contracts[1]
        .program
        .graph()
        .entries
        .keys()
        .find_map(|k| loom_fuzz_bridge::parse_selector_key(k))
        .expect("impl should have at least one selector");

    let tf_closure = reachable_entries(&tf_bundle, &[(0, Some(impl_sel))]);
    eprintln!(
        "TeamFinance closure for proxy sel {:?}: {} edges, {} reachable",
        impl_sel,
        tf_closure.edges.len(),
        tf_closure.reachable.len()
    );
    assert!(
        tf_closure.contains(1, Some(impl_sel)),
        "proxy DELEGATECALL closure must preserve selector onto impl"
    );
    assert!(
        tf_closure
            .edges
            .iter()
            .any(|e| e.from_contract == 0 && e.to_contract == 1 && e.preserves_selector),
        "expected selector-preserving proxy->impl edge, got: {:?}",
        tf_closure.edges
    );

    // Part B: Synthetic Router -> Vault CALL with constant 4-byte selector (0xdeadbeef) and NO links!
    // Router bytecode:
    //   PUSH4 0xdeadbeef, PUSH1 0xe0, SHL, PUSH1 0x00, MSTORE
    //   PUSH1 0x00, PUSH1 0x00, PUSH1 0x04, PUSH1 0x00, PUSH1 0x00, PUSH20 0x2222...2222, GAS, CALL, POP, STOP
    let mut router_code = vec![
        0x63, 0xde, 0xad, 0xbe, 0xef, // PUSH4 0xdeadbeef
        0x60, 0xe0, // PUSH1 0xe0
        0x1b, // SHL
        0x60, 0x00, // PUSH1 0x00
        0x52, // MSTORE
        0x60, 0x00, // retSize = 0
        0x60, 0x00, // retOffset = 0
        0x60, 0x04, // argSize = 4
        0x60, 0x00, // argOffset = 0
        0x60, 0x00, // value = 0
        0x73, // PUSH20 0x22..22
    ];
    router_code.extend_from_slice(&[0x22u8; 20]);
    router_code.extend_from_slice(&[
        0x5a, // GAS
        0xf1, // CALL
        0x50, // POP
        0x00, // STOP
    ]);

    // Minimal vault bytecode accepting selector 0xdeadbeef and stopping:
    //   PUSH1 0x00, CALLDATALOAD, PUSH1 0xe0, SHR, PUSH4 0xdeadbeef, EQ, PUSH1 0x13, JUMPI, PUSH1 0x00, DUP1, REVERT, JUMPDEST, STOP
    let vault_code = vec![
        0x60, 0x00, // PUSH1 0
        0x35, // CALLDATALOAD
        0x60, 0xe0, // PUSH1 0xe0
        0x1c, // SHR
        0x63, 0xde, 0xad, 0xbe, 0xef, // PUSH4 0xdeadbeef
        0x14, // EQ
        0x60, 0x13, // PUSH1 0x13 (JUMPDEST)
        0x57, // JUMPI
        0x60, 0x00, // PUSH1 0
        0x80, // DUP1
        0xfd, // REVERT
        0x5b, // JUMPDEST (pc = 0x13 = 19)
        0x00, // STOP
    ];

    let rv_bundle = AnalysisBundle::load(
        vec![
            ContractInput::from_runtime_bytes(router_code)
                .with_address([0x11; 20])
                .with_role("router"),
            ContractInput::from_runtime_bytes(vault_code)
                .with_address([0x22; 20])
                .with_role("vault"),
        ],
        vec![], // ZERO explicit links — resolved purely from PUSH20 target address!
    )
    .expect("load synthetic router+vault");

    let edges = build_intercontract_callgraph(&rv_bundle);
    eprintln!("Router->Vault recovered edges: {edges:?}");
    let rv_closure = reachable_entries(&rv_bundle, &[(0, None)]);
    assert!(
        edges.iter().any(|e| {
            e.from_contract == 0
                && e.to_contract == 1
                && e.kind == CallEdgeKind::Call
                && e.to_selector == Some([0xde, 0xad, 0xbe, 0xef])
        }),
        "expected router->vault CALL edge with selector 0xdeadbeef, got: {edges:?}"
    );
    assert!(
        rv_closure.contains(1, Some([0xde, 0xad, 0xbe, 0xef])),
        "closure must propagate constant selector 0xdeadbeef from router to vault"
    );
}

/// Builds minimal EVM bytecode exhibiting an exact CEI callback split:
///   - Pre-guard: `SLOAD(0) != 0` (else revert)
///   - Pre-write: `SSTORE(1, 1)`
///   - External call: `CALL(gas, CALLER, 0, 0, 0, 0, 0)`
///   - Post-guard: `callsuccess != 0` (else revert)
///   - Post-write: `SSTORE(0, 0)`
///   - Normal exit: `STOP`
fn build_cei_reentrancy_bytecode() -> Vec<u8> {
    // Bytecode layout (verified byte-by-byte):
    // 0x00: 60 00       PUSH1 0x00
    // 0x02: 54          SLOAD
    // 0x03: 60 0a       PUSH1 0x0a  (jump to ok1 if SLOAD(0) != 0)
    // 0x05: 57          JUMPI
    // 0x06: 60 00       PUSH1 0x00
    // 0x08: 80          DUP1
    // 0x09: fd          REVERT
    // 0x0a: 5b          JUMPDEST    (ok1)
    // 0x0b: 60 01       PUSH1 0x01  (val = 1)
    // 0x0d: 60 01       PUSH1 0x01  (slot = 1)
    // 0x0f: 55          SSTORE      (PRE-CALL WRITE to slot 1)
    // 0x10: 60 00       PUSH1 0x00  (retSize)
    // 0x12: 60 00       PUSH1 0x00  (retOff)
    // 0x14: 60 00       PUSH1 0x00  (argSize)
    // 0x16: 60 00       PUSH1 0x00  (argOff)
    // 0x18: 60 00       PUSH1 0x00  (value)
    // 0x1a: 33          CALLER      (target = msg.sender)
    // 0x1b: 5a          GAS
    // 0x1c: f1          CALL
    // 0x1d: 60 24       PUSH1 0x24  (jump to ok2 if call succeeded)
    // 0x1f: 57          JUMPI
    // 0x20: 60 00       PUSH1 0x00
    // 0x22: 80          DUP1
    // 0x23: fd          REVERT
    // 0x24: 5b          JUMPDEST    (ok2)
    // 0x25: 60 00       PUSH1 0x00  (val = 0)
    // 0x27: 60 00       PUSH1 0x00  (slot = 0)
    // 0x29: 55          SSTORE      (POST-CALL WRITE to slot 0)
    // 0x2a: 00          STOP
    vec![
        0x60, 0x00, 0x54, 0x60, 0x0a, 0x57, 0x60, 0x00, 0x80, 0xfd, 0x5b, 0x60, 0x01, 0x60, 0x01,
        0x55, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x33, 0x5a, 0xf1, 0x60,
        0x24, 0x57, 0x60, 0x00, 0x80, 0xfd, 0x5b, 0x60, 0x00, 0x60, 0x00, 0x55, 0x00,
    ]
}

#[test]
fn operator_extracts_non_commutative_callback_split_pre_vs_post() {
    let code = build_cei_reentrancy_bytecode();
    let bundle = AnalysisBundle::load(
        vec![ContractInput::from_runtime_bytes(code)
            .with_address([0xaa; 20])
            .with_role("victim")],
        vec![],
    )
    .expect("load CEI bytecode");

    let ops = extract_contract_operators(0, &bundle.contracts[0].program);
    let fallback_ops = ops.get(&None).expect("fallback entry operators");
    let normal_br = fallback_ops
        .branches
        .iter()
        .find(|b| b.halts_normal)
        .expect("normal halt branch");

    assert_eq!(
        normal_br.storage_writes.len(),
        2,
        "expected 2 SSTORE writes (slot 1 pre, slot 0 post), got: {:?}",
        normal_br.storage_writes
    );
    assert_eq!(
        normal_br.external_calls.len(),
        1,
        "expected 1 CALL site, got: {:?}",
        normal_br.external_calls
    );

    let cs = &normal_br.external_calls[0];
    assert_eq!(cs.kind, CallEdgeKind::Call);
    assert_eq!(cs.pc, 0x1c);

    // Exact non-commutative split: slot 1 MUST be in pre_writes, slot 0 MUST be in post_writes!
    let slot_0 = SlotRoot::Scalar(Word::from_u64(0).0);
    let slot_1 = SlotRoot::Scalar(Word::from_u64(1).0);
    assert!(
        cs.pre_writes.iter().any(|w| w.slot_root == Some(slot_1)),
        "pre_writes must contain slot 1 write, got: {:?}",
        cs.pre_writes
    );
    assert!(
        !cs.pre_writes.iter().any(|w| w.slot_root == Some(slot_0)),
        "pre_writes must NOT contain post-call slot 0 write"
    );
    assert!(
        cs.post_writes.iter().any(|w| w.slot_root == Some(slot_0)),
        "post_writes must contain slot 0 write, got: {:?}",
        cs.post_writes
    );
    assert!(
        !cs.post_writes.iter().any(|w| w.slot_root == Some(slot_1)),
        "post_writes must NOT contain pre-call slot 1 write"
    );

    // Pre-guards must contain the SLOAD(0) check; post-guards must contain the callsuccess check!
    assert!(
        !cs.pre_guards.is_empty(),
        "pre_guards should capture SLOAD(0) guard before CALL"
    );
    assert!(
        !cs.post_guards.is_empty(),
        "post_guards should capture callsuccess guard after CALL"
    );
    // Pre-guards and post-guards must be disjoint and cover all branch path_guards!
    let pre_keys: BTreeSet<(u32, bool)> = cs
        .pre_guards
        .iter()
        .map(|g| (g.guard_id, g.polarity))
        .collect();
    let post_keys: BTreeSet<(u32, bool)> = cs
        .post_guards
        .iter()
        .map(|g| (g.guard_id, g.polarity))
        .collect();
    assert!(
        pre_keys.is_disjoint(&post_keys),
        "pre_guards and post_guards must be disjoint"
    );
    for g in &normal_br.path_guards {
        assert!(
            pre_keys.contains(&(g.guard_id, g.polarity))
                || post_keys.contains(&(g.guard_id, g.polarity)),
            "path_guard {g:?} must be covered by pre_guards U post_guards"
        );
    }
}

#[test]
fn topology_discovers_proxy_beacon_diamond_storage_push20_logs_and_dedups_codehash() {
    struct MockFetcher {
        codes: BTreeMap<[u8; 20], Vec<u8>>,
        storage: BTreeMap<([u8; 20], [u8; 32]), [u8; 32]>,
        calls: BTreeMap<([u8; 20], Vec<u8>), Vec<u8>>,
        logs: BTreeMap<[u8; 20], Vec<[u8; 20]>>,
    }
    impl StateFetcher for MockFetcher {
        fn code_at(&self, address: [u8; 20]) -> Result<Vec<u8>, BridgeError> {
            Ok(self.codes.get(&address).cloned().unwrap_or_default())
        }
        fn storage_at(&self, address: [u8; 20], slot: [u8; 32]) -> Result<[u8; 32], BridgeError> {
            Ok(self.storage.get(&(address, slot)).copied().unwrap_or([0u8; 32]))
        }
        fn static_call(&self, to: [u8; 20], calldata: &[u8]) -> Result<Vec<u8>, BridgeError> {
            Ok(self.calls.get(&(to, calldata.to_vec())).cloned().unwrap_or_default())
        }
        fn recent_log_addresses(&self, address: [u8; 20]) -> Result<Vec<[u8; 20]>, BridgeError> {
            Ok(self.logs.get(&address).cloned().unwrap_or_default())
        }
    }

    let seed_proxy = [0x10u8; 20];
    let impl_addr = [0x20u8; 20];
    let beacon_addr = [0x30u8; 20];
    let beacon_impl = [0x31u8; 20];
    let facet_addr = [0x40u8; 20];
    let dep_storage = [0x50u8; 20];
    let eoa_addr = [0x60u8; 20]; // no code -> must be skipped!
    let log_peer = [0x70u8; 20]; // identical runtime code to dep_storage -> tests codehash dedup!
    let push20_target = [0x80u8; 20]; // embedded inside impl_addr -> depth 2 discovery!

    let simple_stop = vec![0x00]; // STOP
    let mut impl_with_push20 = vec![0x73];
    impl_with_push20.extend_from_slice(&push20_target);
    impl_with_push20.extend_from_slice(&[0x50, 0x00]); // POP, STOP
    let shared_peer_code = build_cei_reentrancy_bytecode();

    let mut codes = BTreeMap::new();
    codes.insert(seed_proxy, simple_stop.clone());
    codes.insert(impl_addr, impl_with_push20);
    codes.insert(beacon_impl, vec![0x60, 0x01, 0x50, 0x00]);
    codes.insert(facet_addr, vec![0x60, 0x02, 0x50, 0x00]);
    codes.insert(dep_storage, shared_peer_code.clone());
    codes.insert(log_peer, shared_peer_code); // same codehash as dep_storage!
    codes.insert(push20_target, vec![0x60, 0x03, 0x50, 0x00]);

    let mut storage = BTreeMap::new();
    storage.insert((seed_proxy, EIP1967_IMPL_SLOT), word_from_address(impl_addr).0);
    storage.insert((seed_proxy, EIP1967_BEACON_SLOT), word_from_address(beacon_addr).0);
    storage.insert((seed_proxy, Word::from_u64(0).0), word_from_address(dep_storage).0);
    storage.insert((seed_proxy, Word::from_u64(1).0), word_from_address(eoa_addr).0);

    // Beacon.implementation() -> beacon_impl; Diamond.facetAddresses() -> [facet_addr].
    let mut calls = BTreeMap::new();
    calls.insert(
        (beacon_addr, SEL_IMPLEMENTATION.to_vec()),
        word_from_address(beacon_impl).0.to_vec(),
    );
    let mut facet_abi = Vec::new();
    facet_abi.extend_from_slice(&Word::from_u64(32).0); // offset = 32
    facet_abi.extend_from_slice(&Word::from_u64(1).0); // len = 1
    facet_abi.extend_from_slice(&word_from_address(facet_addr).0);
    calls.insert((seed_proxy, SEL_FACET_ADDRESSES.to_vec()), facet_abi);

    let mut logs = BTreeMap::new();
    logs.insert(seed_proxy, vec![log_peer]);

    let fetcher = MockFetcher {
        codes,
        storage,
        calls,
        logs,
    };

    let closed = discover_topology(
        &[(seed_proxy, "proxy".to_string())],
        &fetcher,
        &TopologyConfig::default(),
    )
    .expect("discover_topology");

    let found_addrs: BTreeSet<[u8; 20]> =
        closed.bundle.contracts.iter().map(|c| c.address).collect();
    for expected in [
        seed_proxy,
        impl_addr,
        beacon_impl,
        facet_addr,
        dep_storage,
        log_peer,
        push20_target,
    ] {
        assert!(
            found_addrs.contains(&expected),
            "expected {expected:02x?} to be discovered, got: {found_addrs:02x?}"
        );
    }
    assert!(
        !found_addrs.contains(&eoa_addr),
        "EOA with empty bytecode must not enter closed bundle"
    );
    assert!(
        closed.unique_codehashes_compiled < closed.bundle.contracts.len(),
        "duplicate runtime codehash ({} unique vs {} contracts) must compile once",
        closed.unique_codehashes_compiled,
        closed.bundle.contracts.len()
    );
    assert!(
        closed.bundle.links.len() >= 3,
        "expected proxy->impl, proxy->beacon_impl, proxy->facet links, got: {:?}",
        closed.bundle.links
    );
    assert!(closed
        .discovered
        .iter()
        .any(|d| matches!(d.source, DiscoverySource::Push20Literal { .. })));

    // Verify EIP-1167 minimal proxy parser independently.
    let mut eip1167 = vec![0x36, 0x3d, 0x3d, 0x37, 0x3d, 0x3d, 0x3d, 0x36, 0x3d, 0x73];
    eip1167.extend_from_slice(&impl_addr);
    eip1167.extend_from_slice(&[
        0x5a, 0xf4, 0x3d, 0x82, 0x80, 0x3e, 0x90, 0x3d, 0x91, 0x60, 0x2b, 0x57, 0xfd, 0x5b, 0xf3,
    ]);
    assert_eq!(parse_eip1167_target(&eip1167), Some(impl_addr));
}

#[test]
fn graph_export_emits_canonical_loom_graph_v1_schema() {
    // Combine CEI reentrancy victim + a router calling it so ALL 6 node kinds & ALL 7 edge kinds appear!
    let cei_code = build_cei_reentrancy_bytecode();
    let mut router_code = vec![
        0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x60, 0x00, 0x73,
    ];
    router_code.extend_from_slice(&[0xaa; 20]);
    router_code.extend_from_slice(&[0x5a, 0xf1, 0x50, 0x00]);

    let bundle = AnalysisBundle::load(
        vec![
            ContractInput::from_runtime_bytes(cei_code)
                .with_address([0xaa; 20])
                .with_role("victim"),
            ContractInput::from_runtime_bytes(router_code)
                .with_address([0xbb; 20])
                .with_role("router"),
        ],
        vec![],
    )
    .expect("load cei+router bundle");

    let opts = GraphExportOptions {
        fork_block: Some(17_366_979),
        ..Default::default()
    };
    let g1 = export_bundle_graph(&bundle, opts);
    let g2 = export_bundle_graph(&bundle, opts);

    // Determinism / permutation-canonical check.
    let j1 = serde_json::to_string(&g1).expect("serialize g1");
    let j2 = serde_json::to_string(&g2).expect("serialize g2");
    assert_eq!(j1, j2, "export_bundle_graph must be byte-for-byte deterministic");

    // Verify exact §7.1 JSON contract fields.
    let val: serde_json::Value = serde_json::from_str(&j1).expect("parse json");
    assert_eq!(val["schema"], GRAPH_EXPORT_SCHEMA);
    assert_eq!(val["fork_block"], 17_366_979);
    assert_eq!(g1.contracts.len(), 2);
    assert!(!g1.contracts[0].entries.is_empty());
    assert!(g1.contracts[0].entries[0].compact_lep_ir.contains("fn fallback"));

    // Verify all 6 node kinds & fixed feature dim with no NaNs.
    let node_kinds: BTreeSet<ExportNodeKind> = g1.nodes.iter().map(|n| n.kind).collect();
    for k in [
        ExportNodeKind::Contract,
        ExportNodeKind::Entry,
        ExportNodeKind::Branch,
        ExportNodeKind::SlotRoot,
        ExportNodeKind::Guard,
        ExportNodeKind::CallSite,
    ] {
        assert!(
            node_kinds.contains(&k),
            "expected node kind {k:?} in exported graph, got: {node_kinds:?}"
        );
    }
    for n in &g1.nodes {
        assert_eq!(n.features.len(), NODE_FEATURE_DIM);
        assert!(n.features.iter().all(|f| f.is_finite()));
        if n.kind == ExportNodeKind::Guard {
            let gid = n.guard_id.as_deref().expect("Guard node must carry guard_id");
            let expected_prefix = format!("c{}_", n.contract);
            assert!(
                gid.starts_with(&expected_prefix) && gid.contains("_pc"),
                "unexpected guard_id format: {gid}"
            );
        }
    }

    // Verify all 7 edge kinds (including CallbackSplitPre, CallbackSplitPost, InterContractCall)!
    let edge_kinds: BTreeSet<ExportEdgeKind> = g1.edges.iter().map(|e| e.kind).collect();
    for k in [
        ExportEdgeKind::Contains,
        ExportEdgeKind::RawRead,
        ExportEdgeKind::RawWrite,
        ExportEdgeKind::GuardOf,
        ExportEdgeKind::CallbackSplitPre,
        ExportEdgeKind::CallbackSplitPost,
        ExportEdgeKind::InterContractCall,
    ] {
        assert!(
            edge_kinds.contains(&k),
            "expected edge kind {k:?} in exported graph, got: {edge_kinds:?}"
        );
    }
}

#[test]
fn lep_codehash_disk_cache_writes_and_reloads_cleanly() {
    let cache_dir = std::env::temp_dir().join(format!(
        "loom_bridge_lep_cache_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);

    let code = build_cei_reentrancy_bytecode();

    // First load: compiles runtime bytecode and writes `<codehash>.lep` atomically.
    let u1 = loom_fuzz_bridge::ContractUnit::from_runtime_bytes_cached(
        0,
        [0xaa; 20],
        "victim".to_string(),
        code.clone(),
        Some(&cache_dir),
    )
    .expect("first cached compile");
    let lep_file = cache_dir.join(format!("{}.lep", u1.codehash_hex()));
    assert!(
        lep_file.is_file(),
        "expected codehash .lep cache file at {}",
        lep_file.display()
    );
    let mtime1 = std::fs::metadata(&lep_file).unwrap().modified().unwrap();

    // Second load via `AnalysisBundle::load_with_lep_cache`: hits disk cache without rewriting.
    let b2 = AnalysisBundle::load_with_lep_cache(
        vec![ContractInput::from_runtime_bytes(code.clone())
            .with_address([0xaa; 20])
            .with_role("victim")],
        vec![],
        Some(&cache_dir),
    )
    .expect("second load from .lep disk cache");
    assert_eq!(b2.contracts.len(), 1);
    assert_eq!(b2.contracts[0].codehash, u1.codehash);
    assert_eq!(b2.contracts[0].runtime_code(), u1.runtime_code());
    assert_eq!(
        b2.contracts[0].program.graph().entries.len(),
        u1.program.graph().entries.len()
    );
    let mtime2 = std::fs::metadata(&lep_file).unwrap().modified().unwrap();
    assert_eq!(mtime1, mtime2, "cache hit must not rewrite .lep file");

    // Also verify flexible `deployment.json` manifest with inline `code_hex` loads via `.lep` cache.
    let manifest_path = cache_dir.join("deployment.json");
    let mut code_hex = String::from("0x");
    for byte in &code {
        use std::fmt::Write as _;
        let _ = write!(&mut code_hex, "{byte:02x}");
    }
    let manifest_json = serde_json::json!({
        "contracts": [
            {
                "address": "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "code_hex": code_hex,
                "role": "victim"
            }
        ],
        "links": []
    });
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest_json).unwrap()).unwrap();
    let b3 = AnalysisBundle::from_manifest_file_with_lep_cache(&manifest_path, Some(&cache_dir))
        .expect("manifest with inline code_hex must load via .lep cache");
    assert_eq!(b3.contracts.len(), 1);
    assert_eq!(b3.contracts[0].codehash, u1.codehash);

    let _ = std::fs::remove_dir_all(&cache_dir);
}
