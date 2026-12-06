use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use loom_evm::ep::model::EffectKind;
use loom_evm::term::model::{BinaryOp, CopySource, MemoryChain, StorageChain, Term, UnaryOp};
use loom_evm::word::Word;
use loom_fuzz_bridge::{
    analyze_guards_with_reduced_product, analyze_hit_feasibility, build_intercontract_callgraph,
    decompile_entry_abi, detect_bundle, eval_bytes, eval_guard, eval_word,
    extract_contract_dictionary, extract_hit_guard_slots, parse_abi_signature, reachable_entries,
    recover_contract_abis, word_from_address, AbiType, AnalysisBundle, CallEdgeKind,
    ConcreteCallResponse, ConcreteEnv, ContractInput, DetectOptions, FuzzAnalysis,
    GuardConstraint, HitFilter, RawDepGraph, SlotRoot, VulnFamily,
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
    assert!(!unit.cfg.functions.is_empty());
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

#[test]
fn trv_like_detection_raw_dep_and_abi() {
    let path = fixture_path("trv-like/TrvLikeRouter.bin-runtime");
    let bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load trv-like");

    // 1. Run LoomQL detection across unchecked_call + arbitrary_call + access_control.
    // Note: in loom-evm v0.20.0, `require(serviceRegistry[service])` satisfies `target_checked`,
    // so `arbitrary_call` intentionally filters out TrvLikeRouter while `unchecked_call` fires on forwardRequest.
    let opts = DetectOptions::with_families(vec![
        VulnFamily::UncheckedCall,
        VulnFamily::ArbitraryCall,
        VulnFamily::AccessControl,
    ]);
    let analysis = FuzzAnalysis::analyze(bundle, &opts).expect("FuzzAnalysis::analyze");

    let fwd_sel = selector_of("forwardRequest(address,bytes)");
    let reg_sel = selector_of("registerService(address)");

    let call_hits: Vec<_> = analysis
        .detection
        .hits
        .iter()
        .filter(|h| h.family == VulnFamily::UncheckedCall && h.selector == Some(fwd_sel))
        .collect();
    assert!(
        !call_hits.is_empty(),
        "expected UncheckedCall hit on forwardRequest, got hits: {:?}",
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
    let opts = DetectOptions::with_families(vec![VulnFamily::UncheckedCall]);
    let report = detect_bundle(&bundle, &opts).expect("detect guard-boundary");

    let fwd_sel = selector_of("forwardRequest(address,uint256,uint256,bytes)");
    let hit = report
        .hits
        .iter()
        .find(|h| h.selector == Some(fwd_sel))
        .expect("expected UncheckedCall hit on GuardBoundaryRouter::forwardRequest");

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
    let path = fixture_path("trv-like/TrvLikeRouter.bin-runtime");
    let bundle = AnalysisBundle::from_runtime_hex_file(&path).expect("load trv-like");
    let report = detect_bundle(&bundle, &DetectOptions::default()).expect("run all 23 packs");
    assert!(!report.truncated);
    assert!(
        report.hits.iter().any(|h| h.family == VulnFamily::UncheckedCall),
        "all-23 pack run should include UncheckedCall hit on TrvLikeRouter"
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
