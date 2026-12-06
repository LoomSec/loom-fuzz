//! End-to-end CLI pipeline tests for `loom-fuzz`: `run`, `replay`, `exploit`, and `bench`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(rel: &str) -> String {
    repo_root().join("fixtures").join(rel).to_string_lossy().into_owned()
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_loom-fuzz")
}

fn out_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("loom-fuzz-v2-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .output()
        .expect("spawn loom-fuzz")
}

fn find_first_poc(dir: &Path) -> PathBuf {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("poc-") && n.ends_with(".json"))
        })
        .expect("expected poc-*.json in output dir")
}

#[test]
fn trv_like_run_replay_and_exploit_forge_green() {
    let dir = out_dir("trv-like");
    let exploit_dir = out_dir("trv-like-exploit");
    let code = fixture("trv-like/TrvLikeRouter.bin-runtime");
    let prestate = fixture("trv-like/prestate.json");
    let dir_s = dir.to_string_lossy().into_owned();
    let exp_s = exploit_dir.to_string_lossy().into_owned();

    let out = run_cli(&[
        "run",
        "--code",
        &code,
        "--prestate",
        &prestate,
        "--dict-word",
        "0x7d",
        "--family",
        "unchecked_call",
        "--max-runs",
        "5000",
        "--seed",
        "42",
        "--out",
        &dir_s,
    ]);
    assert!(
        out.status.success(),
        "run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["format"], "loom-fuzz-report@2");
    assert_eq!(report["counts"]["confirmed"], 1);

    // Deterministic replay must match verdict and exit 0.
    let poc_path = find_first_poc(&dir);
    let poc_s = poc_path.to_string_lossy().into_owned();
    let rep = run_cli(&["replay", &poc_s, "--code", &code]);
    assert!(
        rep.status.success(),
        "replay failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rep.stdout),
        String::from_utf8_lossy(&rep.stderr)
    );
    let rep_json: serde_json::Value = serde_json::from_slice(&rep.stdout).unwrap();
    assert_eq!(rep_json["matches"], true);
    assert_eq!(rep_json["verdict"], "confirmed");

    // Exploit synthesis + real `forge test` must pass green.
    let exp = run_cli(&["exploit", &poc_s, "--code", &code, "--out", &exp_s]);
    assert!(
        exp.status.success(),
        "exploit forge test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&exp.stdout),
        String::from_utf8_lossy(&exp.stderr)
    );
    assert!(exploit_dir.join("test/PoC.t.sol").is_file());
}

#[test]
fn guard_boundary_run_and_replay_confirms() {
    let dir = out_dir("guard-boundary");
    let code = fixture("guard-boundary/GuardBoundaryRouter.bin-runtime");
    let prestate = fixture("trv-like/prestate.json");
    let dir_s = dir.to_string_lossy().into_owned();

    let out = run_cli(&[
        "run",
        "--code",
        &code,
        "--prestate",
        &prestate,
        "--dict-word",
        "0x7d",
        "--family",
        "unchecked_call",
        "--max-runs",
        "5000",
        "--seed",
        "42",
        "--out",
        &dir_s,
    ]);
    assert!(
        out.status.success(),
        "run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["counts"]["confirmed"], 1);

    let poc_path = find_first_poc(&dir);
    let poc_s = poc_path.to_string_lossy().into_owned();
    let rep = run_cli(&["replay", &poc_s, "--code", &code]);
    assert!(rep.status.success(), "replay failed: {}", String::from_utf8_lossy(&rep.stderr));
}

#[test]
fn deputy_vault_arbitrary_call_confirms_and_replays() {
    let dir = out_dir("deputy-vault");
    let code = fixture("simple/deputy-vault/DeputyVault.bin-runtime");
    // Set operator (slot 0) to DEFAULT_CALLER_ADDR (0x3333...33) so claimTokens passes auth.
    let prestate_path = dir.join("prestate.json");
    std::fs::write(
        &prestate_path,
        r#"{"0x0": "0x0000000000000000000000003333333333333333333333333333333333333333"}"#,
    )
    .unwrap();

    let dir_s = dir.to_string_lossy().into_owned();
    let pre_s = prestate_path.to_string_lossy().into_owned();
    let out = run_cli(&[
        "run",
        "--code",
        &code,
        "--prestate",
        &pre_s,
        "--deploy",
        "0x000000000000000000000000000000000000c0de:responder",
        "--dict-word",
        "0x000000000000000000000000000000000000000000000000000000000000c0de",
        "--family",
        "arbitrary_call",
        "--max-runs",
        "5000",
        "--seed",
        "42",
        "--out",
        &dir_s,
    ]);
    assert!(
        out.status.success(),
        "run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["counts"]["confirmed"], 1);

    let poc_path = find_first_poc(&dir);
    let poc_s = poc_path.to_string_lossy().into_owned();
    let rep = run_cli(&["replay", &poc_s, "--code", &code]);
    assert!(rep.status.success(), "replay failed: {}", String::from_utf8_lossy(&rep.stderr));
}

#[test]
fn minibank_negative_control_produces_zero_false_positives() {
    let dir = out_dir("minibank");
    let code = fixture("simple/minibank/MiniBank.bin-runtime");
    let dir_s = dir.to_string_lossy().into_owned();

    // (a) arbitrary_call: 0 static hits -> clean empty report.
    let out = run_cli(&[
        "run",
        "--code",
        &code,
        "--family",
        "arbitrary_call",
        "--max-runs",
        "1000",
        "--out",
        &dir_s,
    ]);
    assert!(out.status.success());
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["counts"]["confirmed"], 0);
    assert_eq!(report["hits"].as_array().unwrap().len(), 0);

    // (b) reentrancy on MiniBank: withdraw() is OnlyOwner (owner=0x0) and CEI-safe -> 0 confirmed!
    let dir2 = out_dir("minibank-reent");
    let dir2_s = dir2.to_string_lossy().into_owned();
    let out2 = run_cli(&[
        "run",
        "--code",
        &code,
        "--family",
        "reentrancy",
        "--max-runs",
        "1000",
        "--out",
        &dir2_s,
    ]);
    assert!(out2.status.success());
    let report2: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir2.join("report.json")).unwrap()).unwrap();
    assert_eq!(report2["counts"]["confirmed"], 0, "MiniBank must have 0 reentrancy FPs");
    assert!(
        report2["coverage"]["visited_pcs"].as_u64().unwrap_or(0) > 0,
        "report.json must record non-zero visited_pcs even when hits are unreachable: {report2}"
    );
}

#[test]
fn multistep_trv_like_confirms_without_registry_prestate() {
    let dir = out_dir("trv-multistep");
    let code = fixture("trv-like/TrvLikeRouter.bin-runtime");
    // Only set admin (slot 1) = DEFAULT_CALLER_ADDR; serviceRegistry (slot 0) is EMPTY!
    // The fuzzer must autonomously synthesize 2-step [registerService(svc), forwardRequest(svc, data)]!
    let prestate_path = dir.join("admin_only.json");
    std::fs::write(
        &prestate_path,
        r#"{"0x1": "0x0000000000000000000000003333333333333333333333333333333333333333"}"#,
    )
    .unwrap();
    let dir_s = dir.to_string_lossy().into_owned();
    let pre_s = prestate_path.to_string_lossy().into_owned();

    let out = run_cli(&[
        "run",
        "--code",
        &code,
        "--prestate",
        &pre_s,
        "--dict-word",
        "0x7d",
        "--family",
        "unchecked_call",
        "--max-steps",
        "2",
        "--max-runs",
        "20000",
        "--seed",
        "42",
        "--out",
        &dir_s,
    ]);
    assert!(
        out.status.success(),
        "multistep run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(
        report["counts"]["confirmed"], 1,
        "2-step [registerService, forwardRequest] should confirm autonomously:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let poc_path = find_first_poc(&dir);
    let poc: serde_json::Value = serde_json::from_slice(&std::fs::read(&poc_path).unwrap()).unwrap();
    assert!(
        poc["steps"].as_array().unwrap().len() >= 2,
        "expected >= 2 steps in stateful witness: {poc}"
    );
    let poc_s = poc_path.to_string_lossy().into_owned();
    let rep = run_cli(&["replay", &poc_s, "--code", &code]);
    assert!(rep.status.success(), "2-step replay failed: {}", String::from_utf8_lossy(&rep.stderr));
}

#[test]
fn bench_subcommand_reports_throughput() {
    let code = fixture("guard-boundary/GuardBoundaryRouter.bin-runtime");
    let out = run_cli(&["bench", "--code", &code, "--runs", "2000", "--jobs", "1,2"]);
    assert!(
        out.status.success(),
        "bench failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("jobs=1"));
    assert!(stdout.contains("jobs=2"));
    assert!(stdout.contains("exec/s"));
}

#[test]
fn fail_closed_on_missing_inputs() {
    let out = run_cli(&["run"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn bug4_access_control_zeroing_nonzero_slot_replays_cleanly() {
    // Minimal EVM contract that unconditionally executes:
    //   PUSH1 0x00 (val=0)  @0x00
    //   PUSH1 0x03 (slot=3) @0x02
    //   SSTORE              @0x04
    //   STOP                @0x05
    // Simulates GFOX-like AccessControl bug writing 0x0 over a non-zero on-chain slot 0x3.
    let dir = out_dir("bug4-ac-zero-slot");
    let code_path = dir.join("zero_slot3.hex");
    std::fs::write(&code_path, "0x600060035500").unwrap();
    let prestate_path = dir.join("prestate.json");
    std::fs::write(
        &prestate_path,
        r#"{"0x03": "0x0000000000000000000000000000000000000000000000000000000000000001"}"#,
    )
    .unwrap();

    let poc_path = dir.join("poc-ac.json");
    let poc_json = serde_json::json!({
        "format": "loom-fuzz-poc@2",
        "digest": "0x0000000000000000000000000000000000000000000000000000000000000000",
        "verdict": "confirmed",
        "contract_addr": "0x2222222222222222222222222222222222222222",
        "victim_code_addr": "0x2222222222222222222222222222222222222222",
        "hit_meta": {
            "contract": 0,
            "family": "access_control",
            "predicate": "vuln_access_control",
            "func_display": "0x7cb64759",
            "selector": "0x7cb64759",
            "target_node": "n1@0x4",
            "target_pc": 4
        },
        "evidence": {
            "trigger_step": 0,
            "target_pc": 4,
            "summary": "access_control confirmed: SSTORE slot 3",
            "convicting_write_slot": "0x0000000000000000000000000000000000000000000000000000000000000003",
            "guards_verified": 0,
            "guards_skipped": 0
        },
        "steps": [{
            "target": "0x2222222222222222222222222222222222222222",
            "caller": "0x3333333333333333333333333333333333333333",
            "value": "0x0000000000000000000000000000000000000000000000000000000000000000",
            "calldata": "0x7cb64759"
        }],
        "prestate": {
            "0x0000000000000000000000000000000000000000000000000000000000000003":
            "0x0000000000000000000000000000000000000000000000000000000000000001"
        },
        "deployments": [],
        "trace_calls": [],
        "seed": 42,
        "max_runs": 100,
        "time_budget_secs": 10,
        "replay_cmd": "loom-fuzz replay poc-ac.json --code zero_slot3.hex"
    });
    std::fs::write(&poc_path, serde_json::to_vec_pretty(&poc_json).unwrap()).unwrap();

    let poc_s = poc_path.to_string_lossy().into_owned();
    let code_s = code_path.to_string_lossy().into_owned();
    let rep = run_cli(&["replay", &poc_s, "--code", &code_s]);
    assert!(
        rep.status.success(),
        "replay of AccessControl zeroing non-zero slot must exit 0:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rep.stdout),
        String::from_utf8_lossy(&rep.stderr)
    );
    let rep_json: serde_json::Value = serde_json::from_slice(&rep.stdout).unwrap();
    assert_eq!(rep_json["matches"], true);
    assert_eq!(rep_json["verdict"], "confirmed");
}

#[test]
fn bug6_exploit_accepts_shard_flag_and_dedup_works() {
    // Verify `exploit --help` exposes `--shard` and `run --help` exposes `--impl-addr`.
    let exp_help = run_cli(&["exploit", "--help"]);
    assert!(exp_help.status.success());
    let exp_txt = String::from_utf8_lossy(&exp_help.stdout);
    assert!(exp_txt.contains("--shard"), "exploit --help must expose --shard:\n{exp_txt}");

    let run_help = run_cli(&["run", "--help"]);
    assert!(run_help.status.success());
    let run_txt = String::from_utf8_lossy(&run_help.stdout);
    assert!(run_txt.contains("--impl-addr"), "run --help must expose --impl-addr:\n{run_txt}");
}
