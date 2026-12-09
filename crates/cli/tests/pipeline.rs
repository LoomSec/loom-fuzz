//! End-to-end CLI pipeline tests for `loom-fuzz` v0.3 GPU-native Neural CEGIS:
//! 1. `export-graph` -> canonical `loom-graph@1` JSON.
//! 2. `eval-cegis` -> exact `sat_confirmed` (`reward = 1.0`) & `unsat` (`reward = 0.0` + `UnsatCore`) JSONL.
//! 3. `run --model-url <local_mock>` (2-round CEGIS loop: UNSAT core -> repaired 2-step SAT + revm confirm)
//!    -> `loom-fuzz-poc@3` `poc.json` -> `replay` exit 0 -> `exploit` `forge test` GREEN!
//! 4. `run` without `--model-url` -> fails closed with non-zero exit (zero CPU fallback).

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use loom_fuzz_oracle::{bytes_hex, POC_FORMAT};

fn loom_fuzz_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_loom-fuzz"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("loom_cli_v03_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

/// Builds a real 2-function EVM contract (verified exact offsets):
/// - `0x11111111()`: `SSTORE(0, 1); STOP`
/// - `0x22222222(uint256 x)`: `require(SLOAD(0) == 1); require(x == 0x1337); SSTORE(1, 0xbeef); STOP`
///
/// Returns `(runtime_bytes, sstore_pc)` where `sstore_pc` is the PC of `SSTORE(1, 0xbeef)`.
fn build_two_step_contract() -> (Vec<u8>, u32) {
    // Dispatcher:
    //  0x00: 60 00          PUSH1 0
    //  0x02: 35             CALLDATALOAD
    //  0x03: 60 e0          PUSH1 0xe0
    //  0x05: 1c             SHR
    //  0x06: 80             DUP1
    //  0x07: 63 11 11 11 11 PUSH4 0x11111111
    //  0x0c: 14             EQ
    //  0x0d: 60 1d          PUSH1 0x1d  (unlock)
    //  0x0f: 57             JUMPI
    //  0x10: 63 22 22 22 22 PUSH4 0x22222222
    //  0x15: 14             EQ
    //  0x16: 60 24          PUSH1 0x24  (trigger)
    //  0x18: 57             JUMPI
    //  0x19: 60 00 80 fd    REVERT
    //
    // unlock (0x1d):
    //  0x1d: 5b             JUMPDEST
    //  0x1e: 60 01          PUSH1 1 (val)
    //  0x20: 60 00          PUSH1 0 (slot)
    //  0x22: 55             SSTORE
    //  0x23: 00             STOP
    //
    // trigger (0x24):
    //  0x24: 5b             JUMPDEST
    //  0x25: 60 00          PUSH1 0
    //  0x27: 54             SLOAD
    //  0x28: 60 01          PUSH1 1
    //  0x2a: 14             EQ
    //  0x2b: 15             ISZERO
    //  0x2c: 60 44          PUSH1 0x44 (rev)
    //  0x2e: 57             JUMPI
    //  0x2f: 60 04          PUSH1 4
    //  0x31: 35             CALLDATALOAD
    //  0x32: 61 13 37       PUSH2 0x1337
    //  0x35: 14             EQ
    //  0x36: 15             ISZERO
    //  0x37: 60 44          PUSH1 0x44 (rev)
    //  0x39: 57             JUMPI
    //  0x3a: 61 be ef       PUSH2 0xbeef (val)
    //  0x3d: 60 01          PUSH1 1 (slot)
    //  0x3f: 55             SSTORE      <-- target PC = 0x3f = 63!
    //  0x40: 00             STOP
    //  0x41: 00 00 00       padding
    //  0x44: 5b 60 00 80 fd JUMPDEST REVERT
    let code = vec![
        0x60, 0x00, 0x35, 0x60, 0xe0, 0x1c, 0x80, 0x63, 0x11, 0x11, 0x11, 0x11, 0x14, 0x60, 0x1d,
        0x57, 0x63, 0x22, 0x22, 0x22, 0x22, 0x14, 0x60, 0x24, 0x57, 0x60, 0x00, 0x80, 0xfd,
        // 0x1d: unlock
        0x5b, 0x60, 0x01, 0x60, 0x00, 0x55, 0x00,
        // 0x24: trigger
        0x5b, 0x60, 0x00, 0x54, 0x60, 0x01, 0x14, 0x15, 0x60, 0x44, 0x57, 0x60, 0x04, 0x35, 0x61,
        0x13, 0x37, 0x14, 0x15, 0x60, 0x44, 0x57, 0x61, 0xbe, 0xef, 0x60, 0x01, 0x55, 0x00, 0x00,
        0x00, 0x00, // 0x44: revert
        0x5b, 0x60, 0x00, 0x80, 0xfd,
    ];
    assert_eq!(code[0x1d], 0x5b);
    assert_eq!(code[0x24], 0x5b);
    assert_eq!(code[0x3f], 0x55);
    assert_eq!(code[0x44], 0x5b);
    (code, 0x3f)
}

#[test]
fn export_graph_produces_valid_loom_graph_v1_json() {
    let dir = temp_dir("export_graph");
    let (code, _) = build_two_step_contract();
    let code_path = dir.join("two_step.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    let out = Command::new(loom_fuzz_bin())
        .args(["export-graph", "--code"])
        .arg(&code_path)
        .output()
        .expect("run loom-fuzz export-graph");
    assert!(
        out.status.success(),
        "export-graph failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("export-graph must output valid JSON");
    assert_eq!(json["schema"], "loom-graph@1");
    assert_eq!(json["contracts"].as_array().unwrap().len(), 1);
    assert!(json["nodes"].as_array().unwrap().len() >= 6);
    assert!(!json["edges"].as_array().unwrap().is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eval_cegis_streams_sat_confirmed_and_unsat_core_jsonl() {
    let dir = temp_dir("eval_cegis");
    let (code, target_pc) = build_two_step_contract();
    let code_path = dir.join("two_step.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    let goal = serde_json::json!({
        "kind": "loom_hit",
        "contract": 0,
        "selector": "0x22222222",
        "target_pcs": [target_pc],
        "family": "access_control"
    });

    // Line 1: Incomplete 1-step skeleton (must be UNSAT with non-empty UnsatCore).
    let line_unsat = serde_json::json!({
        "id": "s_unsat",
        "goal": goal,
        "skeleton": {
            "goal": goal,
            "steps": [
                {
                    "kind": "call",
                    "contract": 0,
                    "selector": "0x22222222",
                    "args": [{ "kind": "hole", "name": "x0" }],
                    "value": { "kind": "uint", "value": "0" }
                }
            ]
        }
    });

    // Line 2: Complete 2-step skeleton (must be SAT_CONFIRMED with reward=1.0 and poc@3).
    let line_sat = serde_json::json!({
        "id": "s_sat",
        "goal": goal,
        "skeleton": {
            "goal": goal,
            "steps": [
                {
                    "kind": "call",
                    "contract": 0,
                    "selector": "0x11111111",
                    "args": [],
                    "value": { "kind": "uint", "value": "0" }
                },
                {
                    "kind": "call",
                    "contract": 0,
                    "selector": "0x22222222",
                    "args": [{ "kind": "hole", "name": "x0" }],
                    "value": { "kind": "uint", "value": "0" }
                }
            ]
        }
    });

    let stdin_payload = format!("{line_unsat}\n{line_sat}\n");
    let mut child = Command::new(loom_fuzz_bin())
        .args(["eval-cegis", "--code"])
        .arg(&code_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn loom-fuzz eval-cegis");

    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_payload.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait eval-cegis");
    assert!(
        out.status.success(),
        "eval-cegis failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout_str = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<serde_json::Value> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid JSONL line"))
        .collect();
    assert_eq!(lines.len(), 2, "expected 2 JSONL output lines, got: {stdout_str}");

    // Line 0: UNSAT with exact UnsatCore.
    assert_eq!(lines[0]["id"], "s_unsat");
    assert_eq!(lines[0]["verdict"], "unsat");
    assert_eq!(lines[0]["reward"], 0.0);
    assert!(
        !lines[0]["unsat_core"]["guards"]
            .as_array()
            .unwrap()
            .is_empty(),
        "UNSAT line must report non-empty unsat_core.guards: {}",
        lines[0]
    );

    // Line 1: SAT_CONFIRMED with reward=1.0 and valid loom-fuzz-poc@3.
    assert_eq!(lines[1]["id"], "s_sat");
    assert_eq!(lines[1]["verdict"], "sat_confirmed");
    assert_eq!(lines[1]["reward"], 1.0);
    assert_eq!(lines[1]["poc"]["format"], POC_FORMAT);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_cegis_two_round_loop_then_replay_and_forge_exploit_green() {
    let dir = temp_dir("cegis_e2e");
    let (code, target_pc) = build_two_step_contract();
    let code_path = dir.join("two_step.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    // Start a tiny local HTTP mock GPU `/propose` server implementing 2-round CEGIS refinement.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    let rounds_seen = Arc::new(AtomicUsize::new(0));
    let rounds_srv = rounds_seen.clone();

    let server_handle = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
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
            let body_bytes = &buf[header_end.unwrap_or(0)..];
            let req_json: serde_json::Value =
                serde_json::from_slice(body_bytes).expect("parse /propose body");
            let history_len = req_json["unsat_history"].as_array().map_or(0, Vec::len);
            let round = rounds_srv.fetch_add(1, Ordering::SeqCst);

            let goal = req_json["goal"].clone();
            let resp_body = if round == 0 {
                assert_eq!(history_len, 0, "round 0 must start with empty unsat_history");
                serde_json::json!({
                    "skeletons": [{
                        "goal": goal,
                        "steps": [{
                            "kind": "call",
                            "contract": 0,
                            "selector": "0x22222222",
                            "args": [{ "kind": "hole", "name": "x0" }],
                            "value": { "kind": "uint", "value": "0" }
                        }]
                    }],
                    "logprobs": [-0.5],
                    "latency_ms": 1.0
                })
            } else {
                assert!(
                    history_len >= 1,
                    "round 1 must receive Round 0's MinimalUnsatCore!"
                );
                serde_json::json!({
                    "skeletons": [{
                        "goal": goal,
                        "steps": [
                            {
                                "kind": "call",
                                "contract": 0,
                                "selector": "0x11111111",
                                "args": [],
                                "value": { "kind": "uint", "value": "0" }
                            },
                            {
                                "kind": "call",
                                "contract": 0,
                                "selector": "0x22222222",
                                "args": [{ "kind": "hole", "name": "x0" }],
                                "value": { "kind": "uint", "value": "0" }
                            }
                        ]
                    }],
                    "logprobs": [-0.1],
                    "latency_ms": 1.0
                })
            };

            let payload = serde_json::to_string(&resp_body).unwrap();
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            stream.write_all(http.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    // 1. Run 2-round Neural CEGIS loop!
    let run_out_dir = dir.join("run_out");
    let run_out = Command::new(loom_fuzz_bin())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .args([
            "run",
            "--model-url",
            &format!("http://127.0.0.1:{port}"),
            "--code",
        ])
        .arg(&code_path)
        .args([
            "--goal",
            "loom-hit",
            "--family",
            "access_control",
            "--selector",
            "0x22222222",
            "--target-pc",
            &target_pc.to_string(),
            "--max-rounds",
            "4",
            "--batch-g",
            "1",
            "--out",
        ])
        .arg(&run_out_dir)
        .output()
        .expect("run loom-fuzz run");
    server_handle.join().expect("mock GPU server thread");

    assert!(
        run_out.status.success(),
        "loom-fuzz run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let summary: serde_json::Value =
        serde_json::from_slice(&run_out.stdout).expect("parse run summary");
    assert_eq!(summary["confirmed"], true, "expected confirmed: {summary}");
    assert_eq!(summary["rounds_executed"], 2);
    assert_eq!(rounds_seen.load(Ordering::SeqCst), 2);
    assert_eq!(summary["poc_format"], POC_FORMAT);

    let poc_path = run_out_dir.join("poc.json");
    assert!(poc_path.is_file(), "poc.json must be written");

    // 2. Independent deterministic `loom-fuzz replay` -> exit 0!
    let replay_out = Command::new(loom_fuzz_bin())
        .args(["replay"])
        .arg(&poc_path)
        .arg("--code")
        .arg(&code_path)
        .output()
        .expect("run loom-fuzz replay");
    assert!(
        replay_out.status.success(),
        "loom-fuzz replay failed: {}",
        String::from_utf8_lossy(&replay_out.stderr)
    );

    // 3. Foundry PoC synthesis (+ REAL `forge test` -> exit 0 + PASS when `forge` is installed)!
    let has_forge = Command::new("forge").arg("--version").output().is_ok();
    let forge_dir = dir.join("forge_poc");
    let mut exploit_cmd = Command::new(loom_fuzz_bin());
    exploit_cmd
        .env("NO_PROXY", "127.0.0.1,localhost")
        .args(["exploit"])
        .arg(&poc_path)
        .arg("--code")
        .arg(&code_path)
        .arg("--out")
        .arg(&forge_dir);
    if !has_forge {
        exploit_cmd.arg("--no-forge");
    }
    let exploit_out = exploit_cmd.output().expect("run loom-fuzz exploit");
    assert!(
        exploit_out.status.success(),
        "loom-fuzz exploit failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&exploit_out.stdout),
        String::from_utf8_lossy(&exploit_out.stderr)
    );
    assert!(forge_dir.join("foundry.toml").is_file());
    assert!(forge_dir.join("test/PoC.t.sol").is_file());
    if has_forge {
        let exploit_stdout = String::from_utf8_lossy(&exploit_out.stdout);
        assert!(
            exploit_stdout.contains("PASS") || exploit_stdout.contains("passed"),
            "expected forge test PASS in exploit stdout: {exploit_stdout}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_without_model_url_fails_closed() {
    let dir = temp_dir("no_model_url");
    let (code, _) = build_two_step_contract();
    let code_path = dir.join("two_step.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    let out = Command::new(loom_fuzz_bin())
        .args(["run", "--code"])
        .arg(&code_path)
        .output()
        .expect("run loom-fuzz without --model-url");
    assert!(
        !out.status.success(),
        "run without --model-url MUST fail closed (zero CPU fallback)"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--model-url"),
        "expected stderr to mention required --model-url, got: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replay_auto_inherits_poc_fork_metadata_even_with_code() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let dir = temp_dir("replay_fork_inherit");
    let (code, target_pc) = build_two_step_contract();
    let code_path = dir.join("two_step.hex");
    fs::write(&code_path, bytes_hex(&code)).unwrap();

    // Local mock Ethereum JSON-RPC server answering `eth_getBlockByNumber`, `eth_getStorageAt`
    // (returning slot 0 == 1!), `eth_getBalance`, `eth_getTransactionCount`, `eth_getCode`.
    // Notice the 1-step PoC calls ONLY `0x22222222(0x1337)` WITHOUT calling `0x11111111()` and
    // WITHOUT local `prestate` — so replay can ONLY succeed if `cmd_replay` auto-inherits
    // `poc.fork` (even though `--code` was passed and `--fork`/`--fork-block` were omitted!).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock rpc");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();

    let saw_block_rpc = Arc::new(AtomicBool::new(false));
    let saw_storage_rpc = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let saw_blk_srv = saw_block_rpc.clone();
    let saw_sto_srv = saw_storage_rpc.clone();
    let stop_srv = stop_flag.clone();
    let code_hex_srv = bytes_hex(&code);

    let rpc_thread = thread::spawn(move || {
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
                            "eth_getBlockByNumber" => {
                                saw_blk_srv.store(true, Ordering::SeqCst);
                                serde_json::json!({
                                    "number": "0x121eac0",
                                    "hash": "0x1111111111111111111111111111111111111111111111111111111111111111",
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
                                    "timestamp": "0x6553f100",
                                    "transactions": [],
                                    "uncles": [],
                                    "baseFeePerGas": "0x3b9aca00"
                                })
                            }
                            "eth_getStorageAt" => {
                                saw_sto_srv.store(true, Ordering::SeqCst);
                                // Fork slot 0 == 1 unlocks `0x22222222(0x1337)` without prestate!
                                serde_json::json!(
                                    "0x0000000000000000000000000000000000000000000000000000000000000001"
                                )
                            }
                            "eth_getCode" => serde_json::json!(code_hex_srv),
                            "eth_getBalance" => serde_json::json!("0x56bc75e2d63100000"),
                            "eth_getTransactionCount" => serde_json::json!("0x1"),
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
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    // Build a 1-step loom-fuzz-poc@3 with `fork` set, zero `prestate`, calling `0x22222222(0x1337)`.
    let mut cd = vec![0x22, 0x22, 0x22, 0x22];
    let mut arg = [0u8; 32];
    arg[30] = 0x13;
    arg[31] = 0x37;
    cd.extend_from_slice(&arg);

    let poc_json = serde_json::json!({
        "format": POC_FORMAT,
        "digest": "0x1111111111111111111111111111111111111111111111111111111111111111",
        "verdict": "confirmed",
        "goal_kind": "loom_hit",
        "contract_addr": "0x2222222222222222222222222222222222222222",
        "victim_code_addr": "0x2222222222222222222222222222222222222222",
        "hit_meta": {
            "contract": 0,
            "family": "access_control",
            "predicate": "cegis_access_control",
            "func_display": "0x22222222",
            "selector": "0x22222222",
            "target_node": "n0@0x3f",
            "target_pc": target_pc
        },
        "evidence": {
            "trigger_step": 0,
            "target_pc": target_pc,
            "summary": "fork-inherited replay test",
            "guards_verified": 1,
            "guards_skipped": 0
        },
        "steps": [{
            "target": "0x2222222222222222222222222222222222222222",
            "caller": "0x3333333333333333333333333333333333333333",
            "value": "0x0000000000000000000000000000000000000000000000000000000000000000",
            "calldata": bytes_hex(&cd),
            "timestamp_delta": 0,
            "block_delta": 0
        }],
        "prestate": {},
        "fork": {
            "rpc_url": format!("http://127.0.0.1:{port}"),
            "block_number": 19_000_000u64,
            "timestamp": 1_700_000_000u64
        },
        "deployments": [],
        "trace_calls": [],
        "seed": 0,
        "max_runs": 1,
        "time_budget_secs": 1,
        "replay_cmd": "loom-fuzz replay poc.json"
    });
    let poc_path = dir.join("poc_fork.json");
    fs::write(&poc_path, serde_json::to_string_pretty(&poc_json).unwrap()).unwrap();

    // Run `loom-fuzz replay <poc.json> --code <hex>` WITHOUT `--fork` or `--fork-block`!
    let out = Command::new(loom_fuzz_bin())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .args(["replay"])
        .arg(&poc_path)
        .arg("--code")
        .arg(&code_path)
        .output()
        .expect("run loom-fuzz replay");

    stop_flag.store(true, Ordering::SeqCst);
    let _ = rpc_thread.join();

    assert!(
        out.status.success(),
        "replay must auto-inherit poc.fork even when --code is passed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        saw_block_rpc.load(Ordering::SeqCst),
        "expected replay to query pinned block from poc.fork"
    );
    assert!(
        saw_storage_rpc.load(Ordering::SeqCst),
        "expected replay to query storage slot 0 from poc.fork"
    );

    // Also verify `exploit --shard/--code --fork --no-forge` inherits `poc.fork` into `run.sh`.
    let exploit_dir = dir.join("exploit_fork_out");
    let exp_out = Command::new(loom_fuzz_bin())
        .args(["exploit"])
        .arg(&poc_path)
        .arg("--code")
        .arg(&code_path)
        .args(["--fork", "--no-forge", "--out"])
        .arg(&exploit_dir)
        .output()
        .expect("run loom-fuzz exploit --fork --no-forge");
    assert!(
        exp_out.status.success(),
        "exploit --fork --no-forge failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    let run_sh = fs::read_to_string(exploit_dir.join("run.sh")).unwrap();
    assert!(run_sh.contains("--fork-block-number 19000000"));
    assert!(run_sh.contains(&format!("http://127.0.0.1:{port}")));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eval_cegis_offline_fork_cache_dir_and_lep_cache_dir_end_to_end() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let dir = temp_dir("eval_cegis_offline");
    let fork_cache = dir.join("fork_cache");
    let lep_cache = dir.join("lep_cache");
    let (code, target_pc) = build_two_step_contract();
    let code_path = dir.join("two_step.hex");
    let code_hex = bytes_hex(&code);
    fs::write(&code_path, &code_hex).unwrap();

    let block_num = 18_500_000u64;
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback rpc");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_srv = stop_flag.clone();
    let code_hex_srv = code_hex.clone();

    let rpc_thread = thread::spawn(move || {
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
                                "hash": "0x3333333333333333333333333333333333333333333333333333333333333333",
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
                                "timestamp": "0x6553f100",
                                "transactions": [],
                                "uncles": [],
                                "baseFeePerGas": "0x3b9aca00"
                            }),
                            // Fork slot 0 == 1 unlocks 1-step `0x22222222(?x0)`!
                            "eth_getStorageAt" => serde_json::json!(
                                "0x0000000000000000000000000000000000000000000000000000000000000001"
                            ),
                            "eth_getCode" => serde_json::json!(code_hex_srv),
                            "eth_getBalance" => serde_json::json!("0x56bc75e2d63100000"),
                            "eth_getTransactionCount" => serde_json::json!("0x1"),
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
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let goal = serde_json::json!({
        "kind": "loom_hit",
        "contract": 0,
        "selector": "0x22222222",
        "target_pcs": [target_pc],
        "family": "access_control"
    });
    let req_line = serde_json::json!({
        "id": "offline_fork_test",
        "goal": goal,
        "skeleton": {
            "goal": goal,
            "steps": [{
                "kind": "call",
                "contract": 0,
                "selector": "0x22222222",
                "args": [{ "kind": "hole", "name": "x0" }],
                "value": { "kind": "uint", "value": "0" }
            }]
        }
    });
    let payload = format!("{req_line}\n");

    // Phase 1: Online capture populates `fork_cache/block_18500000.json` and `lep_cache/<codehash>.lep`.
    let mut child1 = Command::new(loom_fuzz_bin())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .args([
            "eval-cegis",
            "--code",
        ])
        .arg(&code_path)
        .args([
            "--contract-addr",
            "0x2222222222222222222222222222222222222222",
            "--fork",
            "--fork-url",
            &format!("http://127.0.0.1:{port}"),
            "--fork-block",
            &block_num.to_string(),
            "--fork-cache-dir",
        ])
        .arg(&fork_cache)
        .arg("--lep-cache-dir")
        .arg(&lep_cache)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn online eval-cegis");
    child1.stdin.as_mut().unwrap().write_all(payload.as_bytes()).unwrap();
    let out1 = child1.wait_with_output().expect("wait online eval-cegis");
    assert!(
        out1.status.success(),
        "online eval-cegis failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let res1: serde_json::Value =
        serde_json::from_slice(&out1.stdout).expect("parse online eval-cegis json");
    assert_eq!(res1["verdict"], "sat_confirmed");
    assert_eq!(res1["reward"], 1.0);

    // Shut down mock RPC server completely before offline run!
    stop_flag.store(true, Ordering::SeqCst);
    let _ = rpc_thread.join();

    // Verify block-keyed fork cache and codehash .lep cache both exist on disk.
    let block_cache_file = fork_cache.join(format!("block_{block_num}.json"));
    assert!(
        block_cache_file.is_file(),
        "expected block-keyed cache file {}",
        block_cache_file.display()
    );
    let lep_entries: Vec<_> = fs::read_dir(&lep_cache)
        .expect("read lep_cache")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("lep"))
        .collect();
    assert_eq!(
        lep_entries.len(),
        1,
        "expected exactly 1 cached <codehash>.lep shard in lep_cache"
    );

    // Phase 2: Air-gapped offline eval-cegis — NO --fork-url, NO BLOCKMACHINE_RPC_URL, NO RPC server!
    let mut child2 = Command::new(loom_fuzz_bin())
        .env_remove("BLOCKMACHINE_RPC_URL")
        .env_remove("BLOCKMACHINE_API_KEY")
        .args(["eval-cegis", "--code"])
        .arg(&code_path)
        .args([
            "--contract-addr",
            "0x2222222222222222222222222222222222222222",
            "--fork",
            "--fork-block",
            &block_num.to_string(),
            "--fork-cache-dir",
        ])
        .arg(&fork_cache)
        .arg("--lep-cache-dir")
        .arg(&lep_cache)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn offline eval-cegis");
    child2.stdin.as_mut().unwrap().write_all(payload.as_bytes()).unwrap();
    let out2 = child2.wait_with_output().expect("wait offline eval-cegis");
    assert!(
        out2.status.success(),
        "offline eval-cegis failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let res2: serde_json::Value =
        serde_json::from_slice(&out2.stdout).expect("parse offline eval-cegis json");
    assert_eq!(res2["verdict"], "sat_confirmed");
    assert_eq!(res2["reward"], 1.0);

    let _ = fs::remove_dir_all(&dir);
}
