//! Clean adapter helpers converting between `loom-fuzz-engine` and `loom-fuzz-oracle`,
//! plus CLI parsing utilities (hex, prestate, deployments, seed calldata, fork block pinning).

use std::collections::BTreeMap;
use std::path::Path;

use alloy_primitives::{Address, Bytes, U256};
use loom_fuzz_engine::{
    callback_driver_runtime, forwarder_runtime, responder_runtime, responder_runtime_sender,
    CallKind as EngCallKind, Deployment, DiagnosticTrace, TxSequence, TxStep as EngTxStep,
};
use loom_fuzz_oracle::{
    hex_addr, hex_bytes, hex_word, CallEvent as OraCallEvent, CallKind as OraCallKind,
    LogEvent as OraLogEvent, StepTrace, StorageWrite, TxStep as OraTxStep, WitnessTrace,
};

/// Default victim address used when `--contract-addr` is not supplied in offline mode.
pub const DEFAULT_CONTRACT_ADDR: [u8; 20] = [0x22; 20];
/// Default attacker EOA caller address.
pub const DEFAULT_CALLER_ADDR: [u8; 20] = [0x33; 20];
/// Default programmable callback-driver helper address (`0x0000...CA11`) auto-deployed for
/// reentrancy/callback hits when no custom callback contract is provided.
pub const DEFAULT_CALLBACK_DRIVER_ADDR: [u8; 20] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0xca, 0x11,
];

fn map_call_kind(k: EngCallKind) -> OraCallKind {
    match k {
        EngCallKind::Call => OraCallKind::Call,
        EngCallKind::CallCode => OraCallKind::CallCode,
        EngCallKind::DelegateCall => OraCallKind::DelegateCall,
        EngCallKind::StaticCall => OraCallKind::StaticCall,
        EngCallKind::Create => OraCallKind::Create,
        EngCallKind::Create2 => OraCallKind::Create2,
        EngCallKind::SelfDestruct => OraCallKind::SelfDestruct,
    }
}

/// Converts an `engine::TxSequence` + `engine::DiagnosticTrace` into an `oracle::WitnessTrace`.
///
/// Crucially reconstructs each [`OraCallEvent::code_addr`] as the **calling frame's bytecode
/// address** using a per-step call-depth stack (since `engine::CallEvent::code_addr` stores the
/// callee's `bytecode_address`), ensuring exact `(victim_code_addr, pc)` alignment across direct
/// calls, forwarder proxies, and proxy `DELEGATECALL` -> implementation/facet chains.
pub fn diagnostic_to_witness(
    seq: &TxSequence,
    trace: &DiagnosticTrace,
    prestate: &BTreeMap<U256, U256>,
    block_number: u64,
    timestamp: u64,
) -> WitnessTrace {
    let contract_addr: [u8; 20] = trace.victim_address.into();
    let victim_code_addr: [u8; 20] = trace.victim_code_address.into();

    let mut ora_prestate: BTreeMap<[u8; 32], [u8; 32]> = BTreeMap::new();
    let mut live_storage: BTreeMap<([u8; 20], [u8; 32]), [u8; 32]> = BTreeMap::new();
    for (&slot, &val) in prestate {
        let sk = slot.to_be_bytes::<32>();
        let sv = val.to_be_bytes::<32>();
        ora_prestate.insert(sk, sv);
        live_storage.insert((contract_addr, sk), sv);
    }

    let mut steps = Vec::with_capacity(seq.steps.len());
    for (idx, step) in seq.steps.iter().enumerate() {
        let outcome = trace
            .step_outcomes
            .get(idx)
            .copied()
            .unwrap_or(loom_fuzz_engine::OutcomeKind::Invalid);
        let success = outcome.is_success();
        let reverted = !success;
        let return_data = trace
            .step_return_data
            .get(idx)
            .cloned()
            .unwrap_or_default();

        let mut storage_before = live_storage.clone();
        // Seed pre-step storage with real pre-SSTORE old_values and observed SLOADs (first-write-wins
        // so intra-step post-SSTORE reads never overwrite the pre-step storage snapshot).
        for w in trace.storage_writes.iter().filter(|w| w.step as usize == idx) {
            let acct: [u8; 20] = w.contract.into();
            let slot = w.slot.to_be_bytes::<32>();
            let old_val = w.old_value.to_be_bytes::<32>();
            storage_before.entry((acct, slot)).or_insert(old_val);
        }
        for r in trace.storage_reads.iter().filter(|r| r.step as usize == idx) {
            let acct: [u8; 20] = r.contract.into();
            let slot = r.slot.to_be_bytes::<32>();
            let val = r.value.to_be_bytes::<32>();
            storage_before.entry((acct, slot)).or_insert(val);
        }

        // Filter events for this step.
        let step_eng_calls: Vec<&loom_fuzz_engine::CallEvent> = trace
            .calls
            .iter()
            .filter(|c| c.step as usize == idx)
            .collect();

        // Determine depth-0 executing code address:
        // If this is a proxy -> impl DELEGATECALL (contract_addr != victim_code_addr and depth-1
        // delegatecalls into victim_code_addr), depth-0 is contract_addr (proxy); otherwise when
        // step.target == contract_addr, depth-0 executes victim_code_addr directly.
        let step_target: [u8; 20] = step.target.into();
        let has_proxy_delegate = contract_addr != victim_code_addr
            && step_eng_calls.iter().any(|c| {
                c.depth == 1
                    && c.kind == EngCallKind::DelegateCall
                    && <[u8; 20]>::from(c.code_addr) == victim_code_addr
            });
        let root_code_addr = if step_target == contract_addr && !has_proxy_delegate {
            victim_code_addr
        } else {
            step_target
        };

        let mut frame_code_stack: Vec<[u8; 20]> = vec![root_code_addr];
        let mut ora_calls = Vec::with_capacity(step_eng_calls.len());
        let mut hit_pcs: Vec<u32> = Vec::new();
        let mut target_frame_hit = trace.arrival_step == Some(idx);
        if target_frame_hit {
            if let Some(pc) = trace.arrival_pc {
                hit_pcs.push(pc);
            }
        }

        for c in step_eng_calls {
            let depth = c.depth as usize;
            let caller_code = if depth == 0 {
                root_code_addr
            } else {
                frame_code_stack
                    .get(depth - 1)
                    .copied()
                    .unwrap_or(root_code_addr)
            };
            let callee_code: [u8; 20] = c.code_addr.into();
            if frame_code_stack.len() <= depth {
                frame_code_stack.resize(depth + 1, callee_code);
            } else {
                frame_code_stack[depth] = callee_code;
                frame_code_stack.truncate(depth + 1);
            }

            let pc = c.pc.unwrap_or(0);
            if caller_code == victim_code_addr {
                target_frame_hit = true;
                if !hit_pcs.contains(&pc) {
                    hit_pcs.push(pc);
                }
            }
            if callee_code == victim_code_addr {
                target_frame_hit = true;
            }

            let selector = c.input.get(..4).and_then(|s| s.try_into().ok());
            ora_calls.push(OraCallEvent {
                step_idx: idx,
                depth: c.depth,
                from: c.from.into(),
                to: c.to.into(),
                code_addr: caller_code,
                kind: map_call_kind(c.kind),
                pc,
                selector,
                value: c.value.to_be_bytes::<32>(),
                input: c.input.clone(),
                output: c.output.clone(),
                success: c.success,
            });
        }

        // Convert storage writes using the exact pre-SSTORE old_value recorded by DiagnosticInspector.
        let mut step_writes = Vec::new();
        let mut step_storage = storage_before.clone();
        for w in trace.storage_writes.iter().filter(|w| w.step as usize == idx) {
            let acct: [u8; 20] = w.contract.into();
            let slot = w.slot.to_be_bytes::<32>();
            let old_value = w.old_value.to_be_bytes::<32>();
            let new_value = w.value.to_be_bytes::<32>();
            step_storage.insert((acct, slot), new_value);
            if acct == contract_addr && !hit_pcs.contains(&w.pc) {
                hit_pcs.push(w.pc);
            }
            step_writes.push(StorageWrite {
                step_idx: idx,
                contract: acct,
                slot,
                old_value,
                new_value,
                pc: w.pc,
            });
        }
        // Only commit storage changes to subsequent steps if this step did not revert!
        if success {
            live_storage = step_storage.clone();
        }
        let storage_after = if success {
            live_storage.clone()
        } else {
            storage_before.clone()
        };

        let logs: Vec<OraLogEvent> = trace
            .logs
            .iter()
            .filter(|l| l.step as usize == idx)
            .map(|l| OraLogEvent {
                step_idx: idx,
                address: l.contract.into(),
                topics: l.topics.iter().map(|t| t.to_be_bytes::<32>()).collect(),
                data: l.data.clone(),
            })
            .collect();

        steps.push(StepTrace {
            step: OraTxStep {
                target: step_target,
                caller: step.caller.into(),
                value: step.value.to_be_bytes::<32>(),
                calldata: step.calldata.clone(),
            },
            success,
            reverted,
            gas_used: trace.gas_used / (seq.steps.len().max(1) as u64),
            return_data,
            target_frame_hit,
            hit_pcs_in_target_frame: hit_pcs,
            calls: ora_calls,
            storage_writes: step_writes,
            logs,
            storage_before,
            storage_after,
        });
    }

    let mut codes: BTreeMap<[u8; 20], Vec<u8>> = BTreeMap::new();
    for (&addr, bytes) in &trace.touched_codes {
        if !bytes.is_empty() {
            codes.insert(addr.into(), bytes.clone());
        }
    }

    WitnessTrace {
        contract_addr,
        victim_code_addr,
        steps,
        prestate: ora_prestate,
        codes,
        balances: BTreeMap::new(),
        block_number,
        timestamp,
    }
}

/// Attaches known victim + deployed runtime bytecodes into [`WitnessTrace::codes`] so
/// `EXTCODESIZE`/`EXTCODEHASH` dominating guards evaluate accurately.
pub fn attach_known_codes(
    wt: &mut WitnessTrace,
    victim_code: &[u8],
    deployments: &[Deployment],
) {
    if !victim_code.is_empty() {
        wt.codes
            .entry(wt.victim_code_addr)
            .or_insert_with(|| victim_code.to_vec());
        if wt.contract_addr != wt.victim_code_addr {
            wt.codes
                .entry(wt.contract_addr)
                .or_insert_with(|| victim_code.to_vec());
        }
    }
    for d in deployments {
        if !d.runtime.is_empty() {
            wt.codes
                .entry(d.address.into())
                .or_insert_with(|| d.runtime.to_vec());
        }
    }
}

/// Parses a 20-byte address flag (`0x...`).
pub fn parse_address(s: &str) -> Result<Address, String> {
    hex_addr(s).map(Address::from)
}

/// Parses a 4-byte selector flag (`0x12345678`).
pub fn parse_selector(s: &str) -> Result<[u8; 4], String> {
    let bytes = hex_bytes(s)?;
    if bytes.len() != 4 {
        return Err(format!("expected 4-byte selector, got {} bytes: {s:?}", bytes.len()));
    }
    let mut out = [0u8; 4];
    out.copy_from_slice(&bytes);
    Ok(out)
}

/// Parses a 256-bit hex scalar (`0x...`) into `U256`.
pub fn parse_u256(s: &str) -> Result<U256, String> {
    hex_word(s).map(U256::from_be_bytes)
}

/// Reads a runtime bytecode hex file (`0x...` optional, whitespace trimmed).
pub fn read_code_hex_file(path: &Path) -> Result<(String, Vec<u8>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read bytecode {}: {e}", path.display()))?;
    let trimmed = text.trim().to_string();
    let bytes = hex_bytes(&trimmed)
        .map_err(|e| format!("invalid hex bytecode in {}: {e}", path.display()))?;
    Ok((trimmed, bytes))
}

/// Reads a prestate JSON map (`{ "0xslot": "0xvalue" }`).
pub fn read_prestate_json(path: &Path) -> Result<BTreeMap<U256, U256>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read prestate {}: {e}", path.display()))?;
    let raw: BTreeMap<String, String> = serde_json::from_str(&text)
        .map_err(|e| format!("prestate {} is not a JSON map: {e}", path.display()))?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        out.insert(parse_u256(&k)?, parse_u256(&v)?);
    }
    Ok(out)
}

/// Parses `--deploy <addr>:<spec>` where `<spec>` is `responder`, `responder-sender`,
/// `forwarder`, a path to a hex file, or raw hex runtime bytecode.
pub fn parse_deploy_spec(spec_flag: &str, victim_addr: Address) -> Result<Deployment, String> {
    let (addr_str, spec) = spec_flag.split_once(':').ok_or_else(|| {
        format!(
            "invalid --deploy {spec_flag:?}: expected <addr>:<responder|responder-sender|forwarder|hex-or-file>"
        )
    })?;
    let address = parse_address(addr_str)?;
    let runtime = match spec {
        "responder" => {
            let mut word = [0u8; 32];
            word[31] = 1;
            responder_runtime(word)
        }
        "responder-sender" => responder_runtime_sender(),
        "forwarder" => forwarder_runtime(victim_addr),
        "callback" => callback_driver_runtime(victim_addr, &[]),
        other => {
            let p = Path::new(other);
            if p.is_file() {
                read_code_hex_file(p)?.1
            } else {
                hex_bytes(other)?
            }
        }
    };
    Ok(Deployment {
        address,
        runtime: Bytes::from(runtime),
        balance: U256::from(u128::MAX),
    })
}

/// Parses `--seed-calldata <0x-hex>[@<wei-decimal>]` into an [`EngTxStep`].
pub fn parse_seed_calldata(
    spec: &str,
    target: Address,
    caller: Address,
) -> Result<EngTxStep, String> {
    let (hex_str, value) = match spec.split_once('@') {
        Some((h, wei)) => {
            if h.is_empty() || wei.is_empty() || !wei.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("invalid --seed-calldata {spec:?}: expected <0x-hex>[@<wei>]"));
            }
            let v: u128 = wei
                .parse()
                .map_err(|_| format!("invalid wei value in --seed-calldata: {wei:?}"))?;
            (h, U256::from(v))
        }
        None => (spec, U256::ZERO),
    };
    let calldata = hex_bytes(hex_str)?;
    if calldata.len() < 4 {
        return Err(format!("--seed-calldata must be >= 4 bytes, got {}", calldata.len()));
    }
    Ok(EngTxStep {
        target,
        caller,
        value,
        calldata,
    })
}

/// EIP-1967 standard implementation storage slot (`keccak256("eip1967.proxy.implementation") - 1`).
pub const EIP1967_IMPL_SLOT: &str =
    "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc";
/// Legacy OpenZeppelin `org.zeppelinos.proxy.implementation` storage slot.
pub const OZ_LEGACY_IMPL_SLOT: &str =
    "0x7050c9e0f4ca769c69bd3a8ef740bc37934f8e2c036e5a723fd8ee048ed3f8c3";

fn build_rpc_client(rpc_url: &str, api_key: &str) -> Result<(reqwest::Client, reqwest::Url), String> {
    let url: reqwest::Url = rpc_url
        .parse()
        .map_err(|e| format!("invalid --fork-url {rpc_url:?}: {e}"))?;
    let mut builder = reqwest::Client::builder();
    if matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "::1" | "[::1]"))
        || url.host_str().is_some_and(|h| h.starts_with("127."))
    {
        builder = builder.no_proxy();
    }
    if !api_key.is_empty() {
        let mut headers = reqwest::header::HeaderMap::new();
        let val = reqwest::header::HeaderValue::from_str(&format!("Bearer {api_key}"))
            .map_err(|e| format!("invalid API key header: {e}"))?;
        headers.insert(reqwest::header::AUTHORIZATION, val);
        builder = builder.default_headers(headers);
    }
    let client = builder
        .build()
        .map_err(|e| format!("failed to create HTTP client: {e}"))?;
    Ok((client, url))
}

/// Resolves `--fork-block` (`"latest"` via `eth_blockNumber` JSON-RPC with loopback `no_proxy`,
/// or explicit decimal/hex block number).
pub fn resolve_fork_block(rpc_url: &str, api_key: &str, block_arg: &str) -> Result<u64, String> {
    let trimmed = block_arg.trim();
    if trimmed != "latest" {
        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            return u64::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid hex --fork-block: {block_arg:?}"));
        }
        return trimmed
            .parse::<u64>()
            .map_err(|_| format!("invalid --fork-block (expected number or latest): {block_arg:?}"));
    }

    let (client, url) = build_rpc_client(rpc_url, api_key)?;
    let rt = tokio::runtime::Runtime::new().map_err(|e| format!("tokio runtime: {e}"))?;
    let body: serde_json::Value = rt.block_on(async {
        client
            .post(url)
            .json(&serde_json::json!({
                "jsonrpc": "2.0",
                "method": "eth_blockNumber",
                "params": [],
                "id": 1
            }))
            .send()
            .await
            .map_err(|e| format!("eth_blockNumber request failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("eth_blockNumber HTTP error: {e}"))?
            .json()
            .await
            .map_err(|e| format!("eth_blockNumber JSON decode failed: {e}"))
    })?;
    let hex_str = body
        .get("result")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("eth_blockNumber missing result field: {body}"))?;
    let stripped = hex_str.strip_prefix("0x").unwrap_or(hex_str);
    u64::from_str_radix(stripped, 16)
        .map_err(|_| format!("eth_blockNumber invalid hex result: {hex_str:?}"))
}

/// Queries standard proxy implementation slots (EIP-1967, then legacy OpenZeppelin) via
/// `eth_getStorageAt` at `block_number`, returning the resolved implementation address if non-zero.
pub fn resolve_proxy_impl_addr(
    rpc_url: &str,
    api_key: &str,
    block_number: u64,
    proxy_addr: [u8; 20],
) -> Result<Option<[u8; 20]>, String> {
    let (client, url) = build_rpc_client(rpc_url, api_key)?;
    let rt = tokio::runtime::Runtime::new().map_err(|e| format!("tokio runtime: {e}"))?;
    let addr_hex_str = loom_fuzz_oracle::addr_hex(proxy_addr);
    let block_hex = format!("0x{block_number:x}");

    for slot in [EIP1967_IMPL_SLOT, OZ_LEGACY_IMPL_SLOT] {
        let body: serde_json::Value = rt.block_on(async {
            client
                .post(url.clone())
                .json(&serde_json::json!({
                    "jsonrpc": "2.0",
                    "method": "eth_getStorageAt",
                    "params": [&addr_hex_str, slot, &block_hex],
                    "id": 1
                }))
                .send()
                .await
                .map_err(|e| format!("eth_getStorageAt request failed: {e}"))?
                .error_for_status()
                .map_err(|e| format!("eth_getStorageAt HTTP error: {e}"))?
                .json()
                .await
                .map_err(|e| format!("eth_getStorageAt JSON decode failed: {e}"))
        })?;
        if let Some(res) = body.get("result").and_then(|v| v.as_str()) {
            if let Ok(word) = hex_word(res) {
                let mut impl_addr = [0u8; 20];
                impl_addr.copy_from_slice(&word[12..32]);
                if !loom_fuzz_oracle::is_degenerate_address(impl_addr) {
                    return Ok(Some(impl_addr));
                }
            }
        }
    }
    Ok(None)
}
