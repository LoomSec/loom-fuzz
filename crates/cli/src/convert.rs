//! Clean conversion layer between `loom-fuzz-cegis` concrete execution types and
//! `loom-fuzz-oracle` witness/PoC types (`loom-fuzz-poc@3`).

use std::collections::BTreeMap;

use alloy_primitives::{Address, U256};
use loom_fuzz_cegis::{
    CallKind as CegisCallKind, Deployment, DiagnosticTrace, TerminalEconReport, TxSequence,
};
use loom_fuzz_oracle::{
    addr_hex, bytes_hex, CallEvent as OracleCallEvent, CallKind as OracleCallKind, EconValuation,
    LogEvent as OracleLogEvent, PocDeployment, StepTrace, StorageWrite as OracleStorageWrite,
    TokenLiquidation, TxStep as OracleTxStep, WitnessTrace,
};

/// Converts a `cegis` `DiagnosticTrace` + `TxSequence` into an `oracle::WitnessTrace`.
#[allow(clippy::too_many_arguments)]
pub fn to_witness_trace(
    seq: &TxSequence,
    trace: &DiagnosticTrace,
    prestate: &BTreeMap<[u8; 32], [u8; 32]>,
    target_pcs: &[u32],
    block_number: u64,
    timestamp: u64,
) -> WitnessTrace {
    let mut steps = Vec::with_capacity(seq.steps.len());

    for (idx, step) in seq.steps.iter().enumerate() {
        let outcome = trace.step_outcomes.get(idx).copied();
        let success = outcome.is_some_and(|o| o.is_success());
        let reverted = outcome.is_some_and(|o| !o.is_success());
        let return_data = trace
            .step_return_data
            .get(idx)
            .cloned()
            .unwrap_or_default();

        let step_calls: Vec<OracleCallEvent> = trace
            .calls
            .iter()
            .filter(|c| c.step as usize == idx)
            .map(|c| {
                let selector = c.input.get(..4).and_then(|s| s.try_into().ok());
                OracleCallEvent {
                    step_idx: idx,
                    depth: c.depth,
                    from: c.from.0 .0,
                    to: c.to.0 .0,
                    code_addr: c.code_addr.0 .0,
                    kind: map_call_kind(c.kind),
                    pc: c.pc.unwrap_or(0),
                    selector,
                    value: c.value.to_be_bytes::<32>(),
                    input: c.input.clone(),
                    output: c.output.clone(),
                    success: c.success,
                }
            })
            .collect();

        let step_writes: Vec<OracleStorageWrite> = trace
            .storage_writes
            .iter()
            .filter(|w| w.step as usize == idx)
            .map(|w| OracleStorageWrite {
                step_idx: idx,
                contract: w.contract.0 .0,
                slot: w.slot.to_be_bytes::<32>(),
                old_value: w.old_value.to_be_bytes::<32>(),
                new_value: w.value.to_be_bytes::<32>(),
                pc: w.pc,
            })
            .collect();

        let step_logs: Vec<OracleLogEvent> = trace
            .logs
            .iter()
            .filter(|l| l.step as usize == idx)
            .map(|l| OracleLogEvent {
                step_idx: idx,
                address: l.contract.0 .0,
                topics: l.topics.iter().map(|t| t.to_be_bytes::<32>()).collect(),
                data: l.data.clone(),
            })
            .collect();

        let mut storage_before = BTreeMap::new();
        let mut storage_after = BTreeMap::new();
        for r in &trace.storage_reads {
            if r.step as usize == idx {
                storage_before
                    .entry((r.contract.0 .0, r.slot.to_be_bytes::<32>()))
                    .or_insert_with(|| r.value.to_be_bytes::<32>());
            }
        }
        for w in &trace.storage_writes {
            if w.step as usize == idx {
                storage_before
                    .entry((w.contract.0 .0, w.slot.to_be_bytes::<32>()))
                    .or_insert_with(|| w.old_value.to_be_bytes::<32>());
                storage_after.insert(
                    (w.contract.0 .0, w.slot.to_be_bytes::<32>()),
                    w.value.to_be_bytes::<32>(),
                );
            }
        }

        let target_frame_hit = trace.arrival_step == Some(idx)
            || !trace.visited_pcs.is_empty()
            || step_calls
                .iter()
                .any(|c| c.code_addr == trace.victim_code_address.0 .0);
        let mut hit_pcs = trace.visited_pcs.clone();
        if let Some(arr_pc) = trace.arrival_pc {
            if trace.arrival_step == Some(idx) && !hit_pcs.contains(&arr_pc) {
                hit_pcs.push(arr_pc);
            }
        }
        for c in &step_calls {
            if c.code_addr == trace.victim_code_address.0 .0 && !hit_pcs.contains(&c.pc) {
                hit_pcs.push(c.pc);
            }
        }
        for w in &step_writes {
            if w.contract == trace.victim_address.0 .0 && !hit_pcs.contains(&w.pc) {
                hit_pcs.push(w.pc);
            }
        }
        if target_frame_hit && hit_pcs.is_empty() {
            hit_pcs.extend_from_slice(target_pcs);
        }

        steps.push(StepTrace {
            step: OracleTxStep {
                target: step.target.0 .0,
                caller: step.caller.0 .0,
                value: step.value.to_be_bytes::<32>(),
                calldata: step.calldata.clone(),
                timestamp_delta: step.timestamp_delta,
                block_delta: step.block_delta,
            },
            success,
            reverted,
            gas_used: if idx + 1 == seq.steps.len() {
                trace.gas_used
            } else {
                0
            },
            return_data,
            target_frame_hit,
            hit_pcs_in_target_frame: hit_pcs,
            calls: step_calls,
            storage_writes: step_writes,
            logs: step_logs,
            storage_before,
            storage_after,
        });
    }

    let codes: BTreeMap<[u8; 20], Vec<u8>> = trace
        .touched_codes
        .iter()
        .map(|(addr, code)| (addr.0 .0, code.clone()))
        .collect();

    WitnessTrace {
        contract_addr: trace.victim_address.0 .0,
        victim_code_addr: trace.victim_code_address.0 .0,
        steps,
        prestate: prestate.clone(),
        codes,
        balances: BTreeMap::new(),
        block_number,
        timestamp,
    }
}

/// Converts `cegis::TerminalEconReport` into `oracle::EconValuation` for fail-closed `judge_econ`.
pub fn to_econ_valuation(report: &TerminalEconReport, min_profit_wei: &str) -> EconValuation {
    EconValuation {
        coalition: report.coalition.iter().map(|a| a.0 .0).collect(),
        initial_eth_wei: report.initial_eth_wei.to_string(),
        terminal_eth_wei: report.terminal_eth_wei.to_string(),
        token_liquidations: report
            .token_liquidations
            .iter()
            .map(|q| TokenLiquidation {
                token: q.token.0 .0,
                amount: q.delta_amount.to_string(),
                eth_out_wei: q.eth_out_wei.to_string(),
                pool: q.pool.0 .0,
            })
            .collect(),
        gas_cost_wei: report.gas_cost_wei.to_string(),
        net_delta_wei: report.net_delta_wei.to_string(),
        min_profit_wei: min_profit_wei.to_string(),
    }
}

/// Converts SMT-materialized `cegis::Deployment` records into `oracle::PocDeployment` records.
pub fn to_poc_deployments(deps: &[Deployment]) -> Vec<PocDeployment> {
    deps.iter()
        .map(|d| PocDeployment {
            address: addr_hex(d.address.0 .0),
            runtime_hex: bytes_hex(&d.runtime),
        })
        .collect()
}

/// Converts `oracle::PocDeployment` records back into `cegis::Deployment` records for `replay`.
pub fn from_poc_deployments(deps: &[PocDeployment]) -> Result<Vec<Deployment>, String> {
    let mut out = Vec::with_capacity(deps.len());
    for (idx, d) in deps.iter().enumerate() {
        let addr = loom_fuzz_oracle::hex_addr(&d.address)
            .map_err(|e| format!("deployments[{idx}].address: {e}"))?;
        let code = loom_fuzz_oracle::hex_bytes(&d.runtime_hex)
            .map_err(|e| format!("deployments[{idx}].runtime_hex: {e}"))?;
        out.push(Deployment {
            address: Address::from(addr),
            runtime: code.into(),
            balance: U256::ZERO,
        });
    }
    Ok(out)
}

fn map_call_kind(k: CegisCallKind) -> OracleCallKind {
    match k {
        CegisCallKind::Call => OracleCallKind::Call,
        CegisCallKind::CallCode => OracleCallKind::CallCode,
        CegisCallKind::DelegateCall => OracleCallKind::DelegateCall,
        CegisCallKind::StaticCall => OracleCallKind::StaticCall,
        CegisCallKind::Create => OracleCallKind::Create,
        CegisCallKind::Create2 => OracleCallKind::Create2,
        CegisCallKind::SelfDestruct => OracleCallKind::SelfDestruct,
    }
}
