//! Concrete `revm 42` execution & conversion helpers connecting `loom-fuzz-fuzzer::vm`
//! and `loom-fuzz-oracle` (`loom-fuzz-poc@4`) for `concrete-check`, `fuzz`, and `replay`.

use std::collections::BTreeMap;
use std::sync::Arc;

use alloy_primitives::{Address, Bytes, TxKind, U256};
use loom_fuzz_fuzzer::{BaseState, CommittedTxRecord, Deployment, StateTreeConfig, WorldDb};
use loom_fuzz_oracle::{
    addr_hex, bytes_hex, hex_addr, hex_bytes, PocDeployment, StepTrace, TxStep, WitnessTrace,
};
use revm::context::{BlockEnv, CfgEnv, Context, TxEnv};
use revm::context_interface::result::ExecutionResult;
use revm::database_interface::DatabaseCommit;
use revm::primitives::hardfork::SpecId;
use revm::{ExecuteEvm, MainBuilder, MainContext};

/// Outcome of executing a concrete transaction sequence on `WorldDb`.
pub struct ConcreteExecResult {
    pub witness_trace: WitnessTrace,
    pub total_gas_used: u64,
    pub all_succeeded: bool,
    pub final_timestamp: u64,
    pub final_block: u64,
    pub term_db: WorldDb,
}

/// Executes a concrete transaction sequence deterministically on `revm 42` (`WorldDb`),
/// installing `deployments`, advancing `timestamp_delta`/`block_delta` before each step,
/// and committing state transitions on success.
#[allow(clippy::too_many_arguments)]
pub fn exec_concrete_steps(
    base: Arc<BaseState>,
    deployments: &[Deployment],
    steps: &[TxStep],
    contract_addr: [u8; 20],
    victim_code_addr: [u8; 20],
    prestate: &BTreeMap<[u8; 32], [u8; 32]>,
    gas_per_tx: u64,
    gas_price_wei: u128,
    initial_timestamp: u64,
    initial_block: u64,
) -> ConcreteExecResult {
    let mut db = WorldDb::new(base);
    for dep in deployments {
        db.install_deployment(dep);
    }

    let mut cur_ts = initial_timestamp;
    let mut cur_blk = initial_block;
    let mut total_gas_used = 0u64;
    let mut all_succeeded = !steps.is_empty();
    let mut step_traces = Vec::with_capacity(steps.len());

    for step in steps {
        cur_ts = cur_ts.saturating_add(step.timestamp_delta);
        cur_blk = cur_blk.saturating_add(step.block_delta);

        let caller = Address::from(step.caller);
        let target = Address::from(step.target);
        let value = U256::from_be_bytes(step.value);

        let exec_res = {
            let ctx = Context::mainnet()
                .with_db(&mut db)
                .modify_cfg_chained(|c: &mut CfgEnv| {
                    c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                    c.disable_nonce_check = true;
                    c.disable_eip3607 = true;
                })
                .modify_block_chained(|b: &mut BlockEnv| {
                    b.timestamp = U256::from(cur_ts);
                    b.number = U256::from(cur_blk);
                });
            let mut evm = ctx.build_mainnet();
            let tx = match TxEnv::builder()
                .caller(caller)
                .kind(TxKind::Call(target))
                .value(value)
                .data(Bytes::from(step.calldata.clone()))
                .gas_limit(gas_per_tx)
                .gas_price(gas_price_wei)
                .build()
            {
                Ok(t) => t,
                Err(_) => {
                    all_succeeded = false;
                    step_traces.push(StepTrace {
                        step: step.clone(),
                        success: false,
                        reverted: true,
                        gas_used: 0,
                        return_data: Vec::new(),
                        target_frame_hit: false,
                        hit_pcs_in_target_frame: Vec::new(),
                        calls: Vec::new(),
                        storage_writes: Vec::new(),
                        logs: Vec::new(),
                        storage_before: BTreeMap::new(),
                        storage_after: BTreeMap::new(),
                    });
                    break;
                }
            };
            evm.transact(tx)
        };

        match exec_res {
            Ok(res) => {
                let gas_used = res.result.tx_gas_used();
                total_gas_used = total_gas_used.saturating_add(gas_used);
                match res.result {
                    ExecutionResult::Success { output, .. } => {
                        db.commit(res.state);
                        step_traces.push(StepTrace {
                            step: step.clone(),
                            success: true,
                            reverted: false,
                            gas_used,
                            return_data: output.into_data().to_vec(),
                            target_frame_hit: true,
                            hit_pcs_in_target_frame: Vec::new(),
                            calls: Vec::new(),
                            storage_writes: Vec::new(),
                            logs: Vec::new(),
                            storage_before: BTreeMap::new(),
                            storage_after: BTreeMap::new(),
                        });
                    }
                    ExecutionResult::Revert { output, .. } => {
                        all_succeeded = false;
                        step_traces.push(StepTrace {
                            step: step.clone(),
                            success: false,
                            reverted: true,
                            gas_used,
                            return_data: output.to_vec(),
                            target_frame_hit: false,
                            hit_pcs_in_target_frame: Vec::new(),
                            calls: Vec::new(),
                            storage_writes: Vec::new(),
                            logs: Vec::new(),
                            storage_before: BTreeMap::new(),
                            storage_after: BTreeMap::new(),
                        });
                        break;
                    }
                    ExecutionResult::Halt { .. } => {
                        all_succeeded = false;
                        step_traces.push(StepTrace {
                            step: step.clone(),
                            success: false,
                            reverted: true,
                            gas_used,
                            return_data: Vec::new(),
                            target_frame_hit: false,
                            hit_pcs_in_target_frame: Vec::new(),
                            calls: Vec::new(),
                            storage_writes: Vec::new(),
                            logs: Vec::new(),
                            storage_before: BTreeMap::new(),
                            storage_after: BTreeMap::new(),
                        });
                        break;
                    }
                }
            }
            Err(_) => {
                all_succeeded = false;
                step_traces.push(StepTrace {
                    step: step.clone(),
                    success: false,
                    reverted: true,
                    gas_used: 0,
                    return_data: Vec::new(),
                    target_frame_hit: false,
                    hit_pcs_in_target_frame: Vec::new(),
                    calls: Vec::new(),
                    storage_writes: Vec::new(),
                    logs: Vec::new(),
                    storage_before: BTreeMap::new(),
                    storage_after: BTreeMap::new(),
                });
                break;
            }
        }
    }

    let witness_trace = WitnessTrace {
        contract_addr,
        victim_code_addr,
        steps: step_traces,
        prestate: prestate.clone(),
        codes: BTreeMap::new(),
        balances: BTreeMap::new(),
        block_number: initial_block,
        timestamp: initial_timestamp,
    };

    ConcreteExecResult {
        witness_trace,
        total_gas_used,
        all_succeeded,
        final_timestamp: cur_ts,
        final_block: cur_blk,
        term_db: db,
    }
}

/// Extracts materialized router/callback [`PocDeployment`] entries from a winning committed trace.
pub fn deployments_from_committed_txs(
    txs: &[CommittedTxRecord],
    tree_cfg: &StateTreeConfig,
) -> Vec<PocDeployment> {
    let mut seen: BTreeMap<[u8; 20], Vec<u8>> = BTreeMap::new();
    for tx in txs {
        if let Some(ref code) = tx.router_runtime {
            seen.insert(tx.router_target.into_array(), code.clone());
        }
        if let Some(ref code) = tx.callback_runtime {
            seen.insert(tree_cfg.callback_addr.into_array(), code.clone());
        }
    }
    seen.into_iter()
        .map(|(addr, code)| PocDeployment {
            address: addr_hex(addr),
            runtime_hex: bytes_hex(&code),
        })
        .collect()
}

/// Converts `oracle::PocDeployment` records into `fuzzer::Deployment` records for `replay`.
pub fn from_poc_deployments(deps: &[PocDeployment]) -> Result<Vec<Deployment>, String> {
    let mut out = Vec::with_capacity(deps.len());
    for (idx, d) in deps.iter().enumerate() {
        let addr = hex_addr(&d.address)
            .map_err(|e| format!("deployments[{idx}].address: {e}"))?;
        let code = hex_bytes(&d.runtime_hex)
            .map_err(|e| format!("deployments[{idx}].runtime_hex: {e}"))?;
        out.push(Deployment {
            address: Address::from(addr),
            runtime: code,
            balance: U256::ZERO,
        });
    }
    Ok(out)
}
