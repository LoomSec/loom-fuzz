//! Persistent per-worker `revm` 42 executor, Precision-Tier 3-stage solver driver
//! (Stage A Algebraic + Stage B Gradient + Stage C Incremental QF_BV SMT),
//! universal concolic stub synthesis, resumable `CampaignSession`, and multi-core runner.

use alloy_primitives::{Address, Bytes, TxKind, U256};
use parking_lot::RwLock;
use revm::bytecode::opcode;
use revm::context::{BlockEnv, CfgEnv, Context, ContextTr, TxEnv};
use revm::context_interface::result::{ExecutionResult, HaltReason, SuccessReason};
use revm::handler::MainnetContext;
use revm::primitives::hardfork::SpecId;
use revm::{InspectCommitEvm, MainBuilder, MainContext};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::guide::{build_fast_guidance_from_bytecode, RawDepGraph, RawSlice};
use crate::inspect::branch::BranchMiss;
use crate::inspect::fast::{FastGuidance, FastInspector, KeccakPreimage};
use crate::inspect::taint::TaintInspector;
use crate::inspect::DiagnosticInspector;
use crate::mutate::{
    extract_push_immediates, mutate_step, random_calldata_for_schema, DynamicPools,
};
use crate::rng::Rng;
use crate::sched::bandit::{ArmKey, UcbBandit};
use crate::sched::corpus::{CorpusEntry, SnapshotCorpus};
use crate::sched::precond::{
    detect_token_preconditions, synthesize_provision_chain, TokenPrecondition,
};
use crate::solve::{
    invert_mapping_domain, solve_gradient, solve_guard_term, solve_terms_smt, BranchEval,
    ConcolicEnv, SmtConstraint, DEFAULT_SMT_TIMEOUT,
};
use crate::types::{
    AbiSchema, DiagnosticTrace, EngineConfig, FuzzReport, OracleDecision, OutcomeKind, SlotRoot,
    TargetSpec, TxSequence, TxStep, FALLBACK_SELECTOR,
};
use crate::vm::bytecode::{
    concolic_stub_runtime, is_passive_stub_bytecode, BytecodeCache, StubFallbackMode,
};
use crate::vm::fork::ForkDb;
use crate::vm::snapshot::{SnapshotId, StateDiff};
use crate::vm::worker_db::{BaseState, WorkerDb};

type WorkerCtx = MainnetContext<WorkerDb>;

/// Compact output of one hot-loop `FastInspector` execution.
#[derive(Clone, Debug)]
pub struct FastStepOut {
    pub outcome: OutcomeKind,
    pub gas_used: u64,
    pub truncated: bool,
    pub fitness: f32,
    pub reached: bool,
    pub arrival_pc: Option<u32>,
    pub coverage_hash: u64,
    pub best_miss: Option<BranchMiss>,
    pub has_writes: bool,
    pub return_artifacts: SmallVec<[U256; 16]>,
}

/// Persistent per-worker `revm` instance (reused across every run in the worker thread!).
pub struct WorkerVm {
    evm: revm::handler::MainnetEvm<WorkerCtx, FastInspector>,
    gas_per_tx: u64,
}

impl WorkerVm {
    pub fn new(
        base: Arc<BaseState>,
        guidance: Arc<FastGuidance>,
        gas_per_tx: u64,
        step_cap: u64,
        block_timestamp: u64,
        block_number: u64,
    ) -> Self {
        let db = WorkerDb::new(base);
        let ctx: WorkerCtx = Context::mainnet()
            .with_db(db)
            .modify_cfg_chained(|cfg: &mut CfgEnv| {
                cfg.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                cfg.disable_nonce_check = true;
                cfg.disable_balance_check = true;
            })
            .modify_block_chained(|blk: &mut BlockEnv| {
                blk.timestamp = U256::from(block_timestamp);
                blk.number = U256::from(block_number);
            });
        let evm = ctx.build_mainnet_with_inspector(FastInspector::new(guidance, step_cap));
        Self { evm, gas_per_tx }
    }

    /// Executes a single `TxStep` on top of an optional CoW `StateDiff` snapshot with zero
    /// EVM/Bytecode reallocation.
    pub fn exec_fast_step(
        &mut self,
        snapshot: Option<Arc<StateDiff>>,
        step: &TxStep,
    ) -> FastStepOut {
        self.evm.ctx.db_mut().reset_to_snapshot(snapshot);
        self.evm.ctx.db_mut().ensure_caller_funded(step.caller);
        self.evm.inspector.reset();

        let tx = TxEnv::builder()
            .caller(step.caller)
            .kind(TxKind::Call(step.target))
            .value(step.value)
            .data(Bytes::copy_from_slice(&step.calldata))
            .gas_limit(self.gas_per_tx)
            .build()
            .expect("legacy tx env build");

        let (outcome, gas_used, gas_trunc, ret_bytes) = match self.evm.inspect_tx_commit(tx) {
            Ok(res) => map_exec_result(&res),
            Err(_) => (OutcomeKind::Invalid, self.gas_per_tx, true, Vec::new()),
        };

        let mut return_artifacts = self.evm.inspector.artifacts.clone();
        harvest_return_words(&ret_bytes, &mut return_artifacts);

        let insp = &self.evm.inspector;
        let fitness = insp.lyapunov_potential(outcome);
        let best_miss = if insp.reached {
            insp.best_post_miss
        } else {
            insp.best_miss
        };
        FastStepOut {
            outcome,
            gas_used,
            truncated: insp.step_capped || gas_trunc,
            fitness,
            reached: insp.reached,
            arrival_pc: insp.arrival_pc,
            coverage_hash: insp.coverage_hash(),
            best_miss,
            has_writes: self.evm.ctx.db_ref().has_storage_writes(),
            return_artifacts,
        }
    }

    pub fn inspector(&self) -> &FastInspector {
        &self.evm.inspector
    }

    pub fn export_merged_diff(&self) -> StateDiff {
        self.evm.ctx.db_ref().export_merged_diff()
    }

    pub fn working_storage(&self) -> &FxHashMap<(Address, U256), U256> {
        self.evm.ctx.db_ref().working_storage()
    }

    /// Reads `(addr, slot)` directly against `WorkerDb` mounted on `snapshot` (zero EVM execution).
    pub fn read_storage_at(
        &mut self,
        snapshot: Option<Arc<StateDiff>>,
        addr: Address,
        slot: U256,
    ) -> U256 {
        use revm::database_interface::Database;
        self.evm.ctx.db_mut().reset_to_snapshot(snapshot);
        self.evm
            .ctx
            .db_mut()
            .storage(addr, slot)
            .unwrap_or(U256::ZERO)
    }
}

/// Executes a full `TxSequence` from `BaseState` under `DiagnosticInspector` for
/// exact witness verification & deterministic replay.
pub fn exec_diagnostic_sequence(
    base: Arc<BaseState>,
    cfg: &EngineConfig,
    target: &TargetSpec,
    seq: &TxSequence,
) -> DiagnosticTrace {
    let mut db = WorkerDb::new(base);
    db.set_strict_fork(true);
    let ctx: WorkerCtx = Context::mainnet()
        .with_db(db)
        .modify_cfg_chained(|c: &mut CfgEnv| {
            c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
            c.disable_nonce_check = true;
            c.disable_balance_check = true;
        })
        .modify_block_chained(|b: &mut BlockEnv| {
            b.timestamp = U256::from(cfg.block_timestamp);
            b.number = U256::from(cfg.block_number);
        });

    let init_insp = DiagnosticInspector::new(
        target.victim_code_address,
        target.victim_address,
        target.selector,
        &target.target_pcs,
        cfg.step_cap,
        0,
    );
    let mut evm = ctx.build_mainnet_with_inspector(init_insp);

    let mut trace = DiagnosticTrace {
        victim_address: target.victim_address,
        victim_code_address: target.victim_code_address,
        ..Default::default()
    };

    let mut all_visited_pcs = std::collections::BTreeSet::new();

    for (idx, step) in seq.steps.iter().enumerate() {
        evm.ctx.db_mut().ensure_caller_funded(step.caller);
        evm.inspector = DiagnosticInspector::new(
            target.victim_code_address,
            target.victim_address,
            target.selector,
            &target.target_pcs,
            cfg.step_cap,
            idx as u32,
        );

        let tx = TxEnv::builder()
            .caller(step.caller)
            .kind(TxKind::Call(step.target))
            .value(step.value)
            .data(Bytes::copy_from_slice(&step.calldata))
            .gas_limit(cfg.gas_per_tx)
            .build()
            .expect("legacy tx env");

        let (outcome, gas, gas_trunc, ret) = match evm.inspect_tx_commit(tx) {
            Ok(res) => map_exec_result(&res),
            Err(_) => (OutcomeKind::Invalid, cfg.gas_per_tx, true, Vec::new()),
        };

        let step_trunc = evm.inspector.step_capped || gas_trunc;
        if evm.inspector.reached && trace.arrival_step.is_none() {
            trace.arrival_step = Some(idx);
            trace.arrival_pc = evm.inspector.arrival_pc;
        }
        if trace.arrival_step.is_none() || trace.arrival_step == Some(idx) {
            trace.truncated |= step_trunc;
        }
        trace.gas_used = trace.gas_used.saturating_add(gas);
        trace.step_outcomes.push(outcome);
        trace.step_return_data.push(ret);
        trace.calls.append(&mut evm.inspector.calls);
        trace
            .storage_writes
            .append(&mut evm.inspector.storage_writes);
        trace
            .storage_reads
            .append(&mut evm.inspector.storage_reads);
        for (addr, code) in std::mem::take(&mut evm.inspector.touched_codes) {
            trace.touched_codes.entry(addr).or_insert(code);
        }
        if !outcome.is_success() && evm.inspector.last_cmp.is_some() {
            trace.last_revert_cmp = evm.inspector.last_cmp;
        }
        for rc in std::mem::take(&mut evm.inspector.return_constraints) {
            if trace.return_constraints.len() < 64 {
                trace.return_constraints.push(rc);
            }
        }
        all_visited_pcs.extend(evm.inspector.visited_pcs.iter().copied());
        trace.logs.append(&mut evm.inspector.logs);
    }
    trace.visited_pcs = all_visited_pcs.into_iter().collect();

    trace
}

/// Evaluates whether a failing comparison on a controlled stub's return value implies a concrete
/// `(selector -> word)` rule and upgrades the stub in `BaseState` via `concolic_stub_runtime`.
///
/// Returns `true` if any controlled stub's bytecode was upgraded.
fn apply_concolic_stub_feedback(
    diag: &DiagnosticTrace,
    base: &BaseState,
    controlled_stubs: &FxHashSet<Address>,
    stub_rules: &mut FxHashMap<Address, Vec<(u32, U256)>>,
) -> bool {
    if controlled_stubs.is_empty() || diag.return_constraints.is_empty() {
        return false;
    }
    let reverted = diag.step_outcomes.last().is_some_and(|o| !o.is_success());
    if !reverted {
        return false;
    }

    let mut upgraded_addrs: SmallVec<[Address; 4]> = SmallVec::new();
    for rc in &diag.return_constraints {
        if !controlled_stubs.contains(&rc.callee)
            || rc.word_offset != 0
            || rc.selector == FALLBACK_SELECTOR
        {
            continue;
        }
        let desired = match rc.opcode {
            opcode::EQ => {
                if rc.observed != rc.expected {
                    Some(rc.expected)
                } else {
                    Some(rc.expected.wrapping_add(U256::from(1u64)))
                }
            }
            opcode::LT => {
                if rc.observed >= rc.expected {
                    rc.expected.checked_sub(U256::from(1u64))
                } else {
                    Some(rc.expected)
                }
            }
            opcode::GT => {
                if rc.observed <= rc.expected {
                    rc.expected.checked_add(U256::from(1u64))
                } else {
                    Some(rc.expected)
                }
            }
            opcode::SLT => {
                let obs_lt = signed_lt_u256(rc.observed, rc.expected);
                if obs_lt {
                    Some(rc.expected)
                } else {
                    Some(rc.expected.wrapping_sub(U256::from(1u64)))
                }
            }
            opcode::SGT => {
                let obs_gt = signed_lt_u256(rc.expected, rc.observed);
                if obs_gt {
                    Some(rc.expected)
                } else {
                    Some(rc.expected.wrapping_add(U256::from(1u64)))
                }
            }
            _ => None,
        };
        let Some(val) = desired else {
            continue;
        };
        let rules = stub_rules.entry(rc.callee).or_default();
        let changed = if let Some(existing) = rules.iter_mut().find(|(s, _)| *s == rc.selector) {
            if existing.1 != val {
                existing.1 = val;
                true
            } else {
                false
            }
        } else if rules.len() < 128 {
            rules.push((rc.selector, val));
            true
        } else {
            false
        };
        if changed && !upgraded_addrs.contains(&rc.callee) {
            upgraded_addrs.push(rc.callee);
        }
    }

    for addr in &upgraded_addrs {
        if let Some(rules) = stub_rules.get(addr) {
            let code = concolic_stub_runtime(rules, StubFallbackMode::Origin);
            base.override_deployment(*addr, code);
        }
    }
    !upgraded_addrs.is_empty()
}

#[inline]
fn signed_lt_u256(a: U256, b: U256) -> bool {
    let sign = U256::from(1u64) << 255usize;
    (a ^ sign) < (b ^ sign)
}

/// Runs Precision-Tier dynamic taint + Stage A (algebraic) + Stage B (coordinate descent)
/// + Stage C (incremental `QF_BV` SMT) on a stalled candidate `(snapshot, step)`.
#[allow(clippy::too_many_arguments)]
fn run_precision_solver(
    base: Arc<BaseState>,
    guidance: Arc<FastGuidance>,
    vm: &mut WorkerVm,
    cfg: &EngineConfig,
    target: &TargetSpec,
    snapshot: Option<Arc<StateDiff>>,
    step: &TxStep,
    pools: &DynamicPools,
) -> (Option<TxStep>, Option<u64>) {
    // 1. Run `TaintInspector` once on the stalled step to obtain exact tainted words.
    let mut db = WorkerDb::new(base);
    db.reset_to_snapshot(snapshot.clone());
    db.ensure_caller_funded(step.caller);
    let ctx: WorkerCtx = Context::mainnet()
        .with_db(db)
        .modify_cfg_chained(|c: &mut CfgEnv| {
            c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
            c.disable_nonce_check = true;
            c.disable_balance_check = true;
        })
        .modify_block_chained(|b: &mut BlockEnv| {
            b.timestamp = U256::from(cfg.block_timestamp);
            b.number = U256::from(cfg.block_number);
        });
    let mut taint_evm = ctx.build_mainnet_with_inspector(TaintInspector::new(
        guidance.clone(),
        cfg.step_cap.min(200_000),
    ));
    let tx = TxEnv::builder()
        .caller(step.caller)
        .kind(TxKind::Call(step.target))
        .value(step.value)
        .data(Bytes::copy_from_slice(&step.calldata))
        .gas_limit(cfg.gas_per_tx)
        .build()
        .expect("taint tx env");
    let _ = taint_evm.inspect_tx_commit(tx);

    let branch_is_post = taint_evm.inspector.reached;
    let branches = std::mem::take(&mut taint_evm.inspector.tainted_branches);
    let Some(branch) = branches
        .into_iter()
        .min_by(|a, b| a.dist.total_cmp(&b.dist))
    else {
        return (None, None);
    };
    let taint_mask = (!branch.taint.is_empty()).then_some(branch.taint.word_mask);

    // Helper: build `ConcolicEnv` seeded with live fork/snapshot storage.
    let build_env = |vm: &mut WorkerVm| -> ConcolicEnv {
        let mut storage_map = FxHashMap::default();
        for &(slot, val) in pools.storage.as_slice() {
            storage_map.insert(slot, val);
        }
        for &(slot, val) in &vm.inspector().sload_observed {
            storage_map.insert(slot, val);
        }
        if let Some(ref snap) = snapshot {
            for (&(addr, slot), &val) in &snap.storage {
                if addr == target.victim_address {
                    storage_map.insert(slot, val);
                }
            }
        }
        ConcolicEnv {
            caller: step.caller,
            this_addr: target.victim_address,
            callvalue: step.value,
            calldata: step.calldata.clone(),
            timestamp: U256::from(cfg.block_timestamp),
            block_number: U256::from(cfg.block_number),
            storage: storage_map,
        }
    };

    let cand_improves = |out: &FastStepOut| -> bool {
        if branch_is_post {
            (out.reached && out.outcome.is_success())
                || (out.reached
                    && out
                        .best_miss
                        .is_none_or(|m| m.pc != branch.pc || m.dist < branch.dist))
        } else {
            out.reached
                || out
                    .best_miss
                    .is_none_or(|m| m.pc != branch.pc || m.dist < branch.dist)
        }
    };

    // 2. Stage A: Concolic algebraic inversion if `loom-evm` provided a symbolic Term for `branch.pc`.
    let env_opt = (!target.guard_terms.is_empty()).then(|| build_env(vm));
    if let (Some(hint), Some(ref env)) = (
        target.guard_terms.iter().find(|g| g.pc == branch.pc),
        &env_opt,
    ) {
        let assignments = solve_guard_term(&hint.cond, hint.want_taken, &hint.terms, env);
        for assign in assignments {
            let mut cand = step.clone();
            assign.apply(&mut cand);
            let out = vm.exec_fast_step(snapshot.clone(), &cand);
            if cand_improves(&out) {
                return (Some(cand), taint_mask);
            }
        }
    }

    // 3. Stage B: Angora-style coordinate descent / discrete secant + Keccak key injection.
    let target_pc = branch.pc;
    let keccak_keys = pools.keccak_keys.as_slice();
    let solved = solve_gradient(step, &branch, keccak_keys, 24, |cand| {
        let out = vm.exec_fast_step(snapshot.clone(), cand);
        if (!branch_is_post && out.reached) || (branch_is_post && out.reached && out.outcome.is_success())
        {
            return Some(BranchEval {
                flipped: true,
                dist: 0.0,
                operands: None,
            });
        }
        if let Some(m) = vm
            .inspector()
            .missed_branches
            .iter()
            .find(|m| m.pc == target_pc)
        {
            Some(BranchEval {
                flipped: false,
                dist: m.dist,
                operands: Some((m.op, m.a, m.b, m.want_true)),
            })
        } else if (!branch_is_post && (out.fitness < 1000.0 + branch.dist || out.best_miss.is_none()))
            || (branch_is_post && out.reached && out.best_miss.is_none())
        {
            Some(BranchEval {
                flipped: true,
                dist: 0.0,
                operands: None,
            })
        } else {
            None
        }
    });
    if let Some((s, _)) = solved {
        return (Some(s), taint_mask);
    }

    // 4. Stage C: Incremental `QF_BV` exact SMT solver (invoked ONLY when Stages A & B stalled
    //    on coupled multi-variable 256-bit constraints!).
    if let Some(ref env) = env_opt {
        if let Some(first_hint) = target.guard_terms.first() {
            let shared_terms = &first_hint.terms;
            // First try solving all dominating guards jointly (coupled multi-variable system).
            let all_constraints: Vec<SmtConstraint<'_>> = target
                .guard_terms
                .iter()
                .map(|g| SmtConstraint {
                    cond: &g.cond,
                    want_true: g.want_taken,
                })
                .collect();
            if let Some(assignments) =
                solve_terms_smt(&all_constraints, shared_terms, env, DEFAULT_SMT_TIMEOUT)
            {
                let mut cand = step.clone();
                for a in &assignments {
                    a.apply(&mut cand);
                }
                let out = vm.exec_fast_step(snapshot.clone(), &cand);
                if cand_improves(&out) {
                    return (Some(cand), taint_mask);
                }
            }
            // Fallback: solve just the stalled guard PC in isolation via QF_BV.
            if let Some(hint) = target.guard_terms.iter().find(|g| g.pc == branch.pc) {
                let single = [SmtConstraint {
                    cond: &hint.cond,
                    want_true: hint.want_taken,
                }];
                if let Some(assignments) =
                    solve_terms_smt(&single, &hint.terms, env, DEFAULT_SMT_TIMEOUT)
                {
                    let mut cand = step.clone();
                    for a in &assignments {
                        a.apply(&mut cand);
                    }
                    let out = vm.exec_fast_step(snapshot.clone(), &cand);
                    if cand_improves(&out) {
                        return (Some(cand), taint_mask);
                    }
                }
            }
        }
    }

    (None, taint_mask)
}

/// Shared cross-worker state protected by a low-contention `RwLock` (touched ONLY at epoch boundaries).
struct GlobalState {
    corpus: SnapshotCorpus,
    bandit: UcbBandit,
    pools: DynamicPools,
    visited_blocks: Vec<u64>,
    tried_preconds: FxHashSet<(SnapshotId, TokenPrecondition)>,
    stub_rules: FxHashMap<Address, Vec<(u32, U256)>>,
}

/// Local batch buffered by a worker during one micro-epoch (zero lock contention!).
struct EpochDelta {
    arm_rewards: BTreeMap<ArmKey, (u64, f64, f32)>,
    new_entries: Vec<CorpusEntry>,
    new_snapshots: Vec<PendingSnapshot>,
    cmp_obs: Vec<[U256; 2]>,
    sload_obs: Vec<(U256, U256)>,
    keccak_obs: Vec<KeccakPreimage>,
    artifacts: Vec<U256>,
    best: Option<(f32, TxSequence)>,
    visited_blocks: Vec<u64>,
}

struct PendingSnapshot {
    parent_id: SnapshotId,
    tx: TxStep,
    diff: StateDiff,
    mutated_slot_roots: SmallVec<[SlotRoot; 8]>,
    artifacts: SmallVec<[U256; 16]>,
    fitness: f32,
    is_novel_cov: bool,
    state_hash: u64,
}

/// Helper: attempts local-fork ERC20/UniV2/UniV3/LP precondition synthesis for a diagnostic trace,
/// deduped per `(snapshot_id, TokenPrecondition)`.
#[allow(clippy::too_many_arguments)]
fn try_synthesize_preconditions(
    diag: &DiagnosticTrace,
    vm: &mut WorkerVm,
    global: &RwLock<GlobalState>,
    target: &TargetSpec,
    eff_cfg: &EngineConfig,
    raw_slice: &RawSlice,
    extra_sels: &[u32],
    snap_id: SnapshotId,
    snap_diff: &Arc<StateDiff>,
    snap_min_dist: f32,
    caller: Address,
    trigger_selector: u32,
) {
    let preconds = detect_token_preconditions(diag, target.victim_address, caller, trigger_selector);
    for pc in preconds {
        let should_try = {
            let mut g = global.write();
            g.tried_preconds.insert((snap_id, pc))
        };
        if should_try {
            if let Some((chain, diff, acq_bal)) = synthesize_provision_chain(
                vm,
                Some(snap_diff.clone()),
                pc,
                caller,
                eff_cfg.block_timestamp,
            ) {
                let mut arts = SmallVec::<[U256; 16]>::new();
                if !acq_bal.is_zero() {
                    arts.push(acq_bal);
                    let half: U256 = acq_bal >> 1usize;
                    if !half.is_zero() {
                        arts.push(half);
                    }
                    arts.push(U256::from(1u64));
                }
                let sh = diff.state_hash(target.victim_address, &[]);
                let mut g = global.write();
                if let Some(new_id) =
                    g.corpus
                        .admit_provisioned_snapshot(snap_id, chain, diff, arts, sh)
                {
                    let depth = g.corpus.snapshot(new_id).depth;
                    g.bandit.register_snapshot_arms(
                        new_id,
                        depth,
                        eff_cfg.max_steps,
                        raw_slice,
                        extra_sels,
                    );
                    g.bandit
                        .record_outcome((new_id, target.selector), 1, 2.0, snap_min_dist);
                }
            }
        }
    }
}

/// Summary of one time slice executed on a [`CampaignSession`].
#[derive(Clone, Copy, Debug)]
pub struct SliceStats {
    pub confirmed: bool,
    pub exhausted: bool,
    pub runs_delta: u64,
    pub best_fitness_before: f32,
    pub best_fitness_after: f32,
    pub blocks_before: u32,
    pub blocks_after: u32,
}

/// Resumable, persistent fuzzing campaign session for a single target.
///
/// Used both by [`run_campaign`] (single full-budget slice) and by
/// [`crate::sched::multi::run_multi_target_campaign`] (interleaved UCB1 bandit slices
/// across $K$ targets with zero state reset between slices!).
pub struct CampaignSession {
    eff_cfg: EngineConfig,
    target: TargetSpec,
    guidance: Arc<FastGuidance>,
    raw_slice: RawSlice,
    raw_scalar_slots: Vec<U256>,
    extra_sels: Vec<u32>,
    default_callers: Vec<Address>,
    controlled_stubs: FxHashSet<Address>,
    base: Arc<BaseState>,
    fork_db: Option<Arc<ForkDb>>,
    global: Arc<RwLock<GlobalState>>,
    cov_words: usize,
    total_runs: Arc<AtomicU64>,
    solver_invocations: Arc<AtomicU64>,
    solver_hits: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    started: Instant,
    seeds_booted: bool,
    initial_seeds: Vec<TxSequence>,
    slice_counter: u64,
}

impl CampaignSession {
    /// Initializes a resumable fuzzing session (fork prewarm, on-chain context mining,
    /// exact mapping domain inversion, static pools, and CoW corpus root).
    pub fn new(
        cfg: &EngineConfig,
        target: TargetSpec,
        guidance_override: Option<Arc<FastGuidance>>,
        raw_graph: &RawDepGraph,
        guard_slots: &[SlotRoot],
        initial_seeds: Vec<TxSequence>,
    ) -> Self {
        let started = Instant::now();
        let bytecodes = Arc::new(BytecodeCache::new());
        let mut eff_cfg = cfg.clone();
        let fork_db = cfg.fork.as_ref().and_then(|fc| {
            ForkDb::shared(fc, bytecodes.clone()).ok().inspect(|fdb| {
                let pinned = fdb.pinned();
                eff_cfg.block_number = pinned.number;
                eff_cfg.block_timestamp = pinned.timestamp;
                let mut accs = cfg.prewarm_accounts.clone();
                accs.push(target.victim_address);
                if target.victim_code_address != target.victim_address {
                    accs.push(target.victim_code_address);
                }
                fdb.prewarm(&accs, &cfg.prewarm_slots);
            })
        });

        let default_callers = if target.callers.is_empty() {
            vec![Address::from([0x33u8; 20]), Address::from([0x44u8; 20])]
        } else {
            target.callers.clone()
        };

        // Identify attacker-controlled passive stub deployments eligible for dynamic concolic stub upgrading.
        let mut controlled_stubs = FxHashSet::default();
        for dep in &eff_cfg.deployments {
            if dep.address != target.victim_address
                && dep.address != target.victim_code_address
                && is_passive_stub_bytecode(&dep.runtime)
            {
                controlled_stubs.insert(dep.address);
            }
        }

        let base = BaseState::build(
            target.victim_address,
            target.victim_code_address,
            &target.victim_code,
            &eff_cfg.prestate,
            &eff_cfg.deployments,
            &default_callers,
            bytecodes,
            fork_db.clone(),
        );

        let guidance = guidance_override.unwrap_or_else(|| {
            Arc::new(build_fast_guidance_from_bytecode(
                &target.victim_code,
                target.victim_code_address,
                target.victim_address,
                target.selector,
                &target.target_pcs,
            ))
        });

        let raw_slice = raw_graph.backward_slice(
            target.selector,
            guard_slots,
            eff_cfg.max_steps.saturating_sub(1),
        );
        let raw_scalar_slots: Vec<U256> = raw_slice
            .relevant_slots
            .iter()
            .filter_map(|r| match r {
                SlotRoot::Scalar(s) => Some(*s),
                SlotRoot::Mapping(_) => None,
            })
            .collect();

        let mut static_dict = target.static_dict.clone();
        let mut consts = extract_push_immediates(&target.victim_code);
        consts.sort_unstable();
        consts.dedup();

        let mut addresses = vec![target.victim_address];
        if target.victim_code_address != target.victim_address {
            addresses.push(target.victim_code_address);
        }
        for d in &eff_cfg.deployments {
            if !addresses.contains(&d.address) {
                addresses.push(d.address);
            }
        }
        for &c in &default_callers {
            if !addresses.contains(&c) {
                addresses.push(c);
            }
        }

        if let Some(ref fdb) = fork_db {
            let mut mine_slots: Vec<U256> = raw_scalar_slots.clone();
            for &(addr, slot) in &eff_cfg.prewarm_slots {
                if addr == target.victim_address && !mine_slots.contains(&slot) {
                    mine_slots.push(slot);
                }
            }
            let mined = fdb.mine_contract_context(target.victim_address, &mine_slots);
            for a in mined.addresses {
                if !addresses.contains(&a) && addresses.len() < 128 {
                    addresses.push(a);
                }
            }
            for w in mined.words {
                if !static_dict.contains(&w) {
                    static_dict.push(w);
                }
            }
        }
        static_dict.sort_unstable();
        static_dict.dedup();

        let mut init_pools = DynamicPools::new(
            static_dict,
            consts,
            addresses,
            default_callers.clone(),
            eff_cfg.block_timestamp,
        );
        init_pools.fork_mode = fork_db.is_some();

        // Exact Mapping Domain Inversion on startup.
        let mut mapping_bases: Vec<U256> = guard_slots
            .iter()
            .filter_map(|r| match r {
                SlotRoot::Mapping(base_slot) => Some(*base_slot),
                SlotRoot::Scalar(_) => None,
            })
            .collect();
        mapping_bases.sort_unstable();
        mapping_bases.dedup();
        if !mapping_bases.is_empty() {
            let mut probe_vm = WorkerVm::new(
                base.clone(),
                guidance.clone(),
                eff_cfg.gas_per_tx,
                eff_cfg.step_cap,
                eff_cfg.block_timestamp,
                eff_cfg.block_number,
            );
            let mut key_cands: Vec<U256> = init_pools
                .addresses
                .iter()
                .map(|a| U256::from_be_slice(a.as_slice()))
                .collect();
            for &w in init_pools.static_dict.iter().take(24) {
                if !key_cands.contains(&w) {
                    key_cands.push(w);
                }
            }
            for base_slot in mapping_bases.iter().take(6) {
                let proven = invert_mapping_domain(
                    target.victim_address,
                    *base_slot,
                    &key_cands,
                    32,
                    |addr, slot| probe_vm.read_storage_at(None, addr, slot),
                );
                for (k, val) in proven {
                    init_pools.keccak_keys.insert(k);
                    init_pools.artifacts.insert(k);
                    init_pools.cmp.insert(val);
                    let half: U256 = val >> 1usize;
                    if !half.is_zero() {
                        init_pools.artifacts.insert(half);
                    }
                    init_pools
                        .keccak_by_base
                        .entry(*base_slot)
                        .or_insert_with(|| crate::mutate::RingPool::with_capacity(64))
                        .insert(k);
                }
            }
        }

        let cov_words = guidance.num_blocks.div_ceil(64).max(1);
        let init_visited_blocks = vec![0u64; cov_words];
        let init_corpus = SnapshotCorpus::new();
        let mut init_bandit = UcbBandit::default();
        let extra_sels: Vec<u32> = raw_graph
            .all_selectors
            .iter()
            .copied()
            .filter(|&s| s != target.selector && s != FALLBACK_SELECTOR)
            .take(16)
            .collect();
        init_bandit.register_snapshot_arms(0, 0, eff_cfg.max_steps, &raw_slice, &extra_sels);

        let global = Arc::new(RwLock::new(GlobalState {
            corpus: init_corpus,
            bandit: init_bandit,
            pools: init_pools,
            visited_blocks: init_visited_blocks,
            tried_preconds: FxHashSet::default(),
            stub_rules: FxHashMap::default(),
        }));

        Self {
            eff_cfg,
            target,
            guidance,
            raw_slice,
            raw_scalar_slots,
            extra_sels,
            default_callers,
            controlled_stubs,
            base,
            fork_db,
            global,
            cov_words,
            total_runs: Arc::new(AtomicU64::new(0)),
            solver_invocations: Arc::new(AtomicU64::new(0)),
            solver_hits: Arc::new(AtomicU64::new(0)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            started,
            seeds_booted: false,
            initial_seeds,
            slice_counter: 0,
        }
    }

    pub fn is_confirmed(&self) -> bool {
        self.stop_flag.load(Ordering::Acquire)
    }

    pub fn is_exhausted(&self) -> bool {
        self.total_runs.load(Ordering::Relaxed) >= self.eff_cfg.max_runs
    }

    pub fn best_fitness(&self) -> f32 {
        self.global.read().corpus.best_fitness
    }

    fn count_visited_blocks(&self) -> u32 {
        self.global
            .read()
            .visited_blocks
            .iter()
            .map(|w| w.count_ones())
            .sum()
    }

    fn boot_initial_seeds<O>(&mut self, deadline: Instant, live_oracle: &O)
    where
        O: Fn(&TxSequence, &DiagnosticTrace) -> OracleDecision + Send + Sync,
    {
        if self.seeds_booted {
            return;
        }
        self.seeds_booted = true;

        let mut seed_vm = WorkerVm::new(
            self.base.clone(),
            self.guidance.clone(),
            self.eff_cfg.gas_per_tx,
            self.eff_cfg.step_cap,
            self.eff_cfg.block_timestamp,
            self.eff_cfg.block_number,
        );

        let mut boot_rng = Rng::new(self.eff_cfg.seed ^ 0xB007_5EED);
        let mut auto_seeds: Vec<TxSequence> = self.initial_seeds.clone();
        let target_payable = self
            .target
            .schemas
            .get(&self.target.selector)
            .is_none_or(|s| s.payable);
        if target_payable {
            if let Some(first) = self.initial_seeds.first() {
                let mut paid = first.clone();
                if let Some(last) = paid.steps.last_mut() {
                    if last.value.is_zero() {
                        last.value = U256::from(10_000_000_000_000_000u128); // 0.01 ETH
                        auto_seeds.push(paid);
                    }
                }
            }
        }
        if auto_seeds.is_empty() {
            let pools_snap = self.global.read().pools.clone();
            let target_schema = self
                .target
                .schemas
                .get(&self.target.selector)
                .cloned()
                .unwrap_or_else(|| AbiSchema::unknown(self.target.selector, 4));
            for idx in 0..4 {
                let cd = random_calldata_for_schema(&target_schema, &mut boot_rng, &pools_snap);
                let value = if target_schema.payable && idx == 1 {
                    U256::from(10_000_000_000_000_000u128)
                } else {
                    U256::ZERO
                };
                auto_seeds.push(TxSequence::single(TxStep {
                    target: self.target.victim_address,
                    caller: self.default_callers[0],
                    value,
                    calldata: cd,
                }));
            }
            if self.eff_cfg.max_steps > 1 {
                for &wsel in &self.raw_slice.ranked_writers {
                    let wschema = self
                        .target
                        .schemas
                        .get(&wsel)
                        .cloned()
                        .unwrap_or_else(|| AbiSchema::unknown(wsel, 3));
                    let cd = random_calldata_for_schema(&wschema, &mut boot_rng, &pools_snap);
                    auto_seeds.push(TxSequence::single(TxStep {
                        target: self.target.victim_address,
                        caller: self.default_callers[0],
                        value: U256::ZERO,
                        calldata: cd,
                    }));
                }
            }
        }

        for seq in &auto_seeds {
            if self.stop_flag.load(Ordering::Relaxed)
                || self.total_runs.load(Ordering::Relaxed) >= self.eff_cfg.max_runs
                || Instant::now() >= deadline
            {
                break;
            }
            let mut cur_snap_id: SnapshotId = 0;
            for step in &seq.steps {
                let snap_diff = Some(self.global.read().corpus.snapshot(cur_snap_id).diff.clone());
                let out = seed_vm.exec_fast_step(snap_diff, step);
                let run_n = self.total_runs.fetch_add(1, Ordering::Relaxed) + 1;
                let insp = seed_vm.inspector();

                let full_seq = {
                    let mut g = self.global.write();
                    for (dst, &src) in g
                        .visited_blocks
                        .iter_mut()
                        .zip(insp.visited_blocks.iter())
                    {
                        *dst |= src;
                    }
                    g.pools.absorb_observations(
                        &insp.cmp_observed,
                        &insp.sload_observed,
                        &insp.keccak_preimages,
                        &out.return_artifacts,
                    );
                    let fseq = g.corpus.full_sequence(cur_snap_id, step.clone());
                    g.corpus.maybe_update_best(out.fitness, fseq.clone());
                    g.corpus.insert_entry(CorpusEntry {
                        snapshot_id: cur_snap_id,
                        step: step.clone(),
                        fitness: out.fitness,
                        coverage_hash: out.coverage_hash,
                        stall_count: 0,
                        taint_mask: None,
                        best_miss_pc: out.best_miss.map(|m| m.pc),
                    });
                    fseq
                };

                if out.reached {
                    let diag = exec_diagnostic_sequence(
                        self.base.clone(),
                        &self.eff_cfg,
                        &self.target,
                        &full_seq,
                    );
                    let decision = live_oracle(&full_seq, &diag);
                    let mut g = self.global.write();
                    g.corpus.reached = true;
                    if decision == OracleDecision::Confirmed {
                        g.corpus.confirmed = true;
                        g.corpus.runs_to_confirm = Some(run_n);
                        g.corpus.best_fitness = 0.0;
                        g.corpus.best_sequence = Some(full_seq);
                        g.corpus.best_trace = Some(diag);
                        self.stop_flag.store(true, Ordering::Release);
                        break;
                    } else {
                        g.pools
                            .absorb_diagnostic_feedback(&diag, &self.eff_cfg.deployments);
                        apply_concolic_stub_feedback(
                            &diag,
                            &self.base,
                            &self.controlled_stubs,
                            &mut g.stub_rules,
                        );
                    }
                }
                if out.outcome.is_success() && out.has_writes && self.eff_cfg.max_steps > 1 {
                    let diff = seed_vm.export_merged_diff();
                    let sh = diff.state_hash(self.target.victim_address, &self.raw_scalar_slots);
                    let mut g = self.global.write();
                    let roots = collect_mutated_roots(seed_vm.working_storage(), &g.pools);
                    if let Some(new_id) = g.corpus.try_admit_snapshot(
                        cur_snap_id,
                        step.clone(),
                        diff,
                        roots,
                        out.return_artifacts,
                        out.fitness,
                        true,
                        sh,
                        self.eff_cfg.max_steps,
                        &self.raw_slice,
                    ) {
                        let depth = g.corpus.snapshot(new_id).depth;
                        g.bandit.register_snapshot_arms(
                            new_id,
                            depth,
                            self.eff_cfg.max_steps,
                            &self.raw_slice,
                            &self.extra_sels,
                        );
                        cur_snap_id = new_id;
                    }
                }
            }
        }
    }

    /// Executes one bounded time slice (until `deadline`, `max_runs`, or `OracleDecision::Confirmed`),
    /// preserving all corpus, CoW snapshots, bandit arms, dynamic pools, and learned stub rules.
    pub fn run_slice<O>(&mut self, deadline: Instant, live_oracle: &O) -> SliceStats
    where
        O: Fn(&TxSequence, &DiagnosticTrace) -> OracleDecision + Send + Sync,
    {
        let runs_before = self.total_runs.load(Ordering::Relaxed);
        let best_before = self.best_fitness();
        let blocks_before = self.count_visited_blocks();

        if !self.seeds_booted {
            self.boot_initial_seeds(deadline, live_oracle);
        }

        let slice_id = self.slice_counter;
        self.slice_counter = self.slice_counter.wrapping_add(1);
        let jobs = self.eff_cfg.jobs.max(1);
        let epoch_size = self.eff_cfg.epoch_size.max(16);

        if !self.stop_flag.load(Ordering::Acquire) && Instant::now() < deadline {
            let base = &self.base;
            let guidance = &self.guidance;
            let eff_cfg = &self.eff_cfg;
            let target = &self.target;
            let raw_slice = &self.raw_slice;
            let raw_scalar_slots = &self.raw_scalar_slots;
            let extra_sels = &self.extra_sels;
            let default_callers = &self.default_callers;
            let controlled_stubs = &self.controlled_stubs;
            let has_fork = self.fork_db.is_some();
            let global = &self.global;
            let cov_words = self.cov_words;
            let total_runs = &self.total_runs;
            let solver_invocations = &self.solver_invocations;
            let solver_hits = &self.solver_hits;
            let stop_flag = &self.stop_flag;

            let worker_fn = |worker_id: usize| {
                let seed_mix = ((worker_id as u64).wrapping_add(slice_id.wrapping_mul(31)))
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut rng = Rng::new(eff_cfg.seed ^ seed_mix);
                let mut vm = WorkerVm::new(
                    base.clone(),
                    guidance.clone(),
                    eff_cfg.gas_per_tx,
                    eff_cfg.step_cap,
                    eff_cfg.block_timestamp,
                    eff_cfg.block_number,
                );
                let mut local_pools = global.read().pools.clone();
                let mut stall_map: FxHashMap<(SnapshotId, u32), u32> = FxHashMap::default();

                loop {
                    if stop_flag.load(Ordering::Acquire) || Instant::now() >= deadline {
                        break;
                    }
                    let prev = total_runs.fetch_add(epoch_size, Ordering::Relaxed);
                    if prev >= eff_cfg.max_runs {
                        total_runs.fetch_sub(epoch_size, Ordering::Relaxed);
                        break;
                    }
                    let budget_this_epoch = epoch_size.min(eff_cfg.max_runs - prev);

                    let (selected_arm, snap_ref, seed_entries) = {
                        let g = global.read();
                        let arm = g
                            .bandit
                            .select(&mut rng)
                            .unwrap_or((0, target.selector));
                        let snap = g.corpus.snapshot(arm.0).clone();
                        let entries = g
                            .corpus
                            .entries_by_arm
                            .get(&arm)
                            .cloned()
                            .unwrap_or_default();
                        (arm, snap, entries)
                    };

                    let mut delta = EpochDelta {
                        arm_rewards: BTreeMap::new(),
                        new_entries: Vec::new(),
                        new_snapshots: Vec::new(),
                        cmp_obs: Vec::new(),
                        sload_obs: Vec::new(),
                        keccak_obs: Vec::new(),
                        artifacts: Vec::new(),
                        best: None,
                        visited_blocks: vec![0u64; cov_words],
                    };
                    let mut local_entries = seed_entries;
                    let mut epoch_reward = 0.0f64;
                    let mut epoch_best_fit = f32::INFINITY;
                    let mut executed = 0u64;

                    for _ in 0..budget_this_epoch {
                        if stop_flag.load(Ordering::Relaxed) || Instant::now() >= deadline {
                            break;
                        }
                        executed += 1;

                        let (parent, parent_fit, taint_mask) = if local_entries.is_empty() {
                            let schema = target
                                .schemas
                                .get(&selected_arm.1)
                                .cloned()
                                .unwrap_or_else(|| AbiSchema::unknown(selected_arm.1, 4));
                            let cd = random_calldata_for_schema(&schema, &mut rng, &local_pools);
                            let caller = default_callers[rng.below_usize(default_callers.len())];
                            (
                                TxStep {
                                    target: target.victim_address,
                                    caller,
                                    value: U256::ZERO,
                                    calldata: cd,
                                },
                                f32::INFINITY,
                                None,
                            )
                        } else {
                            let i1 = rng.below_usize(local_entries.len());
                            let i2 = rng.below_usize(local_entries.len());
                            let chosen = if local_entries[i1].fitness <= local_entries[i2].fitness {
                                &local_entries[i1]
                            } else {
                                &local_entries[i2]
                            };
                            (chosen.step.clone(), chosen.fitness, chosen.taint_mask)
                        };

                        // Precision-Tier trigger when frontier branch stalls.
                        let stall = stall_map.entry(selected_arm).or_insert(0);
                        let mut child = if *stall >= eff_cfg.solver_stall_threshold
                            && !local_entries.is_empty()
                        {
                            *stall = 0;
                            solver_invocations.fetch_add(1, Ordering::Relaxed);
                            let mut p_steps = Vec::with_capacity(snap_ref.prefix_txs.len() + 1);
                            p_steps.extend_from_slice(&snap_ref.prefix_txs);
                            p_steps.push(parent.clone());
                            let stall_diag = exec_diagnostic_sequence(
                                base.clone(),
                                eff_cfg,
                                target,
                                &TxSequence { steps: p_steps },
                            );
                            local_pools
                                .absorb_diagnostic_feedback(&stall_diag, &eff_cfg.deployments);

                            // Universal concolic stub synthesis from return-value taint!
                            let stub_upgraded = {
                                let mut g = global.write();
                                apply_concolic_stub_feedback(
                                    &stall_diag,
                                    base,
                                    controlled_stubs,
                                    &mut g.stub_rules,
                                )
                            };

                            if has_fork {
                                try_synthesize_preconditions(
                                    &stall_diag,
                                    &mut vm,
                                    global,
                                    target,
                                    eff_cfg,
                                    raw_slice,
                                    extra_sels,
                                    selected_arm.0,
                                    &snap_ref.diff,
                                    snap_ref.min_target_dist,
                                    parent.caller,
                                    parent.selector(),
                                );
                            }

                            if stub_upgraded {
                                // Re-test the exact parent step immediately against the upgraded concolic stub!
                                solver_hits.fetch_add(1, Ordering::Relaxed);
                                parent.clone()
                            } else {
                                let (solved, new_taint) = run_precision_solver(
                                    base.clone(),
                                    guidance.clone(),
                                    &mut vm,
                                    eff_cfg,
                                    target,
                                    Some(snap_ref.diff.clone()),
                                    &parent,
                                    &local_pools,
                                );
                                if let Some(tm) = new_taint {
                                    for e in &mut local_entries {
                                        if e.taint_mask.is_none() {
                                            e.taint_mask = Some(tm);
                                        }
                                    }
                                }
                                if let Some(s) = solved {
                                    solver_hits.fetch_add(1, Ordering::Relaxed);
                                    s
                                } else {
                                    mutate_step(
                                        &parent,
                                        &mut rng,
                                        &local_pools,
                                        &target.schemas,
                                        new_taint.or(taint_mask),
                                        &snap_ref.artifacts,
                                    )
                                }
                            }
                        } else {
                            mutate_step(
                                &parent,
                                &mut rng,
                                &local_pools,
                                &target.schemas,
                                taint_mask,
                                &snap_ref.artifacts,
                            )
                        };

                        if selected_arm.1 != FALLBACK_SELECTOR && child.calldata.len() >= 4 {
                            child.calldata[..4].copy_from_slice(&selected_arm.1.to_be_bytes());
                        }

                        let out = vm.exec_fast_step(Some(snap_ref.diff.clone()), &child);
                        let insp = vm.inspector();
                        for (dst, &src) in delta
                            .visited_blocks
                            .iter_mut()
                            .zip(insp.visited_blocks.iter())
                        {
                            *dst |= src;
                        }
                        local_pools.absorb_observations(
                            &insp.cmp_observed,
                            &insp.sload_observed,
                            &insp.keccak_preimages,
                            &out.return_artifacts,
                        );
                        for &t in &insp.temporal_targets {
                            local_pools.cmp.insert(t);
                            local_pools.cmp.insert(t.saturating_add(U256::from(1u64)));
                            local_pools.cmp.insert(t.saturating_add(U256::from(5u64)));
                            local_pools
                                .cmp
                                .insert(t.saturating_add(U256::from(40_005u64)));
                        }

                        if delta.cmp_obs.len() < 128 {
                            delta.cmp_obs.extend_from_slice(&insp.cmp_observed);
                        }
                        if delta.sload_obs.len() < 64 {
                            delta.sload_obs.extend_from_slice(&insp.sload_observed);
                        }
                        if delta.keccak_obs.len() < 64 {
                            delta.keccak_obs.extend_from_slice(&insp.keccak_preimages);
                        }
                        if delta.artifacts.len() < 32 {
                            delta.artifacts.extend_from_slice(&out.return_artifacts);
                        }

                        if out.fitness < epoch_best_fit {
                            epoch_best_fit = out.fitness;
                        }
                        if out.fitness < parent_fit {
                            *stall = 0;
                            let gain = if parent_fit.is_finite() {
                                ((parent_fit - out.fitness) as f64).clamp(0.05, 1.0)
                            } else {
                                0.5
                            };
                            epoch_reward += gain;
                            let entry = CorpusEntry {
                                snapshot_id: selected_arm.0,
                                step: child.clone(),
                                fitness: out.fitness,
                                coverage_hash: out.coverage_hash,
                                stall_count: 0,
                                taint_mask,
                                best_miss_pc: out.best_miss.map(|m| m.pc),
                            };
                            local_entries.push(entry.clone());
                            local_entries.sort_by(|a, b| a.fitness.total_cmp(&b.fitness));
                            if local_entries.len() > 32 {
                                local_entries.truncate(32);
                            }
                            delta.new_entries.push(entry);

                            let mut steps = Vec::with_capacity(snap_ref.prefix_txs.len() + 1);
                            steps.extend_from_slice(&snap_ref.prefix_txs);
                            steps.push(child.clone());
                            let seq = TxSequence { steps };
                            if delta.best.as_ref().is_none_or(|(bf, _)| out.fitness < *bf) {
                                delta.best = Some((out.fitness, seq));
                            }
                        } else {
                            *stall = stall.saturating_add(1);
                        }

                        // Live oracle check on target arrival!
                        if out.reached {
                            let mut steps = Vec::with_capacity(snap_ref.prefix_txs.len() + 1);
                            steps.extend_from_slice(&snap_ref.prefix_txs);
                            steps.push(child.clone());
                            let full_seq = TxSequence { steps };
                            let diag = exec_diagnostic_sequence(
                                base.clone(),
                                eff_cfg,
                                target,
                                &full_seq,
                            );
                            let decision = live_oracle(&full_seq, &diag);
                            if decision != OracleDecision::Confirmed {
                                local_pools
                                    .absorb_diagnostic_feedback(&diag, &eff_cfg.deployments);
                                if has_fork {
                                    try_synthesize_preconditions(
                                        &diag,
                                        &mut vm,
                                        global,
                                        target,
                                        eff_cfg,
                                        raw_slice,
                                        extra_sels,
                                        selected_arm.0,
                                        &snap_ref.diff,
                                        snap_ref.min_target_dist,
                                        child.caller,
                                        child.selector(),
                                    );
                                }
                            }
                            let stub_upgraded = {
                                let mut g = global.write();
                                g.corpus.reached = true;
                                if decision == OracleDecision::Confirmed {
                                    g.corpus.confirmed = true;
                                    g.corpus.runs_to_confirm = Some(prev + executed);
                                    g.corpus.best_fitness = 0.0;
                                    g.corpus.best_sequence = Some(full_seq);
                                    g.corpus.best_trace = Some(diag);
                                    stop_flag.store(true, Ordering::Release);
                                    break;
                                } else {
                                    g.pools
                                        .absorb_diagnostic_feedback(&diag, &eff_cfg.deployments);
                                    let upgraded = apply_concolic_stub_feedback(
                                        &diag,
                                        base,
                                        controlled_stubs,
                                        &mut g.stub_rules,
                                    );
                                    if g.corpus.best_trace.is_none() {
                                        g.corpus.best_sequence = Some(full_seq.clone());
                                        g.corpus.best_trace = Some(diag);
                                    }
                                    upgraded
                                }
                            };
                            // If a post-target revert taught our concolic stub a new `(sel -> K)` rule,
                            // immediately re-verify `full_seq` against the upgraded stub!
                            if stub_upgraded {
                                let retry_diag = exec_diagnostic_sequence(
                                    base.clone(),
                                    eff_cfg,
                                    target,
                                    &full_seq,
                                );
                                if live_oracle(&full_seq, &retry_diag) == OracleDecision::Confirmed {
                                    let mut g = global.write();
                                    g.corpus.confirmed = true;
                                    g.corpus.runs_to_confirm = Some(prev + executed);
                                    g.corpus.best_fitness = 0.0;
                                    g.corpus.best_sequence = Some(full_seq);
                                    g.corpus.best_trace = Some(retry_diag);
                                    stop_flag.store(true, Ordering::Release);
                                    break;
                                }
                            }
                        }

                        // CoW snapshot promotion for stateful multi-tx chains.
                        if out.outcome.is_success()
                            && out.has_writes
                            && usize::from(snap_ref.depth) + 1 < eff_cfg.max_steps
                            && delta.new_snapshots.len() < 4
                        {
                            let roots = collect_mutated_roots(vm.working_storage(), &local_pools);
                            let touches_raw = roots.iter().any(|r| raw_slice.is_relevant_slot(*r));
                            if touches_raw || out.fitness < snap_ref.min_target_dist {
                                let diff = vm.export_merged_diff();
                                let sh = diff.state_hash(target.victim_address, raw_scalar_slots);
                                if touches_raw {
                                    epoch_reward += 0.75;
                                }
                                delta.new_snapshots.push(PendingSnapshot {
                                    parent_id: selected_arm.0,
                                    tx: child,
                                    diff,
                                    mutated_slot_roots: roots,
                                    artifacts: out.return_artifacts,
                                    fitness: out.fitness,
                                    is_novel_cov: out.fitness < parent_fit,
                                    state_hash: sh,
                                });
                            }
                        }
                    }

                    let unused = epoch_size.saturating_sub(executed);
                    if unused > 0 {
                        total_runs.fetch_sub(unused, Ordering::Relaxed);
                    }
                    delta
                        .arm_rewards
                        .insert(selected_arm, (executed, epoch_reward, epoch_best_fit));

                    let mut g = global.write();
                    for (dst, &src) in g
                        .visited_blocks
                        .iter_mut()
                        .zip(delta.visited_blocks.iter())
                    {
                        *dst |= src;
                    }
                    for (arm, (pulls, rew, bf)) in delta.arm_rewards {
                        g.bandit.record_outcome(arm, pulls, rew, bf);
                    }
                    for entry in delta.new_entries {
                        g.corpus.insert_entry(entry);
                    }
                    if let Some((bf, seq)) = delta.best {
                        g.corpus.maybe_update_best(bf, seq);
                    }
                    g.pools.absorb_observations(
                        &delta.cmp_obs,
                        &delta.sload_obs,
                        &delta.keccak_obs,
                        &delta.artifacts,
                    );
                    for ps in delta.new_snapshots {
                        if let Some(new_id) = g.corpus.try_admit_snapshot(
                            ps.parent_id,
                            ps.tx,
                            ps.diff,
                            ps.mutated_slot_roots,
                            ps.artifacts,
                            ps.fitness,
                            ps.is_novel_cov,
                            ps.state_hash,
                            eff_cfg.max_steps,
                            raw_slice,
                        ) {
                            let depth = g.corpus.snapshot(new_id).depth;
                            g.bandit.register_snapshot_arms(
                                new_id,
                                depth,
                                eff_cfg.max_steps,
                                raw_slice,
                                extra_sels,
                            );
                        }
                    }
                    local_pools = g.pools.clone();
                }
            };

            if jobs == 1 {
                worker_fn(0);
            } else {
                std::thread::scope(|s| {
                    for wid in 0..jobs {
                        s.spawn(move || worker_fn(wid));
                    }
                });
            }
        }

        let runs_after = self.total_runs.load(Ordering::Relaxed);
        SliceStats {
            confirmed: self.is_confirmed(),
            exhausted: self.is_exhausted(),
            runs_delta: runs_after.saturating_sub(runs_before),
            best_fitness_before: best_before,
            best_fitness_after: self.best_fitness(),
            blocks_before,
            blocks_after: self.count_visited_blocks(),
        }
    }

    /// Finalizes the session, flushing any fork disk cache and producing the [`FuzzReport`].
    pub fn finish(self) -> FuzzReport {
        if let Some(fdb) = self.fork_db {
            let _ = fdb.flush_disk_cache();
        }

        let elapsed = self.started.elapsed();
        let runs_completed = self.total_runs.load(Ordering::Relaxed);
        let execs_per_sec = if elapsed.as_secs_f64() > 0.0 {
            (runs_completed as f64) / elapsed.as_secs_f64()
        } else {
            0.0
        };

        let mut g = self.global.write();
        if g.corpus.best_trace.is_none() {
            if let Some(seq) = g.corpus.best_sequence.clone() {
                let diag =
                    exec_diagnostic_sequence(self.base.clone(), &self.eff_cfg, &self.target, &seq);
                g.corpus.best_trace = Some(diag);
            }
        }

        let mut visited_pcs: Vec<u32> = Vec::new();
        for (word_idx, &bits) in g.visited_blocks.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                let block_idx = (word_idx << 6) + bit;
                if let Some(&pc) = self.guidance.block_to_pc.get(block_idx) {
                    visited_pcs.push(pc);
                }
                m &= m - 1;
            }
        }
        if let Some(ref tr) = g.corpus.best_trace {
            visited_pcs.extend_from_slice(&tr.visited_pcs);
        }
        visited_pcs.sort_unstable();
        visited_pcs.dedup();

        FuzzReport {
            confirmed: g.corpus.confirmed,
            reached: g.corpus.reached,
            runs_completed,
            runs_to_confirm: g.corpus.runs_to_confirm,
            elapsed,
            execs_per_sec,
            best_fitness: g.corpus.best_fitness,
            best_sequence: g.corpus.best_sequence.clone(),
            best_trace: g.corpus.best_trace.clone(),
            snapshots_created: g.corpus.snapshots.len(),
            solver_invocations: self.solver_invocations.load(Ordering::Relaxed),
            solver_hits: self.solver_hits.load(Ordering::Relaxed),
            visited_pcs,
            total_blocks: self.guidance.num_blocks,
            synthesized_deployments: self.base.synthesized_deployments(),
        }
    }
}

/// Runs a full directed, multi-core, stateful fuzzing campaign.
///
/// - When `cfg.jobs == 1`, runs strictly on the current thread (bit-for-bit deterministic).
/// - When `cfg.jobs > 1`, spawns `cfg.jobs` parallel worker threads with micro-epoch sync.
/// - `live_oracle` is invoked whenever a candidate hits `target.target_pcs`: returning
///   `OracleDecision::Confirmed` terminates all workers immediately; returning
///   `OracleDecision::DegenerateArrival` keeps searching.
pub fn run_campaign<O>(
    cfg: &EngineConfig,
    target: &TargetSpec,
    guidance_override: Option<Arc<FastGuidance>>,
    raw_graph: &RawDepGraph,
    guard_slots: &[SlotRoot],
    initial_seeds: &[TxSequence],
    live_oracle: O,
) -> FuzzReport
where
    O: Fn(&TxSequence, &DiagnosticTrace) -> OracleDecision + Send + Sync,
{
    let deadline = Instant::now() + cfg.time_budget;
    let mut session = CampaignSession::new(
        cfg,
        target.clone(),
        guidance_override,
        raw_graph,
        guard_slots,
        initial_seeds.to_vec(),
    );
    let _ = session.run_slice(deadline, &live_oracle);
    session.finish()
}

fn collect_mutated_roots(
    working_storage: &FxHashMap<(Address, U256), U256>,
    pools: &DynamicPools,
) -> SmallVec<[SlotRoot; 8]> {
    let mut roots = SmallVec::new();
    for &(_addr, slot) in working_storage.keys() {
        let (root, _key) = pools.classify_slot(slot);
        if !roots.contains(&root) && roots.len() < 8 {
            roots.push(root);
        }
    }
    roots
}

fn harvest_return_words(ret: &[u8], out: &mut SmallVec<[U256; 16]>) {
    let mut off = 0usize;
    while off + 32 <= ret.len() && off < 128 && out.len() < 16 {
        let w = U256::from_be_slice(&ret[off..off + 32]);
        if !w.is_zero() && !out.contains(&w) {
            out.push(w);
        }
        off += 32;
    }
}

fn map_exec_result(res: &ExecutionResult) -> (OutcomeKind, u64, bool, Vec<u8>) {
    match res {
        ExecutionResult::Success {
            reason,
            gas,
            output,
            ..
        } => {
            let kind = match reason {
                SuccessReason::Return => OutcomeKind::Return,
                SuccessReason::Stop => OutcomeKind::Stop,
                SuccessReason::SelfDestruct => OutcomeKind::SelfDestruct,
            };
            (kind, gas.tx_gas_used(), false, output.data().to_vec())
        }
        ExecutionResult::Revert { gas, output, .. } => {
            (OutcomeKind::Revert, gas.tx_gas_used(), false, output.to_vec())
        }
        ExecutionResult::Halt { reason, gas, .. } => {
            let oog = matches!(reason, HaltReason::OutOfGas(_));
            let kind = if oog {
                OutcomeKind::OutOfGas
            } else {
                OutcomeKind::Invalid
            };
            (kind, gas.tx_gas_used(), oog, Vec::new())
        }
    }
}
