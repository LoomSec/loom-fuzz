//! `.lep`-ICFG-Guided Generational Concolic Search (`solve_skeleton_concolic`).
//!
//! Replaces static `.lep -> SMT` unrolling with exact byte-level concolic symbolic
//! execution directly inside `revm 42`:
//! 1. Precomputes/lazily caches bidirectional `.lep` `ExactIcfg` distances across all touched
//!    contracts (`d_pre` to `target_pcs` for `LoomHit`, `d_post` to normal halts excluding
//!    `REVERT`/`INVALID` for all contracts).
//! 2. Seeds valid recursive Solidity ABI concrete inputs (`Bytes` / `Array` / `Tuple`),
//!    preserving full symbolic visibility for BOTH top-level calls AND `Step::Splice` inner calls.
//! 3. Runs SAGE-style generational branch negation (up to `MAX_CONCOLIC_FLIPS = 24`) via `QF_ABV`
//!    Z3/Yices, confirming every witness live in `revm 42` (0% `sat_spurious` by construction).
//! 4. Pairs SMT guard solving with the unified bilevel continuous optimizer (`econ_opt`)
//!    strictly budgeted within `cfg.smt_timeout` for `GoalSpec::Econ`.

use alloy_primitives::{keccak256, Address, Bytes, TxKind, B256, I256, U256};
use dashmap::DashMap;
use loom_fuzz_bridge::{load_exact_icfg_cached, AbiType, ExactIcfg, FunctionAbi};
use revm::bytecode::opcode;
use revm::context::{BlockEnv, CfgEnv, Context, ContextTr, TxEnv};
use revm::context_interface::result::{ExecutionResult, HaltReason, SuccessReason};
use revm::handler::MainnetContext;
use revm::primitives::hardfork::SpecId;
use revm::{InspectCommitEvm, MainBuilder, MainContext};
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::calculus::{
    parse_b256_hex, parse_selector_hex, validate_skeleton, Expr, GoalSpec, LetSource, Role,
    SkeletonProgram, Step,
};
use crate::cegis_loop::{CegisConfig, EvalVerdict, SkeletonEvalResult};
use crate::concolic::econ_opt::optimize_econ_bilevel;
use crate::concolic::inspector::{
    CallbackInvocation, ConcolicInspector, ConcolicSession, InnerCallSymSpec, PathBranch,
    RootStepSymSpec,
};
use crate::concolic::solver::{
    map_pc_to_canonical_guard, solve_path_query, ConcolicModel, ExtraConstraint, GroundingContext,
    PathSolveOutcome,
};
use crate::concolic::sym::{SymArena, SymBinOp, SymExpr, SymId, SymUnOp};
use crate::smt::{SmtModel, SmtSolver, UnsatCore, UnsatGuard};
use crate::types::{
    ContractUnrollView, Deployment, DiagnosticTrace, OutcomeKind, TxSequence, TxStep,
    FALLBACK_SELECTOR,
};
use crate::vm::bytecode::{materialize_callback_contract_staged, MaterializedInnerCall};
use crate::vm::db::{BaseState, CegisDb};
use crate::vm::econ::{
    eval_terminal_econ_delta, snapshot_initial_equity, TerminalEconReport, MAINNET_WETH,
};
use crate::vm::materialize::{abi_layout_for_fn_with_dyn_len, MaterializedWitness};

type ExecCtx = MainnetContext<CegisDb>;

/// Maximum number of SMT path-negation queries per skeleton evaluation.
pub const MAX_CONCOLIC_FLIPS: usize = 24;

/// Maximum number of concrete `revm` executions per skeleton evaluation.
const MAX_CONCOLIC_EXECS: usize = 40;

static ICFG_CACHE: OnceLock<DashMap<B256, Arc<ExactIcfg>>> = OnceLock::new();

/// Pre-seeds the in-process `ExactIcfg` cache (e.g. from already-loaded `AnalysisBundle` units)
/// so concolic search never re-runs `ExactBuilder::build` for bundle contracts.
pub fn seed_icfg_cache(codehash: [u8; 32], icfg: ExactIcfg) {
    let cache = ICFG_CACHE.get_or_init(DashMap::new);
    cache
        .entry(B256::from(codehash))
        .or_insert_with(|| Arc::new(icfg));
}

fn cached_exact_icfg(runtime_code: &[u8]) -> Option<Arc<ExactIcfg>> {
    if runtime_code.is_empty() {
        return None;
    }
    let cache = ICFG_CACHE.get_or_init(DashMap::new);
    let hash = keccak256(runtime_code);
    if let Some(existing) = cache.get(&hash) {
        return Some(existing.clone());
    }
    let icfg = Arc::new(load_exact_icfg_cached(runtime_code, None).ok()?);
    cache.insert(hash, icfg.clone());
    Some(icfg)
}

/// Bidirectional `.lep` `ExactIcfg` distance oracle for a contract.
#[derive(Clone, Debug, Default)]
pub struct IcfgDistances {
    /// Shortest directed ICFG distance from `pc` to any `target_pc` (`u32::MAX` if unreachable).
    pub d_pre: FxHashMap<u32, u32>,
    /// Shortest directed ICFG distance from `pc` to `{STOP, RETURN, SELFDESTRUCT}` avoiding `REVERT`/`INVALID`.
    pub d_post: FxHashMap<u32, u32>,
    /// PCs whose straight-line block terminates immediately in `REVERT` or `INVALID`.
    pub revert_block_pcs: BTreeSet<u32>,
}

impl IcfgDistances {
    pub fn build(runtime_code: &[u8], target_pcs: &[u32]) -> Self {
        let mut normal_halts = Vec::new();
        let mut revert_pcs = BTreeSet::new();
        let mut insts: Vec<(u32, u8)> = Vec::new();

        // Linear opcode scan skipping PUSH immediates.
        let mut pc = 0usize;
        while pc < runtime_code.len() {
            let op = runtime_code[pc];
            insts.push((pc as u32, op));
            match op {
                opcode::STOP | opcode::RETURN | opcode::SELFDESTRUCT => {
                    normal_halts.push(pc as u32);
                }
                opcode::REVERT | opcode::INVALID => {
                    revert_pcs.insert(pc as u32);
                }
                _ => {}
            }
            let push_imm = if (opcode::PUSH1..=opcode::PUSH32).contains(&op) {
                (op - opcode::PUSH1 + 1) as usize
            } else {
                0
            };
            pc += 1 + push_imm;
        }

        // Identify straight-line revert blocks (up to 8 instructions leading straight into REVERT/INVALID).
        let mut revert_block_pcs = revert_pcs.clone();
        for i in 0..insts.len() {
            let mut j = i;
            let mut steps = 0usize;
            while j < insts.len() && steps < 8 {
                let (_, op) = insts[j];
                if matches!(op, opcode::REVERT | opcode::INVALID) {
                    revert_block_pcs.insert(insts[i].0);
                    break;
                }
                if matches!(
                    op,
                    opcode::JUMP
                        | opcode::JUMPI
                        | opcode::STOP
                        | opcode::RETURN
                        | opcode::SELFDESTRUCT
                ) {
                    break;
                }
                j += 1;
                steps += 1;
            }
        }

        let Some(icfg) = cached_exact_icfg(runtime_code) else {
            return Self {
                d_pre: FxHashMap::default(),
                d_post: FxHashMap::default(),
                revert_block_pcs,
            };
        };

        // Build reverse adjacency list across intraprocedural CFG edges + internal call/return edges.
        let mut rev_adj: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for func in icfg.functions.values() {
            for &(from_pc, to_pc, _) in &func.edges {
                rev_adj.entry(to_pc).or_default().push(from_pc);
            }
        }
        for ce in &icfg.call_edges {
            rev_adj.entry(ce.callee_entry).or_default().push(ce.call_pc);
            if let Some(callee_fn) = icfg.functions.get(&ce.callee_entry) {
                for &exit_pc in &callee_fn.exit_pcs {
                    rev_adj
                        .entry(ce.continuation_pc)
                        .or_default()
                        .push(exit_pc);
                }
            }
        }

        let d_pre = reverse_bfs(&rev_adj, target_pcs, None);
        let d_post = reverse_bfs(&rev_adj, &normal_halts, Some(&revert_pcs));

        Self {
            d_pre,
            d_post,
            revert_block_pcs,
        }
    }

    #[inline]
    pub fn pre(&self, pc: u32) -> u32 {
        self.d_pre.get(&pc).copied().unwrap_or(u32::MAX)
    }

    #[inline]
    pub fn post(&self, pc: u32) -> u32 {
        self.d_post.get(&pc).copied().unwrap_or(u32::MAX)
    }

    #[inline]
    pub fn is_revert_entry(&self, pc: u32) -> bool {
        self.revert_block_pcs.contains(&pc)
    }
}

/// Lazy multi-contract `IcfgDistances` cache so branch ranking guides revert avoidance
/// across ALL contracts touched by a multi-step `GoalSpec::Econ` sequence.
struct MultiIcfgOracle<'a> {
    base: &'a BaseState,
    by_addr: FxHashMap<Address, IcfgDistances>,
}

impl<'a> MultiIcfgOracle<'a> {
    fn new(base: &'a BaseState, victim_addr: Address, target_pcs: &[u32]) -> Self {
        let mut by_addr = FxHashMap::default();
        let victim_code = fetch_runtime_code(base, victim_addr);
        by_addr.insert(victim_addr, IcfgDistances::build(&victim_code, target_pcs));
        Self { base, by_addr }
    }

    fn get_or_build(&mut self, addr: Address) -> &IcfgDistances {
        self.by_addr.entry(addr).or_insert_with(|| {
            let code = fetch_runtime_code(self.base, addr);
            IcfgDistances::build(&code, &[])
        })
    }
}

fn reverse_bfs(
    rev_adj: &FxHashMap<u32, Vec<u32>>,
    seeds: &[u32],
    blocked: Option<&BTreeSet<u32>>,
) -> FxHashMap<u32, u32> {
    let mut dist: FxHashMap<u32, u32> = FxHashMap::default();
    let mut queue = VecDeque::new();
    for &s in seeds {
        if blocked.is_some_and(|b| b.contains(&s)) {
            continue;
        }
        if dist.insert(s, 0).is_none() {
            queue.push_back(s);
        }
    }
    while let Some(cur) = queue.pop_front() {
        let d = dist[&cur];
        if let Some(preds) = rev_adj.get(&cur) {
            for &p in preds {
                if blocked.is_some_and(|b| b.contains(&p)) {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(p) {
                    e.insert(d.saturating_add(1));
                    queue.push_back(p);
                }
            }
        }
    }
    dist
}

/// Typed metadata for one symbolic calldata hole word.
#[derive(Clone, Debug)]
pub(crate) struct HoleMeta {
    pub name: String,
    pub offset: usize,
    pub is_signed: bool,
    pub is_dynamic_bytes: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledInnerCallPlan {
    pub stage_idx: usize,
    pub call_idx: usize,
    /// Pre-order index of this inner call among all callback-emitted calls during its outer tx step.
    pub step_inner_idx: usize,
    /// Unified virtual step id used in `SymExpr::CalldataByte`/`CallValue` & `ConcolicModel`.
    pub sym_step_id: u32,
    pub mutable_mask: Vec<bool>,
    pub holes: Vec<HoleMeta>,
    pub value_hole: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledTxPlan {
    pub skeleton_step_idx: u32,
    pub is_splice: bool,
    pub mutable_mask: Vec<bool>,
    pub holes: Vec<HoleMeta>,
    pub value_hole: Option<String>,
    pub timestamp_hole: Option<String>,
    pub block_hole: Option<String>,
    pub let_arg_refs: Vec<(usize, String)>,
    pub let_value_ref: Option<String>,
    /// Pre-order indices into `CompiledSkeletonPlan::inner_call_plans`.
    pub inner_plan_indices: Vec<usize>,
    /// Post-order indices into `CompiledSkeletonPlan::inner_call_plans` (children before parent splice).
    pub inner_post_order: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct LetBindingPlan {
    pub after_tx_idx: usize,
    pub name: String,
    pub source: LetSource,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledSkeletonPlan {
    pub tx_plans: Vec<CompiledTxPlan>,
    pub let_plans: Vec<LetBindingPlan>,
    pub needs_callback_deploy: bool,
    pub inner_call_plans: Vec<CompiledInnerCallPlan>,
    /// Maps skeleton step index -> executable tx index (for `LetSource::Ret/Log`).
    pub skel_to_tx_idx: BTreeMap<u32, usize>,
}

/// Concrete multi-transaction input candidate mutated directly by Z3 byte patches and `econ_opt`.
#[derive(Clone, Debug)]
pub(crate) struct ConcolicInput {
    pub steps: Vec<TxStep>,
    /// Staged inner calls embedded in the materialized `Step::Splice` callback contract.
    pub inner_stages: Vec<Vec<MaterializedInnerCall>>,
    /// Multi-word return values per callback selector (`None` = fallback).
    pub callback_returns: BTreeMap<Option<u32>, Vec<U256>>,
    /// Per `(step_idx, call_site)` solved word 0 (for `SmtModel::callback_returns`).
    pub callback_site_word0: BTreeMap<(u32, u32), U256>,
}

impl ConcolicInput {
    pub(crate) fn materialize_witness(
        &self,
        plan: &CompiledSkeletonPlan,
        attacker: Address,
        callback_addr: Address,
    ) -> MaterializedWitness {
        let mut deployments = Vec::new();
        if plan.needs_callback_deploy {
            let mut sel_rets: Vec<(u32, Vec<U256>)> = Vec::new();
            let mut fb_ret: Vec<U256> = vec![U256::ZERO];
            for (k, words) in &self.callback_returns {
                match k {
                    Some(sel) => sel_rets.push((*sel, words.clone())),
                    None => fb_ret = words.clone(),
                }
            }
            let runtime =
                materialize_callback_contract_staged(&self.inner_stages, &sel_rets, &fb_ret);
            deployments.push(Deployment {
                address: callback_addr,
                runtime: Bytes::from(runtime),
                balance: U256::ZERO,
            });
        }
        MaterializedWitness {
            deployments,
            sequence: TxSequence {
                steps: self.steps.clone(),
            },
            attacker,
            callback_addr,
        }
    }

    fn apply_model(
        &self,
        model: &ConcolicModel,
        callbacks: &[CallbackInvocation],
        plan: &CompiledSkeletonPlan,
        init_timestamp: u64,
        init_block_number: u64,
    ) -> Self {
        let mut next = self.clone();

        for (&sym_step_id, patches) in &model.calldata_patches {
            let idx = sym_step_id as usize;
            if let (Some(tx), Some(tp)) = (next.steps.get_mut(idx), plan.tx_plans.get(idx)) {
                for (&off, &byte) in patches {
                    let is_mut = tp.mutable_mask.get(off).copied().unwrap_or(false);
                    if is_mut && off < tx.calldata.len() {
                        tx.calldata[off] = byte;
                    }
                }
            } else if let Some(icp) = plan
                .inner_call_plans
                .iter()
                .find(|p| p.sym_step_id == sym_step_id)
            {
                if let Some(ic) = next
                    .inner_stages
                    .get_mut(icp.stage_idx)
                    .and_then(|st| st.get_mut(icp.call_idx))
                {
                    for (&off, &byte) in patches {
                        let is_mut = icp.mutable_mask.get(off).copied().unwrap_or(false);
                        if is_mut && off < ic.calldata.len() {
                            ic.calldata[off] = byte;
                        }
                    }
                }
            }
        }

        for (&sym_step_id, &val) in &model.call_values {
            let idx = sym_step_id as usize;
            if let (Some(tx), Some(tp)) = (next.steps.get_mut(idx), plan.tx_plans.get(idx)) {
                if tp.value_hole.is_some() {
                    tx.value = val;
                }
            } else if let Some(icp) = plan
                .inner_call_plans
                .iter()
                .find(|p| p.sym_step_id == sym_step_id)
            {
                if icp.value_hole.is_some() {
                    if let Some(ic) = next
                        .inner_stages
                        .get_mut(icp.stage_idx)
                        .and_then(|st| st.get_mut(icp.call_idx))
                    {
                        ic.value = val;
                    }
                }
            }
        }

        // Convert solved absolute timestamps / block numbers back to step deltas.
        let mut running_ts = init_timestamp;
        let mut running_blk = init_block_number;
        for (idx, tx) in next.steps.iter_mut().enumerate() {
            let step_u = idx as u32;
            if let Some(&abs_ts) = model.timestamps.get(&step_u) {
                if plan.tx_plans[idx].timestamp_hole.is_some() {
                    tx.timestamp_delta = abs_ts.saturating_sub(running_ts);
                }
            }
            running_ts = running_ts.saturating_add(tx.timestamp_delta);

            if let Some(&abs_blk) = model.block_numbers.get(&step_u) {
                if plan.tx_plans[idx].block_hole.is_some() {
                    tx.block_delta = abs_blk.saturating_sub(running_blk);
                }
            }
            running_blk = running_blk.saturating_add(tx.block_delta);
        }

        for (&(step_idx, call_site, word_idx), &word_val) in &model.callback_words {
            if word_idx == 0 {
                let skel_step = plan
                    .tx_plans
                    .get(step_idx as usize)
                    .map(|tp| tp.skeleton_step_idx)
                    .unwrap_or(step_idx);
                next.callback_site_word0
                    .insert((skel_step, call_site), word_val);
            }
            let sel_key = callbacks
                .iter()
                .find(|c| c.step == step_idx && c.call_site == call_site)
                .and_then(|c| c.selector);
            let entry = next
                .callback_returns
                .entry(sel_key)
                .or_insert_with(|| vec![U256::ZERO]);
            let w_i = word_idx as usize;
            if entry.len() <= w_i {
                entry.resize(w_i + 1, U256::ZERO);
            }
            entry[w_i] = word_val;
        }

        next
    }

    fn extract_smt_model(&self, plan: &CompiledSkeletonPlan) -> SmtModel {
        let mut holes = BTreeMap::new();
        for (idx, tp) in plan.tx_plans.iter().enumerate() {
            let Some(tx) = self.steps.get(idx) else {
                continue;
            };
            for h in &tp.holes {
                if h.offset + 32 <= tx.calldata.len() {
                    let word = U256::from_be_slice(&tx.calldata[h.offset..h.offset + 32]);
                    holes.insert(h.name.clone(), word);
                }
            }
            if let Some(ref vh) = tp.value_hole {
                holes.insert(vh.clone(), tx.value);
            }
            if let Some(ref th) = tp.timestamp_hole {
                holes.insert(th.clone(), U256::from(tx.timestamp_delta));
            }
            if let Some(ref bh) = tp.block_hole {
                holes.insert(bh.clone(), U256::from(tx.block_delta));
            }
        }
        for icp in &plan.inner_call_plans {
            let Some(ic) = self
                .inner_stages
                .get(icp.stage_idx)
                .and_then(|st| st.get(icp.call_idx))
            else {
                continue;
            };
            for h in &icp.holes {
                if h.offset + 32 <= ic.calldata.len() {
                    let word = U256::from_be_slice(&ic.calldata[h.offset..h.offset + 32]);
                    holes.insert(h.name.clone(), word);
                }
            }
            if let Some(ref vh) = icp.value_hole {
                holes.insert(vh.clone(), ic.value);
            }
        }
        SmtModel {
            holes,
            callback_returns: self.callback_site_word0.clone(),
            raw_vars: BTreeMap::new(),
        }
    }
}

/// Evaluates one $\lambda_{\text{EVM}}$ skeleton via `.lep`-ICFG-guided exact byte-level
/// concolic symbolic execution directly inside `revm 42`.
#[allow(clippy::too_many_arguments)]
pub fn solve_skeleton_concolic<O>(
    id: &str,
    prog: &SkeletonProgram,
    contracts: &[ContractUnrollView<'_>],
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    base: Arc<BaseState>,
    tracked_tokens: &[Address],
    cfg: &CegisConfig,
    solver: &mut SmtSolver,
    oracle_fn: &O,
) -> SkeletonEvalResult
where
    O: Fn(&MaterializedWitness, &DiagnosticTrace, Option<&TerminalEconReport>) -> bool,
{
    if let Err(err) = validate_skeleton(prog, contracts.len(), abis) {
        return SkeletonEvalResult {
            id: id.to_string(),
            verdict: EvalVerdict::Invalid,
            reward: 0.0,
            unsat_core: None,
            model: None,
            witness: None,
            trace: None,
            econ: None,
            smt_ms: 0.0,
            revm_ms: 0.0,
            detail: err,
        };
    }

    let contract_addrs: Vec<Address> = contracts.iter().map(|c| c.address).collect();
    let is_econ_goal = matches!(prog.goal, GoalSpec::Econ { .. });
    let (victim_addr, hit_sel, target_pcs) = match &prog.goal {
        GoalSpec::LoomHit {
            contract,
            selector,
            target_pcs,
            ..
        } => {
            let va = contract_addrs
                .get(*contract as usize)
                .copied()
                .unwrap_or_else(|| contract_addrs.first().copied().unwrap_or(Address::ZERO));
            let hs = parse_selector_hex(selector).unwrap_or(FALLBACK_SELECTOR);
            (va, hs, target_pcs.clone())
        }
        GoalSpec::Econ { .. } => {
            let va = contract_addrs.first().copied().unwrap_or(Address::ZERO);
            (va, FALLBACK_SELECTOR, Vec::new())
        }
    };

    // Lazy multi-contract `.lep` `ExactIcfg` distance oracle (guides revert avoidance across all contracts).
    let mut icfg_oracle = MultiIcfgOracle::new(&base, victim_addr, &target_pcs);

    // Pre-collect on-chain candidate mapping keys for grounded `SymbolicSload` ite chains.
    let candidate_keys_by_addr =
        collect_candidate_keys_by_addr(&base, &contract_addrs, cfg.attacker, cfg.callback_addr);

    let coalition = [cfg.attacker, cfg.callback_addr];
    let mut tokens: Vec<Address> = tracked_tokens.to_vec();
    if !tokens.contains(&MAINNET_WETH) {
        tokens.push(MAINNET_WETH);
    }

    let has_dyn_abi = skeleton_has_dynamic_abi(prog, abis);
    // Unified dynamic length sweep: `Step::Splice` always allocates `dyn_elem_len.max(1)` so
    // splice callbacks trigger on pass 0 while non-splice `Step::Call`s start at `0`.
    let dyn_lens: &[usize] = if has_dyn_abi { &[0, 1, 2] } else { &[1] };

    let search_started = Instant::now();
    let total_budget = cfg.smt_timeout.max(Duration::from_millis(500));
    let mut total_smt_ms = 0.0f64;
    let mut total_revm_ms = 0.0f64;
    let mut total_flips_used = 0usize;
    let mut total_execs = 0usize;

    let mut best_unsat_core: Option<UnsatCore> = None;
    let mut best_trace: Option<DiagnosticTrace> = None;
    let mut best_econ: Option<TerminalEconReport> = None;
    let mut best_trace_score: (bool, usize) = (false, 0);

    for (len_idx, &dyn_elem_len) in dyn_lens.iter().enumerate() {
        if total_flips_used >= MAX_CONCOLIC_FLIPS
            || total_execs >= MAX_CONCOLIC_EXECS
            || search_started.elapsed() >= total_budget
        {
            break;
        }
        // Give pass 0 (`dyn_elem_len = 0` for Call, `1` for Splice — the standard non-nested layout)
        // 75% of the total budget so `revm` optimization never evicts pass 0 prematurely.
        let len_budget = if !has_dyn_abi {
            total_budget
        } else {
            match len_idx {
                0 => total_budget.mul_f64(0.75),
                1 => total_budget.mul_f64(0.90),
                _ => total_budget,
            }
        };

        let (plan, init_input) = match compile_skeleton_plan(
            prog,
            abis,
            &contract_addrs,
            cfg.attacker,
            cfg.callback_addr,
            dyn_elem_len,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                return SkeletonEvalResult {
                    id: id.to_string(),
                    verdict: EvalVerdict::Invalid,
                    reward: 0.0,
                    unsat_core: None,
                    model: None,
                    witness: None,
                    trace: None,
                    econ: None,
                    smt_ms: total_smt_ms,
                    revm_ms: total_revm_ms,
                    detail: err,
                };
            }
        };

        let len_flip_cap = if has_dyn_abi {
            match len_idx {
                0 => 16,
                1 => 20,
                _ => MAX_CONCOLIC_FLIPS,
            }
        } else {
            MAX_CONCOLIC_FLIPS
        };

        let needed_cb_stages = init_input
            .inner_stages
            .iter()
            .filter(|s| !s.is_empty())
            .count();

        // Priority worklist: smaller `(tier, dist, seq_id)` popped first via `Reverse`.
        let mut queue: BinaryHeap<QueueEntry> = BinaryHeap::new();
        let mut next_q_seq = 0usize;
        queue.push(QueueEntry {
            score: (0, 0, next_q_seq),
            bound_branch_idx: 0,
            input: init_input,
        });
        next_q_seq += 1;

        let mut global_visited: BTreeSet<(Address, u32)> = BTreeSet::new();
        let mut tried_flips: BTreeSet<(u64, u32, Address, u32, bool)> = BTreeSet::new();
        let mut flip_pc_counts: FxHashMap<(u32, Address, u32, bool), usize> = FxHashMap::default();
        let mut expanded_cb_sizes: BTreeSet<(Option<u32>, usize)> = BTreeSet::new();

        let mut best_econ_frontier: (usize, usize, usize) = (0, 0, 0);
        let mut ran_init_opt = false;

        while let Some(node) = queue.pop() {
            if total_execs >= MAX_CONCOLIC_EXECS || search_started.elapsed() >= len_budget {
                break;
            }
            total_execs += 1;

            let revm_t0 = Instant::now();
            let exec_out = exec_concolic_sequence(
                base.clone(),
                &plan,
                &node.input,
                victim_addr,
                victim_addr,
                cfg.attacker,
                cfg.callback_addr,
                hit_sel,
                &target_pcs,
                &coalition,
                &tokens,
                &prog.goal,
                cfg,
            );
            total_revm_ms += revm_t0.elapsed().as_secs_f64() * 1000.0;

            if let Some(ref e) = exec_out.econ {
                if best_econ
                    .as_ref()
                    .is_none_or(|b| e.net_delta_wei > b.net_delta_wei)
                {
                    best_econ = Some(e.clone());
                }
            }

            let goal_ok = check_goal(
                &prog.goal,
                &exec_out.witness,
                &exec_out.trace,
                exec_out.econ.as_ref(),
                oracle_fn,
            );
            if goal_ok {
                let model = node.input.extract_smt_model(&plan);
                return SkeletonEvalResult {
                    id: id.to_string(),
                    verdict: EvalVerdict::SatConfirmed,
                    reward: 1.0,
                    unsat_core: None,
                    model: Some(model),
                    witness: Some(exec_out.witness),
                    trace: Some(exec_out.trace),
                    econ: exec_out.econ,
                    smt_ms: total_smt_ms,
                    revm_ms: total_revm_ms,
                    detail: "confirmed".to_string(),
                };
            }

            // Budgeted Bilevel Continuous Economic Optimizer for `GoalSpec::Econ`:
            // - For splice skeletons with `needed_cb_stages > 0`, allow only a tiny fast-check
            //   on `init_input` (so guardless UniV2 flash-swaps solve immediately without starving Z3),
            //   then wait until Z3 unlocks all `needed_cb_stages` callbacks before running the full
            //   multi-scale bilevel optimization.
            // - Strictly bounded inside `len_budget` (`cfg.smt_timeout`).
            if is_econ_goal {
                let ok_steps = exec_out
                    .trace
                    .step_outcomes
                    .iter()
                    .take_while(|o| o.is_success())
                    .count();
                let cb_entries = exec_out
                    .trace
                    .calls
                    .iter()
                    .filter(|c| c.to == cfg.callback_addr)
                    .count()
                    .max(exec_out.session.callbacks.len());
                let ok_inner = exec_out
                    .trace
                    .calls
                    .iter()
                    .filter(|c| c.from == cfg.callback_addr && c.success)
                    .count();
                let frontier = (ok_steps, cb_entries, ok_inner);
                let remaining = len_budget.saturating_sub(search_started.elapsed());
                let all_stages_ready = needed_cb_stages == 0 || cb_entries >= needed_cb_stages;
                let should_run_opt = if all_stages_ready {
                    !ran_init_opt || frontier > best_econ_frontier
                } else {
                    // Single fast probe on `init_input` only; otherwise let Z3 unlock remaining stages first.
                    !ran_init_opt
                };

                if should_run_opt && remaining > Duration::from_millis(120) {
                    ran_init_opt = true;
                    if all_stages_ready && frontier > best_econ_frontier {
                        best_econ_frontier = frontier;
                    }
                    let opt_slice = if all_stages_ready {
                        remaining.min(
                            (len_budget * 3 / 5)
                                .clamp(Duration::from_millis(400), Duration::from_millis(4500)),
                        )
                    } else {
                        remaining.min(Duration::from_millis(200))
                    };
                    let opt_t0 = Instant::now();
                    let opt_cand = optimize_econ_bilevel(
                        base.clone(),
                        &plan,
                        &node.input,
                        &exec_out.session,
                        cfg.attacker,
                        cfg.callback_addr,
                        &coalition,
                        &tokens,
                        &prog.goal,
                        cfg,
                        opt_t0 + opt_slice,
                    );
                    total_revm_ms += opt_t0.elapsed().as_secs_f64() * 1000.0;

                    if let Some(win_input) = opt_cand {
                        // One final full concolic/diagnostic replay to produce exact witness & trace.
                        let confirm_t0 = Instant::now();
                        let confirm_out = exec_concolic_sequence(
                            base.clone(),
                            &plan,
                            &win_input,
                            victim_addr,
                            victim_addr,
                            cfg.attacker,
                            cfg.callback_addr,
                            hit_sel,
                            &target_pcs,
                            &coalition,
                            &tokens,
                            &prog.goal,
                            cfg,
                        );
                        total_revm_ms += confirm_t0.elapsed().as_secs_f64() * 1000.0;
                        if let Some(ref e) = confirm_out.econ {
                            if best_econ
                                .as_ref()
                                .is_none_or(|b| e.net_delta_wei > b.net_delta_wei)
                            {
                                best_econ = Some(e.clone());
                            }
                        }
                        if check_goal(
                            &prog.goal,
                            &confirm_out.witness,
                            &confirm_out.trace,
                            confirm_out.econ.as_ref(),
                            oracle_fn,
                        ) {
                            let model = win_input.extract_smt_model(&plan);
                            return SkeletonEvalResult {
                                id: id.to_string(),
                                verdict: EvalVerdict::SatConfirmed,
                                reward: 1.0,
                                unsat_core: None,
                                model: Some(model),
                                witness: Some(confirm_out.witness),
                                trace: Some(confirm_out.trace),
                                econ: confirm_out.econ,
                                smt_ms: total_smt_ms,
                                revm_ms: total_revm_ms,
                                detail: "confirmed".to_string(),
                            };
                        }
                    }
                }
            }

            // Record newly visited PCs.
            for &pc in &exec_out.trace.visited_pcs {
                global_visited.insert((victim_addr, pc));
            }
            for br in &exec_out.session.branches {
                global_visited.insert((br.code_addr, br.pc));
            }

            let all_succeeded = !exec_out.trace.step_outcomes.is_empty()
                && exec_out.trace.step_outcomes.iter().all(|o| o.is_success());

            // Auto-expand multi-word callback buffers when a callee requested >32 bytes (e.g. getReserves()).
            let mut expanded_cb = false;
            for cb in &exec_out.session.callbacks {
                if cb.requested_ret_size > cb.concrete_output.len() && cb.requested_ret_size <= 256
                {
                    let want_words = cb.requested_ret_size.div_ceil(32).clamp(2, 8);
                    if expanded_cb_sizes.insert((cb.selector, want_words)) {
                        let mut widened = node.input.clone();
                        let entry = widened
                            .callback_returns
                            .entry(cb.selector)
                            .or_insert_with(|| vec![U256::ZERO]);
                        if entry.len() < want_words {
                            entry.resize(want_words, U256::ZERO);
                            queue.push(QueueEntry {
                                score: (0, 0, next_q_seq),
                                bound_branch_idx: 0,
                                input: widened,
                            });
                            next_q_seq += 1;
                            expanded_cb = true;
                        }
                    }
                }
            }
            if expanded_cb {
                update_best_trace(&mut best_trace, &mut best_trace_score, exec_out.trace);
                continue;
            }

            // Prepare grounding context for SMT queries on this trace.
            let grounding = build_grounding_ctx(
                &base,
                contracts,
                &candidate_keys_by_addr,
                &plan,
                &node.input,
                cfg,
                total_budget,
                search_started.elapsed(),
            );

            // Non-degeneracy solving: target reached non-reverting, yet oracle rejected degenerate witness!
            let target_hit_non_reverting =
                all_succeeded && (is_econ_goal || exec_out.trace.arrival_pc.is_some());
            if target_hit_non_reverting
                && total_flips_used < len_flip_cap
                && search_started.elapsed() < total_budget
            {
                let non_degen = build_non_degeneracy_constraints(&exec_out.session);
                if !non_degen.is_empty() {
                    total_flips_used += 1;
                    let smt_t0 = Instant::now();
                    let outcome = solve_path_query(
                        id,
                        &exec_out.session.arena,
                        &exec_out.session.branches,
                        false,
                        &non_degen,
                        &grounding,
                        solver,
                    );
                    total_smt_ms += smt_t0.elapsed().as_secs_f64() * 1000.0;
                    if let PathSolveOutcome::Sat(cmodel) = outcome {
                        let refined = node.input.apply_model(
                            &cmodel,
                            &exec_out.session.callbacks,
                            &plan,
                            cfg.block_timestamp,
                            cfg.block_number,
                        );
                        queue.push(QueueEntry {
                            score: (0, 0, next_q_seq),
                            bound_branch_idx: exec_out.session.branches.len(),
                            input: refined,
                        });
                        next_q_seq += 1;
                        update_best_trace(&mut best_trace, &mut best_trace_score, exec_out.trace);
                        continue;
                    }
                }
            }

            // Score and rank symbolic branches for generational branch negation.
            let target_reached = exec_out.trace.arrival_pc.is_some();
            let prefix_hashes = compute_branch_prefix_hashes(&exec_out.session.branches);
            let candidates = rank_branch_candidates(
                &exec_out.session.branches,
                &prefix_hashes,
                node.bound_branch_idx,
                is_econ_goal,
                target_reached,
                all_succeeded,
                &mut icfg_oracle,
                &global_visited,
                &tried_flips,
                &flip_pc_counts,
            );

            let node_smt_t0 = Instant::now();
            let mut pushed_sat_for_node = false;
            for cand in candidates {
                if total_flips_used >= len_flip_cap || search_started.elapsed() >= len_budget {
                    break;
                }
                let br = &exec_out.session.branches[cand.branch_idx];
                let pc_dir_key = (br.step, br.code_addr, br.pc, !br.taken);
                if flip_pc_counts.get(&pc_dir_key).copied().unwrap_or(0) >= 4 {
                    continue;
                }
                let flip_key = (
                    prefix_hashes[cand.branch_idx],
                    br.step,
                    br.code_addr,
                    br.pc,
                    !br.taken,
                );
                if !tried_flips.insert(flip_key) {
                    continue;
                }
                *flip_pc_counts.entry(pc_dir_key).or_insert(0) += 1;

                total_flips_used += 1;
                let sliced_branches = slice_connected_branches(
                    &exec_out.session.arena,
                    &exec_out.session.branches[..=cand.branch_idx],
                );
                let smt_t0 = Instant::now();
                let outcome = solve_path_query(
                    id,
                    &exec_out.session.arena,
                    &sliced_branches,
                    true,
                    &[],
                    &grounding,
                    solver,
                );
                total_smt_ms += smt_t0.elapsed().as_secs_f64() * 1000.0;

                match outcome {
                    PathSolveOutcome::Sat(cmodel) => {
                        let mut child_input = node.input.apply_model(
                            &cmodel,
                            &exec_out.session.callbacks,
                            &plan,
                            cfg.block_timestamp,
                            cfg.block_number,
                        );
                        if is_econ_goal {
                            normalize_nonzero_guard_witness(
                                &exec_out.session.arena,
                                &sliced_branches,
                                &plan,
                                &mut child_input,
                            );
                        }
                        queue.push(QueueEntry {
                            score: (cand.tier, cand.dist_metric, next_q_seq),
                            bound_branch_idx: cand.branch_idx + 1,
                            input: child_input,
                        });
                        next_q_seq += 1;
                        pushed_sat_for_node = true;
                        // Best-first deepening: once a reverting `GoalSpec::Econ` node unlocks a
                        // high-priority guard (`tier <= 1`) or has spent >250ms solving secondary
                        // branches, immediately execute the newly unlocked child instead of
                        // burning the budget on earlier nonlinear loop branches.
                        if is_econ_goal
                            && !all_succeeded
                            && (cand.tier <= 1
                                || node_smt_t0.elapsed() > Duration::from_millis(250))
                        {
                            break;
                        }
                    }
                    PathSolveOutcome::Unsat(core) => {
                        if best_unsat_core.is_none() || cand.tier <= 2 {
                            best_unsat_core = Some(core);
                        }
                    }
                    PathSolveOutcome::Unknown(_) => {}
                }
                if is_econ_goal
                    && !all_succeeded
                    && pushed_sat_for_node
                    && node_smt_t0.elapsed() > Duration::from_millis(250)
                {
                    break;
                }
            }

            update_best_trace(&mut best_trace, &mut best_trace_score, exec_out.trace);
        }
    }

    // No concrete witness satisfied the goal: emit exact canonical `loom-graph@1` `UnsatCore`.
    let unsat_core = best_unsat_core.unwrap_or_else(|| {
        build_fallback_unsat_core(id, prog, contracts, best_trace.as_ref(), victim_addr)
    });

    SkeletonEvalResult {
        id: id.to_string(),
        verdict: EvalVerdict::Unsat,
        reward: 0.0,
        unsat_core: Some(unsat_core),
        model: None,
        witness: None,
        trace: best_trace,
        econ: best_econ,
        smt_ms: total_smt_ms,
        revm_ms: total_revm_ms,
        detail: "unsat".to_string(),
    }
}

/// Symbolic input variable key used for exact KLEE/SAGE independent-constraint slicing.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum SymInputKey {
    CalldataByte(u32, usize),
    CalldataDynStep(u32),
    CalldataSize(u32),
    CallValue(u32),
    Timestamp(u32),
    BlockNumber(u32),
    CallbackRet(u32, u32, u32),
}

fn collect_sym_inputs(arena: &SymArena, root: SymId) -> BTreeSet<SymInputKey> {
    let mut keys = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match arena.get(id) {
            SymExpr::Const(_) => {}
            SymExpr::CalldataByte { step, offset } => {
                keys.insert(SymInputKey::CalldataByte(*step, *offset));
            }
            SymExpr::CalldataByteAt { step, offset } => {
                keys.insert(SymInputKey::CalldataDynStep(*step));
                stack.push(*offset);
            }
            SymExpr::CalldataSize { step } => {
                keys.insert(SymInputKey::CalldataSize(*step));
            }
            SymExpr::CallValue { step } => {
                keys.insert(SymInputKey::CallValue(*step));
            }
            SymExpr::Timestamp { step } => {
                keys.insert(SymInputKey::Timestamp(*step));
            }
            SymExpr::BlockNumber { step } => {
                keys.insert(SymInputKey::BlockNumber(*step));
            }
            SymExpr::CallbackRetWord {
                step,
                call_site,
                word_idx,
            } => {
                keys.insert(SymInputKey::CallbackRet(*step, *call_site, *word_idx));
            }
            SymExpr::SymbolicSload {
                slot,
                mapping_preimage,
                ..
            } => {
                stack.push(*slot);
                if let Some((key_sym, _)) = mapping_preimage {
                    stack.push(*key_sym);
                }
            }
            SymExpr::Concat32(bytes) => {
                stack.extend(bytes.iter().copied());
            }
            SymExpr::ExtractByte { word, .. } => {
                stack.push(*word);
            }
            SymExpr::Keccak { bytes, .. } => {
                stack.extend(bytes.iter().copied());
            }
            SymExpr::Unary(_, x) => {
                stack.push(*x);
            }
            SymExpr::Binary(_, a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            SymExpr::Ternary(_, a, b, n) => {
                stack.push(*a);
                stack.push(*b);
                stack.push(*n);
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                stack.push(*cond);
                stack.push(*then_val);
                stack.push(*else_val);
            }
        }
    }
    keys
}

fn sym_input_sets_overlap(a: &BTreeSet<SymInputKey>, b: &BTreeSet<SymInputKey>) -> bool {
    for &k in a {
        if b.contains(&k) {
            return true;
        }
        match k {
            SymInputKey::CalldataDynStep(s) => {
                if b.iter()
                    .any(|o| matches!(o, SymInputKey::CalldataByte(s2, _) if *s2 == s))
                {
                    return true;
                }
            }
            SymInputKey::CalldataByte(s, _) => {
                if b.contains(&SymInputKey::CalldataDynStep(s)) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Sound minimal-witness normalization for isolated `word != 0` guards:
/// when the ENTIRE connected component `sliced_branches` is a single negated branch asserting
/// `word != 0` on one 32-byte mutable calldata word or call value, `U256::from(1)` is a provably
/// exact model (preventing arbitrary 252-bit Z3 bit-blast values from causing OOG / tick-crossing
/// storms before `econ_opt` runs).
fn normalize_nonzero_guard_witness(
    arena: &SymArena,
    sliced_branches: &[PathBranch],
    plan: &CompiledSkeletonPlan,
    input: &mut ConcolicInput,
) {
    if sliced_branches.len() != 1 {
        return;
    }
    let br = &sliced_branches[0];
    let mut id = br.cond;
    let mut want_nonzero = !br.taken;
    for _ in 0..6 {
        match *arena.get(id) {
            SymExpr::Unary(SymUnOp::IsZero, inner) => {
                id = inner;
                want_nonzero = !want_nonzero;
            }
            SymExpr::Binary(SymBinOp::Eq, a, b) => {
                if arena.as_const(b).is_some_and(|c| c.is_zero()) {
                    id = a;
                    want_nonzero = !want_nonzero;
                } else if arena.as_const(a).is_some_and(|c| c.is_zero()) {
                    id = b;
                    want_nonzero = !want_nonzero;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    if !want_nonzero {
        return;
    }
    for _ in 0..3 {
        match *arena.get(id) {
            SymExpr::Binary(SymBinOp::And, a, b) => {
                if let Some(m) = arena.as_const(b) {
                    if (m & U256::from(1u64)) == U256::from(1u64) {
                        id = a;
                    } else {
                        return;
                    }
                } else if let Some(m) = arena.as_const(a) {
                    if (m & U256::from(1u64)) == U256::from(1u64) {
                        id = b;
                    } else {
                        return;
                    }
                } else {
                    return;
                }
            }
            SymExpr::Binary(SymBinOp::SignExtend, _, inner) => {
                id = inner;
            }
            _ => break,
        }
    }
    let one_bytes = U256::from(1u64).to_be_bytes::<32>();
    match arena.get(id) {
        SymExpr::Concat32(bytes) => {
            let SymExpr::CalldataByte { step, offset: base } = *arena.get(bytes[0]) else {
                return;
            };
            for (i, &b_id) in bytes.iter().enumerate() {
                if !matches!(
                    *arena.get(b_id),
                    SymExpr::CalldataByte { step: s, offset: o } if s == step && o == base + i
                ) {
                    return;
                }
            }
            let idx = step as usize;
            if let (Some(tx), Some(tp)) = (input.steps.get_mut(idx), plan.tx_plans.get(idx)) {
                if base + 32 <= tx.calldata.len()
                    && tp.mutable_mask.get(base..base + 32).is_some_and(|m| m.iter().all(|&b| b))
                {
                    tx.calldata[base..base + 32].copy_from_slice(&one_bytes);
                }
            } else if let Some(icp) = plan.inner_call_plans.iter().find(|p| p.sym_step_id == step) {
                if let Some(ic) = input
                    .inner_stages
                    .get_mut(icp.stage_idx)
                    .and_then(|st| st.get_mut(icp.call_idx))
                {
                    if base + 32 <= ic.calldata.len()
                        && icp.mutable_mask.get(base..base + 32).is_some_and(|m| m.iter().all(|&b| b))
                    {
                        ic.calldata[base..base + 32].copy_from_slice(&one_bytes);
                    }
                }
            }
        }
        SymExpr::CallValue { step } => {
            let idx = *step as usize;
            if let (Some(tx), Some(tp)) = (input.steps.get_mut(idx), plan.tx_plans.get(idx)) {
                if tp.value_hole.is_some() {
                    tx.value = U256::from(1u64);
                }
            } else if let Some(icp) = plan.inner_call_plans.iter().find(|p| p.sym_step_id == *step) {
                if icp.value_hole.is_some() {
                    if let Some(ic) = input
                        .inner_stages
                        .get_mut(icp.stage_idx)
                        .and_then(|st| st.get_mut(icp.call_idx))
                    {
                        ic.value = U256::from(1u64);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Exact KLEE/SAGE connected-component path slicing: retains only prefix branches whose
/// symbolic input variables transitively overlap with the target branch `prefix.last()`.
/// Any disjoint prefix branch is already satisfied by the current concrete `node.input`
/// and remains untouched by `apply_model`, preventing nonlinear arithmetic in earlier calls
/// (e.g. `c0` `FullMath.mulDiv`) from causing Z3 timeouts on independent downstream guards.
fn slice_connected_branches(arena: &SymArena, prefix: &[PathBranch]) -> Vec<PathBranch> {
    if prefix.len() <= 1 {
        return prefix.to_vec();
    }
    let branch_vars: Vec<BTreeSet<SymInputKey>> = prefix
        .iter()
        .map(|br| collect_sym_inputs(arena, br.cond))
        .collect();
    let last = prefix.len() - 1;
    let mut active = branch_vars[last].clone();
    let mut keep = vec![false; prefix.len()];
    keep[last] = true;

    loop {
        let mut changed = false;
        for i in 0..last {
            if !keep[i] && sym_input_sets_overlap(&branch_vars[i], &active) {
                keep[i] = true;
                active.extend(branch_vars[i].iter().copied());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    prefix
        .iter()
        .enumerate()
        .filter_map(|(i, br)| keep[i].then(|| br.clone()))
        .collect()
}

fn update_best_trace(
    best_trace: &mut Option<DiagnosticTrace>,
    best_score: &mut (bool, usize),
    candidate: DiagnosticTrace,
) {
    let score = (candidate.arrival_pc.is_some(), candidate.visited_pcs.len());
    if best_trace.is_none() || score >= *best_score {
        *best_score = score;
        *best_trace = Some(candidate);
    }
}

struct QueueEntry {
    /// Lower `(tier, dist, seq)` has higher priority.
    score: (u8, u32, usize),
    bound_branch_idx: usize,
    input: ConcolicInput,
}

impl Eq for QueueEntry {}
impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
    }
}
impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        Reverse(self.score).cmp(&Reverse(other.score))
    }
}
impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct RankedBranch {
    branch_idx: usize,
    tier: u8,
    dist_metric: u32,
}

/// Computes a 64-bit FNV-1a rolling prefix path hash for every branch index `0..branches.len()`.
/// Distinguishes identical PCs reached under different short-circuit prefix paths
/// (e.g., `require(A && B)` reached under `¬A` vs `A`) while deduplicating identical paths.
fn compute_branch_prefix_hashes(branches: &[PathBranch]) -> Vec<u64> {
    let mut out = Vec::with_capacity(branches.len());
    let mut h: u64 = 0xcbf29ce484222325;
    for br in branches {
        out.push(h);
        for byte in br.step.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        for byte in br.pc.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= u64::from(br.taken);
        h = h.wrapping_mul(0x100000001b3);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn rank_branch_candidates(
    branches: &[PathBranch],
    prefix_hashes: &[u64],
    bound_idx: usize,
    is_econ_goal: bool,
    target_reached: bool,
    all_succeeded: bool,
    icfg_oracle: &mut MultiIcfgOracle<'_>,
    global_visited: &BTreeSet<(Address, u32)>,
    tried_flips: &BTreeSet<(u64, u32, Address, u32, bool)>,
    flip_pc_counts: &FxHashMap<(u32, Address, u32, bool), usize>,
) -> Vec<RankedBranch> {
    let mut ranked = Vec::new();
    let mut per_pc_counts: FxHashMap<(u32, Address, u32), usize> = FxHashMap::default();
    let last_idx = branches.len().saturating_sub(1);
    let start_idx = if branches.is_empty() {
        0
    } else {
        bound_idx.min(last_idx)
    };

    for (idx, br) in branches.iter().enumerate().skip(start_idx) {
        let pc_dir_key = (br.step, br.code_addr, br.pc, !br.taken);
        if flip_pc_counts.get(&pc_dir_key).copied().unwrap_or(0) >= 4 {
            continue;
        }
        let flip_key = (prefix_hashes[idx], br.step, br.code_addr, br.pc, !br.taken);
        if tried_flips.contains(&flip_key) {
            continue;
        }
        // Cap loop-body branches at the same PC to avoid spamming repetitive iterations.
        let pc_cnt = per_pc_counts
            .entry((br.step, br.code_addr, br.pc))
            .or_insert(0);
        if *pc_cnt >= 3 {
            continue;
        }
        *pc_cnt += 1;

        let cur_pc = if br.taken { br.dest_pc } else { br.fall_pc };
        let alt_pc = if br.taken { br.fall_pc } else { br.dest_pc };
        let icfg = icfg_oracle.get_or_build(br.code_addr);

        let (tier, dist_metric) = if is_econ_goal {
            // Multi-contract revert-avoidance guidance across ALL touched contracts.
            let p_alt = icfg.post(alt_pc);
            let p_cur = icfg.post(cur_pc);
            if icfg.is_revert_entry(alt_pc) {
                continue;
            }
            if !all_succeeded && idx == last_idx {
                (0, p_alt.min(50_000))
            } else if !all_succeeded && p_alt < p_cur {
                (1, p_alt)
            } else if !global_visited.contains(&(br.code_addr, alt_pc)) {
                (2, p_alt.min(200_000))
            } else {
                (4, p_alt.min(500_000))
            }
        } else if br.is_victim && !target_reached {
            let d_alt = icfg.pre(alt_pc);
            let d_cur = icfg.pre(cur_pc);
            if d_alt < d_cur {
                (0, d_alt)
            } else if !all_succeeded && idx == last_idx && !icfg.is_revert_entry(alt_pc) {
                (2, d_alt.min(100_000))
            } else if !icfg.is_revert_entry(alt_pc)
                && !global_visited.contains(&(br.code_addr, alt_pc))
            {
                (3, d_alt.min(200_000))
            } else if !icfg.is_revert_entry(alt_pc) {
                (5, d_alt.min(500_000))
            } else {
                continue;
            }
        } else if br.is_victim && target_reached && !all_succeeded {
            let p_alt = icfg.post(alt_pc);
            let p_cur = icfg.post(cur_pc);
            if p_alt < p_cur {
                (1, p_alt)
            } else if idx == last_idx && !icfg.is_revert_entry(alt_pc) {
                (2, p_alt.min(100_000))
            } else if !icfg.is_revert_entry(alt_pc) {
                (4, p_alt.min(300_000))
            } else {
                continue;
            }
        } else if !all_succeeded && idx == last_idx && !icfg.is_revert_entry(alt_pc) {
            (2, 50_000)
        } else if !icfg.is_revert_entry(alt_pc)
            && !global_visited.contains(&(br.code_addr, alt_pc))
        {
            (4, 250_000)
        } else if !icfg.is_revert_entry(alt_pc) {
            (5, 600_000)
        } else {
            continue;
        };

        ranked.push(RankedBranch {
            branch_idx: idx,
            tier,
            dist_metric,
        });
    }

    // Prefer lower tier, lower distance, and later branches (closer to the failing guard).
    ranked.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| a.dist_metric.cmp(&b.dist_metric))
            .then_with(|| b.branch_idx.cmp(&a.branch_idx))
    });
    ranked.truncate(8);
    ranked
}

fn build_non_degeneracy_constraints(session: &ConcolicSession) -> Vec<ExtraConstraint> {
    let mut out = Vec::new();
    for obs in &session.sym_calls {
        let target_u = U256::from_be_slice(obs.concrete_target.as_slice());
        if target_u <= U256::from(0x0au64) && session.arena.is_symbolic(obs.target_sym) {
            out.push(ExtraConstraint::AddressGt {
                expr: obs.target_sym,
                min_addr: 0x0a,
            });
        }
        if obs.concrete_value.is_zero() && session.arena.is_symbolic(obs.value_sym) {
            out.push(ExtraConstraint::NonZero(obs.value_sym));
        }
    }
    for obs in &session.sym_sstores {
        if obs.concrete_new_val == obs.concrete_old_val
            && (session.arena.is_symbolic(obs.new_val_sym)
                || session.arena.is_symbolic(obs.old_val_sym))
        {
            out.push(ExtraConstraint::Distinct(obs.new_val_sym, obs.old_val_sym));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_grounding_ctx<'a>(
    base: &'a BaseState,
    contracts: &'a [ContractUnrollView<'a>],
    candidate_keys_by_addr: &BTreeMap<Address, Vec<U256>>,
    plan: &CompiledSkeletonPlan,
    input: &ConcolicInput,
    cfg: &CegisConfig,
    total_budget: Duration,
    elapsed: Duration,
) -> GroundingContext<'a> {
    let mut step_concrete_calldata = BTreeMap::new();
    let mut step_min_timestamps = BTreeMap::new();
    let mut step_min_block_numbers = BTreeMap::new();
    let mut running_ts = cfg.block_timestamp;
    let mut running_blk = cfg.block_number;

    for (idx, (tx, tp)) in input.steps.iter().zip(plan.tx_plans.iter()).enumerate() {
        let s = idx as u32;
        step_concrete_calldata.insert(s, (tx.calldata.clone(), tp.mutable_mask.clone()));
        step_min_timestamps.insert(s, running_ts);
        step_min_block_numbers.insert(s, running_blk);
        running_ts = running_ts.saturating_add(tx.timestamp_delta);
        running_blk = running_blk.saturating_add(tx.block_delta);
    }

    // Also register every symbolic inner splice call so dynamic-offset reads remain anchored.
    for icp in &plan.inner_call_plans {
        if let Some(ic) = input
            .inner_stages
            .get(icp.stage_idx)
            .and_then(|st| st.get(icp.call_idx))
        {
            step_concrete_calldata.insert(
                icp.sym_step_id,
                (ic.calldata.clone(), icp.mutable_mask.clone()),
            );
        }
    }

    let remaining = total_budget.saturating_sub(elapsed);
    // Cap per-query timeout so a single nonlinear 256-bit BVUDIV/FullMath formula cannot
    // starve subsequent linear guard queries (AS/SPL/deadline/mapping) in the same budget.
    let cap = (total_budget / 5).clamp(Duration::from_millis(300), Duration::from_millis(600));
    let per_query = remaining.min(cap).max(Duration::from_millis(50));

    GroundingContext {
        base,
        contracts,
        candidate_keys_by_addr: candidate_keys_by_addr.clone(),
        step_concrete_calldata,
        step_min_timestamps,
        step_min_block_numbers,
        timeout_override: Some(per_query),
    }
}

struct ConcolicExecOutput {
    witness: MaterializedWitness,
    trace: DiagnosticTrace,
    session: ConcolicSession,
    econ: Option<TerminalEconReport>,
}

#[allow(clippy::too_many_arguments)]
fn exec_concolic_sequence(
    base: Arc<BaseState>,
    plan: &CompiledSkeletonPlan,
    input: &ConcolicInput,
    victim_code_addr: Address,
    victim_storage_addr: Address,
    attacker: Address,
    callback_addr: Address,
    hit_selector: u32,
    target_pcs: &[u32],
    coalition: &[Address],
    tokens: &[Address],
    goal: &GoalSpec,
    cfg: &CegisConfig,
) -> ConcolicExecOutput {
    let mut runtime_input = input.clone();
    let mut witness = runtime_input.materialize_witness(plan, attacker, callback_addr);

    let initial_equity = if matches!(goal, GoalSpec::Econ { .. }) {
        let mut init_db = CegisDb::new(base.clone());
        for dep in &witness.deployments {
            init_db.install_deployment(dep);
        }
        for step in &witness.sequence.steps {
            let min_bal = step
                .value
                .saturating_add(U256::from(1_000_000_000_000_000_000u128));
            init_db.ensure_caller_balance(step.caller, min_bal);
        }
        Some(snapshot_initial_equity(
            &mut init_db,
            coalition,
            tokens,
            cfg.block_timestamp,
            cfg.block_number,
        ))
    } else {
        None
    };

    let mut db = CegisDb::new(base);
    for dep in &witness.deployments {
        db.install_deployment(dep);
    }

    let ctx: ExecCtx = Context::mainnet()
        .with_db(db)
        .modify_cfg_chained(|c: &mut CfgEnv| {
            c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
            c.disable_nonce_check = true;
            c.disable_balance_check = false;
            c.disable_eip3607 = true;
        })
        .modify_block_chained(|b: &mut BlockEnv| {
            b.timestamp = U256::from(cfg.block_timestamp);
            b.number = U256::from(cfg.block_number);
        });

    let mut session = ConcolicSession::default();
    let mut trace = DiagnosticTrace {
        victim_address: victim_storage_addr,
        victim_code_address: victim_code_addr,
        ..Default::default()
    };
    let mut cur_ts = cfg.block_timestamp;
    let mut cur_blk = cfg.block_number;
    let mut all_visited_pcs = BTreeSet::new();

    // Dynamic `let` bindings resolved after each step completes.
    let mut let_concrete: BTreeMap<String, U256> = BTreeMap::new();
    let mut let_sym_words: BTreeMap<String, [SymId; 32]> = BTreeMap::new();

    let mut cur_ctx = ctx;

    for idx in 0..runtime_input.steps.len() {
        let tp = &plan.tx_plans[idx];

        // Inject any resolved `let` references into this step's calldata & symbolic overlay.
        let mut sym_overrides: BTreeMap<usize, SymId> = BTreeMap::new();
        {
            let step = &mut runtime_input.steps[idx];
            for (off, var_name) in &tp.let_arg_refs {
                if let Some(&val) = let_concrete.get(var_name) {
                    if off + 32 <= step.calldata.len() {
                        step.calldata[*off..*off + 32].copy_from_slice(&val.to_be_bytes::<32>());
                    }
                }
                if let Some(sbytes) = let_sym_words.get(var_name) {
                    for (b, &sym_id) in sbytes.iter().enumerate() {
                        if session.arena.is_symbolic(sym_id) {
                            sym_overrides.insert(*off + b, sym_id);
                        }
                    }
                }
            }
            if let Some(ref vref) = tp.let_value_ref {
                if let Some(&val) = let_concrete.get(vref) {
                    step.value = val;
                }
            }
        }
        // Keep `witness.sequence.steps[idx]` synchronized with any `let`-substituted bytes.
        witness.sequence.steps[idx] = runtime_input.steps[idx].clone();

        let step = &runtime_input.steps[idx];
        cur_ts = cur_ts.saturating_add(step.timestamp_delta);
        cur_blk = cur_blk.saturating_add(step.block_delta);
        cur_ctx.block.timestamp = U256::from(cur_ts);
        cur_ctx.block.number = U256::from(cur_blk);

        let min_bal = step
            .value
            .saturating_add(U256::from(1_000_000_000_000_000_000u128));
        cur_ctx.db_mut().ensure_caller_balance(step.caller, min_bal);

        // Attach first-class symbolic specs for every pre-order inner call emitted by `callback_addr`.
        let inner_calls: Vec<InnerCallSymSpec> = tp
            .inner_plan_indices
            .iter()
            .filter_map(|&icp_idx| {
                let icp = &plan.inner_call_plans[icp_idx];
                let ic = runtime_input
                    .inner_stages
                    .get(icp.stage_idx)?
                    .get(icp.call_idx)?;
                Some(InnerCallSymSpec {
                    sym_step_id: icp.sym_step_id,
                    concrete_calldata: ic.calldata.clone(),
                    mutable_mask: icp.mutable_mask.clone(),
                    sym_callvalue: icp.value_hole.is_some(),
                    concrete_callvalue: ic.value,
                })
            })
            .collect();

        let root_spec = RootStepSymSpec {
            step_index: idx as u32,
            concrete_calldata: step.calldata.clone(),
            mutable_mask: tp.mutable_mask.clone(),
            sym_overrides,
            sym_callvalue: tp.value_hole.is_some(),
            concrete_callvalue: step.value,
            sym_timestamp: tp.timestamp_hole.is_some(),
            concrete_timestamp: cur_ts,
            sym_block_number: tp.block_hole.is_some(),
            concrete_block_number: cur_blk,
            inner_calls,
        };

        let insp = ConcolicInspector::new(
            &mut session,
            root_spec,
            victim_code_addr,
            victim_storage_addr,
            callback_addr,
            hit_selector,
            target_pcs,
            cfg.step_cap,
        );
        let mut evm = cur_ctx.build_mainnet_with_inspector(insp);

        let tx = TxEnv::builder()
            .caller(step.caller)
            .kind(TxKind::Call(step.target))
            .value(step.value)
            .data(Bytes::copy_from_slice(&step.calldata))
            .gas_limit(cfg.gas_per_tx)
            .build()
            .expect("tx env");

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
        trace.step_return_data.push(ret.clone());
        trace.calls.append(&mut evm.inspector.calls);
        trace
            .storage_writes
            .append(&mut evm.inspector.storage_writes);
        trace.storage_reads.append(&mut evm.inspector.storage_reads);
        for (addr, code) in std::mem::take(&mut evm.inspector.touched_codes) {
            trace.touched_codes.entry(addr).or_insert(code);
        }
        if !outcome.is_success() && evm.inspector.last_victim_jumpi_pc.is_some() {
            trace.last_revert_jumpi_pc = evm.inspector.last_victim_jumpi_pc;
        }
        for kp in std::mem::take(&mut evm.inspector.keccak_preimages) {
            if trace.keccak_preimages.len() < 128 && !trace.keccak_preimages.contains(&kp) {
                trace.keccak_preimages.push(kp);
            }
        }
        for kr in std::mem::take(&mut evm.inspector.keccak_raw_preimages) {
            if trace.keccak_raw_preimages.len() < 128 && !trace.keccak_raw_preimages.contains(&kr) {
                trace.keccak_raw_preimages.push(kr);
            }
        }
        for (a, sz) in std::mem::take(&mut evm.inspector.ext_codesizes) {
            trace.ext_codesizes.insert(a, sz);
        }
        for (a, h) in std::mem::take(&mut evm.inspector.ext_codehashes) {
            trace.ext_codehashes.insert(a, h);
        }
        for (a, bal) in std::mem::take(&mut evm.inspector.observed_balances) {
            trace.observed_balances.insert(a, bal);
        }
        all_visited_pcs.extend(evm.inspector.visited_pcs.iter().copied());
        let step_logs = std::mem::take(&mut evm.inspector.logs);
        let root_ret_sym = std::mem::take(&mut evm.inspector.root_return_sym);
        trace.logs.extend(step_logs);

        // Recover owned `cur_ctx` after dropping inspector borrow on `session`.
        cur_ctx = evm.ctx;
        session.step_return_syms.push(root_ret_sym);

        // Resolve any `Step::Let` bindings attached to this tx step.
        for lp in &plan.let_plans {
            if lp.after_tx_idx != idx {
                continue;
            }
            match &lp.source {
                LetSource::Ret {
                    step: src_skel,
                    word_idx,
                } => {
                    let src_tx = plan
                        .skel_to_tx_idx
                        .get(src_skel)
                        .copied()
                        .unwrap_or(*src_skel as usize);
                    if let Some(rdata) = trace.step_return_data.get(src_tx) {
                        let off = (*word_idx as usize) * 32;
                        let val = read_word_padded(rdata, off);
                        let_concrete.insert(lp.name.clone(), val);
                        if let Some(smap) = session.step_return_syms.get(src_tx).cloned() {
                            let mut wbytes = [SymId::ZERO; 32];
                            let concrete_b = val.to_be_bytes::<32>();
                            for b in 0..32 {
                                wbytes[b] = smap
                                    .get(&(off + b))
                                    .copied()
                                    .unwrap_or_else(|| session.arena.const_u8(concrete_b[b]));
                            }
                            let_sym_words.insert(lp.name.clone(), wbytes);
                        }
                    }
                }
                LetSource::Log {
                    step: src_skel,
                    topic,
                    idx: field_idx,
                } => {
                    let src_tx = plan
                        .skel_to_tx_idx
                        .get(src_skel)
                        .copied()
                        .unwrap_or(*src_skel as usize);
                    let want_topic = parse_b256_hex(topic)
                        .ok()
                        .map(|b| U256::from_be_bytes(b.0));
                    if let Some(ev) = trace.logs.iter().find(|l| {
                        l.step == src_tx as u32
                            && want_topic.is_none_or(|wt| l.topics.first() == Some(&wt))
                    }) {
                        let f_i = *field_idx as usize;
                        let val = if f_i + 1 < ev.topics.len() {
                            ev.topics[f_i + 1]
                        } else {
                            let data_word_i = f_i.saturating_sub(ev.topics.len().saturating_sub(1));
                            read_word_padded(&ev.data, data_word_i * 32)
                        };
                        let_concrete.insert(lp.name.clone(), val);
                    }
                }
            }
        }
    }

    trace.visited_pcs = all_visited_pcs.into_iter().collect();
    let mut terminal_db = cur_ctx.journaled_state.database;

    let econ = initial_equity.map(|init_eq| {
        eval_terminal_econ_delta(
            &mut terminal_db,
            coalition,
            &init_eq,
            tokens,
            trace.gas_used,
            cfg.gas_price_wei,
            cfg.block_timestamp,
            cfg.block_number,
        )
    });

    ConcolicExecOutput {
        witness,
        trace,
        session,
        econ,
    }
}

fn check_goal<O>(
    goal: &GoalSpec,
    witness: &MaterializedWitness,
    trace: &DiagnosticTrace,
    econ: Option<&TerminalEconReport>,
    oracle_fn: &O,
) -> bool
where
    O: Fn(&MaterializedWitness, &DiagnosticTrace, Option<&TerminalEconReport>) -> bool,
{
    let all_succeeded =
        !trace.step_outcomes.is_empty() && trace.step_outcomes.iter().all(|o| o.is_success());
    match goal {
        GoalSpec::Econ { .. } => {
            let min_p = goal
                .min_profit_u256()
                .and_then(|u| I256::try_from(u).ok())
                .unwrap_or(I256::ZERO);
            all_succeeded
                && econ.is_some_and(|e| e.net_delta_wei > min_p)
                && oracle_fn(witness, trace, econ)
        }
        GoalSpec::LoomHit { .. } => {
            all_succeeded && trace.arrival_pc.is_some() && oracle_fn(witness, trace, econ)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_splice_body(
    body: &[Step],
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
    dyn_elem_len: usize,
    inner_stages: &mut Vec<Vec<MaterializedInnerCall>>,
    inner_call_plans: &mut Vec<CompiledInnerCallPlan>,
    step_inner_indices: &mut Vec<usize>,
    step_inner_post_order: &mut Vec<usize>,
    next_step_inner_idx: &mut usize,
) -> Result<(), String> {
    let stage_idx = inner_stages.len();
    inner_stages.push(Vec::new());

    for bstep in body {
        match bstep {
            Step::Call {
                contract: ic,
                selector: isel,
                args: iargs,
                value: ival,
            } => {
                let itarget = *contract_addrs
                    .get(*ic as usize)
                    .ok_or_else(|| format!("splice body contract c{ic} out of range"))?;
                let isel_u32 = parse_selector_hex(isel)?;
                let (icd, mutable_mask, holes, _let_refs) = build_seeded_calldata(
                    isel_u32,
                    abis.get(&(*ic, isel_u32)),
                    iargs,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    dyn_elem_len,
                )?;
                let (iv, value_hole, _) =
                    resolve_value_expr(ival, contract_addrs, attacker, callback_addr)?;
                let call_idx = inner_stages[stage_idx].len();
                inner_stages[stage_idx].push(MaterializedInnerCall {
                    target: itarget,
                    value: iv,
                    calldata: icd,
                });
                let step_inner_idx = *next_step_inner_idx;
                *next_step_inner_idx += 1;
                let plan_idx = inner_call_plans.len();
                inner_call_plans.push(CompiledInnerCallPlan {
                    stage_idx,
                    call_idx,
                    step_inner_idx,
                    sym_step_id: 0, // Assigned after all top-level steps are compiled.
                    mutable_mask,
                    holes,
                    value_hole,
                });
                step_inner_indices.push(plan_idx);
                step_inner_post_order.push(plan_idx);
            }
            Step::Splice {
                contract: ic,
                selector: isel,
                args: iargs,
                value: ival,
                body: nested_body,
                ..
            } => {
                let itarget = *contract_addrs
                    .get(*ic as usize)
                    .ok_or_else(|| format!("nested splice contract c{ic} out of range"))?;
                let isel_u32 = parse_selector_hex(isel)?;
                let (icd, mutable_mask, holes, _let_refs) = build_seeded_calldata(
                    isel_u32,
                    abis.get(&(*ic, isel_u32)),
                    iargs,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    dyn_elem_len.max(1),
                )?;
                let (iv, value_hole, _) =
                    resolve_value_expr(ival, contract_addrs, attacker, callback_addr)?;
                let call_idx = inner_stages[stage_idx].len();
                inner_stages[stage_idx].push(MaterializedInnerCall {
                    target: itarget,
                    value: iv,
                    calldata: icd,
                });
                let step_inner_idx = *next_step_inner_idx;
                *next_step_inner_idx += 1;
                let plan_idx = inner_call_plans.len();
                inner_call_plans.push(CompiledInnerCallPlan {
                    stage_idx,
                    call_idx,
                    step_inner_idx,
                    sym_step_id: 0, // Assigned after all top-level steps are compiled.
                    mutable_mask,
                    holes,
                    value_hole,
                });
                step_inner_indices.push(plan_idx);
                // Pre-order compile nested splice stage so `SSTORE(0xdead, idx + 1)` matches re-entry;
                // push `plan_idx` to `step_inner_post_order` AFTER children for post-order projection!
                compile_splice_body(
                    nested_body,
                    abis,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    dyn_elem_len,
                    inner_stages,
                    inner_call_plans,
                    step_inner_indices,
                    step_inner_post_order,
                    next_step_inner_idx,
                )?;
                step_inner_post_order.push(plan_idx);
            }
            _ => {}
        }
    }
    Ok(())
}

fn compile_skeleton_plan(
    prog: &SkeletonProgram,
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
    dyn_elem_len: usize,
) -> Result<(CompiledSkeletonPlan, ConcolicInput), String> {
    let mut tx_plans = Vec::new();
    let mut tx_steps = Vec::new();
    let mut let_plans = Vec::new();
    let mut skel_to_tx_idx = BTreeMap::new();
    let mut inner_stages: Vec<Vec<MaterializedInnerCall>> = Vec::new();
    let mut inner_call_plans: Vec<CompiledInnerCallPlan> = Vec::new();
    let has_splice = prog.steps.iter().any(|s| matches!(s, Step::Splice { .. }));
    let mut needs_callback_deploy = has_splice;
    // Single-principal rule: any skeleton containing `Step::Splice` executes atomically from
    // `callback_addr` so setup calls (`approve`, `WETH.deposit`) and callback bodies share one principal.
    let single_caller = if has_splice { callback_addr } else { attacker };

    let mut pending_ts = 0u64;
    let mut pending_ts_hole: Option<String> = None;
    let mut pending_blk = 0u64;
    let mut pending_blk_hole: Option<String> = None;

    for (skel_idx, step) in prog.steps.iter().enumerate() {
        let skel_u = skel_idx as u32;
        match step {
            Step::Warp { delta } => match delta {
                Expr::Hole { name } => {
                    pending_ts_hole = Some(name.clone());
                }
                other => {
                    let v = resolve_static_expr(other, contract_addrs, attacker, callback_addr)?;
                    pending_ts =
                        pending_ts.saturating_add(u64::try_from(v).unwrap_or(u64::MAX / 2));
                }
            },
            Step::Roll { delta } => match delta {
                Expr::Hole { name } => {
                    pending_blk_hole = Some(name.clone());
                }
                other => {
                    let v = resolve_static_expr(other, contract_addrs, attacker, callback_addr)?;
                    pending_blk =
                        pending_blk.saturating_add(u64::try_from(v).unwrap_or(u64::MAX / 2));
                }
            },
            Step::Let { name, source } => {
                let after_tx_idx = tx_steps.len().saturating_sub(1);
                let_plans.push(LetBindingPlan {
                    after_tx_idx,
                    name: name.clone(),
                    source: source.clone(),
                });
            }
            Step::Call {
                contract,
                selector,
                args,
                value,
            } => {
                let target = *contract_addrs
                    .get(*contract as usize)
                    .ok_or_else(|| format!("contract c{contract} out of range"))?;
                let sel = parse_selector_hex(selector)?;
                let abi = abis.get(&(*contract, sel));
                if args.iter().any(expr_uses_callback) {
                    needs_callback_deploy = true;
                }
                let (calldata, mutable_mask, holes, let_arg_refs) = build_seeded_calldata(
                    sel,
                    abi,
                    args,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    dyn_elem_len,
                )?;
                let (val_u256, value_hole, let_value_ref) =
                    resolve_value_expr(value, contract_addrs, attacker, callback_addr)?;

                let tx_idx = tx_steps.len();
                skel_to_tx_idx.insert(skel_u, tx_idx);
                tx_steps.push(TxStep {
                    target,
                    caller: single_caller,
                    value: val_u256,
                    calldata,
                    timestamp_delta: std::mem::take(&mut pending_ts),
                    block_delta: std::mem::take(&mut pending_blk),
                });
                tx_plans.push(CompiledTxPlan {
                    skeleton_step_idx: skel_u,
                    is_splice: false,
                    mutable_mask,
                    holes,
                    value_hole,
                    timestamp_hole: pending_ts_hole.take(),
                    block_hole: pending_blk_hole.take(),
                    let_arg_refs,
                    let_value_ref,
                    inner_plan_indices: Vec::new(),
                    inner_post_order: Vec::new(),
                });
            }
            Step::Splice {
                contract,
                selector,
                args,
                value,
                body,
                ..
            } => {
                needs_callback_deploy = true;
                let target = *contract_addrs
                    .get(*contract as usize)
                    .ok_or_else(|| format!("splice contract c{contract} out of range"))?;
                let sel = parse_selector_hex(selector)?;
                let abi = abis.get(&(*contract, sel));
                // A `Step::Splice` always allocates non-empty dynamic bytes (`max(1)`) so
                // flash-swap callbacks (e.g. UniV2 `data.length > 0`) trigger on pass 0.
                let (calldata, mutable_mask, holes, let_arg_refs) = build_seeded_calldata(
                    sel,
                    abi,
                    args,
                    contract_addrs,
                    attacker,
                    callback_addr,
                    dyn_elem_len.max(1),
                )?;
                let (val_u256, value_hole, let_value_ref) =
                    resolve_value_expr(value, contract_addrs, attacker, callback_addr)?;

                let mut step_inner_indices = Vec::new();
                let mut step_inner_post_order = Vec::new();
                let mut next_step_inner_idx = 0usize;
                if !body.is_empty() {
                    compile_splice_body(
                        body,
                        abis,
                        contract_addrs,
                        attacker,
                        callback_addr,
                        dyn_elem_len,
                        &mut inner_stages,
                        &mut inner_call_plans,
                        &mut step_inner_indices,
                        &mut step_inner_post_order,
                        &mut next_step_inner_idx,
                    )?;
                }

                let tx_idx = tx_steps.len();
                skel_to_tx_idx.insert(skel_u, tx_idx);
                tx_steps.push(TxStep {
                    target,
                    caller: single_caller,
                    value: val_u256,
                    calldata,
                    timestamp_delta: std::mem::take(&mut pending_ts),
                    block_delta: std::mem::take(&mut pending_blk),
                });
                tx_plans.push(CompiledTxPlan {
                    skeleton_step_idx: skel_u,
                    is_splice: true,
                    mutable_mask,
                    holes,
                    value_hole,
                    timestamp_hole: pending_ts_hole.take(),
                    block_hole: pending_blk_hole.take(),
                    let_arg_refs,
                    let_value_ref,
                    inner_plan_indices: step_inner_indices,
                    inner_post_order: step_inner_post_order,
                });
            }
        }
    }

    // Assign unified virtual `sym_step_id = num_root_steps + icp_idx` to every inner splice call.
    let base_root = tx_plans.len() as u32;
    for (i, icp) in inner_call_plans.iter_mut().enumerate() {
        icp.sym_step_id = base_root + i as u32;
    }

    let mut callback_returns = BTreeMap::new();
    callback_returns.insert(None, vec![U256::ZERO]);

    let plan = CompiledSkeletonPlan {
        tx_plans,
        let_plans,
        needs_callback_deploy,
        inner_call_plans,
        skel_to_tx_idx,
    };
    let input = ConcolicInput {
        steps: tx_steps,
        inner_stages,
        callback_returns,
        callback_site_word0: BTreeMap::new(),
    };
    Ok((plan, input))
}

#[allow(clippy::type_complexity)]
fn build_seeded_calldata(
    selector: u32,
    abi: Option<&FunctionAbi>,
    args: &[Expr],
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
    dyn_elem_len: usize,
) -> Result<(Vec<u8>, Vec<bool>, Vec<HoleMeta>, Vec<(usize, String)>), String> {
    let layout = abi_layout_for_fn_with_dyn_len(selector, abi, args.len(), dyn_elem_len);
    let mut data = vec![0u8; layout.total_bytes];
    let mut mutable = vec![false; layout.total_bytes];
    let mut holes = Vec::new();
    let mut let_arg_refs = Vec::new();

    if selector != FALLBACK_SELECTOR && data.len() >= 4 {
        data[0..4].copy_from_slice(&selector.to_be_bytes());
    }
    for (&off, &val) in &layout.fixed_words {
        if off + 32 <= data.len() {
            data[off..off + 32].copy_from_slice(&val.to_be_bytes::<32>());
        }
    }

    let mut hole_param_indices = BTreeSet::new();
    for (idx, &off) in layout.arg_word_offsets.iter().enumerate() {
        if layout.fixed_words.contains_key(&off) {
            continue;
        }
        let Some(expr) = args.get(idx) else {
            // Unspecified extra parameter (if ABI had more params than skeleton): mark mutable.
            for slot in mutable.iter_mut().skip(off).take(32) {
                *slot = true;
            }
            continue;
        };
        let p_ty = abi.and_then(|f| f.params.get(idx)).map(|p| &p.ty);
        let is_signed = matches!(p_ty, Some(AbiType::Int(_)));
        let is_dynamic_bytes = matches!(p_ty, Some(AbiType::Bytes | AbiType::String));

        match expr {
            Expr::Hole { name } => {
                hole_param_indices.insert(idx);
                holes.push(HoleMeta {
                    name: name.clone(),
                    offset: off,
                    is_signed,
                    is_dynamic_bytes,
                });
                for slot in mutable.iter_mut().skip(off).take(32) {
                    *slot = true;
                }
            }
            Expr::Ref { name } => {
                let_arg_refs.push((off, name.clone()));
            }
            other => {
                let val = resolve_static_expr(other, contract_addrs, attacker, callback_addr)?;
                if off + 32 <= data.len() {
                    data[off..off + 32].copy_from_slice(&val.to_be_bytes::<32>());
                }
            }
        }
    }

    for &(param_idx, _elem_idx, off) in &layout.extra_word_offsets {
        if layout.fixed_words.contains_key(&off) {
            continue;
        }
        if hole_param_indices.contains(&param_idx) || param_idx >= args.len() {
            for slot in mutable.iter_mut().skip(off).take(32) {
                *slot = true;
            }
        }
    }

    Ok((data, mutable, holes, let_arg_refs))
}

fn resolve_value_expr(
    expr: &Expr,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
) -> Result<(U256, Option<String>, Option<String>), String> {
    match expr {
        Expr::Hole { name } => Ok((U256::ZERO, Some(name.clone()), None)),
        Expr::Ref { name } => Ok((U256::ZERO, None, Some(name.clone()))),
        other => Ok((
            resolve_static_expr(other, contract_addrs, attacker, callback_addr)?,
            None,
            None,
        )),
    }
}

fn resolve_static_expr(
    expr: &Expr,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
) -> Result<U256, String> {
    match expr {
        Expr::Hole { .. } | Expr::Ref { .. } => Ok(U256::ZERO),
        Expr::Role { role } => match role {
            Role::Attacker => Ok(U256::from_be_slice(attacker.as_slice())),
            Role::Callback => Ok(U256::from_be_slice(callback_addr.as_slice())),
            Role::Zero => Ok(U256::ZERO),
        },
        Expr::Contract { id } => {
            let addr = contract_addrs
                .get(*id as usize)
                .ok_or_else(|| format!("contract id c{id} out of range"))?;
            Ok(U256::from_be_slice(addr.as_slice()))
        }
        Expr::Hex { .. } | Expr::Uint { .. } => expr
            .as_u256_lit()
            .ok_or_else(|| format!("invalid literal expression {expr:?}")),
    }
}

fn expr_uses_callback(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Role {
            role: Role::Callback
        }
    )
}

fn skeleton_has_dynamic_abi(
    prog: &SkeletonProgram,
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
) -> bool {
    fn step_has_dyn(step: &Step, abis: &BTreeMap<(u32, u32), FunctionAbi>) -> bool {
        match step {
            Step::Call {
                contract, selector, ..
            } => parse_selector_hex(selector)
                .ok()
                .and_then(|sel| abis.get(&(*contract, sel)))
                .is_some_and(|a| a.has_dynamic_calldata),
            Step::Splice {
                contract,
                selector,
                body,
                ..
            } => {
                parse_selector_hex(selector)
                    .ok()
                    .and_then(|sel| abis.get(&(*contract, sel)))
                    .is_some_and(|a| a.has_dynamic_calldata)
                    || body.iter().any(|b| step_has_dyn(b, abis))
            }
            _ => false,
        }
    }
    prog.steps.iter().any(|s| step_has_dyn(s, abis))
}

fn fetch_runtime_code(base: &BaseState, addr: Address) -> Vec<u8> {
    if let Some(acc) = base.accounts.get(&addr) {
        if let Some(ref c) = acc.code {
            return c.original_bytes().to_vec();
        }
        if let Some(c) = base.bytecodes.get(&acc.code_hash) {
            return c.original_bytes().to_vec();
        }
    }
    if let Some(ref f) = base.fork {
        if let Ok(Some(acc)) = f.get_basic(addr) {
            if let Some(ref c) = acc.code {
                return c.original_bytes().to_vec();
            }
            if acc.code_hash != revm::primitives::KECCAK_EMPTY {
                let c = f.code_by_hash(acc.code_hash);
                return c.original_bytes().to_vec();
            }
        }
    }
    Vec::new()
}

fn collect_candidate_keys_by_addr(
    base: &BaseState,
    contract_addrs: &[Address],
    attacker: Address,
    callback_addr: Address,
) -> BTreeMap<Address, Vec<U256>> {
    const MAX_KEYS_PER_CONTRACT: usize = 32;
    let addr_mask = (U256::from(1u64) << 160usize) - U256::from(1u64);
    let mut out = BTreeMap::new();

    for &c_addr in contract_addrs {
        let mut keys: Vec<U256> = Vec::new();
        let mut push_key = |k: U256| {
            if keys.len() < MAX_KEYS_PER_CONTRACT && !keys.contains(&k) {
                keys.push(k);
            }
        };

        if let Some(ref fork) = base.fork {
            for k in fork.recent_log_keys(c_addr) {
                push_key(k);
            }
        }
        for slot_i in 0..=16u64 {
            let val = base.read_initial_storage(c_addr, U256::from(slot_i));
            if !val.is_zero() {
                push_key(val);
                let low160 = val & addr_mask;
                if low160 > U256::from(0xffffu64) {
                    push_key(low160);
                }
            }
        }
        for (&(addr, _slot), &val) in &base.storage {
            if addr == c_addr && !val.is_zero() {
                push_key(val);
                let low160 = val & addr_mask;
                if low160 > U256::from(0xffffu64) {
                    push_key(low160);
                }
            }
        }
        for &a in contract_addrs {
            push_key(U256::from_be_slice(a.as_slice()));
        }
        push_key(U256::from_be_slice(attacker.as_slice()));
        push_key(U256::from_be_slice(callback_addr.as_slice()));
        push_key(U256::ZERO);
        push_key(U256::from(1u64));

        out.insert(c_addr, keys);
    }
    out
}

fn build_fallback_unsat_core(
    skeleton_id: &str,
    prog: &SkeletonProgram,
    contracts: &[ContractUnrollView<'_>],
    trace_opt: Option<&DiagnosticTrace>,
    victim_addr: Address,
) -> UnsatCore {
    let Some(trace) = trace_opt else {
        return UnsatCore {
            skeleton_id: skeleton_id.to_string(),
            guards: vec![UnsatGuard {
                step_idx: 0,
                contract: 0,
                selector: "0x00000000".to_string(),
                guard_pc: 0,
                guard_id: "c0_00000000_no_trace".to_string(),
                expr: "no concrete trace executed".to_string(),
                reason: "concolic search terminated before executing trace".to_string(),
            }],
        };
    };

    let all_succeeded =
        !trace.step_outcomes.is_empty() && trace.step_outcomes.iter().all(|o| o.is_success());
    let fail_tx_idx = trace
        .step_outcomes
        .iter()
        .position(|o| !o.is_success())
        .unwrap_or(0);

    let mut exec_idx = 0usize;
    let mut fail_contract = 0u32;
    let mut fail_selector = "0x00000000".to_string();
    for step in &prog.steps {
        match step {
            Step::Call {
                contract, selector, ..
            }
            | Step::Splice {
                contract, selector, ..
            } => {
                if exec_idx == fail_tx_idx {
                    fail_contract = *contract;
                    fail_selector = selector.clone();
                    break;
                }
                exec_idx += 1;
            }
            Step::Warp { .. } | Step::Roll { .. } | Step::Let { .. } => {}
        }
    }

    if all_succeeded {
        let (goal_c, goal_sel, goal_pc) = match &prog.goal {
            GoalSpec::LoomHit {
                contract,
                selector,
                target_pcs,
                ..
            } => (
                *contract,
                selector.clone(),
                target_pcs.first().copied().unwrap_or(0),
            ),
            GoalSpec::Econ { .. } => (fail_contract, fail_selector.clone(), 0),
        };
        let sel_clean = goal_sel.strip_prefix("0x").unwrap_or(&goal_sel).to_string();
        return UnsatCore {
            skeleton_id: skeleton_id.to_string(),
            guards: vec![UnsatGuard {
                step_idx: fail_tx_idx as u32,
                contract: goal_c,
                selector: goal_sel,
                guard_pc: trace.arrival_pc.unwrap_or(goal_pc),
                guard_id: format!("c{goal_c}_{sel_clean}_pc{goal_pc:x}_goal_miss"),
                expr: format!("concrete outcomes={:?}", trace.step_outcomes),
                reason: "concolic search completed without satisfying goal predicate".to_string(),
            }],
        };
    }

    let fail_addr = contracts
        .get(fail_contract as usize)
        .map(|c| c.address)
        .unwrap_or(victim_addr);
    let fail_sel_u32 = parse_selector_hex(&fail_selector).unwrap_or(FALLBACK_SELECTOR);

    if let Some(revert_pc) = trace.last_revert_jumpi_pc {
        let g = map_pc_to_canonical_guard(
            fail_tx_idx as u32,
            fail_addr,
            fail_sel_u32,
            revert_pc,
            contracts,
            "concolic revm reverted at canonical static guard",
        );
        return UnsatCore {
            skeleton_id: skeleton_id.to_string(),
            guards: vec![g],
        };
    }

    let sel_clean = fail_selector
        .strip_prefix("0x")
        .unwrap_or(&fail_selector)
        .to_string();
    UnsatCore {
        skeleton_id: skeleton_id.to_string(),
        guards: vec![UnsatGuard {
            step_idx: fail_tx_idx as u32,
            contract: fail_contract,
            selector: fail_selector,
            guard_pc: trace.arrival_pc.unwrap_or(0),
            guard_id: format!("c{fail_contract}_{sel_clean}_revert_no_jumpi"),
            expr: format!("concrete outcomes={:?}", trace.step_outcomes),
            reason: "concrete revm reverted prior to any victim JUMPI".to_string(),
        }],
    }
}

pub(crate) fn read_word_padded(bytes: &[u8], off: usize) -> U256 {
    if off >= bytes.len() {
        return U256::ZERO;
    }
    let mut buf = [0u8; 32];
    let avail = (bytes.len() - off).min(32);
    buf[..avail].copy_from_slice(&bytes[off..off + avail]);
    U256::from_be_bytes(buf)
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
