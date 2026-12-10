//! Bilevel Joint Prefix Continuous Optimization Reflex (`docs/design.md` §5.3).
//!
//! Whenever an action prefix `\vec{a}_{1..k}` touches a value- or balance-affecting morphism,
//! jointly maximizes liquidation-anchored net equity delta:
//!
//! `\max_{x_{1..k} \in \gamma(\Pi_{1..k})} \Delta \mathcal{V}_{net}(\vec{a}_{1..k}(x_{1..k}); W_0)`
//!
//! across **all** continuous prefix holes `x_{1..k}` simultaneously in raw `revm` (~64 evaluations,
//! ~1.2 ms), seeded directly from `.lep` `ParamDomain` interval bounds, comparison/division
//! signedness (`SLt`/`SDiv` vs `Lt`/`Div`), and `RoundingDir` truncation kink coordinates.

use alloy_primitives::{Address, Bytes, TxKind, I256, U256};
use loom_fuzz_bridge::{
    saturate_tier0_domains, AnalysisBundle, LepHypergraph, LepStateQuotient, ParamDomain,
};
use revm::context::{BlockEnv, CfgEnv, Context, TxEnv};
use revm::context_interface::result::ExecutionResult;
use revm::database_interface::DatabaseCommit;
use revm::primitives::hardfork::SpecId;
use revm::{ExecuteEvm, MainBuilder, MainContext};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::action::{constrain_to_domain, encode_morphism_calldata};
use crate::state_tree::{
    IntraTxCheckpoint, RouterStepRecord, StateLevel, StateNode, StateNodeId, StateNodeView,
    StateTree,
};
use crate::vm::{
    eval_terminal_econ_delta, materialize_callback_contract_staged,
    materialize_router_contract_for_caller, CowOverlay, Deployment, InitialEquitySnapshot,
    MaterializedInnerCall, TerminalEconReport, WorldDb,
};

/// Configuration for the Bilevel Joint Prefix Continuous Optimization Reflex.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BilevelOptConfig {
    /// Maximum raw `revm` prefix evaluations per reflex invocation (default `64`, ~1.2 ms).
    pub max_evals: usize,
}

impl Default for BilevelOptConfig {
    fn default() -> Self {
        Self { max_evals: 64 }
    }
}

/// Identifier of one continuous parameter or callvalue hole inside an open prefix `\vec{a}_{1..k}`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixHoleKind {
    CalldataWord { step_idx: usize, param_idx: usize },
    CallValue { step_idx: usize },
}

/// Result returned by [`optimize_prefix_continuous`].
#[derive(Clone, Debug)]
pub struct BilevelOptResult {
    /// Whether optimization ran (`true` if prefix touched a value/balance morphism & had `>= 1` hole).
    pub triggered: bool,
    /// Number of raw `revm` prefix evaluations executed (`<= config.max_evals`).
    pub evals_used: usize,
    /// Whether a strictly higher `\Delta \mathcal{V}_{net}` (or newly solvent non-reverting prefix) was found.
    pub improved: bool,
    /// Baseline net economic delta in wei before optimization (`None` if baseline prefix reverted atomically).
    pub baseline_net_delta_wei: Option<I256>,
    /// Best net economic delta in wei achieved (`None` if all evaluated assignments reverted).
    pub best_net_delta_wei: Option<I256>,
    /// Terminal economic valuation report of the winning assignment, if non-reverting.
    pub best_report: Option<TerminalEconReport>,
    /// Updated `StateNodeId` inserted into `StateTree` when `improved == true` (otherwise `state_id`).
    pub best_node_id: StateNodeId,
}

/// Returns `true` iff any step in the open intra-tx prefix touches a value/balance-affecting morphism.
pub fn prefix_touches_value_or_balance(steps: &[RouterStepRecord], hg: &LepHypergraph) -> bool {
    steps
        .iter()
        .any(|s| s.action.touches_value_or_balance(hg) || !s.value.is_zero())
}

/// Jointly maximizes `\Delta \mathcal{V}_{net}(\vec{a}_{1..k}(x_{1..k}); W_0)` over all continuous
/// prefix holes `x_{1..k} \in \gamma(\Pi_{1..k})` on `state_id` (`IntraTxCheckpoint`).
#[allow(clippy::too_many_arguments)]
pub fn optimize_prefix_continuous(
    tree: &mut StateTree,
    state_id: StateNodeId,
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    initial_equity: &InitialEquitySnapshot,
    tracked_tokens: &[Address],
    config: BilevelOptConfig,
) -> BilevelOptResult {
    let node_clone = tree.node(state_id).clone();
    let StateLevel::IntraTx(ref checkpoint) = node_clone.level else {
        return BilevelOptResult {
            triggered: false,
            evals_used: 0,
            improved: false,
            baseline_net_delta_wei: None,
            best_net_delta_wei: None,
            best_report: None,
            best_node_id: state_id,
        };
    };

    if checkpoint.open_router_steps.is_empty()
        || !prefix_touches_value_or_balance(&checkpoint.open_router_steps, hg)
    {
        return BilevelOptResult {
            triggered: false,
            evals_used: 0,
            improved: false,
            baseline_net_delta_wei: None,
            best_net_delta_wei: None,
            best_report: None,
            best_node_id: state_id,
        };
    }

    // Collect all free continuous holes across `open_router_steps[0..k]` + per-hole kink seeds.
    let (holes, hole_kinks) = discover_continuous_prefix_holes(tree, state_id, checkpoint, hg, bundle);
    if holes.is_empty() || config.max_evals == 0 {
        return BilevelOptResult {
            triggered: false,
            evals_used: 0,
            improved: false,
            baseline_net_delta_wei: None,
            best_net_delta_wei: None,
            best_report: None,
            best_node_id: state_id,
        };
    }

    let mut evals_used = 0usize;
    let mut best_steps = checkpoint.open_router_steps.clone();

    // Evaluate baseline prefix atomically on `committed_overlay`.
    let base_eval = eval_prefix_in_revm(
        tree,
        checkpoint,
        &best_steps,
        initial_equity,
        tracked_tokens,
    );
    evals_used += 1;

    let baseline_delta = base_eval.as_ref().map(|(rep, _, _)| rep.net_delta_wei);
    let mut best_delta = baseline_delta;
    let mut best_report = base_eval.as_ref().map(|(rep, _, _)| rep.clone());
    let mut best_overlay_and_gas = base_eval.map(|(_, ov, gu)| (ov, gu));
    let mut improved = false;

    // Build scale-invariant dyadic grid + `.lep` RoundingDir kink coordinates.
    let mut shared_scales: Vec<U256> = vec![
        U256::from(1u64),
        U256::from(2u64),
        U256::from(10u64),
        U256::from(100u64),
        U256::from(1_000u64),
        U256::from(10_000u64),
        U256::from(1_000_000u64),
        U256::from(1_000_000_000u64),
        U256::from(1_000_000_000_000u64),
        U256::from(1_000_000_000_000_000u64),
        U256::from(100_000_000_000_000_000u128),        // 0.1 ETH
        U256::from(500_000_000_000_000_000u128),        // 0.5 ETH
        U256::from(1_000_000_000_000_000_000u128),      // 1 ETH
        U256::from(5_000_000_000_000_000_000u128),      // 5 ETH
        U256::from(10_000_000_000_000_000_000u128),     // 10 ETH
        U256::from(50_000_000_000_000_000_000u128),     // 50 ETH
        U256::from(100_000_000_000_000_000_000u128),    // 100 ETH
        U256::from(1_000_000_000_000_000_000_000u128),  // 1,000 ETH
        U256::from(10_000_000_000_000_000_000_000u128), // 10,000 ETH
    ];
    for ks in &hole_kinks {
        for &k in ks {
            if !k.is_zero() && !shared_scales.contains(&k) && shared_scales.len() < 32 {
                shared_scales.push(k);
            }
        }
    }

    let phase1_cap = (config.max_evals / 2).max(8);

    // Phase 1: Joint Coupled Prefix Sweep (solves coupled `x_1 == x_2` flash-loan/swap scales
    // AND `(1, scale)` truncation / share-inflation thresholds simultaneously!).
    for &scale in &shared_scales {
        if evals_used >= phase1_cap || evals_used >= config.max_evals {
            break;
        }
        let mut cand_steps = best_steps.clone();
        for &hole in &holes {
            apply_hole_value(&mut cand_steps, hole, scale, hg);
        }
        if let Some((rep, ov, gu)) =
            eval_prefix_in_revm(tree, checkpoint, &cand_steps, initial_equity, tracked_tokens)
        {
            if is_better(best_delta, rep.net_delta_wei) {
                best_delta = Some(rep.net_delta_wei);
                best_report = Some(rep);
                best_overlay_and_gas = Some((ov, gu));
                best_steps = cand_steps;
                improved = true;
            }
        }
        evals_used += 1;

        // Coupled asymmetry probe `(1, scale, ...)` for `RoundingDir::Floor` truncation regimes.
        if holes.len() >= 2 && evals_used < phase1_cap && evals_used < config.max_evals {
            let mut skew_steps = best_steps.clone();
            apply_hole_value(&mut skew_steps, holes[0], U256::from(1u64), hg);
            for &hole in &holes[1..] {
                apply_hole_value(&mut skew_steps, hole, scale, hg);
            }
            if let Some((rep, ov, gu)) =
                eval_prefix_in_revm(tree, checkpoint, &skew_steps, initial_equity, tracked_tokens)
            {
                if is_better(best_delta, rep.net_delta_wei) {
                    best_delta = Some(rep.net_delta_wei);
                    best_report = Some(rep);
                    best_overlay_and_gas = Some((ov, gu));
                    best_steps = skew_steps;
                    improved = true;
                }
            }
            evals_used += 1;
        }
    }

    // Phase 2: Alternating Coordinate Dyadic + Kink Refinement up to `config.max_evals` (~64 total).
    for pass in 0..2 {
        if evals_used >= config.max_evals {
            break;
        }
        for (h_idx, &hole) in holes.iter().enumerate() {
            if evals_used >= config.max_evals {
                break;
            }
            let cur_val = read_hole_value(&best_steps, hole);
            let mut candidates = generate_local_refinements(cur_val, pass, &hole_kinks[h_idx], hole, &best_steps);
            candidates.dedup();

            for cand_v in candidates {
                if evals_used >= config.max_evals {
                    break;
                }
                let mut trial_steps = best_steps.clone();
                apply_hole_value(&mut trial_steps, hole, cand_v, hg);
                if trial_steps == best_steps {
                    continue;
                }
                if let Some((rep, ov, gu)) = eval_prefix_in_revm(
                    tree,
                    checkpoint,
                    &trial_steps,
                    initial_equity,
                    tracked_tokens,
                ) {
                    if is_better(best_delta, rep.net_delta_wei) {
                        best_delta = Some(rep.net_delta_wei);
                        best_report = Some(rep);
                        best_overlay_and_gas = Some((ov, gu));
                        best_steps = trial_steps;
                        improved = true;
                    }
                }
                evals_used += 1;
            }
        }
    }

    // If strictly improved, append the optimized Level-2 `IntraTxCheckpoint` node into `StateTree`.
    let best_node_id = if improved {
        if let Some((opt_overlay, opt_gas)) = best_overlay_and_gas {
            push_optimized_checkpoint(
                tree,
                state_id,
                &node_clone,
                checkpoint,
                best_steps,
                opt_overlay,
                opt_gas,
                hg,
                bundle,
            )
        } else {
            state_id
        }
    } else {
        state_id
    };

    BilevelOptResult {
        triggered: true,
        evals_used,
        improved,
        baseline_net_delta_wei: baseline_delta,
        best_net_delta_wei: best_delta,
        best_report,
        best_node_id,
    }
}

#[inline]
fn is_better(current: Option<I256>, candidate: I256) -> bool {
    match current {
        None => true,
        Some(cur) => candidate > cur,
    }
}

fn discover_continuous_prefix_holes(
    tree: &StateTree,
    state_id: StateNodeId,
    checkpoint: &IntraTxCheckpoint,
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
) -> (Vec<PrefixHoleKind>, Vec<Vec<U256>>) {
    let mut holes = Vec::new();
    let mut hole_kinks = Vec::new();
    let view = tree.state_view(state_id);
    let reg_pairs = tree.node(state_id).registers.as_tier0_pairs();
    let addr_max = (U256::from(1u64) << 160usize) - U256::from(1u64);

    for (step_idx, step) in checkpoint.open_router_steps.iter().enumerate() {
        let t0 = saturate_tier0_domains(hg, bundle, step.morphism_id, &view, &reg_pairs);

        for param_idx in 0..step.param_words.len() {
            let dom_opt = step
                .param_domains
                .get(param_idx)
                .or_else(|| t0.param_bounds.get(param_idx));
            if let Some(dom) = dom_opt {
                if dom.exact.is_some() || dom.equals_caller || dom.equals_this {
                    continue;
                }
                if !dom.is_signed && dom.min == dom.max {
                    continue;
                }
                // Skip fixed 160-bit address parameters already bound to a known contract/actor address.
                let cur = step.param_words[param_idx];
                let looks_bound_address = (dom.tnum_mask | dom.tnum_value) <= addr_max
                    && dom.tnum_mask != U256::ZERO
                    && !cur.is_zero()
                    && tree
                        .node(state_id)
                        .registers
                        .entries()
                        .iter()
                        .any(|e| e.value == cur);
                if looks_bound_address {
                    continue;
                }
            }

            let mut kinks = Vec::new();
            for seed_vec in &t0.kink_seeds {
                if let Some(&kv) = seed_vec.get(param_idx) {
                    if !kinks.contains(&kv) {
                        kinks.push(kv);
                    }
                }
            }
            holes.push(PrefixHoleKind::CalldataWord {
                step_idx,
                param_idx,
            });
            hole_kinks.push(kinks);
        }

        // Include payable ETH `call_value` as a continuous hole when morphism touches value/balance
        // and `call_value` is not fixed to exact `0` (`call_value_bounds.1 > 0`).
        let (cv_lo, cv_hi) = step.call_value_bounds;
        if step.action.touches_value_or_balance(hg) && cv_hi > cv_lo && (!cv_lo.is_zero() || step.param_words.is_empty()) {
            holes.push(PrefixHoleKind::CallValue { step_idx });
            hole_kinks.push(vec![cv_lo, U256::from(1_000_000_000_000_000_000u128)]);
        }
    }

    (holes, hole_kinks)
}

fn read_hole_value(steps: &[RouterStepRecord], hole: PrefixHoleKind) -> U256 {
    match hole {
        PrefixHoleKind::CalldataWord {
            step_idx,
            param_idx,
        } => steps[step_idx].param_words[param_idx],
        PrefixHoleKind::CallValue { step_idx } => steps[step_idx].value,
    }
}

fn apply_hole_value(
    steps: &mut [RouterStepRecord],
    hole: PrefixHoleKind,
    raw_val: U256,
    hg: &LepHypergraph,
) {
    match hole {
        PrefixHoleKind::CalldataWord {
            step_idx,
            param_idx,
        } => {
            let step = &mut steps[step_idx];
            let clamped = if let Some(dom) = step.param_domains.get(param_idx) {
                constrain_signed_aware(raw_val, dom)
            } else {
                raw_val
            };
            step.param_words[param_idx] = clamped;
            step.calldata = encode_morphism_calldata(hg, step.morphism_id, &step.param_words);
        }
        PrefixHoleKind::CallValue { step_idx } => {
            let step = &mut steps[step_idx];
            let (lo, hi) = step.call_value_bounds;
            let mut v = raw_val;
            if lo <= hi {
                if v < lo {
                    v = lo;
                } else if v > hi {
                    v = hi;
                }
            }
            step.value = v;
        }
    }
}

fn constrain_signed_aware(val: U256, dom: &ParamDomain) -> U256 {
    if dom.is_signed {
        // Keep positive signed `int256` magnitudes below `2^255` (`I256::MAX`) unless `exact` is set.
        let i256_max = (U256::from(1u64) << 255usize) - U256::from(1u64);
        let capped = if val > i256_max { i256_max } else { val };
        constrain_to_domain(capped, dom)
    } else {
        constrain_to_domain(val, dom)
    }
}

fn generate_local_refinements(
    cur: U256,
    pass: usize,
    kinks: &[U256],
    hole: PrefixHoleKind,
    steps: &[RouterStepRecord],
) -> Vec<U256> {
    let mut out = Vec::with_capacity(12);
    if pass == 0 {
        for &k in kinks.iter().take(5) {
            out.push(k);
            if k > U256::ZERO {
                out.push(k.saturating_sub(U256::from(1u64)));
                out.push(k.saturating_add(U256::from(1u64)));
            }
        }
    }
    let base = if cur.is_zero() {
        U256::from(1_000_000_000_000_000_000u128)
    } else {
        cur
    };

    // Multiplicative dyadic & golden-ratio-style brackets + `±1` truncation boundary probes.
    out.push(base >> 1usize);
    out.push(base.saturating_mul(U256::from(2u64)));
    out.push((base.saturating_mul(U256::from(3u64))) >> 1usize); // 1.5x
    out.push((base.saturating_mul(U256::from(3u64))) >> 2usize); // 0.75x
    out.push((base.saturating_mul(U256::from(5u64))) >> 2usize); // 1.25x
    out.push((base.saturating_mul(U256::from(7u64))) >> 3usize); // 0.875x
    out.push((base.saturating_mul(U256::from(9u64))) >> 3usize); // 1.125x
    out.push(base.saturating_add(U256::from(1u64)));
    if base > U256::ZERO {
        out.push(base - U256::from(1u64));
    }

    // Also include values from neighboring steps' parameters (e.g. matching Step 2 redeem to Step 1 mint!).
    if let PrefixHoleKind::CalldataWord { step_idx, .. } = hole {
        for (other_idx, other_step) in steps.iter().enumerate() {
            if other_idx != step_idx {
                for &w in &other_step.param_words {
                    if !w.is_zero() {
                        out.push(w);
                        out.push(w.saturating_sub(U256::from(1u64)));
                    }
                }
            }
        }
    }

    out
}

/// Executes the full prefix `steps[0..k]` atomically as ONE single `revm` router transaction
/// on `checkpoint.committed_overlay` and evaluates `\Delta \mathcal{V}_{net}`.
fn eval_prefix_in_revm(
    tree: &StateTree,
    checkpoint: &IntraTxCheckpoint,
    steps: &[RouterStepRecord],
    initial_equity: &InitialEquitySnapshot,
    tracked_tokens: &[Address],
) -> Option<(TerminalEconReport, CowOverlay, u64)> {
    let mut inner_calls = Vec::with_capacity(steps.len());
    let mut all_cb_stages: Vec<Vec<MaterializedInnerCall>> = Vec::new();
    let mut total_value = U256::ZERO;

    for s in steps {
        total_value = total_value.saturating_add(s.value);
        inner_calls.push(MaterializedInnerCall {
            target: s.target,
            value: s.value,
            calldata: s.calldata.clone(),
        });
        for st in &s.callback_stages {
            if !st.is_empty() {
                all_cb_stages.push(st.clone());
            }
        }
    }

    let mut db = WorldDb::from_overlay(tree.base.clone(), (*checkpoint.committed_overlay).clone());
    if !all_cb_stages.is_empty() {
        let cb_code = materialize_callback_contract_staged(&all_cb_stages, &[], &[U256::ZERO]);
        db.install_deployment(&Deployment {
            address: tree.config.callback_addr,
            runtime: cb_code,
            balance: U256::ZERO,
        });
        db.overlay
            .storage
            .insert((tree.config.callback_addr, U256::from(0xdeadu64)), U256::ZERO);
    }

    let router_code =
        materialize_router_contract_for_caller(tree.config.actor_eoa, &inner_calls);
    db.install_deployment(&Deployment {
        address: tree.config.router_addr,
        runtime: router_code,
        balance: U256::ZERO,
    });

    // Preserve exact initial coalition ETH balance when measuring `\Delta \mathcal{V}_{net}`!
    let exec_res = {
        let ctx = Context::mainnet()
            .with_db(&mut db)
            .modify_cfg_chained(|c: &mut CfgEnv| {
                c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                c.disable_nonce_check = true;
            })
            .modify_block_chained(|b: &mut BlockEnv| {
                b.timestamp = U256::from(checkpoint.block_timestamp);
                b.number = U256::from(checkpoint.block_number);
            });
        let mut evm = ctx.build_mainnet();
        let tx = TxEnv::builder()
            .caller(tree.config.actor_eoa)
            .kind(TxKind::Call(tree.config.router_addr))
            .value(total_value)
            .data(Bytes::new())
            .gas_limit(tree.config.gas_limit)
            .gas_price(tree.config.gas_price_wei)
            .build()
            .ok()?;
        evm.transact(tx).ok()?
    };

    let gas_used = exec_res.result.tx_gas_used();
    match exec_res.result {
        ExecutionResult::Success { .. } => {
            db.commit(exec_res.state);
        }
        _ => return None,
    }

    let post_overlay = db.overlay.clone();
    let coalition = tree.coalition();
    let report = eval_terminal_econ_delta(
        &mut db,
        &coalition,
        initial_equity,
        tracked_tokens,
        gas_used,
        tree.config.gas_price_wei,
        checkpoint.block_timestamp,
        checkpoint.block_number,
    );

    Some((report, post_overlay, gas_used))
}

#[allow(clippy::too_many_arguments)]
fn push_optimized_checkpoint(
    tree: &mut StateTree,
    orig_id: StateNodeId,
    orig_node: &StateNode,
    orig_cp: &IntraTxCheckpoint,
    opt_steps: Vec<RouterStepRecord>,
    opt_overlay: CowOverlay,
    opt_gas: u64,
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
) -> StateNodeId {
    // Update `orig_id` in place with optimized concrete parameters & overlay so downstream
    // `CommitTx` and path extraction immediately inherit the jointly optimal prefix `x*_{1..k}`!
    let new_level = StateLevel::IntraTx(IntraTxCheckpoint {
        committed_world: orig_cp.committed_world,
        committed_overlay: orig_cp.committed_overlay.clone(),
        in_tx_overlay: opt_overlay,
        transient_storage: BTreeMap::new(),
        open_router_steps: opt_steps,
        block_timestamp: orig_cp.block_timestamp,
        block_number: orig_cp.block_number,
        in_tx_gas_used: opt_gas,
    });
    let new_quotient = {
        let view = StateNodeView {
            base: &tree.base,
            contract_addrs: &tree.contract_addrs,
            caller: tree.config.router_addr,
            level: &new_level,
        };
        LepStateQuotient::evaluate_full(hg, bundle, &view)
    };
    tree.archive.insert(orig_id, &new_quotient);
    let node_mut = tree.node_mut(orig_id);
    node_mut.level = new_level;
    node_mut.quotient = new_quotient;
    let _ = orig_node;
    orig_id
}
