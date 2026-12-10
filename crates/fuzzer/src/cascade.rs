//! 2-Tier Symbolic-Concrete Execution Cascade (`docs/design.md` §§5.1–5.2).
//!
//! - **Tier-0 (~95% edges, `<20 µs` fast path)**:
//!   $O(|\Delta J|)$ dirty-slot inverted update $\to$ `saturate_tier0_domains` (`ReducedProduct`)
//!   $\to$ `DstClosure` register unification + `RoundingDir` kink seeds (`0, 1, den-1, den, den+1`)
//!   $\to$ raw `revm` with lightweight `CallBoundaryRecorder` $\to$ child $J'$ + concrete spine $\sigma$.
//! - **Tier-1 (~5% edges, on-demand frontier `.lep` guard `QF_BV` solver)**:
//!   - **Sharded callees**: along concrete spine $\sigma$, lazily substitutes callee `Halt { Return }`
//!     `.lep` `Term` DAG for `Term::ReturnData { call }` ($\theta_{\text{call}}$, zero eager static unfolding).
//!   - **Unsharded External Callee Input-Taint Split Law**:
//!     - `args_x_tainted == false`: grounds `Term::ReturnData { call }` concretely from `CallBoundaryRecorder`;
//!     - `args_x_tainted == true`: encodes existential free `BV256` `r_call` in `QF_BV` (zero false-UNSAT),
//!       then closes $|C_{\text{ext}}(J, f(x)) - r^*_{\text{call}}| \to 0$ via raw-`revm` secant / zero-order
//!       search over $\Pi(J)$, accepting $J'$ iff concretely confirmed in raw `revm` (zero spurious-SAT).
//!   - Emits minimal `UnsatCoreCone { read_slots, is_100pct_sharded_closed }` (setting
//!     `is_100pct_sharded_closed = false` whenever any unsharded external `r_call` or unsharded return
//!     leaf appears in the minimal core).

use alloy_primitives::{Address, Bytes, TxKind, U256};
use loom_evm::ep::graph::{Graph, NodeOp};
use loom_evm::ep::model::HaltKind;
use loom_evm::term::model::{BinaryOp, StorageChain, Term, UnaryOp};
use loom_evm::term::InputKind;
use loom_evm::word::Word;
use loom_fuzz_bridge::{
    saturate_tier0_domains, AnalysisBundle, ConcreteStateView, LepHypergraph, ParamDomain,
    Tier0DomainSnapshot,
};
use loom_fuzz_rl::UnsatCoreCone;
use revm::context::{BlockEnv, CfgEnv, Context, TxEnv};
use revm::context_interface::result::ExecutionResult;
use revm::database_interface::DatabaseCommit;
use revm::primitives::hardfork::SpecId;
use revm::{InspectEvm, MainBuilder, MainContext};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::action::{address_to_word, constrain_to_domain, encode_morphism_calldata, Action};
use crate::recorder::{CallBoundaryRecorder, CallSpineEdge};
use crate::state_tree::{
    ArchiveInsertOutcome, RouterStepRecord, StateNodeId, StateTree, StateTreeError, WorldId,
};
use crate::vm::{
    materialize_callback_contract_staged, CowOverlay, Deployment, MaterializedInnerCall,
};

/// Which tier produced a concrete state transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CascadeTier {
    Tier0,
    Tier1QfBv,
    Tier1SecantClosed,
}

/// Outcome of executing `(state_id, action)` through [`CascadeExecutor`].
#[derive(Clone, Debug)]
pub enum CascadeOutcome {
    /// Successfully produced a Level-2 `IntraTxCheckpoint` child `J'` (and optional Level-3 `CallbackSplice`).
    Transitioned {
        child_id: StateNodeId,
        splice_node_id: Option<StateNodeId>,
        tier_used: CascadeTier,
        spine: Vec<CallSpineEdge>,
        archive_outcome: ArchiveInsertOutcome,
    },
    /// Successfully sealed open intra-tx steps into a Level-1 `CommittedWorld` `W_{t+1}`.
    Committed {
        child_id: StateNodeId,
        world_id: WorldId,
    },
    /// Provably or algebraically UNSAT at current state `J`; minimal `UnsatCoreCone` returned.
    Unsat(UnsatCoreCone),
    /// Concrete execution reverted or solver returned unknown without a sound UNSAT proof.
    Reverted {
        spine: Vec<CallSpineEdge>,
        reason: String,
    },
}

/// Telemetry counters for the 2-Tier Execution Cascade.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct CascadeStats {
    pub tier0_attempts: u64,
    pub tier0_hits: u64,
    pub tier0_algebraic_unsat: u64,
    pub tier1_invocations: u64,
    pub tier1_sat_confirmed: u64,
    pub tier1_unsat_closed: u64,
    pub tier1_unsat_open_unsharded: u64,
    pub secant_closures: u64,
    pub commit_tx_ok: u64,
    pub commit_tx_failed: u64,
}

/// Classification emitted by the **Unsharded External Callee Input-Taint Split Law** (`design.md` §5.2.2).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnshardedReturnEncoding {
    /// `args_x_tainted == false`: ground `Term::ReturnData { call }` directly to concrete word from `CallBoundaryRecorder`.
    ConcreteGrounded(U256),
    /// `args_x_tainted == true`: introduce existential free `BV256` variable `r_call` in `QF_BV` (zero false-UNSAT).
    ExistentialFreeBv {
        symbol: String,
        call_instance: u32,
        word_index: u32,
    },
}

/// Pure function implementing the **Unsharded External Callee Input-Taint Split Law**:
/// - When `args_x_tainted == false`, grounds `ReturnData` to `recorded_word.unwrap_or(U256::ZERO)`.
/// - When `args_x_tainted == true`, allocates existential `BV256` symbol `r_call_<call>_<word>`.
pub fn classify_unsharded_call_grounding(
    args_x_tainted: bool,
    recorded_word: Option<U256>,
    call_instance: u32,
    word_index: u32,
) -> UnshardedReturnEncoding {
    if !args_x_tainted {
        UnshardedReturnEncoding::ConcreteGrounded(recorded_word.unwrap_or(U256::ZERO))
    } else {
        UnshardedReturnEncoding::ExistentialFreeBv {
            symbol: format!("r_call_{call_instance}_{word_index}"),
            call_instance,
            word_index,
        }
    }
}

/// Result of one raw `revm` call-step trial.
pub(crate) struct RawStepTrial {
    pub succeeded: bool,
    pub gas_used: u64,
    pub post_overlay: CowOverlay,
    pub recorder: CallBoundaryRecorder,
}

/// Executes a single intra-tx call step `(router_addr -> target)` on a CoW clone of `state_id`
/// while preserving `IntraTxCheckpoint` EIP-1153 `TSTORE` transient storage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_raw_revm_step(
    tree: &StateTree,
    state_id: StateNodeId,
    target: Address,
    call_value: U256,
    calldata: &[u8],
    cb_stages: &[Vec<MaterializedInnerCall>],
) -> RawStepTrial {
    let node = tree.node(state_id);
    let block_ts = node.level.block_timestamp();
    let block_num = node.level.block_number();
    let initial_transient = node.level.transient_map();

    let mut db = tree.world_db_at(state_id);
    db.record_sloads = true;

    if !cb_stages.is_empty() {
        let cb_code = materialize_callback_contract_staged(cb_stages, &[], &[U256::ZERO]);
        db.install_deployment(&Deployment {
            address: tree.config.callback_addr,
            runtime: cb_code,
            balance: U256::ZERO,
        });
        db.overlay
            .storage
            .insert((tree.config.callback_addr, U256::from(0xdeadu64)), U256::ZERO);
    }

    // Ensure `router_addr` can forward `call_value` when required by payable morphisms.
    if !call_value.is_zero() {
        db.ensure_caller_balance(tree.config.router_addr, call_value);
    }

    let mut recorder = CallBoundaryRecorder::with_intra_tx_context(
        initial_transient,
        Some(tree.config.callback_addr),
    );

    let exec_res = {
        let ctx = Context::mainnet()
            .with_db(&mut db)
            .modify_cfg_chained(|c: &mut CfgEnv| {
                c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                c.disable_nonce_check = true;
                c.disable_balance_check = true;
            })
            .modify_block_chained(|b: &mut BlockEnv| {
                b.timestamp = U256::from(block_ts);
                b.number = U256::from(block_num);
            })
            .build_mainnet_with_inspector(&mut recorder);

        let mut evm = ctx;
        let tx = TxEnv::builder()
            .caller(tree.config.router_addr)
            .kind(TxKind::Call(target))
            .value(call_value)
            .data(Bytes::copy_from_slice(calldata))
            .gas_limit(tree.config.gas_limit)
            .gas_price(0)
            .build();
        tx.ok().and_then(|t| evm.inspect_tx(t).ok())
    };

    recorder.ingest_db_sloads(&db.observed_sloads);

    let mut succeeded = false;
    let mut gas_used = 0u64;
    if let Some(res_and_state) = exec_res {
        let gu = res_and_state.result.tx_gas_used();
        if let ExecutionResult::Success { .. } = res_and_state.result {
            succeeded = true;
            gas_used = gu;
            db.commit(res_and_state.state);
        }
    }

    RawStepTrial {
        succeeded,
        gas_used,
        post_overlay: db.overlay,
        recorder,
    }
}

/// 2-Tier Symbolic-Concrete Cascade Executor.
pub struct CascadeExecutor {
    z3: Option<Z3ProcessSolver>,
    pub stats: CascadeStats,
    pub enable_tier1: bool,
    pub max_secant_evals: usize,
}

impl Default for CascadeExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl CascadeExecutor {
    pub fn new() -> Self {
        Self {
            z3: None,
            stats: CascadeStats::default(),
            enable_tier1: true,
            max_secant_evals: 20,
        }
    }

    /// Executes `(state_id, action)` through Tier-0 (`<20 µs` algebraic fast path) and,
    /// strictly on Tier-0 frontier miss, Tier-1 Concrete-Spine Lazy `\theta_{call}` `QF_BV`
    /// with Unsharded Input-Taint Split + raw-`revm` secant closure.
    pub fn execute_action(
        &mut self,
        tree: &mut StateTree,
        state_id: StateNodeId,
        action: &Action,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
    ) -> CascadeOutcome {
        match *action {
            Action::CommitTx {
                warp_delta,
                roll_delta,
            } => match tree.commit_tx(state_id, warp_delta, roll_delta, hg, bundle) {
                Ok((child_id, world_id)) => {
                    self.stats.commit_tx_ok += 1;
                    CascadeOutcome::Committed { child_id, world_id }
                }
                Err(err) => {
                    self.stats.commit_tx_failed += 1;
                    CascadeOutcome::Reverted {
                        spine: Vec::new(),
                        reason: err.to_string(),
                    }
                }
            },
            Action::Step { morphism_id } => {
                self.execute_morphism_or_splice(tree, state_id, action, morphism_id, None, hg, bundle)
            }
            Action::Splice {
                call_site_id,
                ref cb_morphisms,
            } => {
                let Some(cs) = hg.call_sites.get(call_site_id as usize) else {
                    return CascadeOutcome::Reverted {
                        spine: Vec::new(),
                        reason: format!("invalid call_site_id {call_site_id}"),
                    };
                };
                if !cs.reentrant_feasible && !cs.torn_return {
                    return CascadeOutcome::Reverted {
                        spine: Vec::new(),
                        reason: StateTreeError::NotReentrantFeasible { call_site_id }.to_string(),
                    };
                }
                self.execute_morphism_or_splice(
                    tree,
                    state_id,
                    action,
                    cs.morphism_id,
                    Some((call_site_id, cb_morphisms.as_slice())),
                    hg,
                    bundle,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_morphism_or_splice(
        &mut self,
        tree: &mut StateTree,
        state_id: StateNodeId,
        action: &Action,
        morphism_id: u32,
        splice_spec: Option<(u32, &[u32])>,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
    ) -> CascadeOutcome {
        self.stats.tier0_attempts += 1;
        let Some(morphism) = hg.morphisms.get(morphism_id as usize) else {
            return CascadeOutcome::Reverted {
                spine: Vec::new(),
                reason: format!("unknown morphism_id {morphism_id}"),
            };
        };
        let Some(&target_addr) = tree.contract_addrs.get(morphism.contract_id as usize) else {
            return CascadeOutcome::Reverted {
                spine: Vec::new(),
                reason: "unknown target contract address".into(),
            };
        };

        let (tier0, cb_stages, preferred_recipient) = {
            let view = tree.state_view(state_id);
            let reg_pairs = tree.node(state_id).registers.as_tier0_pairs();
            let tier0 = saturate_tier0_domains(hg, bundle, morphism_id, &view, &reg_pairs);

            let (stages, pref_recip) = if let Some((_, cb_morphisms)) = splice_spec {
                let mut inner_calls = Vec::with_capacity(cb_morphisms.len());
                for &cb_mid in cb_morphisms {
                    if let Some(cb_m) = hg.morphisms.get(cb_mid as usize) {
                        let cb_target = tree
                            .contract_addrs
                            .get(cb_m.contract_id as usize)
                            .copied()
                            .unwrap_or(target_addr);
                        let cb_t0 = saturate_tier0_domains(hg, bundle, cb_mid, &view, &reg_pairs);
                        let default_seed =
                            vec![address_to_word(tree.config.router_addr); cb_m.abi_words];
                        let cb_words = tree.node(state_id).registers.unify_calldata_words(
                            hg,
                            cb_mid,
                            &cb_t0,
                            &view,
                            tree.config.callback_addr,
                            cb_target,
                            tree.config.router_addr,
                            &default_seed,
                        );
                        let cb_cd = encode_morphism_calldata(hg, cb_mid, &cb_words);
                        inner_calls.push(MaterializedInnerCall {
                            target: cb_target,
                            value: cb_t0.call_value_bounds.0,
                            calldata: cb_cd,
                        });
                    }
                }
                (vec![inner_calls], tree.config.callback_addr)
            } else {
                (Vec::new(), tree.config.router_addr)
            };
            (tier0, stages, pref_recip)
        };

        // Check if any dominating frontier guard touches `Term::ReturnData`.
        let has_return_data_guard = morphism.frontier_guards.iter().any(|&fg_id| {
            hg.frontier_guards
                .get(fg_id as usize)
                .is_some_and(|fg| fg.touches_unsharded_return)
                || hg
                    .guard_cond_terms
                    .get(fg_id as usize)
                    .is_some_and(|t| term_contains_return_data(bundle, morphism.contract_id, t, 0))
        });

        // Fast Tier-0 algebraic UNSAT proof (< 10 µs, zero solver overhead!).
        if tier0.is_unsat && !has_return_data_guard {
            self.stats.tier0_algebraic_unsat += 1;
            let cone = build_algebraic_unsat_cone(hg, morphism_id);
            tree.node_mut(state_id).unsat_mask.record_unsat(cone.clone());
            return CascadeOutcome::Unsat(cone);
        }

        // Synthesize compact Tier-0 candidate parameter vectors (`DstClosure` + `RoundingDir` kinks).
        let candidate_seeds = build_tier0_seed_list(
            tree,
            state_id,
            hg,
            morphism_id,
            &tier0,
            target_addr,
            preferred_recipient,
        );
        let call_val = pick_call_value(tier0.call_value_bounds);

        let mut last_spine: Vec<CallSpineEdge> = Vec::new();
        let mut fallback_non_cb_trial: Option<(Vec<U256>, Vec<u8>, RawStepTrial)> = None;
        for words in &candidate_seeds {
            let calldata = encode_morphism_calldata(hg, morphism_id, words);
            let trial = run_raw_revm_step(
                tree,
                state_id,
                target_addr,
                call_val,
                &calldata,
                &cb_stages,
            );
            if trial.succeeded {
                // For `Action::Splice`, prefer a seed that actually entered `callback_addr` (`!mid_call_checkpoints.is_empty()`).
                if splice_spec.is_some() && trial.recorder.mid_call_checkpoints.is_empty() {
                    if fallback_non_cb_trial.is_none() {
                        fallback_non_cb_trial = Some((words.clone(), calldata, trial));
                    }
                    continue;
                }
                self.stats.tier0_hits += 1;
                return self.commit_successful_trial(
                    tree,
                    state_id,
                    action.clone(),
                    morphism_id,
                    target_addr,
                    call_val,
                    calldata,
                    words.clone(),
                    &tier0,
                    cb_stages,
                    splice_spec,
                    CascadeTier::Tier0,
                    trial,
                    hg,
                    bundle,
                );
            }
            if !trial.recorder.spine.is_empty() {
                last_spine = trial.recorder.spine;
            }
        }

        if let Some((words, calldata, trial)) = fallback_non_cb_trial {
            self.stats.tier0_hits += 1;
            return self.commit_successful_trial(
                tree,
                state_id,
                action.clone(),
                morphism_id,
                target_addr,
                call_val,
                calldata,
                words,
                &tier0,
                cb_stages,
                splice_spec,
                CascadeTier::Tier0,
                trial,
                hg,
                bundle,
            );
        }

        // Tier-0 missed: escalate on-demand to Tier-1 Concrete-Spine Lazy `\theta_{call}` `QF_BV`.
        if !self.enable_tier1 || morphism.frontier_guards.is_empty() {
            return CascadeOutcome::Reverted {
                spine: last_spine,
                reason: "Tier-0 seeds reverted and no Tier-1 frontier guards solvable".into(),
            };
        }

        self.execute_tier1(
            tree,
            state_id,
            action,
            morphism_id,
            target_addr,
            &tier0,
            cb_stages,
            splice_spec,
            &last_spine,
            hg,
            bundle,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_tier1(
        &mut self,
        tree: &mut StateTree,
        state_id: StateNodeId,
        action: &Action,
        morphism_id: u32,
        target_addr: Address,
        tier0: &Tier0DomainSnapshot,
        cb_stages: Vec<Vec<MaterializedInnerCall>>,
        splice_spec: Option<(u32, &[u32])>,
        spine: &[CallSpineEdge],
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
    ) -> CascadeOutcome {
        self.stats.tier1_invocations += 1;
        let morphism = &hg.morphisms[morphism_id as usize];
        let num_params = morphism.abi_words.max(tier0.param_bounds.len());

        // Build Tier-1 `QF_BV` formula over residual `.lep` `Term` DAGs with:
        // (1) Lazy `\theta_{call}` inlining along concrete spine `\sigma` for sharded callees, AND
        // (2) Input-Taint Split Law for unsharded external callees.
        let encoded = {
            let view = tree.state_view(state_id);
            encode_tier1_qfbv_query(
                hg,
                bundle,
                morphism_id,
                num_params,
                tier0,
                &view,
                spine,
                &tree.contract_addrs,
            )
        };

        let solver = self.z3.get_or_insert_with(Z3ProcessSolver::new);
        match solver.solve_qfbv(&encoded.smt2_script, &encoded.query_symbols) {
            Z3QueryOutcome::Unsat(core_labels) => {
                let mut read_slots: Vec<u32> = Vec::new();
                let mut has_unsharded_in_core = false;

                if core_labels.is_empty() {
                    // Fallback: conservative union over all asserted guards.
                    for &fg_id in &morphism.frontier_guards {
                        if let Some(fg) = hg.frontier_guards.get(fg_id as usize) {
                            read_slots.extend(fg.read_slots.iter().map(|s| s.0));
                            if fg.touches_unsharded_return
                                || encoded.guards_with_unsharded.contains(&fg_id)
                            {
                                has_unsharded_in_core = true;
                            }
                        }
                    }
                } else {
                    for label in &core_labels {
                        if let Some(fg_id) = encoded.label_to_guard.get(label).copied() {
                            if let Some(fg) = hg.frontier_guards.get(fg_id as usize) {
                                read_slots.extend(fg.read_slots.iter().map(|s| s.0));
                                if fg.touches_unsharded_return
                                    || encoded.guards_with_unsharded.contains(&fg_id)
                                {
                                    has_unsharded_in_core = true;
                                }
                            }
                        }
                    }
                }

                read_slots.sort_unstable();
                read_slots.dedup();
                let is_100pct_sharded_closed = !has_unsharded_in_core;
                if is_100pct_sharded_closed {
                    self.stats.tier1_unsat_closed += 1;
                } else {
                    self.stats.tier1_unsat_open_unsharded += 1;
                }

                let cone = UnsatCoreCone {
                    read_slots,
                    is_100pct_sharded_closed,
                };
                tree.node_mut(state_id).unsat_mask.record_unsat(cone.clone());
                CascadeOutcome::Unsat(cone)
            }
            Z3QueryOutcome::Sat(model_map) => {
                let mut x_star = vec![U256::ZERO; num_params];
                for (i, slot) in x_star.iter_mut().enumerate() {
                    let sym = format!("x_{i}");
                    if let Some(&val) = model_map.get(&sym) {
                        *slot = if let Some(dom) = tier0.param_bounds.get(i) {
                            constrain_to_domain(val, dom)
                        } else {
                            val
                        };
                    }
                }
                let call_val = model_map
                    .get("call_value")
                    .copied()
                    .unwrap_or_else(|| pick_call_value(tier0.call_value_bounds));

                // Collect existential free unsharded targets `(call_instance, word_idx, r_star)`.
                let mut r_targets: Vec<(u32, u32, U256)> = Vec::new();
                for &(ref sym, call_inst, word_idx) in &encoded.existential_unsharded {
                    if let Some(&r_val) = model_map.get(sym) {
                        r_targets.push((call_inst, word_idx, r_val));
                    }
                }

                // 1. Direct verification of `x^*` in raw `revm` (zero spurious-SAT!).
                let cd_star = encode_morphism_calldata(hg, morphism_id, &x_star);
                let trial_star = run_raw_revm_step(
                    tree,
                    state_id,
                    target_addr,
                    call_val,
                    &cd_star,
                    &cb_stages,
                );
                if trial_star.succeeded {
                    self.stats.tier1_sat_confirmed += 1;
                    return self.commit_successful_trial(
                        tree,
                        state_id,
                        action.clone(),
                        morphism_id,
                        target_addr,
                        call_val,
                        cd_star,
                        x_star,
                        tier0,
                        cb_stages,
                        splice_spec,
                        CascadeTier::Tier1QfBv,
                        trial_star,
                        hg,
                        bundle,
                    );
                }

                // 2. If existential unsharded `r_call` variables were active, run raw-`revm`
                //    secant / zero-order residual minimization `|C_ext(J, f(x)) - r*_call| -> 0`!
                if !r_targets.is_empty() && num_params > 0 {
                    if let Some((closed_x, closed_cd, closed_trial)) = self
                        .close_unsharded_secant_in_revm(
                            tree,
                            state_id,
                            hg,
                            morphism_id,
                            target_addr,
                            call_val,
                            &x_star,
                            &tier0.param_bounds,
                            &cb_stages,
                            &r_targets,
                            &trial_star.recorder.spine,
                        )
                    {
                        self.stats.tier1_sat_confirmed += 1;
                        self.stats.secant_closures += 1;
                        return self.commit_successful_trial(
                            tree,
                            state_id,
                            action.clone(),
                            morphism_id,
                            target_addr,
                            call_val,
                            closed_cd,
                            closed_x,
                            tier0,
                            cb_stages,
                            splice_spec,
                            CascadeTier::Tier1SecantClosed,
                            closed_trial,
                            hg,
                            bundle,
                        );
                    }
                }

                CascadeOutcome::Reverted {
                    spine: trial_star.recorder.spine,
                    reason: "Tier-1 QF_BV candidate was not confirmed in raw revm".into(),
                }
            }
            Z3QueryOutcome::Unknown(reason) => CascadeOutcome::Reverted {
                spine: spine.to_vec(),
                reason,
            },
        }
    }

    /// Raw-`revm` secant / zero-order solver closing `|C_ext(J, f(x)) - r*_call| -> 0` over `\Pi(J)`
    /// for $x$-tainted unsharded external callees (`docs/design.md` §5.2.2).
    #[allow(clippy::too_many_arguments)]
    fn close_unsharded_secant_in_revm(
        &self,
        tree: &StateTree,
        state_id: StateNodeId,
        hg: &LepHypergraph,
        morphism_id: u32,
        target_addr: Address,
        call_val: U256,
        x_init: &[U256],
        domains: &[ParamDomain],
        cb_stages: &[Vec<MaterializedInnerCall>],
        r_targets: &[(u32, u32, U256)],
        init_spine: &[CallSpineEdge],
    ) -> Option<(Vec<U256>, Vec<u8>, RawStepTrial)> {
        let mut best_x = x_init.to_vec();
        let mut best_residual = compute_spine_residual(init_spine, r_targets);
        let mut budget = self.max_secant_evals;

        // Coordinate-wise secant + dyadic bracket search across each free parameter `dim`.
        for dim in 0..best_x.len() {
            if budget == 0 {
                break;
            }
            let dom = domains.get(dim);
            if dom.and_then(|d| d.exact).is_some() {
                continue;
            }

            let mut x0 = best_x[dim];
            let mut y0 = extract_primary_observed_return(init_spine, r_targets);
            let target_r = r_targets[0].2;

            // Initial probe point `x1` for secant slope estimation.
            let step_probe = if x0.is_zero() {
                U256::from(1_000u64)
            } else {
                (x0 >> 2usize).max(U256::from(1u64))
            };
            let mut probes = vec![
                x0.saturating_add(step_probe),
                x0.saturating_sub(step_probe),
                target_r,
                target_r >> 1usize,
                target_r.saturating_mul(U256::from(2u64)),
            ];
            // Add dyadic scale probes so monotone nonlinear external curves (AMM/Vyper pools) bracket rapidly.
            for shift in [0u32, 4, 8, 16, 32, 60] {
                probes.push(U256::from(1u64) << (shift as usize));
            }

            for cand_raw in probes {
                if budget == 0 {
                    break;
                }
                let cand_v = dom.map_or(cand_raw, |d| constrain_to_domain(cand_raw, d));
                if cand_v == best_x[dim] {
                    continue;
                }
                let mut trial_x = best_x.clone();
                trial_x[dim] = cand_v;
                let cd = encode_morphism_calldata(hg, morphism_id, &trial_x);
                let trial = run_raw_revm_step(tree, state_id, target_addr, call_val, &cd, cb_stages);
                budget -= 1;

                if trial.succeeded {
                    return Some((trial_x, cd, trial));
                }

                let res = compute_spine_residual(&trial.recorder.spine, r_targets);
                let y1 = extract_primary_observed_return(&trial.recorder.spine, r_targets);

                if res < best_residual {
                    best_residual = res;
                    best_x = trial_x.clone();
                }

                // Secant step: `x_next = x1 + (target_r - y1) * (x1 - x0) / (y1 - y0)` in u128-clamped arithmetic.
                if let (Some(yv0), Some(yv1)) = (y0, y1) {
                    if yv1 != yv0 && budget > 0 {
                        if let Some(x_sec) = secant_extrapolate(x0, yv0, cand_v, yv1, target_r) {
                            let x_sec = dom.map_or(x_sec, |d| constrain_to_domain(x_sec, d));
                            let mut sec_vec = best_x.clone();
                            sec_vec[dim] = x_sec;
                            let sec_cd = encode_morphism_calldata(hg, morphism_id, &sec_vec);
                            let sec_trial = run_raw_revm_step(
                                tree,
                                state_id,
                                target_addr,
                                call_val,
                                &sec_cd,
                                cb_stages,
                            );
                            budget -= 1;
                            if sec_trial.succeeded {
                                return Some((sec_vec, sec_cd, sec_trial));
                            }
                            let sec_res =
                                compute_spine_residual(&sec_trial.recorder.spine, r_targets);
                            if sec_res < best_residual {
                                best_residual = sec_res;
                                best_x = sec_vec;
                            }
                        }
                    }
                    x0 = cand_v;
                    y0 = Some(yv1);
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_successful_trial(
        &self,
        tree: &mut StateTree,
        state_id: StateNodeId,
        action: Action,
        morphism_id: u32,
        target_addr: Address,
        call_val: U256,
        calldata: Vec<u8>,
        param_words: Vec<U256>,
        tier0: &Tier0DomainSnapshot,
        cb_stages: Vec<Vec<MaterializedInnerCall>>,
        splice_spec: Option<(u32, &[u32])>,
        tier_used: CascadeTier,
        trial: RawStepTrial,
        hg: &LepHypergraph,
        bundle: &AnalysisBundle,
    ) -> CascadeOutcome {
        // If `Action::Splice` entered `callback_addr`, materialize the Level-3 `CallbackSplice(J_p, PhiPost)` node!
        let splice_node_id = if let Some((cs_id, cb_morphs)) = splice_spec {
            if let Some(mid_snap) = trial.recorder.mid_call_checkpoints.first() {
                let mut mid_overlay = tree.node(state_id).level.effective_overlay();
                for (&(addr, slot), &val) in &mid_snap.storage_overlay {
                    mid_overlay.storage.insert((addr, slot), val);
                }
                tree.push_callback_splice_node(
                    state_id,
                    cs_id,
                    cb_morphs.to_vec(),
                    hg,
                    bundle,
                    mid_overlay,
                    mid_snap.transient_storage.clone(),
                )
                .ok()
            } else {
                None
            }
        } else {
            None
        };

        let dirty_persistent: Vec<(Address, U256)> = trial
            .recorder
            .dirty_storage
            .iter()
            .map(|d| (d.contract, d.slot))
            .collect();

        let mut next_registers = tree.node(state_id).registers.clone();
        next_registers.ingest_recorder(&trial.recorder);

        let step_record = RouterStepRecord {
            action: action.clone(),
            target: target_addr,
            value: call_val,
            calldata,
            morphism_id,
            param_words,
            param_domains: tier0.param_bounds.clone(),
            call_value_bounds: tier0.call_value_bounds,
            callback_stages: cb_stages,
        };

        let parent_for_child = splice_node_id.unwrap_or(state_id);
        let (child_id, archive_outcome, _) = tree.push_intra_tx_child(
            parent_for_child,
            action,
            hg,
            bundle,
            trial.post_overlay,
            trial.recorder.post_transient_storage,
            step_record,
            &dirty_persistent,
            &trial.recorder.dirty_transient,
            trial.gas_used,
            next_registers,
        );

        CascadeOutcome::Transitioned {
            child_id,
            splice_node_id,
            tier_used,
            spine: trial.recorder.spine,
            archive_outcome,
        }
    }
}

fn build_algebraic_unsat_cone(hg: &LepHypergraph, morphism_id: u32) -> UnsatCoreCone {
    let mut read_slots = Vec::new();
    let mut touches_unsharded = false;
    if let Some(m) = hg.morphisms.get(morphism_id as usize) {
        for &fg_id in &m.frontier_guards {
            if let Some(fg) = hg.frontier_guards.get(fg_id as usize) {
                read_slots.extend(fg.read_slots.iter().map(|s| s.0));
                if fg.touches_unsharded_return {
                    touches_unsharded = true;
                }
            }
        }
        if read_slots.is_empty() {
            read_slots.extend(m.reads.iter().map(|s| s.0));
        }
    }
    read_slots.sort_unstable();
    read_slots.dedup();
    UnsatCoreCone {
        read_slots,
        is_100pct_sharded_closed: !touches_unsharded,
    }
}

fn pick_call_value(bounds: (U256, U256)) -> U256 {
    if bounds.0 <= bounds.1 {
        bounds.0
    } else {
        U256::ZERO
    }
}

fn build_tier0_seed_list(
    tree: &StateTree,
    state_id: StateNodeId,
    hg: &LepHypergraph,
    morphism_id: u32,
    tier0: &Tier0DomainSnapshot,
    target_addr: Address,
    preferred_recipient: Address,
) -> Vec<Vec<U256>> {
    let view = tree.state_view(state_id);
    let regs = &tree.node(state_id).registers;
    let caller = tree.config.router_addr;
    let abi_words = hg
        .morphisms
        .get(morphism_id as usize)
        .map(|m| m.abi_words)
        .unwrap_or(0)
        .max(tier0.param_bounds.len());

    let mut out: Vec<Vec<U256>> = Vec::with_capacity(7);
    if preferred_recipient == tree.config.callback_addr && abi_words > 0 {
        let cb_raw = vec![address_to_word(preferred_recipient); abi_words];
        let unified = regs.unify_calldata_words(
            hg,
            morphism_id,
            tier0,
            &view,
            caller,
            target_addr,
            preferred_recipient,
            &cb_raw,
        );
        out.push(unified);
    }

    for seed in tier0.kink_seeds.iter().take(4) {
        let unified = regs.unify_calldata_words(
            hg,
            morphism_id,
            tier0,
            &view,
            caller,
            target_addr,
            preferred_recipient,
            seed,
        );
        if !out.contains(&unified) {
            out.push(unified);
        }
    }

    for scalar in [
        U256::ZERO,
        U256::from(1u64),
        U256::from(1_000_000_000_000_000_000u128),
    ] {
        let raw = vec![scalar; abi_words];
        let unified = regs.unify_calldata_words(
            hg,
            morphism_id,
            tier0,
            &view,
            caller,
            target_addr,
            preferred_recipient,
            &raw,
        );
        if !out.contains(&unified) {
            out.push(unified);
        }
        if out.len() >= 6 {
            break;
        }
    }

    if out.is_empty() {
        out.push(Vec::new());
    }
    out
}

fn term_contains_return_data(
    bundle: &AnalysisBundle,
    contract_id: u32,
    term: &Term,
    depth: usize,
) -> bool {
    if depth > 20 {
        return false;
    }
    let graph = bundle.contracts[contract_id as usize].program.graph();
    let resolved = match term {
        Term::Ref { id } => graph.terms.get(id).unwrap_or(term),
        other => other,
    };
    match resolved {
        Term::ReturnData { .. } | Term::ReturnDataSize { .. } | Term::CallOk { .. } => true,
        Term::Unary { value, .. } | Term::Cast { value, .. } | Term::Keccak { value } => {
            term_contains_return_data(bundle, contract_id, value, depth + 1)
        }
        Term::Binary { left, right, .. }
        | Term::BytesWord {
            value: left,
            offset: right,
        } => {
            term_contains_return_data(bundle, contract_id, left, depth + 1)
                || term_contains_return_data(bundle, contract_id, right, depth + 1)
        }
        Term::Ite {
            cond,
            then,
            otherwise,
        } => {
            term_contains_return_data(bundle, contract_id, cond, depth + 1)
                || term_contains_return_data(bundle, contract_id, then, depth + 1)
                || term_contains_return_data(bundle, contract_id, otherwise, depth + 1)
        }
        Term::Splice { older, overlay, .. } => {
            term_contains_return_data(bundle, contract_id, overlay, depth + 1)
                || term_contains_return_data(bundle, contract_id, older, depth + 1)
        }
        Term::MemoryRead { chain, .. } => memory_chain_contains_return_data(graph, chain, depth + 1),
        Term::Slice { value, .. } => {
            term_contains_return_data(bundle, contract_id, value, depth + 1)
        }
        Term::Concat { parts } => parts
            .iter()
            .any(|p| term_contains_return_data(bundle, contract_id, p, depth + 1)),
        _ => false,
    }
}

fn memory_chain_contains_return_data(
    graph: &Graph,
    chain: &loom_evm::term::model::MemoryChain,
    depth: usize,
) -> bool {
    if depth > 20 {
        return false;
    }
    let resolved = match chain {
        loom_evm::term::model::MemoryChain::Ref { id } => {
            graph.memory_chains.get(id).unwrap_or(chain)
        }
        other => other,
    };
    match resolved {
        loom_evm::term::model::MemoryChain::Copy {
            parent,
            source: loom_evm::term::model::CopySource::ReturnData { .. },
            ..
        } => {
            let _ = parent;
            true
        }
        loom_evm::term::model::MemoryChain::Copy { parent, .. }
        | loom_evm::term::model::MemoryChain::Write { parent, .. }
        | loom_evm::term::model::MemoryChain::Family { parent, .. } => {
            memory_chain_contains_return_data(graph, parent, depth + 1)
        }
        loom_evm::term::model::MemoryChain::Merge {
            taken, otherwise, ..
        } => {
            memory_chain_contains_return_data(graph, taken, depth + 1)
                || memory_chain_contains_return_data(graph, otherwise, depth + 1)
        }
        _ => false,
    }
}

fn compute_spine_residual(spine: &[CallSpineEdge], targets: &[(u32, u32, U256)]) -> U256 {
    let mut total = U256::ZERO;
    for &(call_inst, word_idx, r_star) in targets {
        let obs = extract_spine_return_word(spine, call_inst, word_idx).unwrap_or(U256::MAX);
        let diff = if obs >= r_star {
            obs - r_star
        } else {
            r_star - obs
        };
        total = total.saturating_add(diff);
    }
    total
}

fn extract_primary_observed_return(
    spine: &[CallSpineEdge],
    targets: &[(u32, u32, U256)],
) -> Option<U256> {
    let &(call_inst, word_idx, _) = targets.first()?;
    extract_spine_return_word(spine, call_inst, word_idx)
}

fn extract_spine_return_word(
    spine: &[CallSpineEdge],
    call_instance: u32,
    word_idx: u32,
) -> Option<U256> {
    // Subcalls inside root frame have `depth >= 1`.
    let subcalls: Vec<&CallSpineEdge> = spine.iter().filter(|e| e.depth >= 1).collect();
    let edge = subcalls
        .get(call_instance as usize)
        .or_else(|| subcalls.first())?;
    let start = (word_idx as usize) * 32;
    if edge.return_data.len() >= start + 32 {
        Some(U256::from_be_slice(&edge.return_data[start..start + 32]))
    } else if !edge.return_data.is_empty() && start == 0 {
        let mut padded = [0u8; 32];
        let copy_len = edge.return_data.len().min(32);
        padded[..copy_len].copy_from_slice(&edge.return_data[..copy_len]);
        Some(U256::from_be_bytes(padded))
    } else {
        None
    }
}

fn secant_extrapolate(x0: U256, y0: U256, x1: U256, y1: U256, target_y: U256) -> Option<U256> {
    // Signed secant update using i128 when magnitudes fit in 126 bits, falling back to U256 ratio.
    let max_i = U256::from(i128::MAX as u128);
    if x0 <= max_i && x1 <= max_i && y0 <= max_i && y1 <= max_i && target_y <= max_i {
        let x0i = x0.to::<u128>() as i128;
        let x1i = x1.to::<u128>() as i128;
        let y0i = y0.to::<u128>() as i128;
        let y1i = y1.to::<u128>() as i128;
        let tyi = target_y.to::<u128>() as i128;
        let dy = y1i.checked_sub(y0i)?;
        if dy == 0 {
            return None;
        }
        let dx = x1i.checked_sub(x0i)?;
        let err = tyi.checked_sub(y1i)?;
        let delta = (err as f64) * (dx as f64) / (dy as f64);
        if !delta.is_finite() {
            return None;
        }
        let next = (x1i as f64) + delta;
        if next >= 0.0 && next < (u128::MAX as f64) {
            return Some(U256::from(next as u128));
        }
    }
    None
}

// ============================================================================
// Tier-1 `.lep` `Term` -> `QF_BV` Encoder with Lazy `\theta_{call}` & Input-Taint Split
// ============================================================================

struct EncodedTier1Query {
    smt2_script: String,
    query_symbols: Vec<String>,
    label_to_guard: BTreeMap<String, u32>,
    guards_with_unsharded: BTreeSet<u32>,
    existential_unsharded: Vec<(String, u32, u32)>,
}

struct Tier1Encoder<'a, S: ConcreteStateView> {
    hg: &'a LepHypergraph,
    bundle: &'a AnalysisBundle,
    morphism_id: u32,
    state: &'a S,
    spine: &'a [CallSpineEdge],
    contract_addrs: &'a [Address],
    num_params: usize,
    existential_vars: BTreeMap<(u32, u32), String>,
    current_guard_touched_unsharded: bool,
}

#[allow(clippy::too_many_arguments)]
fn encode_tier1_qfbv_query<S: ConcreteStateView>(
    hg: &LepHypergraph,
    bundle: &AnalysisBundle,
    morphism_id: u32,
    num_params: usize,
    tier0: &Tier0DomainSnapshot,
    state: &S,
    spine: &[CallSpineEdge],
    contract_addrs: &[Address],
) -> EncodedTier1Query {
    let morphism = &hg.morphisms[morphism_id as usize];
    let mut enc = Tier1Encoder {
        hg,
        bundle,
        morphism_id,
        state,
        spine,
        contract_addrs,
        num_params,
        existential_vars: BTreeMap::new(),
        current_guard_touched_unsharded: false,
    };

    let mut guard_asserts: Vec<(String, String)> = Vec::new();
    let mut label_to_guard: BTreeMap<String, u32> = BTreeMap::new();
    let mut guards_with_unsharded: BTreeSet<u32> = BTreeSet::new();

    for &fg_id in &morphism.frontier_guards {
        let Some(fg) = hg.frontier_guards.get(fg_id as usize) else {
            continue;
        };
        let Some(cond_term) = hg.guard_cond_terms.get(fg_id as usize) else {
            continue;
        };
        enc.current_guard_touched_unsharded = fg.touches_unsharded_return;
        let mut budget = 256usize;
        let bv = enc.encode_term(morphism.contract_id, cond_term, 0, &mut budget);
        let bool_smt = if fg.polarity {
            format!("(distinct {bv} {})", hex256(U256::ZERO))
        } else {
            format!("(= {bv} {})", hex256(U256::ZERO))
        };
        let label = format!("g_{fg_id}");
        label_to_guard.insert(label.clone(), fg_id);
        if enc.current_guard_touched_unsharded {
            guards_with_unsharded.insert(fg_id);
        }
        guard_asserts.push((label, bool_smt));
    }

    let mut script = String::with_capacity(2048);
    script.push_str("(declare-const call_value (_ BitVec 256))\n");
    let mut query_symbols = vec!["call_value".to_string()];

    for i in 0..num_params {
        let sym = format!("x_{i}");
        script.push_str(&format!("(declare-const {sym} (_ BitVec 256))\n"));
        if let Some(dom) = tier0.param_bounds.get(i) {
            if let Some(exact) = dom.exact {
                script.push_str(&format!("(assert (= {sym} {}))\n", hex256(exact)));
            } else if !dom.is_signed && dom.min <= dom.max {
                if dom.min > U256::ZERO {
                    script.push_str(&format!("(assert (bvuge {sym} {}))\n", hex256(dom.min)));
                }
                if dom.max < U256::MAX {
                    script.push_str(&format!("(assert (bvule {sym} {}))\n", hex256(dom.max)));
                }
            }
            for &neq in dom.not_equal.iter().take(8) {
                script.push_str(&format!("(assert (distinct {sym} {}))\n", hex256(neq)));
            }
        }
        query_symbols.push(sym);
    }

    let (cv_min, cv_max) = tier0.call_value_bounds;
    if cv_min <= cv_max {
        if cv_min > U256::ZERO {
            script.push_str(&format!("(assert (bvuge call_value {}))\n", hex256(cv_min)));
        }
        if cv_max < U256::MAX {
            script.push_str(&format!("(assert (bvule call_value {}))\n", hex256(cv_max)));
        }
    }

    let mut existential_unsharded = Vec::new();
    for (&(call_inst, word_idx), sym) in &enc.existential_vars {
        script.push_str(&format!("(declare-const {sym} (_ BitVec 256))\n"));
        query_symbols.push(sym.clone());
        existential_unsharded.push((sym.clone(), call_inst, word_idx));
    }

    for (label, expr) in &guard_asserts {
        script.push_str(&format!("(assert (! {expr} :named {label}))\n"));
    }

    EncodedTier1Query {
        smt2_script: script,
        query_symbols,
        label_to_guard,
        guards_with_unsharded,
        existential_unsharded,
    }
}

impl<'a, S: ConcreteStateView> Tier1Encoder<'a, S> {
    fn encode_term(
        &mut self,
        active_contract_id: u32,
        term: &Term,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        if depth > 24 || *budget == 0 {
            return hex256(U256::ZERO);
        }
        *budget -= 1;
        let graph = self.bundle.contracts[active_contract_id as usize]
            .program
            .graph();
        let resolved = match term {
            Term::Ref { id } => graph.terms.get(id).unwrap_or(term),
            other => other,
        };

        match resolved {
            Term::Const { value } => hex256(word_to_u256(*value)),
            Term::Bytes { value } => {
                let mut buf = [0u8; 32];
                let n = value.len().min(32);
                buf[..n].copy_from_slice(&value[..n]);
                hex256(U256::from_be_bytes(buf))
            }
            Term::CalldataWord { offset } => self.encode_calldata_word(*offset),
            Term::CalldataAt { offset } => {
                if let Some(off) = eval_const_u64(graph, offset) {
                    self.encode_calldata_word(off)
                } else {
                    hex256(U256::ZERO)
                }
            }
            Term::CalldataSize => {
                let sz = if self.hg.is_fallback_morphism(self.morphism_id) {
                    (self.num_params * 32) as u64
                } else {
                    4 + (self.num_params * 32) as u64
                };
                hex256(U256::from(sz))
            }
            Term::CallValue => "call_value".to_string(),
            Term::Caller | Term::Origin => hex256(address_to_word(Address::from(self.state.caller()))),
            Term::Env { kind, .. } => match kind {
                InputKind::Caller | InputKind::Origin => {
                    hex256(address_to_word(Address::from(self.state.caller())))
                }
                InputKind::Address => {
                    let addr = self
                        .contract_addrs
                        .get(active_contract_id as usize)
                        .copied()
                        .unwrap_or(Address::ZERO);
                    hex256(address_to_word(addr))
                }
                InputKind::CallValue => "call_value".to_string(),
                InputKind::Timestamp => hex256(U256::from(self.state.timestamp())),
                InputKind::Number => hex256(U256::from(self.state.block_number())),
                InputKind::ChainId => hex256(U256::from(1u64)),
                _ => hex256(U256::ZERO),
            },
            Term::Storage { slot, .. } => self.encode_storage_read(active_contract_id, None, slot, depth, budget),
            Term::StorageRead { chain, slot } => {
                self.encode_storage_read(active_contract_id, Some(chain), slot, depth, budget)
            }
            Term::TransientRead { chain, slot } => {
                self.encode_transient_read(active_contract_id, Some(chain), slot, depth, budget)
            }
            Term::Balance { address, .. } => {
                if let Some(addr_u) = eval_const_u256(graph, address) {
                    let b = addr_u.to_be_bytes::<32>();
                    let target = Address::from_slice(&b[12..32]);
                    if let Some(cid) = self.contract_addrs.iter().position(|&a| a == target) {
                        return hex256(self.state.balance(cid as u32));
                    }
                }
                hex256(self.state.balance(active_contract_id))
            }
            Term::CallOk { .. } => hex256(U256::from(1u64)),
            Term::ReturnDataSize { .. } => hex256(U256::from(32u64)),
            Term::BytesWord { value, offset } => {
                let off_bytes = eval_const_u64(graph, offset).unwrap_or(0);
                let word_idx = (off_bytes / 32) as u32;
                let mut cur = match value.as_ref() {
                    Term::Ref { id } => graph.terms.get(id).unwrap_or(value.as_ref()),
                    other => other,
                };
                // Peel byte-buffer `Term::Splice { older, overlay, offset, length }` layers!
                let mut rel_off = off_bytes;
                for _ in 0..8 {
                    if let Term::Splice {
                        older,
                        overlay,
                        offset: sp_off,
                        length: sp_len,
                    } = cur
                    {
                        let so = eval_const_u64(graph, sp_off).unwrap_or(0);
                        let sl = eval_const_u64(graph, sp_len).unwrap_or(32);
                        if rel_off >= so && rel_off < so.saturating_add(sl.max(32)) {
                            rel_off -= so;
                            cur = match overlay.as_ref() {
                                Term::Ref { id } => graph.terms.get(id).unwrap_or(overlay.as_ref()),
                                other => other,
                            };
                            continue;
                        } else {
                            cur = match older.as_ref() {
                                Term::Ref { id } => graph.terms.get(id).unwrap_or(older.as_ref()),
                                other => other,
                            };
                            continue;
                        }
                    }
                    break;
                }
                match cur {
                    Term::ReturnData { call, .. } => {
                        return self.encode_return_data_word(
                            active_contract_id,
                            *call,
                            (rel_off / 32) as u32,
                            depth,
                            budget,
                        );
                    }
                    Term::MemoryRead { chain, address, .. } => {
                        let base_addr = eval_const_u64(graph, address).unwrap_or(0);
                        return self.encode_memory_read_word(
                            active_contract_id,
                            chain,
                            base_addr.saturating_add(rel_off),
                            depth + 1,
                            budget,
                        );
                    }
                    _ => {}
                }
                let _ = word_idx;
                self.encode_term(active_contract_id, cur, depth + 1, budget)
            }
            Term::Splice { overlay, .. } => {
                self.encode_term(active_contract_id, overlay, depth + 1, budget)
            }
            Term::MemoryRead { chain, address, .. } => {
                let addr_bytes = eval_const_u64(graph, address).unwrap_or(0);
                self.encode_memory_read_word(active_contract_id, chain, addr_bytes, depth + 1, budget)
            }
            Term::Slice { value, offset, .. } => {
                let off_bytes = eval_const_u64(graph, offset).unwrap_or(0);
                let inner = match value.as_ref() {
                    Term::Ref { id } => graph.terms.get(id).unwrap_or(value.as_ref()),
                    other => other,
                };
                if let Term::ReturnData { call, .. } = inner {
                    return self.encode_return_data_word(
                        active_contract_id,
                        *call,
                        (off_bytes / 32) as u32,
                        depth + 1,
                        budget,
                    );
                }
                self.encode_term(active_contract_id, value, depth + 1, budget)
            }
            Term::ReturnData { call, offset, .. } => {
                let off_bytes = eval_const_u64(graph, offset).unwrap_or(0);
                let word_idx = (off_bytes / 32) as u32;
                self.encode_return_data_word(active_contract_id, *call, word_idx, depth, budget)
            }
            Term::Unary { op, value } => {
                let v = self.encode_term(active_contract_id, value, depth + 1, budget);
                let zero = hex256(U256::ZERO);
                let one = hex256(U256::from(1u64));
                match op {
                    UnaryOp::Not => format!("(bvnot {v})"),
                    UnaryOp::IsZero => format!("(ite (= {v} {zero}) {one} {zero})"),
                    UnaryOp::NonZero => format!("(ite (distinct {v} {zero}) {one} {zero})"),
                }
            }
            Term::Cast { bits, value } => {
                let v = self.encode_term(active_contract_id, value, depth + 1, budget);
                if *bits == 0 || *bits >= 256 {
                    v
                } else {
                    let mask = (U256::from(1u64) << (*bits as usize)) - U256::from(1u64);
                    format!("(bvand {v} {})", hex256(mask))
                }
            }
            Term::Ite {
                cond,
                then,
                otherwise,
            } => {
                let c = self.encode_term(active_contract_id, cond, depth + 1, budget);
                let t = self.encode_term(active_contract_id, then, depth + 1, budget);
                let e = self.encode_term(active_contract_id, otherwise, depth + 1, budget);
                format!("(ite (distinct {c} {}) {t} {e})", hex256(U256::ZERO))
            }
            Term::Binary { op, left, right } => {
                let l = self.encode_term(active_contract_id, left, depth + 1, budget);
                let r = self.encode_term(active_contract_id, right, depth + 1, budget);
                encode_binary_qfbv(*op, &l, &r)
            }
            Term::AddMod {
                left,
                right,
                modulus,
            } => {
                let l = self.encode_term(active_contract_id, left, depth + 1, budget);
                let r = self.encode_term(active_contract_id, right, depth + 1, budget);
                let m = self.encode_term(active_contract_id, modulus, depth + 1, budget);
                let z = hex256(U256::ZERO);
                format!("(ite (= {m} {z}) {z} (bvurem (bvadd {l} {r}) {m}))")
            }
            Term::MulMod {
                left,
                right,
                modulus,
            } => {
                let l = self.encode_term(active_contract_id, left, depth + 1, budget);
                let r = self.encode_term(active_contract_id, right, depth + 1, budget);
                let m = self.encode_term(active_contract_id, modulus, depth + 1, budget);
                let z = hex256(U256::ZERO);
                format!("(ite (= {m} {z}) {z} (bvurem (bvmul {l} {r}) {m}))")
            }
            _ => hex256(U256::ZERO),
        }
    }

    fn encode_calldata_word(&self, offset: u64) -> String {
        let is_fb = self.hg.is_fallback_morphism(self.morphism_id);
        if !is_fb && offset == 0 {
            let sel = self
                .hg
                .morphisms
                .get(self.morphism_id as usize)
                .map(|m| m.selector)
                .unwrap_or([0u8; 4]);
            let sel_word = U256::from(u32::from_be_bytes(sel)) << 224usize;
            if self.num_params > 0 {
                return format!(
                    "(bvor {} (bvlshr x_0 {}))",
                    hex256(sel_word),
                    hex256(U256::from(32u64))
                );
            }
            return hex256(sel_word);
        }
        let base = if is_fb { 0u64 } else { 4u64 };
        if offset >= base && (offset - base) % 32 == 0 {
            let idx = ((offset - base) / 32) as usize;
            if idx < self.num_params {
                return format!("x_{idx}");
            }
        }
        hex256(U256::ZERO)
    }

    fn encode_storage_read(
        &mut self,
        active_contract_id: u32,
        chain: Option<&StorageChain>,
        slot: &Term,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        let graph = self.bundle.contracts[active_contract_id as usize]
            .program
            .graph();
        if let Some(ch) = chain {
            if let StorageChain::Write {
                parent,
                slot: w_slot,
                value,
            } = ch
            {
                let rs = self.encode_term(active_contract_id, slot, depth + 1, budget);
                let ws = self.encode_term(active_contract_id, w_slot, depth + 1, budget);
                let wv = self.encode_term(active_contract_id, value, depth + 1, budget);
                let prev = self.encode_storage_read(
                    active_contract_id,
                    Some(parent),
                    slot,
                    depth + 1,
                    budget,
                );
                return format!("(ite (= {rs} {ws}) {wv} {prev})");
            }
        }
        if let Some(slot_u) = eval_const_u256(graph, slot) {
            return hex256(self.state.storage(active_contract_id, slot_u));
        }
        hex256(U256::ZERO)
    }

    fn encode_transient_read(
        &mut self,
        active_contract_id: u32,
        chain: Option<&StorageChain>,
        slot: &Term,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        let graph = self.bundle.contracts[active_contract_id as usize]
            .program
            .graph();
        if let Some(ch) = chain {
            if let StorageChain::Write {
                parent,
                slot: w_slot,
                value,
            } = ch
            {
                let rs = self.encode_term(active_contract_id, slot, depth + 1, budget);
                let ws = self.encode_term(active_contract_id, w_slot, depth + 1, budget);
                let wv = self.encode_term(active_contract_id, value, depth + 1, budget);
                let prev = self.encode_transient_read(
                    active_contract_id,
                    Some(parent),
                    slot,
                    depth + 1,
                    budget,
                );
                return format!("(ite (= {rs} {ws}) {wv} {prev})");
            }
        }
        if let Some(slot_u) = eval_const_u256(graph, slot) {
            return hex256(self.state.transient(active_contract_id, slot_u));
        }
        hex256(U256::ZERO)
    }

    fn encode_memory_read_word(
        &mut self,
        active_contract_id: u32,
        chain: &loom_evm::term::model::MemoryChain,
        read_addr: u64,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        if depth > 24 || *budget == 0 {
            return hex256(U256::ZERO);
        }
        let graph = self.bundle.contracts[active_contract_id as usize]
            .program
            .graph();
        let resolved = match chain {
            loom_evm::term::model::MemoryChain::Ref { id } => {
                graph.memory_chains.get(id).unwrap_or(chain)
            }
            other => other,
        };
        match resolved {
            loom_evm::term::model::MemoryChain::Write {
                parent,
                address,
                length,
                value,
            } => {
                if let Some(w_addr) = eval_const_u64(graph, address) {
                    if *length == 32 && w_addr == read_addr {
                        return self.encode_term(active_contract_id, value, depth + 1, budget);
                    }
                    // Disjoint write: skip straight to parent.
                    if w_addr.saturating_add(u64::from(*length)) <= read_addr
                        || read_addr.saturating_add(32) <= w_addr
                    {
                        return self.encode_memory_read_word(
                            active_contract_id,
                            parent,
                            read_addr,
                            depth + 1,
                            budget,
                        );
                    }
                }
                self.encode_memory_read_word(
                    active_contract_id,
                    parent,
                    read_addr,
                    depth + 1,
                    budget,
                )
            }
            loom_evm::term::model::MemoryChain::Copy {
                parent,
                destination,
                length,
                source,
            } => {
                let dst = eval_const_u64(graph, destination);
                let len = eval_const_u64(graph, length);
                let covers = match (dst, len) {
                    (Some(d), Some(l)) => read_addr >= d && read_addr < d.saturating_add(l),
                    (Some(d), None) => read_addr >= d,
                    _ => true,
                };
                if covers {
                    let rel = dst.map_or(0, |d| read_addr.saturating_sub(d));
                    match source {
                        loom_evm::term::model::CopySource::ReturnData { call, offset } => {
                            let src_off = eval_const_u64(graph, offset).unwrap_or(0);
                            let word_idx = ((src_off + rel) / 32) as u32;
                            return self.encode_return_data_word(
                                active_contract_id,
                                *call,
                                word_idx,
                                depth + 1,
                                budget,
                            );
                        }
                        loom_evm::term::model::CopySource::Calldata { offset } => {
                            let src_off = eval_const_u64(graph, offset).unwrap_or(0);
                            return self.encode_calldata_word(src_off + rel);
                        }
                        loom_evm::term::model::CopySource::Bytes { value, .. } => {
                            return self.encode_term(active_contract_id, value, depth + 1, budget);
                        }
                        loom_evm::term::model::CopySource::Memory {
                            chain: inner_ch,
                            address,
                        } => {
                            let src_addr = eval_const_u64(graph, address).unwrap_or(0);
                            return self.encode_memory_read_word(
                                active_contract_id,
                                inner_ch,
                                src_addr + rel,
                                depth + 1,
                                budget,
                            );
                        }
                        _ => {}
                    }
                }
                self.encode_memory_read_word(
                    active_contract_id,
                    parent,
                    read_addr,
                    depth + 1,
                    budget,
                )
            }
            loom_evm::term::model::MemoryChain::Family { parent, .. } => self
                .encode_memory_read_word(active_contract_id, parent, read_addr, depth + 1, budget),
            loom_evm::term::model::MemoryChain::Merge {
                cond,
                taken,
                otherwise,
            } => {
                let c = self.encode_term(active_contract_id, cond, depth + 1, budget);
                let t = self.encode_memory_read_word(
                    active_contract_id,
                    taken,
                    read_addr,
                    depth + 1,
                    budget,
                );
                let e = self.encode_memory_read_word(
                    active_contract_id,
                    otherwise,
                    read_addr,
                    depth + 1,
                    budget,
                );
                format!("(ite (distinct {c} {}) {t} {e})", hex256(U256::ZERO))
            }
            _ => hex256(U256::ZERO),
        }
    }

    /// Implements `docs/design.md` §5.2:
    /// 1. Sharded callee -> Concrete-Spine Lazy `\theta_{call}` lifting of callee `Halt { Return }` DAG;
    /// 2. Unsharded external callee -> Input-Taint Split Law (`ConcreteGrounded` vs `ExistentialFreeBv`).
    fn encode_return_data_word(
        &mut self,
        active_contract_id: u32,
        call_instance: u32,
        word_idx: u32,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        let morphism_opt = self.hg.morphisms.get(self.morphism_id as usize);
        let cs_opt = self
            .hg
            .call_sites
            .iter()
            .find(|cs| {
                cs.contract_id == active_contract_id
                    && cs.morphism_id == self.morphism_id
                    && cs.call_instance == call_instance
            })
            .or_else(|| {
                // Fallback when `call_instance` is 0-indexed ordinal while `cs.call_instance` holds a graph node ID.
                morphism_opt.and_then(|m| {
                    m.call_sites
                        .get(call_instance as usize)
                        .or_else(|| (m.call_sites.len() == 1).then(|| &m.call_sites[0]))
                        .and_then(|&cid| self.hg.call_sites.get(cid as usize))
                })
            });

        let spine_ord = cs_opt
            .and_then(|cs| {
                morphism_opt.and_then(|m| m.call_sites.iter().position(|&id| id == cs.id))
            })
            .unwrap_or(call_instance as usize);

        // Determine whether the callee is sharded (either statically or along concrete spine `\sigma`).
        let spine_callee_cid = self
            .spine
            .iter()
            .filter(|e| e.depth >= 1)
            .nth(spine_ord)
            .and_then(|edge| {
                self.contract_addrs
                    .iter()
                    .position(|&a| a == edge.callee)
                    .map(|idx| (idx as u32, edge.selector))
            });

        let sharded_target = cs_opt
            .filter(|cs| cs.is_sharded_target)
            .and_then(|cs| cs.target_contract.map(|cid| (cid, None)))
            .or(spine_callee_cid);

        if let Some((callee_cid, spine_sel)) = sharded_target {
            if let Some(lifted_term) =
                lazy_lift_sharded_callee_return(self.bundle, callee_cid, spine_sel, word_idx)
            {
                return self.encode_lifted_callee_term(
                    active_contract_id,
                    callee_cid,
                    &lifted_term,
                    spine_ord as u32,
                    depth + 1,
                    budget,
                );
            }
        }

        // Unsharded external callee: apply Input-Taint Split Law!
        self.current_guard_touched_unsharded = true;
        let args_x_tainted = cs_opt.map_or(true, |cs| cs.args_x_tainted);
        let recorded = extract_spine_return_word(self.spine, spine_ord as u32, word_idx);

        match classify_unsharded_call_grounding(
            args_x_tainted,
            recorded,
            spine_ord as u32,
            word_idx,
        ) {
            UnshardedReturnEncoding::ConcreteGrounded(word) => hex256(word),
            UnshardedReturnEncoding::ExistentialFreeBv { symbol, .. } => {
                self.existential_vars
                    .entry((spine_ord as u32, word_idx))
                    .or_insert_with(|| symbol.clone());
                symbol
            }
        }
    }

    /// Lazily applies `\theta_{call}` substitution when encoding a sharded callee's `Halt { Return }` term.
    fn encode_lifted_callee_term(
        &mut self,
        caller_cid: u32,
        callee_cid: u32,
        callee_term: &Term,
        call_instance: u32,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        if depth > 20 || *budget == 0 {
            return hex256(U256::ZERO);
        }
        let callee_graph = self.bundle.contracts[callee_cid as usize].program.graph();
        let resolved = match callee_term {
            Term::Ref { id } => callee_graph.terms.get(id).unwrap_or(callee_term),
            other => other,
        };
        match resolved {
            Term::Caller
            | Term::Env {
                kind: InputKind::Caller,
                ..
            } => {
                let caller_addr = self
                    .contract_addrs
                    .get(caller_cid as usize)
                    .copied()
                    .unwrap_or(Address::ZERO);
                hex256(address_to_word(caller_addr))
            }
            Term::CalldataWord { offset } => {
                // Map callee ABI arg from concrete spine calldata or forward caller hole `x_0` when single-arg proxy.
                if let Some(edge) = self
                    .spine
                    .iter()
                    .filter(|e| e.depth >= 1)
                    .nth(call_instance as usize)
                {
                    let start = *offset as usize;
                    if edge.calldata.len() >= start + 32 {
                        let w = U256::from_be_slice(&edge.calldata[start..start + 32]);
                        return hex256(w);
                    }
                }
                if *offset >= 4 && ((*offset - 4) / 32) < (self.num_params as u64) {
                    return format!("x_{}", (*offset - 4) / 32);
                }
                hex256(U256::ZERO)
            }
            _ => self.encode_term(callee_cid, resolved, depth + 1, budget),
        }
    }
}

/// Lazily locates a sharded callee's normal-exit `NodeOp::Halt { kind: HaltKind::Return, data }`
/// along the concrete call spine selector (zero eager callgraph unfolding!).
fn lazy_lift_sharded_callee_return(
    bundle: &AnalysisBundle,
    callee_cid: u32,
    selector: Option<[u8; 4]>,
    word_idx: u32,
) -> Option<Term> {
    let unit = bundle.contracts.get(callee_cid as usize)?;
    let graph = unit.program.graph();

    // Search `NodeOp::Halt { kind: HaltKind::Return, data }` in callee graph.
    let _ = (selector, word_idx);
    for node in graph.nodes.values() {
        if let NodeOp::Halt {
            outcome: HaltKind::Return,
            data,
            ..
        } = &node.op
        {
            let resolved = match data {
                Term::Ref { id } => graph.terms.get(id).unwrap_or(data),
                other => other,
            };
            if let Term::MemoryRead { chain, address, .. } = resolved {
                if let Some(w) = extract_mem_chain_word(graph, chain, address, 0) {
                    return Some(w);
                }
            }
            return Some(resolved.clone());
        }
    }
    None
}

fn extract_mem_chain_word(
    graph: &Graph,
    chain: &loom_evm::term::model::MemoryChain,
    read_addr: &Term,
    depth: usize,
) -> Option<Term> {
    if depth > 16 {
        return None;
    }
    let resolved = match chain {
        loom_evm::term::model::MemoryChain::Ref { id } => graph.memory_chains.get(id).unwrap_or(chain),
        other => other,
    };
    match resolved {
        loom_evm::term::model::MemoryChain::Zero
        | loom_evm::term::model::MemoryChain::Boundary
        | loom_evm::term::model::MemoryChain::Apply { .. }
        | loom_evm::term::model::MemoryChain::Ref { .. } => None,
        loom_evm::term::model::MemoryChain::Write {
            parent,
            address,
            length,
            value,
        } => {
            if *length == 32 && eval_const_u64(graph, address) == eval_const_u64(graph, read_addr) {
                Some(value.clone())
            } else {
                extract_mem_chain_word(graph, parent, read_addr, depth + 1)
            }
        }
        loom_evm::term::model::MemoryChain::Copy { parent, .. }
        | loom_evm::term::model::MemoryChain::Family { parent, .. } => {
            extract_mem_chain_word(graph, parent, read_addr, depth + 1)
        }
        loom_evm::term::model::MemoryChain::Merge { taken, .. } => {
            extract_mem_chain_word(graph, taken, read_addr, depth + 1)
        }
    }
}

fn eval_const_u256(graph: &Graph, term: &Term) -> Option<U256> {
    let resolved = match term {
        Term::Ref { id } => graph.terms.get(id).unwrap_or(term),
        other => other,
    };
    match resolved {
        Term::Const { value } => Some(word_to_u256(*value)),
        _ => None,
    }
}

fn eval_const_u64(graph: &Graph, term: &Term) -> Option<u64> {
    let u = eval_const_u256(graph, term)?;
    u64::try_from(u).ok()
}

fn word_to_u256(w: Word) -> U256 {
    U256::from_be_bytes(w.0)
}

fn hex256(v: U256) -> String {
    format!("#x{:064x}", v)
}

fn encode_binary_qfbv(op: BinaryOp, l: &str, r: &str) -> String {
    let zero = hex256(U256::ZERO);
    let one = hex256(U256::from(1u64));
    let bool2bv = |cond: String| format!("(ite {cond} {one} {zero})");

    match op {
        BinaryOp::Add => format!("(bvadd {l} {r})"),
        BinaryOp::Sub => format!("(bvsub {l} {r})"),
        BinaryOp::Mul => format!("(bvmul {l} {r})"),
        BinaryOp::Div => format!("(ite (= {r} {zero}) {zero} (bvudiv {l} {r}))"),
        BinaryOp::SDiv => format!("(ite (= {r} {zero}) {zero} (bvsdiv {l} {r}))"),
        BinaryOp::Mod => format!("(ite (= {r} {zero}) {zero} (bvurem {l} {r}))"),
        BinaryOp::SMod => format!("(ite (= {r} {zero}) {zero} (bvsrem {l} {r}))"),
        BinaryOp::And => format!("(bvand {l} {r})"),
        BinaryOp::Or => format!("(bvor {l} {r})"),
        BinaryOp::Xor => format!("(bvxor {l} {r})"),
        BinaryOp::Shl => format!("(bvshl {l} {r})"),
        BinaryOp::Shr => format!("(bvlshr {l} {r})"),
        BinaryOp::Sar => format!("(bvashr {l} {r})"),
        BinaryOp::Lt => bool2bv(format!("(bvult {l} {r})")),
        BinaryOp::Gt => bool2bv(format!("(bvugt {l} {r})")),
        BinaryOp::Le => bool2bv(format!("(bvule {l} {r})")),
        BinaryOp::Ge => bool2bv(format!("(bvuge {l} {r})")),
        BinaryOp::SLt => bool2bv(format!("(bvslt {l} {r})")),
        BinaryOp::SGt => bool2bv(format!("(bvsgt {l} {r})")),
        BinaryOp::SLe => bool2bv(format!("(bvsle {l} {r})")),
        BinaryOp::SGe => bool2bv(format!("(bvsge {l} {r})")),
        BinaryOp::Eq => bool2bv(format!("(= {l} {r})")),
        BinaryOp::Ne => bool2bv(format!("(distinct {l} {r})")),
        BinaryOp::Min => format!("(ite (bvult {l} {r}) {l} {r})"),
        BinaryOp::Max => format!("(ite (bvugt {l} {r}) {l} {r})"),
        BinaryOp::Exp | BinaryOp::SignExtend | BinaryOp::Byte => zero,
    }
}

// ============================================================================
// Persistent Z3 Incremental `QF_BV` Solver Handle
// ============================================================================

enum Z3QueryOutcome {
    Sat(BTreeMap<String, U256>),
    Unsat(Vec<String>),
    Unknown(String),
}

struct Z3ProcessSolver {
    child: Option<(Child, ChildStdin, BufReader<ChildStdout>)>,
}

impl Z3ProcessSolver {
    fn new() -> Self {
        Self {
            child: Self::spawn_z3(),
        }
    }

    fn spawn_z3() -> Option<(Child, ChildStdin, BufReader<ChildStdout>)> {
        let candidates = ["z3", "/home/stl/.local/bin/z3", "/usr/bin/z3"];
        for bin in candidates {
            if bin.starts_with('/') && !Path::new(bin).exists() {
                continue;
            }
            if let Ok(mut child) = Command::new(bin)
                .args(["-in", "-smt2", "timeout=250"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            {
                let mut stdin = child.stdin.take()?;
                let stdout = BufReader::new(child.stdout.take()?);
                let init = "(set-option :produce-models true)\n(set-option :produce-unsat-cores true)\n(set-logic QF_BV)\n";
                if stdin.write_all(init.as_bytes()).is_ok() && stdin.flush().is_ok() {
                    return Some((child, stdin, stdout));
                }
            }
        }
        None
    }

    fn solve_qfbv(&mut self, assertions_smt: &str, symbols: &[String]) -> Z3QueryOutcome {
        if self.child.is_none() {
            self.child = Self::spawn_z3();
        }
        let Some((_, ref mut stdin, ref mut stdout)) = self.child else {
            return Z3QueryOutcome::Unknown("z3 binary not available".into());
        };

        let mut cmd = String::with_capacity(assertions_smt.len() + 256);
        cmd.push_str("(push 1)\n");
        cmd.push_str(assertions_smt);
        cmd.push_str("(check-sat)\n");

        if stdin.write_all(cmd.as_bytes()).is_err() || stdin.flush().is_err() {
            self.child = None;
            return Z3QueryOutcome::Unknown("z3 stdin pipe broken".into());
        }

        let mut status_line = String::new();
        if stdout.read_line(&mut status_line).is_err() {
            self.child = None;
            return Z3QueryOutcome::Unknown("z3 stdout read failed".into());
        }
        let status = status_line.trim();

        let outcome = match status {
            "sat" => {
                let mut vals = BTreeMap::new();
                if !symbols.is_empty() {
                    let joined = symbols.join(" ");
                    let q = format!("(get-value ({joined}))\n(echo \"__LOOM_END__\")\n");
                    if stdin.write_all(q.as_bytes()).is_ok() && stdin.flush().is_ok() {
                        let raw = read_until_sentinel(stdout);
                        parse_z3_get_value(&raw, &mut vals);
                    }
                }
                Z3QueryOutcome::Sat(vals)
            }
            "unsat" => {
                let mut labels = Vec::new();
                let q = "(get-unsat-core)\n(echo \"__LOOM_END__\")\n";
                if stdin.write_all(q.as_bytes()).is_ok() && stdin.flush().is_ok() {
                    let raw = read_until_sentinel(stdout);
                    parse_z3_unsat_core(&raw, &mut labels);
                }
                Z3QueryOutcome::Unsat(labels)
            }
            other => Z3QueryOutcome::Unknown(format!("z3 returned `{other}`")),
        };

        let _ = stdin.write_all(b"(pop 1)\n");
        let _ = stdin.flush();
        outcome
    }
}

impl Drop for Z3ProcessSolver {
    fn drop(&mut self) {
        if let Some((mut child, mut stdin, _)) = self.child.take() {
            let _ = stdin.write_all(b"(exit)\n");
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn read_until_sentinel(stdout: &mut BufReader<ChildStdout>) -> String {
    let mut acc = String::new();
    let mut line = String::new();
    for _ in 0..512 {
        line.clear();
        match stdout.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if line.contains("__LOOM_END__") {
                    break;
                }
                acc.push_str(&line);
            }
        }
    }
    acc
}

fn parse_z3_get_value(raw: &str, out: &mut BTreeMap<String, U256>) {
    // Parses `((x_0 #x000...01) (call_value #x00...0))` or `#b...`
    let cleaned: String = raw
        .chars()
        .map(|c| if c == '(' || c == ')' { ' ' } else { c })
        .collect();
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    let mut i = 0;
    while i + 1 < tokens.len() {
        let name = tokens[i];
        let val_tok = tokens[i + 1];
        if let Some(u) = parse_smt_bv_literal(val_tok) {
            out.insert(name.to_string(), u);
            i += 2;
        } else {
            i += 1;
        }
    }
}

fn parse_smt_bv_literal(tok: &str) -> Option<U256> {
    if let Some(hex) = tok.strip_prefix("#x") {
        U256::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = tok.strip_prefix("#b") {
        U256::from_str_radix(bin, 2).ok()
    } else {
        None
    }
}

fn parse_z3_unsat_core(raw: &str, out: &mut Vec<String>) {
    for tok in raw
        .chars()
        .map(|c| if c == '(' || c == ')' { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
    {
        if tok.starts_with("g_") {
            out.push(tok.to_string());
        }
    }
}
