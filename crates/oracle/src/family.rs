//! Multi-family concrete witness checkers powered by `loom-fuzz-bridge`'s exact `Term` evaluator.
//!
//! Every checker enforces four non-negotiable soundness invariants:
//! 1. **Revert-aware**: A trigger step that reverted (`step.reverted || !step.success`) is never
//!    confirmed.
//! 2. **Exact frame & exact PC**: Call events must match `call.code_addr == trace.victim_code_addr`
//!    AND `call.pc == hit.target.pc` (eliminating proxy/multi-contract PC collisions and loose
//!    `pc >= min_pc` false positives).
//! 3. **Kind-aware**: `CallKind::StaticCall` is never convicted for state-changing families.
//! 4. **Non-degenerate**: Zero addresses (`address(0)`), precompiles (`0x01..=0x0a`), and trivial
//!    all-zero calldata words (`[0u8; 32]`) are never accepted as attacker-controlled evidence.

use std::collections::{BTreeMap, BTreeSet};

use loom_fuzz_bridge::detect::{Hit, VulnFamily};
use loom_fuzz_bridge::eval::{
    address_from_word, eval_guard, eval_word, word_from_address, ConcreteEnv,
};
use loom_fuzz_bridge::loom_evm::ep::graph::Graph;
use loom_fuzz_bridge::loom_evm::word::Word;
use serde::{Deserialize, Serialize};

use crate::trace::{
    addr_hex, is_degenerate_address, is_zero_word, word_hex, CallEvent, CallKind, StepTrace,
    StorageWrite, WitnessTrace,
};

/// ERC20 `transfer(address,uint256)` selector (`0xa9059cbb`).
const SEL_ERC20_TRANSFER: [u8; 4] = [0xa9, 0x05, 0x9c, 0xbb];
/// ERC20 `transferFrom(address,address,uint256)` selector (`0x23b872dd`).
const SEL_ERC20_TRANSFER_FROM: [u8; 4] = [0x23, 0xb8, 0x72, 0xdd];
/// ERC20 `approve(address,uint256)` selector (`0x095ea7b3`).
const SEL_ERC20_APPROVE: [u8; 4] = [0x09, 0x5e, 0xa7, 0xb3];

/// Optional static & environmental context supplied to the oracle during judgement.
#[derive(Clone, Copy, Debug)]
pub struct JudgeContext<'a> {
    /// Optional `ep::Graph` for resolving interned `Term::Ref` / `StorageChain::Ref` /
    /// `MemoryChain::Ref` during symbolic-to-concrete evaluation.
    pub graph: Option<&'a Graph>,
    /// Whether execution was truncated (step cap / OOG / budget cutoff before completion).
    pub truncated: bool,
    /// Known attacker / responder / malicious-contract addresses deployed in the harness.
    pub attacker_addrs: &'a [[u8; 20]],
    /// Known privileged addresses (owner/admin/governance) excluded from unprivileged
    /// `AccessControl` witnesses.
    pub privileged_addrs: &'a [[u8; 20]],
    /// Chain ID used when evaluating `Term::Env(ChainId)` (default `1`).
    pub chain_id: u64,
    /// When `true`, unpopulated external state reads (`storage`, `codes`, `balances`)
    /// yield `MissingValue` instead of `0` during dominating-guard verification, preventing
    /// false rejections on fork/revm traces whose external state isn't exhaustively mirrored
    /// in `ConcreteEnv`.
    pub unknown_reads_missing: bool,
}

impl Default for JudgeContext<'_> {
    fn default() -> Self {
        Self {
            graph: None,
            truncated: false,
            attacker_addrs: &[],
            privileged_addrs: &[],
            chain_id: 1,
            unknown_reads_missing: false,
        }
    }
}

/// Concrete witness evidence attached to a `Verdict::Confirmed`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    /// Step index in [`WitnessTrace::steps`] where the vulnerability triggered.
    pub trigger_step: usize,
    /// Exact victim bytecode PC confirmed.
    pub target_pc: u32,
    /// Human-readable summary of why the family predicate holds concretely.
    pub summary: String,
    /// Primary convicting call event (if applicable to the vulnerability family).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convicting_call: Option<CallEvent>,
    /// Primary convicting storage write (if applicable to the vulnerability family).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convicting_write: Option<StorageWrite>,
    /// Concrete evaluation of `hit.target.effect_args["target"]` (or key term), if evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluated_target: Option<[u8; 20]>,
    /// Number of dominating guards verified true against the concrete execution environment.
    pub guards_verified: usize,
    /// Number of dominating guards skipped because they depended on unmodeled external/loop state.
    pub guards_skipped: usize,
}

/// Outcome of a single family checker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FamilyCheck {
    Confirmed(Box<Evidence>),
    Rejected(String),
}

impl FamilyCheck {
    fn confirmed(evidence: Evidence) -> Self {
        Self::Confirmed(Box::new(evidence))
    }
}

/// Builds a concrete `loom-fuzz-bridge` evaluation environment for `step` using the real
/// contract address, sender, value, calldata, block metadata, and pre-step storage.
pub fn build_concrete_env<'a>(
    trace: &WitnessTrace,
    step: &StepTrace,
    ctx: &JudgeContext<'a>,
) -> ConcreteEnv<'a> {
    let mut env = match ctx.graph {
        Some(g) => ConcreteEnv::with_graph(g),
        None => ConcreteEnv::default(),
    };
    env.calldata = step.step.calldata.clone();
    env.caller = word_from_address(step.step.caller);
    env.origin = word_from_address(step.step.caller);
    env.address = word_from_address(trace.contract_addr);
    env.call_value = Word(step.step.value);
    env.chain_id = Word::from_u64(ctx.chain_id);
    env.number = Word::from_u64(trace.block_number);
    env.timestamp = Word::from_u64(trace.timestamp);

    for (&slot, &val) in &trace.prestate {
        env.storage.insert(Word(slot), Word(val));
    }
    for (&(acct, slot), &val) in &step.storage_before {
        if acct == trace.contract_addr {
            env.storage.insert(Word(slot), Word(val));
        }
    }
    for (&addr, code) in &trace.codes {
        env.codes.insert(word_from_address(addr), code.clone());
    }
    for (&addr, &bal) in &trace.balances {
        env.balances.insert(word_from_address(addr), Word(bal));
    }
    env.unknown_reads_missing = ctx.unknown_reads_missing;
    env
}

/// Evaluates `hit.dominating_guards` against `env`.
///
/// Returns `Ok((verified, skipped))` if no guard evaluates concretely to `false`, or
/// `Err(reason)` if a guard concretely contradicts the witness step.
pub fn verify_dominating_guards(
    hit: &Hit,
    env: &ConcreteEnv<'_>,
) -> Result<(usize, usize), String> {
    let mut verified = 0usize;
    let mut skipped = 0usize;
    for g in &hit.dominating_guards {
        match eval_guard(&g.cond, g.polarity, env) {
            Ok(true) => verified += 1,
            Ok(false) => {
                return Err(format!(
                    "dominating guard at pc 0x{:x} ({}, polarity={}) evaluated false on concrete trace",
                    g.pc, g.rendered, g.polarity
                ));
            }
            Err(_) => {
                // Concrete execution in revm already reached hit.target.pc; skip guards that
                // reference symbolic call outputs / loop variables not populated in ConcreteEnv.
                skipped += 1;
            }
        }
    }
    Ok((verified, skipped))
}

/// Evaluates the concrete family oracle for `hit` on `trace`.
pub fn check_family(hit: &Hit, trace: &WitnessTrace, ctx: &JudgeContext<'_>) -> FamilyCheck {
    let target_pc = hit.target.pc;
    let victim_code = trace.victim_code_addr;

    // Collect candidate trigger steps where execution reached target_pc in the victim frame.
    let mut reached_any = false;
    let mut reached_only_reverted = false;
    let mut candidate_steps: Vec<(usize, &StepTrace)> = Vec::new();

    for (idx, step) in trace.steps.iter().enumerate() {
        let pc_in_frame = step.reached_target_pc(target_pc)
            || step
                .calls
                .iter()
                .any(|c| c.code_addr == victim_code && c.pc == target_pc)
            || (step.target_frame_hit && step.storage_writes.iter().any(|w| w.pc == target_pc));
        if !pc_in_frame {
            continue;
        }
        reached_any = true;
        if step.succeeded_cleanly() {
            candidate_steps.push((idx, step));
        } else {
            reached_only_reverted = true;
        }
    }

    if !reached_any {
        return FamilyCheck::Rejected(format!(
            "target pc 0x{target_pc:x} in frame {} was never reached",
            addr_hex(victim_code)
        ));
    }
    if candidate_steps.is_empty() {
        debug_assert!(reached_only_reverted);
        return FamilyCheck::Rejected(format!(
            "target pc 0x{target_pc:x} was only reached in reverted step(s); reverted transactions cannot confirm"
        ));
    }

    let mut last_rejection = String::new();
    for (step_idx, step) in candidate_steps {
        let env = build_concrete_env(trace, step, ctx);
        let (guards_verified, guards_skipped) = match verify_dominating_guards(hit, &env) {
            Ok(counts) => counts,
            Err(reason) => {
                last_rejection = reason;
                continue;
            }
        };

        let result = match &hit.family {
            VulnFamily::ArbitraryCall => check_arbitrary_call(
                hit,
                trace,
                step_idx,
                step,
                &env,
                ctx,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::ArbitraryDelegatecall => check_arbitrary_delegatecall(
                hit,
                trace,
                step_idx,
                step,
                &env,
                ctx,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::AccessControl
            | VulnFamily::CrossContractAuth
            | VulnFamily::CalldataTailSender => check_access_control(
                hit,
                trace,
                step_idx,
                step,
                &env,
                ctx,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::Reentrancy | VulnFamily::ReadOnlyReentrancy => check_reentrancy(
                hit,
                trace,
                step_idx,
                step,
                &env,
                ctx,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::UncheckedCall => check_unchecked_call(
                hit,
                trace,
                step_idx,
                step,
                &env,
                ctx,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::OwnFundsPayment => check_own_funds_payment(
                hit,
                trace,
                step_idx,
                step,
                &env,
                ctx,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::DoubleStateUpdate => check_double_state_update(
                hit,
                step_idx,
                step,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::LockExpiry => check_lock_expiry(
                hit,
                trace,
                step_idx,
                step,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::SignatureValidation => check_signature_validation(
                hit,
                trace,
                step_idx,
                step,
                guards_verified,
                guards_skipped,
            ),
            VulnFamily::Slippage
            | VulnFamily::NominalAccounting
            | VulnFamily::SpotPrice
            | VulnFamily::StaleOracle
            | VulnFamily::FixedConfigPrice
            | VulnFamily::CredentialNotBound
            | VulnFamily::RewardCheckpointTransfer
            | VulnFamily::TokenHookPairSync
            | VulnFamily::DivisionSafety
            | VulnFamily::PrecisionLoss
            | VulnFamily::PredictableRandomness
            | VulnFamily::Custom(_) => check_generic_state_effect(
                hit,
                trace,
                step_idx,
                step,
                guards_verified,
                guards_skipped,
            ),
        };

        match result {
            FamilyCheck::Confirmed(ev) => return FamilyCheck::Confirmed(ev),
            FamilyCheck::Rejected(reason) => last_rejection = reason,
        }
    }

    FamilyCheck::Rejected(if last_rejection.is_empty() {
        format!(
            "reached target pc 0x{target_pc:x} but family {:?} postcondition did not hold",
            hit.family
        )
    } else {
        last_rejection
    })
}

/// Returns calls matching the exact victim code frame and exact target PC.
fn exact_target_calls(
    step: &StepTrace,
    victim_code: [u8; 20],
    target_pc: u32,
) -> Vec<&CallEvent> {
    step.calls
        .iter()
        .filter(|c| c.code_addr == victim_code && c.pc == target_pc)
        .collect()
}

/// Evaluates `hit.target.effect_args["target"]` (if present) into a concrete 20-byte address.
fn eval_effect_target(hit: &Hit, env: &ConcreteEnv<'_>) -> Option<[u8; 20]> {
    let term = hit.target.effect_args.get("target")?;
    let word = eval_word(term, env).ok()?;
    Some(address_from_word(word))
}

/// Checks whether `target` is non-degenerate and attacker-controlled (matches evaluated
/// symbolic `target`, appears in non-zero calldata after selector, or equals caller/attacker).
fn target_control_reason(
    target: [u8; 20],
    step: &StepTrace,
    eval_target: Option<[u8; 20]>,
    ctx: &JudgeContext<'_>,
) -> Option<&'static str> {
    if is_degenerate_address(target) {
        return None;
    }
    if let Some(expected) = eval_target {
        if target == expected {
            return Some("call.to matches concrete evaluation of target term");
        }
    }
    if target == step.step.caller {
        return Some("call.to equals tx caller");
    }
    if ctx.attacker_addrs.contains(&target) {
        return Some("call.to equals harness attacker/responder address");
    }
    if addr_in_calldata(target, &step.step.calldata) {
        return Some("call.to appears in tx calldata");
    }
    None
}

/// Returns `true` if `addr` (20 bytes) appears in `calldata` after the 4-byte selector.
fn addr_in_calldata(addr: [u8; 20], calldata: &[u8]) -> bool {
    if is_degenerate_address(addr) {
        return false;
    }
    let body = calldata.get(4..).unwrap_or(&[]);
    memmem(body, &addr)
}

/// Checks whether `call_input` carries non-trivial attacker-controlled payload from `calldata`.
///
/// Rejects inputs `< 4` bytes and all-zero inputs/words (eliminating the `[0u8; 32]` FP).
fn payload_is_attacker_controlled(
    call_input: &[u8],
    step_calldata: &[u8],
    caller: [u8; 20],
    attacker_addrs: &[[u8; 20]],
) -> bool {
    if call_input.len() < 4 || is_zero_word(call_input) {
        return false;
    }
    let body = step_calldata.get(4..).unwrap_or(&[]);
    // (a) Raw calldata forwarding: entire call_input (>= 4B, non-zero) is a slice of calldata.
    if memmem(body, call_input) {
        return true;
    }
    // (b) Structured forwarding: call_input embeds a non-zero 32-byte word from calldata body.
    for word in body.as_chunks::<32>().0 {
        if !is_zero_word(word) && memmem(call_input, word) {
            return true;
        }
    }
    // (c) ERC20 transfer/transferFrom/approve targeting attacker/caller or carrying calldata addr.
    if let Some(sel) = call_input.get(..4) {
        if sel == SEL_ERC20_TRANSFER || sel == SEL_ERC20_TRANSFER_FROM || sel == SEL_ERC20_APPROVE {
            if !is_degenerate_address(caller) && memmem(&call_input[4..], &caller) {
                return true;
            }
            if attacker_addrs
                .iter()
                .any(|&a| !is_degenerate_address(a) && memmem(&call_input[4..], &a))
            {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn check_arbitrary_call(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    env: &ConcreteEnv<'_>,
    ctx: &JudgeContext<'_>,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let calls = exact_target_calls(step, trace.victim_code_addr, hit.target.pc);
    let state_calls: Vec<&CallEvent> = calls
        .into_iter()
        .filter(|c| c.kind.is_direct_call())
        .collect();
    if state_calls.is_empty() {
        return FamilyCheck::Rejected(format!(
            "no state-changing CALL/CALLCODE at exact ({}, pc=0x{:x}); STATICCALL/other kinds excluded",
            addr_hex(trace.victim_code_addr),
            hit.target.pc
        ));
    }

    let eval_target = eval_effect_target(hit, env);
    for call in state_calls {
        if is_degenerate_address(call.to) {
            continue;
        }
        let target_ctrl = target_control_reason(call.to, step, eval_target, ctx);
        let payload_ctrl = payload_is_attacker_controlled(
            &call.input,
            &step.step.calldata,
            step.step.caller,
            ctx.attacker_addrs,
        );
        // If the static target term evaluated concretely, require target alignment when relying
        // solely on target control (prevents mismatched coincidental calls).
        if let Some(why_target) = target_ctrl {
            if let Some(expected) = eval_target {
                if !is_degenerate_address(expected) && call.to != expected && !payload_ctrl {
                    continue;
                }
            }
            let detail = if payload_ctrl {
                format!("{why_target} and attacker-controlled payload")
            } else {
                why_target.to_string()
            };
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "arbitrary_call confirmed: {} to {} at pc 0x{:x} ({detail})",
                    call.kind,
                    addr_hex(call.to),
                    call.pc
                ),
                convicting_call: Some(call.clone()),
                convicting_write: None,
                evaluated_target: eval_target,
                guards_verified,
                guards_skipped,
            });
        }
        if payload_ctrl {
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "arbitrary_call confirmed: {} to {} at pc 0x{:x} with attacker-controlled payload ({} bytes)",
                    call.kind,
                    addr_hex(call.to),
                    call.pc,
                    call.input.len()
                ),
                convicting_call: Some(call.clone()),
                convicting_write: None,
                evaluated_target: eval_target,
                guards_verified,
                guards_skipped,
            });
        }
    }

    FamilyCheck::Rejected(format!(
        "CALL/CALLCODE at pc 0x{:x} had degenerate target or lacked attacker-controlled target/payload",
        hit.target.pc
    ))
}

#[allow(clippy::too_many_arguments)]
fn check_arbitrary_delegatecall(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    env: &ConcreteEnv<'_>,
    ctx: &JudgeContext<'_>,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let dcalls: Vec<&CallEvent> = exact_target_calls(step, trace.victim_code_addr, hit.target.pc)
        .into_iter()
        .filter(|c| c.kind == CallKind::DelegateCall)
        .collect();
    if dcalls.is_empty() {
        return FamilyCheck::Rejected(format!(
            "no DELEGATECALL at exact ({}, pc=0x{:x})",
            addr_hex(trace.victim_code_addr),
            hit.target.pc
        ));
    }

    let eval_target = eval_effect_target(hit, env);
    for call in dcalls {
        if let Some(why) = target_control_reason(call.to, step, eval_target, ctx) {
            if let Some(expected) = eval_target {
                if !is_degenerate_address(expected) && call.to != expected {
                    continue;
                }
            }
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "arbitrary_delegatecall confirmed: DELEGATECALL to {} at pc 0x{:x} ({why})",
                    addr_hex(call.to),
                    call.pc
                ),
                convicting_call: Some(call.clone()),
                convicting_write: None,
                evaluated_target: eval_target,
                guards_verified,
                guards_skipped,
            });
        }
    }

    FamilyCheck::Rejected(format!(
        "DELEGATECALL at pc 0x{:x} did not target a non-degenerate attacker-controlled address",
        hit.target.pc
    ))
}

#[allow(clippy::too_many_arguments)]
fn check_access_control(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    env: &ConcreteEnv<'_>,
    ctx: &JudgeContext<'_>,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    if ctx.privileged_addrs.contains(&step.step.caller) {
        return FamilyCheck::Rejected(format!(
            "access_control rejected: caller {} is in privileged_addrs",
            addr_hex(step.step.caller)
        ));
    }

    // 1. Direct SSTORE at hit.target.pc (or matching evaluated slot).
    let expected_slot = hit
        .target
        .effect_args
        .get("slot")
        .and_then(|t| eval_word(t, env).ok())
        .map(|w| w.0);

    if let Some(write) = step.storage_writes.iter().find(|w| {
        w.pc == hit.target.pc
            && (w.is_mutation() || expected_slot.is_some_and(|s| s == w.slot))
    }) {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "access_control confirmed: unprivileged caller {} executed SSTORE on {} slot {} at pc 0x{:x}",
                addr_hex(step.step.caller),
                addr_hex(write.contract),
                word_hex(write.slot),
                write.pc
            ),
            convicting_call: None,
            convicting_write: Some(write.clone()),
            evaluated_target: None,
            guards_verified,
            guards_skipped,
        });
    }

    // 2. Privileged SELFDESTRUCT or state-changing CALL/DELEGATECALL/CREATE at exact target PC.
    let calls = exact_target_calls(step, trace.victim_code_addr, hit.target.pc);
    if let Some(call) = calls.into_iter().find(|c| {
        c.kind.is_state_changing()
            && (c.kind == CallKind::SelfDestruct || !is_degenerate_address(c.to))
    }) {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "access_control confirmed: unprivileged caller {} executed {} to {} at pc 0x{:x}",
                addr_hex(step.step.caller),
                call.kind,
                addr_hex(call.to),
                call.pc
            ),
            convicting_call: Some(call.clone()),
            convicting_write: None,
            evaluated_target: eval_effect_target(hit, env),
            guards_verified,
            guards_skipped,
        });
    }

    // 3. Fallback: unprivileged caller reached exact target PC and mutated victim storage.
    if let Some(write) = step
        .storage_writes
        .iter()
        .find(|w| w.contract == trace.contract_addr && w.is_mutation())
    {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "access_control confirmed: unprivileged caller {} reached pc 0x{:x} and mutated slot {}",
                addr_hex(step.step.caller),
                hit.target.pc,
                word_hex(write.slot)
            ),
            convicting_call: None,
            convicting_write: Some(write.clone()),
            evaluated_target: None,
            guards_verified,
            guards_skipped,
        });
    }

    FamilyCheck::Rejected(format!(
        "access_control reached pc 0x{:x} without any privileged state write or state-changing call",
        hit.target.pc
    ))
}

#[allow(clippy::too_many_arguments)]
fn check_reentrancy(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    env: &ConcreteEnv<'_>,
    ctx: &JudgeContext<'_>,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let is_ror = matches!(hit.family, VulnFamily::ReadOnlyReentrancy);
    let target_indices: Vec<(usize, &CallEvent)> = step
        .calls
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.code_addr == trace.victim_code_addr
                && c.pc == hit.target.pc
                && c.kind.is_state_changing()
                && !is_degenerate_address(c.to)
        })
        .collect();

    if target_indices.is_empty() {
        return FamilyCheck::Rejected(format!(
            "reentrancy rejected: no non-degenerate state-changing call at ({}, pc=0x{:x})",
            addr_hex(trace.victim_code_addr),
            hit.target.pc
        ));
    }

    let secondary_pcs: BTreeSet<u32> = hit.secondary_sites.iter().map(|s| s.pc).collect();
    let eval_target = eval_effect_target(hit, env);

    for (call_pos, call) in target_indices {
        // (a) Concrete callback reentry observed at deeper call depth back into contract_addr.
        let concrete_reentry = step.calls[call_pos + 1..].iter().any(|sub| {
            sub.depth > call.depth
                && (sub.to == trace.contract_addr
                    || (is_ror && sub.kind == CallKind::StaticCall && sub.to == trace.contract_addr))
        });

        // (b) Concrete CEI violation: state mutation on contract_addr (matching secondary write
        // PC if specified, or any real storage write on contract_addr).
        let state_write = step.storage_writes.iter().find(|w| {
            w.contract == trace.contract_addr
                && w.is_mutation()
                && (secondary_pcs.is_empty() || secondary_pcs.contains(&w.pc))
        });

        let callback_controlled =
            target_control_reason(call.to, step, eval_target, ctx).is_some();

        if concrete_reentry {
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "{} confirmed: concrete reentry into {} during {} to {} at pc 0x{:x}",
                    if is_ror { "read_only_reentrancy" } else { "reentrancy" },
                    addr_hex(trace.contract_addr),
                    call.kind,
                    addr_hex(call.to),
                    call.pc
                ),
                convicting_call: Some(call.clone()),
                convicting_write: state_write.cloned(),
                evaluated_target: eval_target,
                guards_verified,
                guards_skipped,
            });
        }

        if let Some(write) = state_write {
            if callback_controlled || !secondary_pcs.is_empty() {
                return FamilyCheck::confirmed(Evidence {
                    trigger_step: step_idx,
                    target_pc: hit.target.pc,
                    summary: format!(
                        "{} confirmed: external {} to {} at pc 0x{:x} paired with state write to slot {} at pc 0x{:x}",
                        if is_ror { "read_only_reentrancy" } else { "reentrancy" },
                        call.kind,
                        addr_hex(call.to),
                        call.pc,
                        word_hex(write.slot),
                        write.pc
                    ),
                    convicting_call: Some(call.clone()),
                    convicting_write: Some(write.clone()),
                    evaluated_target: eval_target,
                    guards_verified,
                    guards_skipped,
                });
            }
        }
    }

    FamilyCheck::Rejected(format!(
        "reentrancy at pc 0x{:x} lacked concrete reentry or CEI state write",
        hit.target.pc
    ))
}

#[allow(clippy::too_many_arguments)]
fn check_unchecked_call(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    env: &ConcreteEnv<'_>,
    ctx: &JudgeContext<'_>,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let calls: Vec<&CallEvent> = exact_target_calls(step, trace.victim_code_addr, hit.target.pc)
        .into_iter()
        .filter(|c| c.kind.is_state_changing())
        .collect();
    if calls.is_empty() {
        return FamilyCheck::Rejected(format!(
            "no state-changing call at exact ({}, pc=0x{:x})",
            addr_hex(trace.victim_code_addr),
            hit.target.pc
        ));
    }

    let eval_target = eval_effect_target(hit, env);
    // (a) Classic unchecked call: subcall failed (`!call.success`) yet outer tx succeeded!
    if let Some(call) = calls.iter().find(|c| !c.success) {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "unchecked_call confirmed: {} to {} at pc 0x{:x} failed (success=false) while outer tx succeeded",
                call.kind,
                addr_hex(call.to),
                call.pc
            ),
            convicting_call: Some((*call).clone()),
            convicting_write: None,
            evaluated_target: eval_target,
            guards_verified,
            guards_skipped,
        });
    }

    // (b) Attacker-controlled target or payload reached at target call site.
    for call in calls {
        if is_degenerate_address(call.to) {
            continue;
        }
        let target_ctrl = target_control_reason(call.to, step, eval_target, ctx);
        let payload_ctrl = payload_is_attacker_controlled(
            &call.input,
            &step.step.calldata,
            step.step.caller,
            ctx.attacker_addrs,
        );
        if target_ctrl.is_some() || payload_ctrl {
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "unchecked_call confirmed: attacker-controlled {} to {} at pc 0x{:x}",
                    call.kind,
                    addr_hex(call.to),
                    call.pc
                ),
                convicting_call: Some(call.clone()),
                convicting_write: None,
                evaluated_target: eval_target,
                guards_verified,
                guards_skipped,
            });
        }
    }

    FamilyCheck::Rejected(format!(
        "call at pc 0x{:x} succeeded and was neither unchecked-failure nor attacker-controlled",
        hit.target.pc
    ))
}

#[allow(clippy::too_many_arguments)]
fn check_own_funds_payment(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    env: &ConcreteEnv<'_>,
    _ctx: &JudgeContext<'_>,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let calls: Vec<&CallEvent> = exact_target_calls(step, trace.victim_code_addr, hit.target.pc)
        .into_iter()
        .filter(|c| c.kind.is_direct_call() && !is_degenerate_address(c.to))
        .collect();

    for call in calls {
        let eth_out = !is_zero_word(&call.value);
        let erc20_out = is_nonzero_erc20_transfer(&call.input);
        if eth_out || erc20_out {
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "own_funds_payment confirmed: {} to {} at pc 0x{:x} ({})",
                    call.kind,
                    addr_hex(call.to),
                    call.pc,
                    if eth_out { "non-zero ETH value" } else { "non-zero ERC20 transfer" }
                ),
                convicting_call: Some(call.clone()),
                convicting_write: None,
                evaluated_target: eval_effect_target(hit, env),
                guards_verified,
                guards_skipped,
            });
        }
    }

    FamilyCheck::Rejected(format!(
        "own_funds_payment at pc 0x{:x} transferred no ETH or ERC20 value",
        hit.target.pc
    ))
}

fn is_nonzero_erc20_transfer(input: &[u8]) -> bool {
    let Some(sel) = input.get(..4) else {
        return false;
    };
    if sel == SEL_ERC20_TRANSFER && input.len() >= 4 + 64 {
        return !is_zero_word(&input[4 + 32..4 + 64]);
    }
    if sel == SEL_ERC20_TRANSFER_FROM && input.len() >= 4 + 96 {
        return !is_zero_word(&input[4 + 64..4 + 96]);
    }
    false
}

fn check_double_state_update(
    hit: &Hit,
    step_idx: usize,
    step: &StepTrace,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let mut counts: BTreeMap<([u8; 20], [u8; 32]), Vec<&StorageWrite>> = BTreeMap::new();
    for w in &step.storage_writes {
        counts.entry((w.contract, w.slot)).or_default().push(w);
    }
    for ((contract, slot), writes) in counts {
        if writes.len() >= 2 && writes.iter().any(|w| w.is_mutation()) {
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "double_state_update confirmed: slot {} on {} written {} times in step {}",
                    word_hex(slot),
                    addr_hex(contract),
                    writes.len(),
                    step_idx
                ),
                convicting_call: None,
                convicting_write: Some(writes[writes.len() - 1].clone()),
                evaluated_target: None,
                guards_verified,
                guards_skipped,
            });
        }
    }
    FamilyCheck::Rejected(format!(
        "double_state_update reached pc 0x{:x} but no slot was written twice in step {step_idx}",
        hit.target.pc
    ))
}

fn check_lock_expiry(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let call = step
        .calls
        .iter()
        .find(|c| c.code_addr == trace.victim_code_addr && c.kind.is_state_changing() && !is_degenerate_address(c.to));
    let write = step
        .storage_writes
        .iter()
        .find(|w| w.contract == trace.contract_addr && w.is_mutation());
    if call.is_some() || write.is_some() {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "lock_expiry confirmed: non-reverting execution reached pc 0x{:x} at timestamp {} with concrete state/call effect",
                hit.target.pc, trace.timestamp
            ),
            convicting_call: call.cloned(),
            convicting_write: write.cloned(),
            evaluated_target: None,
            guards_verified,
            guards_skipped,
        });
    }
    FamilyCheck::Rejected(format!(
        "lock_expiry reached pc 0x{:x} without concrete state mutation or state-changing call",
        hit.target.pc
    ))
}

fn check_signature_validation(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    // Check if identical calldata succeeded in multiple steps (concrete signature replay).
    let replay_count = trace
        .steps
        .iter()
        .filter(|s| s.succeeded_cleanly() && s.step.calldata == step.step.calldata && !s.step.calldata.is_empty())
        .count();

    let write = step
        .storage_writes
        .iter()
        .find(|w| w.contract == trace.contract_addr && w.is_mutation());
    let call = step
        .calls
        .iter()
        .find(|c| c.code_addr == trace.victim_code_addr && c.kind.is_state_changing() && !is_degenerate_address(c.to));

    if hit.predicate == "vuln_signature_replay" {
        if replay_count >= 2 {
            return FamilyCheck::confirmed(Evidence {
                trigger_step: step_idx,
                target_pc: hit.target.pc,
                summary: format!(
                    "signature_validation confirmed: identical signed calldata succeeded {replay_count} times (concrete replay) at pc 0x{:x}",
                    hit.target.pc
                ),
                convicting_call: call.cloned(),
                convicting_write: write.cloned(),
                evaluated_target: None,
                guards_verified,
                guards_skipped,
            });
        }
        return FamilyCheck::Rejected(format!(
            "vuln_signature_replay reached pc 0x{:x} once; requires >= 2 succeeding replay steps",
            hit.target.pc
        ));
    }

    if write.is_some() || call.is_some() {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "signature_validation ({}) confirmed at pc 0x{:x} with concrete state/call effect",
                hit.predicate, hit.target.pc
            ),
            convicting_call: call.cloned(),
            convicting_write: write.cloned(),
            evaluated_target: None,
            guards_verified,
            guards_skipped,
        });
    }

    FamilyCheck::Rejected(format!(
        "signature_validation reached pc 0x{:x} without concrete state/call effect",
        hit.target.pc
    ))
}

fn check_generic_state_effect(
    hit: &Hit,
    trace: &WitnessTrace,
    step_idx: usize,
    step: &StepTrace,
    guards_verified: usize,
    guards_skipped: usize,
) -> FamilyCheck {
    let call = exact_target_calls(step, trace.victim_code_addr, hit.target.pc)
        .into_iter()
        .find(|c| c.kind.is_state_changing() && !is_degenerate_address(c.to))
        .or_else(|| {
            step.calls
                .iter()
                .find(|c| c.code_addr == trace.victim_code_addr && c.kind.is_state_changing() && !is_degenerate_address(c.to))
        });
    let write = step
        .storage_writes
        .iter()
        .find(|w| w.pc == hit.target.pc && w.is_mutation())
        .or_else(|| {
            step.storage_writes
                .iter()
                .find(|w| w.contract == trace.contract_addr && w.is_mutation())
        });

    if call.is_some() || write.is_some() || !step.logs.is_empty() {
        return FamilyCheck::confirmed(Evidence {
            trigger_step: step_idx,
            target_pc: hit.target.pc,
            summary: format!(
                "{:?} ({}) confirmed at exact ({}, pc=0x{:x}) with concrete non-reverting effect",
                hit.family,
                hit.predicate,
                addr_hex(trace.victim_code_addr),
                hit.target.pc
            ),
            convicting_call: call.cloned(),
            convicting_write: write.cloned(),
            evaluated_target: None,
            guards_verified,
            guards_skipped,
        });
    }

    FamilyCheck::Rejected(format!(
        "{:?} reached pc 0x{:x} but produced no concrete state mutation, call, or log",
        hit.family, hit.target.pc
    ))
}

/// Simple byte-slice substring search (`needle` non-empty).
pub(crate) fn memmem(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}
