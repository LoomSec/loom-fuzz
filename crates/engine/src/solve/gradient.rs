//! Stage B: Angora-style coordinate descent / discrete secant gradient solver
//! + `KECCAK256` mapping-key injection.
//!
//! Operates strictly on the tainted coordinates identified by `TaintInspector`
//! (typically 1–3 words), solving affine, monotonic, nonlinear AMM/price, and
//! external-call predicates in 3–20 fast EVM executions without any SMT dependency.

use alloy_primitives::U256;

use crate::inspect::branch::{branch_distance, CmpOp};
use crate::inspect::taint::TaintedBranch;
use crate::types::TxStep;

/// Concrete evaluation outcome of a candidate probe at the target frontier branch.
#[derive(Clone, Copy, Debug)]
pub struct BranchEval {
    /// Whether the frontier branch flipped to the desired direction (or target reached).
    pub flipped: bool,
    /// Continuous branch distance (0.0 when flipped).
    pub dist: f32,
    /// Observed comparison operands `(a, b)` at the branch PC (if reached).
    pub operands: Option<(CmpOp, U256, U256, bool)>,
}

/// Coordinate selector: either a 32-byte argument word or `msg.value`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Coord {
    ArgWord(usize),
    MsgValue,
}

impl Coord {
    fn get(self, step: &TxStep) -> U256 {
        match self {
            Self::ArgWord(i) => step.arg_word(i),
            Self::MsgValue => step.value,
        }
    }

    fn set(self, step: &mut TxStep, val: U256) {
        match self {
            Self::ArgWord(i) => step.set_arg_word(i, val),
            Self::MsgValue => step.value = val,
        }
    }
}

/// Signed gap `a - b` clamped into `i128` for discrete secant step estimation.
fn signed_gap_i128(op: CmpOp, a: U256, b: U256, want_true: bool) -> i128 {
    // Target is gap == 0 (for Eq) or gap < 0 (for Lt) or gap > 0 (for Gt).
    let raw = if a >= b {
        let d = a - b;
        u256_to_i128_sat(d)
    } else {
        let d = b - a;
        -u256_to_i128_sat(d)
    };
    match (op, want_true) {
        (CmpOp::Gt, true) | (CmpOp::SGt, true) | (CmpOp::Lt, false) | (CmpOp::SLt, false) => -raw,
        _ => raw,
    }
}

fn u256_to_i128_sat(x: U256) -> i128 {
    let limbs = x.as_limbs();
    if limbs[2] != 0 || limbs[3] != 0 {
        return i128::MAX / 4;
    }
    let val = (u128::from(limbs[1]) << 64) | u128::from(limbs[0]);
    val.min((i128::MAX / 4) as u128) as i128
}

/// Runs Stage B coordinate descent + direct operand & `KECCAK256` key injection
/// on a stalled `TaintedBranch`.
///
/// Returns `Some(solved_step)` if the branch flipped (or significantly improved).
pub fn solve_gradient<F>(
    base_step: &TxStep,
    branch: &TaintedBranch,
    keccak_keys: &[U256],
    max_evals: usize,
    mut eval_fn: F,
) -> Option<(TxStep, bool)>
where
    F: FnMut(&TxStep) -> Option<BranchEval>,
{
    let mut coords: Vec<Coord> = branch
        .taint
        .tainted_arg_words()
        .into_iter()
        .map(Coord::ArgWord)
        .collect();
    if branch.taint.includes_msg_value() {
        coords.push(Coord::MsgValue);
    }
    if coords.is_empty() {
        return None;
    }

    let mut best_step = base_step.clone();
    let mut best_dist = branch.dist;
    let mut best_ops = (branch.op, branch.a, branch.b, branch.want_true);
    let mut evals = 0usize;

    fn try_candidate<F: FnMut(&TxStep) -> Option<BranchEval>>(
        eval_fn: &mut F,
        cand: &TxStep,
        best_step: &mut TxStep,
        best_dist: &mut f32,
        best_ops: &mut (CmpOp, U256, U256, bool),
        evals: &mut usize,
        max_evals: usize,
    ) -> bool {
        if *evals >= max_evals {
            return false;
        }
        *evals += 1;
        if let Some(ev) = eval_fn(cand) {
            if ev.flipped {
                *best_step = cand.clone();
                *best_dist = 0.0;
                return true;
            }
            if ev.dist < *best_dist {
                *best_dist = ev.dist;
                *best_step = cand.clone();
                if let Some(ops) = ev.operands {
                    *best_ops = ops;
                }
            }
        }
        false
    }

    // Phase 1: Direct operand substitution & Keccak mapping-key injection.
    for &coord in &coords {
        let orig = coord.get(&best_step);
        let direct_vals = [
            branch.a,
            branch.b,
            branch.b.wrapping_add(U256::from(1u64)),
            branch.b.wrapping_sub(U256::from(1u64)),
            orig.wrapping_add(branch.b.wrapping_sub(branch.a)),
            orig.wrapping_sub(branch.a.wrapping_sub(branch.b)),
        ];
        for v in direct_vals {
            if v == orig {
                continue;
            }
            let mut cand = best_step.clone();
            coord.set(&mut cand, v);
            if try_candidate(
                &mut eval_fn,
                &cand,
                &mut best_step,
                &mut best_dist,
                &mut best_ops,
                &mut evals,
                max_evals,
            ) {
                return Some((best_step, true));
            }
        }
        for &k in keccak_keys.iter().take(8) {
            if k == orig {
                continue;
            }
            let mut cand = best_step.clone();
            coord.set(&mut cand, k);
            if try_candidate(
                &mut eval_fn,
                &cand,
                &mut best_step,
                &mut best_dist,
                &mut best_ops,
                &mut evals,
                max_evals,
            ) {
                return Some((best_step, true));
            }
        }
    }

    // Phase 2: Logarithmic finite-difference discrete secant / Newton descent.
    const STEP_SHIFTS: [u32; 8] = [0, 4, 8, 16, 32, 64, 128, 192];
    for _round in 0..3 {
        if evals >= max_evals {
            break;
        }
        let mut improved_round = false;
        for &coord in &coords {
            if evals >= max_evals {
                break;
            }
            let x0 = coord.get(&best_step);
            let f0 = signed_gap_i128(best_ops.0, best_ops.1, best_ops.2, best_ops.3);
            if f0 == 0 && best_dist == 0.0 {
                return Some((best_step, true));
            }

            // Find a step size `h` with a non-zero finite difference.
            let mut secant_guess: Option<U256> = None;
            for &shift in &STEP_SHIFTS {
                if evals >= max_evals {
                    break;
                }
                let h_u = U256::from(1u64) << shift;
                for dir_pos in [true, false] {
                    if evals >= max_evals {
                        break;
                    }
                    let x1 = if dir_pos {
                        x0.wrapping_add(h_u)
                    } else {
                        x0.wrapping_sub(h_u)
                    };
                    let mut probe = best_step.clone();
                    coord.set(&mut probe, x1);
                    evals += 1;
                    let Some(ev) = eval_fn(&probe) else {
                        continue;
                    };
                    if ev.flipped {
                        return Some((probe, true));
                    }
                    if ev.dist < best_dist {
                        best_dist = ev.dist;
                        best_step = probe.clone();
                        if let Some(ops) = ev.operands {
                            best_ops = ops;
                        }
                        improved_round = true;
                    }
                    if let Some((op1, a1, b1, wt1)) = ev.operands {
                        let f1 = signed_gap_i128(op1, a1, b1, wt1);
                        let df = f1.saturating_sub(f0);
                        if df != 0 && shift < 120 {
                            let h_signed: i128 = if dir_pos {
                                1i128 << shift
                            } else {
                                -(1i128 << shift)
                            };
                            // Discrete secant step: delta_x = -f0 * h / df
                            let num = f0.checked_mul(h_signed).unwrap_or(i128::MAX / 2);
                            let step_delta = -num / df;
                            if step_delta != 0 {
                                let guess = if step_delta > 0 {
                                    x0.wrapping_add(U256::from(step_delta as u128))
                                } else {
                                    x0.wrapping_sub(U256::from(step_delta.unsigned_abs()))
                                };
                                secant_guess = Some(guess);
                                break;
                            }
                        }
                    }
                }
                if secant_guess.is_some() {
                    break;
                }
            }

            if let Some(guess) = secant_guess {
                for offset in [0i8, 1, -1, 5] {
                    let g = if offset >= 0 {
                        guess.wrapping_add(U256::from(offset as u64))
                    } else {
                        guess.wrapping_sub(U256::from(offset.unsigned_abs() as u64))
                    };
                    let mut cand = best_step.clone();
                    coord.set(&mut cand, g);
                    if try_candidate(
                        &mut eval_fn,
                        &cand,
                        &mut best_step,
                        &mut best_dist,
                        &mut best_ops,
                        &mut evals,
                        max_evals,
                    ) {
                        return Some((best_step, true));
                    }
                }
            }
        }
        if !improved_round {
            break;
        }
    }

    if best_dist < branch.dist {
        Some((best_step, false))
    } else {
        let _ = branch_distance; // keep import explicit for tests
        None
    }
}
