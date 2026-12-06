//! Three-valued fail-closed verdict (`Confirmed` / `Unreachable` / `Inconclusive`) and
//! live search-time `quick_check`.

use std::fmt;

use loom_fuzz_bridge::detect::Hit;
use serde::{Deserialize, Serialize};

use crate::family::{check_family, Evidence, FamilyCheck, JudgeContext};
use crate::trace::WitnessTrace;

/// Three-valued, fail-closed verification verdict.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Verdict {
    /// Concrete non-reverting witness satisfied the family oracle at the exact victim frame & PC.
    Confirmed { evidence: Box<Evidence> },
    /// Search/verification did not produce a valid witness (never reached, only reverted, or
    /// failed the family postcondition). Downgrades static hit without silently erasing it.
    Unreachable { reason: String },
    /// Execution was truncated (step cap, OOG, or missing context) — reported honestly.
    Inconclusive { reason: String },
}

impl Verdict {
    pub fn is_confirmed(&self) -> bool {
        matches!(self, Self::Confirmed { .. })
    }

    pub fn is_unreachable(&self) -> bool {
        matches!(self, Self::Unreachable { .. })
    }

    pub fn is_inconclusive(&self) -> bool {
        matches!(self, Self::Inconclusive { .. })
    }

    pub fn status_str(&self) -> &'static str {
        match self {
            Self::Confirmed { .. } => "confirmed",
            Self::Unreachable { .. } => "unreachable",
            Self::Inconclusive { .. } => "inconclusive",
        }
    }

    pub fn evidence(&self) -> Option<&Evidence> {
        match self {
            Self::Confirmed { evidence } => Some(evidence.as_ref()),
            _ => None,
        }
    }

    pub fn reason(&self) -> &str {
        match self {
            Self::Confirmed { evidence } => &evidence.summary,
            Self::Unreachable { reason } | Self::Inconclusive { reason } => reason,
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.status_str())
    }
}

/// Complete verification result for one static [`Hit`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitReport {
    pub verdict: Verdict,
    pub hit: Hit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<WitnessTrace>,
}

/// Evaluates `hit` on `trace` with default [`JudgeContext`].
pub fn judge(hit: &Hit, trace: &WitnessTrace) -> HitReport {
    judge_with(hit, trace, &JudgeContext::default())
}

/// Evaluates `hit` on `trace` with explicit [`JudgeContext`] (fail-closed three-valued logic).
pub fn judge_with(hit: &Hit, trace: &WitnessTrace, ctx: &JudgeContext<'_>) -> HitReport {
    if ctx.truncated {
        return HitReport {
            verdict: Verdict::Inconclusive {
                reason: "execution truncated (step cap or out-of-gas); witness incomplete".into(),
            },
            hit: hit.clone(),
            trace: None,
        };
    }

    if trace.steps.is_empty() {
        return HitReport {
            verdict: Verdict::Unreachable {
                reason: "empty witness trace (no steps executed)".into(),
            },
            hit: hit.clone(),
            trace: None,
        };
    }

    match check_family(hit, trace, ctx) {
        FamilyCheck::Confirmed(evidence) => HitReport {
            verdict: Verdict::Confirmed { evidence },
            hit: hit.clone(),
            trace: Some(trace.clone()),
        },
        FamilyCheck::Rejected(reason) => HitReport {
            verdict: Verdict::Unreachable { reason },
            hit: hit.clone(),
            trace: None,
        },
    }
}

/// Fast live search-time oracle predicate for `loom-fuzz-engine`.
///
/// Returns `true` iff `trace` concretely confirms `hit` (preventing degenerate arrivals like
/// `call(0x0)` or reverted steps from falsely terminating fuzzing).
pub fn quick_check(hit: &Hit, trace: &WitnessTrace) -> bool {
    quick_check_with(hit, trace, &JudgeContext::default())
}

/// Live search-time oracle predicate with explicit [`JudgeContext`].
pub fn quick_check_with(hit: &Hit, trace: &WitnessTrace, ctx: &JudgeContext<'_>) -> bool {
    if ctx.truncated || trace.steps.is_empty() {
        return false;
    }
    matches!(check_family(hit, trace, ctx), FamilyCheck::Confirmed(_))
}
