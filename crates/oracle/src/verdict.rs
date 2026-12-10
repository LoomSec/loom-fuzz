//! Three-valued fail-closed verification verdict (`Confirmed` / `Unreachable` / `Inconclusive`)
//! and concrete economic witness [`Evidence`].

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::trace::CallEvent;

/// Concrete evidence substantiating a confirmed `\varphi_{econ}` conviction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    /// Index of the terminal transaction step in `WitnessTrace::steps`.
    pub trigger_step: usize,
    /// Human-readable conviction summary.
    pub summary: String,
    /// Optional primary call event recorded along the winning trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_call: Option<CallEvent>,
    /// Number of non-reverting transaction steps verified.
    pub steps_verified: usize,
}

/// Three-valued, fail-closed verification verdict.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Verdict {
    /// Concrete non-reverting witness satisfied `\varphi_{econ}`.
    Confirmed { evidence: Box<Evidence> },
    /// Search/verification did not produce a valid witness (reverted, non-positive profit, or invalid liquidation).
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
