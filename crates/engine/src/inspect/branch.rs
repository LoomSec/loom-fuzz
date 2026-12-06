//! Continuous 256-bit branch-predicate distance functions.
//!
//! Maps every EVM comparison predicate (`EQ`, `LT`, `GT`, `SLT`, `SGT`, `ISZERO`)
//! onto a strictly monotonic normalized distance $\delta \in [0.0, 1.0)$ using
//! pure 256-bit integer bitops (zero overflow, O(1) cost).

use alloy_primitives::U256;
use revm::bytecode::opcode;

/// Comparison operator feeding a `JUMPI` condition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CmpOp {
    Eq,
    Lt,
    Gt,
    SLt,
    SGt,
    IsZero,
}

impl CmpOp {
    #[inline]
    pub fn from_opcode(op: u8) -> Option<Self> {
        match op {
            opcode::EQ => Some(Self::Eq),
            opcode::LT => Some(Self::Lt),
            opcode::GT => Some(Self::Gt),
            opcode::SLT => Some(Self::SLt),
            opcode::SGT => Some(Self::SGt),
            opcode::ISZERO => Some(Self::IsZero),
            _ => None,
        }
    }
}

/// Recorded frontier branch miss during a run.
#[derive(Clone, Copy, Debug)]
pub struct BranchMiss {
    pub pc: u32,
    pub op: CmpOp,
    pub a: U256,
    pub b: U256,
    pub want_true: bool,
    pub dist: f32,
}

/// Smooth, strictly monotonic normalized log-magnitude over `U256`:
/// `0 -> 0.0`, `U256::MAX -> ~0.9999`, strictly `< 1.0`.
#[inline]
pub fn log256_smooth(x: U256) -> f32 {
    if x.is_zero() {
        return 0.0;
    }
    let lz = x.leading_zeros(); // 0..=255
    let msb = 255usize - lz; // 0..=255
    // Extract top 16 fractional bits below the MSB for sub-power-of-2 smoothness.
    let frac = if msb == 0 {
        0.0f32
    } else if msb <= 16 {
        let low = x.as_limbs()[0] as u32;
        let mask = (1u32 << msb) - 1;
        ((low & mask) as f32) / ((1u32 << msb) as f32)
    } else {
        let shift = msb - 16;
        let shifted: U256 = x >> shift;
        let low = (shifted.as_limbs()[0] as u32) & 0xFFFF;
        (low as f32) / 65536.0
    };
    // Map [1, 256.9999] into (0.0, 0.9999) strictly < 1.0.
    ((msb as f32 + 1.0 + frac) / 258.0).min(0.9999)
}

/// Normalized 256-bit bitwise Hamming distance in `[0.0, 1.0]`.
#[inline]
pub fn hamming256(a: U256, b: U256) -> f32 {
    let xor = a ^ b;
    let ones: u32 = xor.as_limbs().iter().map(|w| w.count_ones()).sum();
    (ones as f32) / 256.0
}

/// Order-preserving bijection from two's-complement `i256` to unsigned `U256`.
#[inline]
fn signed_key(x: U256) -> U256 {
    let limbs = x.as_limbs();
    U256::from_limbs([limbs[0], limbs[1], limbs[2], limbs[3] ^ (1u64 << 63)])
}

/// Continuous normalized distance $\delta \in [0.0, 1.0)$ measuring how far
/// `(a op b)` is from evaluating to `want_true`.
///
/// Returns `0.0` iff the predicate already evaluates to `want_true`.
#[inline]
pub fn branch_distance(op: CmpOp, a: U256, b: U256, want_true: bool) -> f32 {
    match op {
        CmpOp::Eq => {
            if want_true {
                if a == b {
                    0.0
                } else {
                    let alg = log256_smooth(a.abs_diff(b));
                    let ham = hamming256(a, b);
                    (0.5 * alg + 0.5 * ham).clamp(1e-6, 0.9999)
                }
            } else if a != b {
                0.0
            } else {
                0.9999
            }
        }
        CmpOp::Lt => unsigned_lt_dist(a, b, want_true),
        CmpOp::Gt => unsigned_lt_dist(b, a, want_true),
        CmpOp::SLt => unsigned_lt_dist(signed_key(a), signed_key(b), want_true),
        CmpOp::SGt => unsigned_lt_dist(signed_key(b), signed_key(a), want_true),
        CmpOp::IsZero => branch_distance(CmpOp::Eq, a, U256::ZERO, want_true),
    }
}

#[inline]
fn unsigned_lt_dist(a: U256, b: U256, want_lt: bool) -> f32 {
    if want_lt {
        // Want a < b.
        if a < b {
            0.0
        } else {
            let gap = (a - b).saturating_add(U256::from(1u64));
            log256_smooth(gap).clamp(1e-6, 0.9999)
        }
    } else {
        // Want a >= b.
        if a >= b {
            0.0
        } else {
            log256_smooth(b - a).clamp(1e-6, 0.9999)
        }
    }
}
