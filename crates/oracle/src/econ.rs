//! Fail-closed Economic Conservation Violation Oracle (`\varphi_{econ}`).
//!
//! Judges terminal liquidation-anchored economic profit (`\Delta V_{net}(W_L, W_0) > min_profit_wei`)
//! strictly from:
//! - Concrete non-reverting execution in `WitnessTrace`,
//! - Attacker coalition native ETH balances before/after,
//! - Terminal on-chain DEX token liquidations (real non-degenerate token + pool addresses;
//!   unliquidated / fake tokens carry zero value!), and
//! - Exact gas cost deduction.
//!
//! Uses exact arbitrary-precision signed integer arithmetic (base-`10^9` limbs, zero external
//! dependencies) so 256-bit wei values never overflow or truncate.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::family::Evidence;
use crate::trace::{addr_hex, is_degenerate_address, WitnessTrace};
use crate::verdict::Verdict;

/// One concrete terminal on-chain DEX liquidation converting an attacker-held ERC-20 token
/// into native ETH/numeraire through a verified non-degenerate pool at terminal state `W_L`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenLiquidation {
    /// ERC-20 token contract address.
    pub token: [u8; 20],
    /// Raw token balance liquidated (decimal or `0x`-hex unsigned integer string).
    pub amount: String,
    /// Terminal ETH/WETH output realized via on-chain pool liquidity (decimal or `0x`-hex wei string).
    pub eth_out_wei: String,
    /// On-chain DEX pool address providing the liquidation quote/swap.
    pub pool: [u8; 20],
}

/// Complete liquidation-anchored economic valuation for an attacker coalition across `W_0 -> W_L`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EconValuation {
    /// All attacker-controlled addresses (EOAs + materialized callback contracts).
    pub coalition: Vec<[u8; 20]>,
    /// Aggregate native ETH balance of `coalition` at `W_0` (decimal or `0x`-hex wei string).
    pub initial_eth_wei: String,
    /// Aggregate native ETH balance of `coalition` at terminal `W_L` (decimal or `0x`-hex wei string).
    pub terminal_eth_wei: String,
    /// Verified terminal token-to-ETH liquidations (unliquidated / fake tokens MUST NOT appear here).
    #[serde(default)]
    pub token_liquidations: Vec<TokenLiquidation>,
    /// Total gas cost spent across all witness transactions (decimal or `0x`-hex wei string).
    pub gas_cost_wei: String,
    /// Claimed net profit delta `(terminal_eth + sum(eth_out) - initial_eth - gas_cost)` in wei
    /// (signed decimal or `0x`-hex string). Recomputed and cross-checked fail-closed by [`judge_econ`].
    pub net_delta_wei: String,
    /// Strictly positive profit threshold required to convict (`net_delta_wei > min_profit_wei`).
    pub min_profit_wei: String,
}

/// Fail-closed economic oracle verdict (`\varphi_{econ}`).
///
/// Rejects (`Verdict::Unreachable`) if ANY of the following fail:
/// 1. `trace.steps` is empty, or ANY step in `trace.steps` reverted (`!step.succeeded_cleanly()`).
/// 2. `val.coalition` is empty or contains only degenerate (`0x0`/precompile) addresses.
/// 3. Any `TokenLiquidation` uses a degenerate `token` or `pool` address, has unparseable amounts,
///    or claims `eth_out_wei > 0` with `amount == 0` (blocks unliquidated/fake token inflation).
/// 4. Any wei string fails exact integer parsing, or `val.net_delta_wei` disagrees with the
///    recomputed conservation identity `(terminal_eth + sum(eth_out)) - (initial_eth + gas_cost)`.
/// 5. Recomputed `net_delta_wei <= 0` OR `net_delta_wei <= min_profit_wei`.
pub fn judge_econ(val: &EconValuation, trace: &WitnessTrace) -> Verdict {
    if trace.steps.is_empty() {
        return Verdict::Unreachable {
            reason: "econ oracle rejected: empty witness trace (zero steps executed)".into(),
        };
    }

    for (idx, step) in trace.steps.iter().enumerate() {
        if !step.succeeded_cleanly() {
            return Verdict::Unreachable {
                reason: format!(
                    "econ oracle rejected: step {idx} reverted (success={}, reverted={})",
                    step.success, step.reverted
                ),
            };
        }
    }

    if val.coalition.is_empty() || val.coalition.iter().all(|&a| is_degenerate_address(a)) {
        return Verdict::Unreachable {
            reason: "econ oracle rejected: coalition has no non-degenerate attacker address".into(),
        };
    }

    let initial_eth = match parse_unsigned_int(&val.initial_eth_wei) {
        Ok(v) => v,
        Err(e) => {
            return Verdict::Unreachable {
                reason: format!("econ oracle rejected: invalid initial_eth_wei: {e}"),
            };
        }
    };
    let terminal_eth = match parse_unsigned_int(&val.terminal_eth_wei) {
        Ok(v) => v,
        Err(e) => {
            return Verdict::Unreachable {
                reason: format!("econ oracle rejected: invalid terminal_eth_wei: {e}"),
            };
        }
    };
    let gas_cost = match parse_unsigned_int(&val.gas_cost_wei) {
        Ok(v) => v,
        Err(e) => {
            return Verdict::Unreachable {
                reason: format!("econ oracle rejected: invalid gas_cost_wei: {e}"),
            };
        }
    };
    let min_profit = match parse_unsigned_int(&val.min_profit_wei) {
        Ok(v) => v,
        Err(e) => {
            return Verdict::Unreachable {
                reason: format!("econ oracle rejected: invalid min_profit_wei: {e}"),
            };
        }
    };
    let claimed_delta = match parse_signed_int(&val.net_delta_wei) {
        Ok(v) => v,
        Err(e) => {
            return Verdict::Unreachable {
                reason: format!("econ oracle rejected: invalid net_delta_wei: {e}"),
            };
        }
    };

    // Validate every terminal token liquidation and sum realized ETH output.
    let mut liquidated_eth_sum = BigUint::zero();
    for (idx, liq) in val.token_liquidations.iter().enumerate() {
        if is_degenerate_address(liq.token) {
            return Verdict::Unreachable {
                reason: format!(
                    "econ oracle rejected: token_liquidations[{idx}] has degenerate token {}",
                    addr_hex(liq.token)
                ),
            };
        }
        if is_degenerate_address(liq.pool) {
            return Verdict::Unreachable {
                reason: format!(
                    "econ oracle rejected: token_liquidations[{idx}] has degenerate/unliquidated pool {}",
                    addr_hex(liq.pool)
                ),
            };
        }
        let amount = match parse_unsigned_int(&liq.amount) {
            Ok(v) => v,
            Err(e) => {
                return Verdict::Unreachable {
                    reason: format!(
                        "econ oracle rejected: invalid token_liquidations[{idx}].amount: {e}"
                    ),
                };
            }
        };
        let eth_out = match parse_unsigned_int(&liq.eth_out_wei) {
            Ok(v) => v,
            Err(e) => {
                return Verdict::Unreachable {
                    reason: format!(
                        "econ oracle rejected: invalid token_liquidations[{idx}].eth_out_wei: {e}"
                    ),
                };
            }
        };
        if amount.is_zero() && !eth_out.is_zero() {
            return Verdict::Unreachable {
                reason: format!(
                    "econ oracle rejected: token_liquidations[{idx}] claims non-zero eth_out for zero token amount"
                ),
            };
        }
        liquidated_eth_sum = liquidated_eth_sum.add(&eth_out);
    }

    // Recompute exact conservation identity:
    //   delta = (terminal_eth + liquidated_eth_sum) - (initial_eth + gas_cost)
    let terminal_total = terminal_eth.add(&liquidated_eth_sum);
    let cost_total = initial_eth.add(&gas_cost);
    let computed_delta = BigInt::sub_unsigned(&terminal_total, &cost_total);

    if computed_delta != claimed_delta {
        return Verdict::Unreachable {
            reason: format!(
                "econ oracle rejected: net_delta_wei mismatch (claimed {}, recomputed {})",
                claimed_delta.to_decimal_string(),
                computed_delta.to_decimal_string()
            ),
        };
    }

    if !computed_delta.is_strictly_positive() {
        return Verdict::Unreachable {
            reason: format!(
                "econ oracle rejected: non-positive net_delta_wei ({})",
                computed_delta.to_decimal_string()
            ),
        };
    }

    let min_profit_signed = BigInt::from_unsigned(min_profit);
    if computed_delta <= min_profit_signed {
        return Verdict::Unreachable {
            reason: format!(
                "econ oracle rejected: net_delta_wei ({}) does not exceed min_profit_wei ({})",
                computed_delta.to_decimal_string(),
                min_profit_signed.to_decimal_string()
            ),
        };
    }

    let trigger_step = trace.steps.len() - 1;
    let summary = format!(
        "econ conservation violated: net_delta_wei={} > min_profit_wei={} (coalition={}, liquidations={}, steps={})",
        computed_delta.to_decimal_string(),
        min_profit_signed.to_decimal_string(),
        val.coalition.len(),
        val.token_liquidations.len(),
        trace.steps.len(),
    );

    Verdict::Confirmed {
        evidence: Box::new(Evidence {
            trigger_step,
            target_pc: 0,
            summary,
            convicting_call: None,
            convicting_write: None,
            evaluated_target: None,
            guards_verified: trace.steps.len(),
            guards_skipped: 0,
        }),
    }
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency Exact Arbitrary-Precision Integer Arithmetic
// ---------------------------------------------------------------------------

const BASE: u64 = 1_000_000_000; // 10^9

#[derive(Clone, Debug, Eq, PartialEq)]
struct BigUint {
    /// Little-endian base-10^9 limbs with no trailing zero limbs.
    limbs: Vec<u32>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn mul_add_small(&mut self, mul: u64, add: u64) {
        let mut carry = add;
        for limb in &mut self.limbs {
            let v = (*limb as u64) * mul + carry;
            *limb = (v % BASE) as u32;
            carry = v / BASE;
        }
        while carry > 0 {
            self.limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
        self.trim();
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u64;
        for i in 0..len {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u64;
            let b = other.limbs.get(i).copied().unwrap_or(0) as u64;
            let sum = a + b + carry;
            out.push((sum % BASE) as u32);
            carry = sum / BASE;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Computes `self - other`, assuming `self >= other`.
    fn sub_ge(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for (i, &limb) in self.limbs.iter().enumerate() {
            let a = limb as i64;
            let b = other.limbs.get(i).copied().unwrap_or(0) as i64;
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += BASE as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn to_decimal_string(&self) -> String {
        if self.limbs.is_empty() {
            return "0".to_string();
        }
        let mut s = self.limbs[self.limbs.len() - 1].to_string();
        for &limb in self.limbs[..self.limbs.len() - 1].iter().rev() {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{limb:09}");
        }
        s
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs.len().cmp(&other.limbs.len()).then_with(|| {
            for (a, b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
                match a.cmp(b) {
                    Ordering::Equal => continue,
                    non_eq => return non_eq,
                }
            }
            Ordering::Equal
        })
    }
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct BigInt {
    neg: bool,
    mag: BigUint,
}

impl BigInt {
    fn from_unsigned(mag: BigUint) -> Self {
        Self { neg: false, mag }
    }

    fn sub_unsigned(a: &BigUint, b: &BigUint) -> Self {
        match a.cmp(b) {
            Ordering::Greater => Self {
                neg: false,
                mag: a.sub_ge(b),
            },
            Ordering::Equal => Self {
                neg: false,
                mag: BigUint::zero(),
            },
            Ordering::Less => Self {
                neg: true,
                mag: b.sub_ge(a),
            },
        }
    }

    fn is_strictly_positive(&self) -> bool {
        !self.neg && !self.mag.is_zero()
    }

    fn to_decimal_string(&self) -> String {
        if self.neg && !self.mag.is_zero() {
            format!("-{}", self.mag.to_decimal_string())
        } else {
            self.mag.to_decimal_string()
        }
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.mag.cmp(&other.mag),
            (true, true) => other.mag.cmp(&self.mag),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_unsigned_int(raw: &str) -> Result<BigUint, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty integer string".into());
    }
    if s.starts_with('-') {
        return Err(format!("expected non-negative integer, got {raw:?}"));
    }
    let s = s.strip_prefix('+').unwrap_or(s);
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() {
            return Err(format!("empty hex integer: {raw:?}"));
        }
        let mut acc = BigUint::zero();
        for b in hex.bytes() {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u64,
                b'a'..=b'f' => (b - b'a' + 10) as u64,
                b'A'..=b'F' => (b - b'A' + 10) as u64,
                _ => return Err(format!("invalid hex digit in {raw:?}")),
            };
            acc.mul_add_small(16, d);
        }
        return Ok(acc);
    }

    let mut acc = BigUint::zero();
    for b in s.bytes() {
        if !b.is_ascii_digit() {
            return Err(format!("invalid decimal digit in {raw:?}"));
        }
        acc.mul_add_small(10, (b - b'0') as u64);
    }
    Ok(acc)
}

fn parse_signed_int(raw: &str) -> Result<BigInt, String> {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix('-') {
        let mag = parse_unsigned_int(rest)?;
        let neg = !mag.is_zero();
        Ok(BigInt { neg, mag })
    } else {
        let mag = parse_unsigned_int(s)?;
        Ok(BigInt { neg: false, mag })
    }
}
