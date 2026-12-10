//! Liquidation-Anchored Terminal Economic Valuation `\Delta V_{net}(W_T, W_0)`.
//!
//! Strictly values coalition net equity at terminal state `W_T` in ETH/WETH:
//! - Native ETH & WETH counted 1:1.
//! - Other ERC-20 tokens valued strictly by executable liquidation depth at terminal state `W_T`
//!   (via on-chain WETH pool reserves; unliquidatable tokens carry zero value).
//! - Initial balances and transaction gas cost are debited.

use alloy_primitives::{address, Address, Bytes, TxKind, I256, U256};
use revm::context::{BlockEnv, CfgEnv, Context, TxEnv};
use revm::context_interface::result::ExecutionResult;
use revm::primitives::hardfork::SpecId;
use revm::{ExecuteEvm, MainBuilder, MainContext};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::vm::db::WorldDb;

/// Canonical Ethereum Mainnet WETH9 address.
pub const MAINNET_WETH: Address = address!("C02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2");
/// Canonical Ethereum Mainnet blue-chip ERC-20 numeraire tokens (WETH, USDC, USDT, DAI, WBTC).
pub const CANONICAL_BLUECHIP_TOKENS: &[Address] = &[
    MAINNET_WETH,
    address!("A0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"), // USDC
    address!("dAC17F958D2ee523a2206206994597C13D831ec7"), // USDT
    address!("6B175474E89094C44Da98b954EedeAC495271d0F"), // DAI
    address!("2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599"), // WBTC
];
/// Canonical Ethereum Mainnet Uniswap V2 Factory (read-only liquidation price anchor).
pub const MAINNET_UNIV2_FACTORY: Address = address!("5C69bEe701ef814a2B6a3EDD4B1652CB9cc5aA6f");

const SEL_BALANCE_OF: [u8; 4] = [0x70, 0xa0, 0x82, 0x31];
const SEL_GET_PAIR: [u8; 4] = [0xe6, 0xa4, 0x39, 0x05];
const SEL_TOKEN0: [u8; 4] = [0x0d, 0xfe, 0x16, 0x81];
const SEL_GET_RESERVES: [u8; 4] = [0x09, 0x02, 0xf1, 0xac];

/// One terminal ERC-20 liquidation entry anchored to an on-chain WETH pool at `W_T`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TokenLiquidationQuote {
    pub token: Address,
    pub delta_amount: U256,
    pub eth_out_wei: U256,
    pub pool: Address,
}

/// Complete liquidation-anchored net value report `\Delta V_{net}(W_T, W_0)`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TerminalEconReport {
    pub coalition: Vec<Address>,
    pub initial_eth_wei: U256,
    pub terminal_eth_wei: U256,
    pub token_liquidations: Vec<TokenLiquidationQuote>,
    pub gas_cost_wei: U256,
    pub net_delta_wei: I256,
}

impl TerminalEconReport {
    /// Converts this report into `loom_fuzz_oracle::EconValuation` for fail-closed `judge_econ`.
    pub fn to_oracle_valuation(&self, min_profit_wei: U256) -> loom_fuzz_oracle::EconValuation {
        loom_fuzz_oracle::EconValuation {
            coalition: self.coalition.iter().map(|a| a.into_array()).collect(),
            initial_eth_wei: self.initial_eth_wei.to_string(),
            terminal_eth_wei: self.terminal_eth_wei.to_string(),
            token_liquidations: self
                .token_liquidations
                .iter()
                .map(|q| loom_fuzz_oracle::TokenLiquidation {
                    token: q.token.into_array(),
                    amount: q.delta_amount.to_string(),
                    eth_out_wei: q.eth_out_wei.to_string(),
                    pool: q.pool.into_array(),
                })
                .collect(),
            gas_cost_wei: self.gas_cost_wei.to_string(),
            net_delta_wei: self.net_delta_wei.to_string(),
            min_profit_wei: min_profit_wei.to_string(),
        }
    }
}

/// Snapshot of coalition ETH + ERC-20 balances at `W_0` before execution.
#[derive(Clone, Debug, Default)]
pub struct InitialEquitySnapshot {
    pub total_eth_wei: U256,
    pub token_balances: BTreeMap<Address, U256>,
}

/// Captures coalition balances at initial state `W_0`.
pub fn snapshot_initial_equity(
    db: &mut WorldDb,
    coalition: &[Address],
    tracked_tokens: &[Address],
    block_timestamp: u64,
    block_number: u64,
) -> InitialEquitySnapshot {
    let mut total_eth_wei = U256::ZERO;
    for &a in coalition {
        total_eth_wei = total_eth_wei.saturating_add(db.eth_balance(a));
    }
    let mut token_balances = BTreeMap::new();
    for &tok in tracked_tokens {
        let mut sum = U256::ZERO;
        for &a in coalition {
            sum = sum.saturating_add(query_erc20_balance(
                db,
                tok,
                a,
                block_timestamp,
                block_number,
            ));
        }
        token_balances.insert(tok, sum);
    }
    InitialEquitySnapshot {
        total_eth_wei,
        token_balances,
    }
}

/// Evaluates liquidation-anchored terminal net economic delta `\Delta V_{net}(W_T, W_0)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_terminal_econ_delta(
    terminal_db: &mut WorldDb,
    coalition: &[Address],
    initial: &InitialEquitySnapshot,
    tracked_tokens: &[Address],
    gas_used: u64,
    gas_price_wei: u128,
    block_timestamp: u64,
    block_number: u64,
) -> TerminalEconReport {
    let mut terminal_eth_wei = U256::ZERO;
    for &a in coalition {
        terminal_eth_wei = terminal_eth_wei.saturating_add(terminal_db.eth_balance(a));
    }

    let mut token_liquidations = Vec::new();
    let mut total_liq_eth = U256::ZERO;

    for &tok in tracked_tokens {
        let mut term_sum = U256::ZERO;
        for &a in coalition {
            term_sum = term_sum.saturating_add(query_erc20_balance(
                terminal_db,
                tok,
                a,
                block_timestamp,
                block_number,
            ));
        }
        let init_sum = initial
            .token_balances
            .get(&tok)
            .copied()
            .unwrap_or(U256::ZERO);
        if term_sum <= init_sum {
            continue;
        }
        let delta = term_sum - init_sum;
        if tok == MAINNET_WETH {
            total_liq_eth = total_liq_eth.saturating_add(delta);
            token_liquidations.push(TokenLiquidationQuote {
                token: tok,
                delta_amount: delta,
                eth_out_wei: delta,
                pool: MAINNET_WETH,
            });
        } else if let Some((pool, eth_out)) =
            quote_univ2_to_weth(terminal_db, tok, delta, block_timestamp, block_number)
        {
            if !eth_out.is_zero() {
                total_liq_eth = total_liq_eth.saturating_add(eth_out);
                token_liquidations.push(TokenLiquidationQuote {
                    token: tok,
                    delta_amount: delta,
                    eth_out_wei: eth_out,
                    pool,
                });
            }
        }
    }

    let gas_cost_wei = U256::from(gas_used).saturating_mul(U256::from(gas_price_wei));
    let terminal_total = terminal_eth_wei.saturating_add(total_liq_eth);
    let debit_total = initial.total_eth_wei.saturating_add(gas_cost_wei);

    let net_delta_wei = if terminal_total >= debit_total {
        I256::try_from(terminal_total - debit_total).unwrap_or(I256::MAX)
    } else {
        let deficit = debit_total - terminal_total;
        I256::ZERO.saturating_sub(I256::try_from(deficit).unwrap_or(I256::MAX))
    };

    TerminalEconReport {
        coalition: coalition.to_vec(),
        initial_eth_wei: initial.total_eth_wei,
        terminal_eth_wei,
        token_liquidations,
        gas_cost_wei,
        net_delta_wei,
    }
}

fn static_probe(
    db: &mut WorldDb,
    to: Address,
    calldata: Vec<u8>,
    block_timestamp: u64,
    block_number: u64,
) -> Option<Vec<u8>> {
    let prev_record = db.record_sloads;
    db.record_sloads = false;
    let res = {
        let ctx = Context::mainnet()
            .with_db(db as &mut WorldDb)
            .modify_cfg_chained(|c: &mut CfgEnv| {
                c.set_spec_and_mainnet_gas_params(SpecId::CANCUN);
                c.disable_nonce_check = true;
                c.disable_balance_check = true;
            })
            .modify_block_chained(|b: &mut BlockEnv| {
                b.timestamp = U256::from(block_timestamp);
                b.number = U256::from(block_number);
            });
        let mut evm = ctx.build_mainnet();
        let tx = TxEnv::builder()
            .caller(Address::ZERO)
            .kind(TxKind::Call(to))
            .data(Bytes::from(calldata))
            .gas_limit(500_000)
            .build()
            .ok();
        tx.and_then(|t| match evm.transact(t).ok()?.result {
            ExecutionResult::Success { output, .. } => Some(output.data().to_vec()),
            _ => None,
        })
    };
    db.record_sloads = prev_record;
    res
}

fn query_erc20_balance(
    db: &mut WorldDb,
    token: Address,
    who: Address,
    ts: u64,
    blk: u64,
) -> U256 {
    let mut cd = Vec::with_capacity(36);
    cd.extend_from_slice(&SEL_BALANCE_OF);
    cd.extend_from_slice(&[0u8; 12]);
    cd.extend_from_slice(who.as_slice());
    static_probe(db, token, cd, ts, blk)
        .filter(|b| b.len() >= 32)
        .map(|b| U256::from_be_slice(&b[..32]))
        .unwrap_or(U256::ZERO)
}

fn quote_univ2_to_weth(
    db: &mut WorldDb,
    token: Address,
    amount_in: U256,
    ts: u64,
    blk: u64,
) -> Option<(Address, U256)> {
    let mut gp_cd = Vec::with_capacity(68);
    gp_cd.extend_from_slice(&SEL_GET_PAIR);
    gp_cd.extend_from_slice(&[0u8; 12]);
    gp_cd.extend_from_slice(MAINNET_WETH.as_slice());
    gp_cd.extend_from_slice(&[0u8; 12]);
    gp_cd.extend_from_slice(token.as_slice());

    let pair_bytes = static_probe(db, MAINNET_UNIV2_FACTORY, gp_cd, ts, blk)?;
    if pair_bytes.len() < 32 {
        return None;
    }
    let pair = Address::from_slice(&pair_bytes[12..32]);
    if pair == Address::ZERO {
        return None;
    }

    let t0_bytes = static_probe(db, pair, SEL_TOKEN0.to_vec(), ts, blk)?;
    if t0_bytes.len() < 32 {
        return None;
    }
    let t0 = Address::from_slice(&t0_bytes[12..32]);

    let res_bytes = static_probe(db, pair, SEL_GET_RESERVES.to_vec(), ts, blk)?;
    if res_bytes.len() < 64 {
        return None;
    }
    let r0 = U256::from_be_slice(&res_bytes[0..32]);
    let r1 = U256::from_be_slice(&res_bytes[32..64]);
    let (r_weth, r_tok) = if t0 == MAINNET_WETH { (r0, r1) } else { (r1, r0) };
    if r_weth.is_zero() || r_tok.is_zero() {
        return None;
    }
    let amt_fee = amount_in.checked_mul(U256::from(997u64))?;
    let num = amt_fee.checked_mul(r_weth)?;
    let den = r_tok.checked_mul(U256::from(1000u64))?.checked_add(amt_fee)?;
    if den.is_zero() {
        return None;
    }
    let out = num / den;
    Some((pair, out))
}
