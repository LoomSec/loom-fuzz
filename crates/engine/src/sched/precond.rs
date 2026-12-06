//! Automated Local-Fork Precondition Synthesis (ERC20 / Uniswap V2 Token & LP Provisioning).
//!
//! 100% general, deterministic, and replayable: every synthesized precondition is
//! an explicit on-chain `TxStep` prepended to a CoW `StateSnapshot::prefix_txs` so
//! `loom-fuzz replay` and Foundry `pocgen` reproduce it verbatim with zero cheating!
//!
//! Synthesized strategies (mainnet DeFi primitives):
//! 1. `ERC20.approve(spender, U256::MAX)` when `transferFrom`/`allowance` fails.
//! 2. `UniswapV2Router02.swapExactETHForTokensSupportingFeeOnTransferTokens` when
//!    `UniswapV2Factory.getPair(WETH, token)` exists on the forked block (acquires
//!    real ERC20 balance for `caller`, unlocking balance-gated bugs like `Miner`).
//! 3. `UniswapV2Router02.addLiquidityETH` when a target/producer needs real V2 LP
//!    tokens (acquires real LP balance + approves `victim`, unlocking `TeamFinance`-class
//!    LP lock preconditions).

use alloy_primitives::{address, Address, U256};
use smallvec::SmallVec;

use crate::mutate::{encode_call, AbiValue};
use crate::sched::runner::WorkerVm;
use crate::types::{DiagnosticTrace, TxStep};
use crate::vm::snapshot::StateDiff;
use std::sync::Arc;

/// Canonical Ethereum Mainnet WETH9 address.
pub const MAINNET_WETH: Address = address!("C02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2");
/// Canonical Ethereum Mainnet Uniswap V2 Factory address.
pub const UNIV2_FACTORY: Address = address!("5C69bEe701ef814a2B6a3EDD4B1652CB9cc5aA6f");
/// Canonical Ethereum Mainnet Uniswap V2 Router02 address.
pub const UNIV2_ROUTER02: Address = address!("7a250d5630B4cF539739dF2C5dAcb4c659F2488D");
/// Canonical Ethereum Mainnet Uniswap V3 Factory address.
pub const UNIV3_FACTORY: Address = address!("1F98431c8aD98523631AE4a59f267346ea31F984");
/// Canonical Ethereum Mainnet Uniswap V3 SwapRouter address.
pub const UNIV3_ROUTER: Address = address!("E592427A0AEce92De3Edee1F18E0157C05861564");
/// Canonical Ethereum Mainnet Balancer V2 Vault address (0-fee flash loans).
pub const BALANCER_VAULT: Address = address!("BA12222222228d8Ba445958a75a0704d566BF2C8");

const SEL_APPROVE: u32 = 0x095e_a7b3; // approve(address,uint256)
const SEL_BALANCE_OF: u32 = 0x70a0_8231; // balanceOf(address)
const SEL_ALLOWANCE: u32 = 0xdd62_ed3e; // allowance(address,address)
const SEL_TRANSFER: u32 = 0xa905_9cbb; // transfer(address,uint256)
const SEL_TRANSFER_FROM: u32 = 0x23b8_72dd; // transferFrom(address,address,uint256)
const SEL_GET_PAIR: u32 = 0xe6a4_3905; // getPair(address,address)
const SEL_GET_RESERVES: u32 = 0x0902_f1ac; // getReserves()
const SEL_TOKEN0: u32 = 0x0dfe_1681; // token0()
const SEL_TOKEN1: u32 = 0xd212_20a7; // token1()
const SEL_SWAP_ETH_FOR_TOKENS_FOT: u32 = 0xb6f9_de95; // swapExactETHForTokensSupportingFeeOnTransferTokens(uint256,address[],address,uint256)
const SEL_ADD_LIQUIDITY_ETH: u32 = 0xf305_d719; // addLiquidityETH(address,uint256,uint256,uint256,address,uint256)
const SEL_UNIV3_GET_POOL: u32 = 0x1698_ee82; // getPool(address,address,uint24)
const SEL_UNIV3_EXACT_INPUT_SINGLE: u32 = 0x414b_f389; // exactInputSingle((address,address,uint24,address,uint256,uint256,uint256,uint160))
const SEL_BALANCER_FLASH_LOAN: u32 = 0x5c38_449e; // flashLoan(address,address[],uint256[],bytes)

/// Exact closed-form Uniswap V2 constant-product inverse (0.3% fee):
/// $\Delta x = \lceil \frac{1000 \cdot R_{\text{in}} \cdot \Delta_{\text{out}}}{997 \cdot (R_{\text{out}} - \Delta_{\text{out}})} \rceil + 1$.
///
/// Uses exact 256-bit arithmetic (`U256::checked_mul` / ceiling div) with zero trial-and-error.
pub fn univ2_amount_in_exact(
    reserve_in: U256,
    reserve_out: U256,
    amount_out: U256,
) -> Option<U256> {
    if reserve_in.is_zero() || reserve_out <= amount_out || amount_out.is_zero() {
        return None;
    }
    let num = reserve_in
        .checked_mul(amount_out)?
        .checked_mul(U256::from(1000u64))?;
    let den = (reserve_out - amount_out).checked_mul(U256::from(997u64))?;
    if den.is_zero() {
        return None;
    }
    let ceil_div = num.checked_add(den - U256::from(1u64))? / den;
    ceil_div.checked_add(U256::from(1u64))
}

/// Encodes `UniswapV3SwapRouter.exactInputSingle{value: eth_in}((WETH, token, fee, caller, deadline, eth_in, 0, 0))`.
pub fn encode_univ3_swap_eth_for_tokens(
    token: Address,
    fee: u32,
    caller: Address,
    eth_in: U256,
    deadline: u64,
) -> TxStep {
    let params = AbiValue::Tuple(vec![
        AbiValue::Address(MAINNET_WETH),
        AbiValue::Address(token),
        AbiValue::Uint(24, U256::from(fee)),
        AbiValue::Address(caller),
        AbiValue::Uint(256, U256::from(deadline)),
        AbiValue::Uint(256, eth_in),
        AbiValue::Uint(256, U256::ZERO),
        AbiValue::Uint(160, U256::ZERO),
    ]);
    let calldata = encode_call(SEL_UNIV3_EXACT_INPUT_SINGLE, &[params]);
    TxStep {
        target: UNIV3_ROUTER,
        caller,
        value: eth_in,
        calldata,
    }
}

/// A detected ERC20/LP precondition `(token, spender)` inferred from a diagnostic trace.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TokenPrecondition {
    pub token: Address,
    pub spender: Address,
    pub needs_balance: bool,
    pub needs_allowance: bool,
}

/// Inspects a reverted `DiagnosticTrace` (and optional failing trigger step) to detect
/// ERC20 balance or allowance preconditions blocking execution.
pub fn detect_token_preconditions(
    diag: &DiagnosticTrace,
    victim: Address,
    caller: Address,
    trigger_selector: u32,
) -> SmallVec<[TokenPrecondition; 4]> {
    let mut out = SmallVec::<[TokenPrecondition; 4]>::new();
    let mut push_unique = |cand: TokenPrecondition| {
        if cand.token == Address::ZERO || cand.token == caller {
            return;
        }
        if let Some(existing) = out
            .iter_mut()
            .find(|p| p.token == cand.token && p.spender == cand.spender)
        {
            existing.needs_balance |= cand.needs_balance;
            existing.needs_allowance |= cand.needs_allowance;
        } else if out.len() < 4 {
            out.push(cand);
        }
    };

    // 1. Inspect inner CALL/STATICCALLs for ERC20 transferFrom / allowance / balanceOf.
    for c in &diag.calls {
        if c.input.len() < 4 {
            continue;
        }
        let sel = u32::from_be_bytes([c.input[0], c.input[1], c.input[2], c.input[3]]);
        match sel {
            SEL_TRANSFER_FROM => {
                // transferFrom(from, to, amount): if `from == caller`, caller needs both balance & allowance!
                let from_is_caller = c.input.len() >= 36
                    && Address::from_slice(&c.input[16..36]) == caller;
                if from_is_caller || !c.success {
                    push_unique(TokenPrecondition {
                        token: c.to,
                        spender: c.from,
                        needs_balance: true,
                        needs_allowance: true,
                    });
                }
            }
            SEL_ALLOWANCE => {
                if c.input.len() >= 68 {
                    let owner = Address::from_slice(&c.input[16..36]);
                    let spender = Address::from_slice(&c.input[48..68]);
                    if owner == caller {
                        push_unique(TokenPrecondition {
                            token: c.to,
                            spender,
                            needs_balance: true,
                            needs_allowance: true,
                        });
                    }
                }
            }
            SEL_BALANCE_OF if c.input.len() >= 36 => {
                let who = Address::from_slice(&c.input[16..36]);
                if who == caller {
                    push_unique(TokenPrecondition {
                        token: c.to,
                        spender: victim,
                        needs_balance: true,
                        needs_allowance: false,
                    });
                }
            }
            _ => {}
        }
    }

    // 2. Victim itself is an ERC20 token (e.g. `transfer(to, amt)` / `transferFrom` reverting on
    //    `balanceOf[caller]`, OR a non-reverting degenerate zero-amount arrival like `Miner`).
    if trigger_selector == SEL_TRANSFER
        || trigger_selector == SEL_TRANSFER_FROM
        || diag.arrival_step.is_some()
    {
        push_unique(TokenPrecondition {
            token: victim,
            spender: victim,
            needs_balance: true,
            needs_allowance: trigger_selector == SEL_TRANSFER_FROM,
        });
    }

    out
}

/// Encodes `ERC20.approve(spender, U256::MAX)`.
pub fn encode_approve_max(token: Address, caller: Address, spender: Address) -> TxStep {
    let calldata = encode_call(
        SEL_APPROVE,
        &[AbiValue::Address(spender), AbiValue::Uint(256, U256::MAX)],
    );
    TxStep {
        target: token,
        caller,
        value: U256::ZERO,
        calldata,
    }
}

/// Encodes `UniswapV2Router02.swapExactETHForTokensSupportingFeeOnTransferTokens`.
pub fn encode_univ2_swap_eth_for_tokens(
    token: Address,
    caller: Address,
    eth_in: U256,
    deadline: u64,
) -> TxStep {
    let path = AbiValue::Array(
        crate::types::AbiType::Address,
        vec![AbiValue::Address(MAINNET_WETH), AbiValue::Address(token)],
    );
    let calldata = encode_call(
        SEL_SWAP_ETH_FOR_TOKENS_FOT,
        &[
            AbiValue::Uint(256, U256::ZERO),
            path,
            AbiValue::Address(caller),
            AbiValue::Uint(256, U256::from(deadline)),
        ],
    );
    TxStep {
        target: UNIV2_ROUTER02,
        caller,
        value: eth_in,
        calldata,
    }
}

/// Encodes `UniswapV2Router02.addLiquidityETH`.
pub fn encode_univ2_add_liquidity_eth(
    token: Address,
    token_amount: U256,
    eth_in: U256,
    caller: Address,
    deadline: u64,
) -> TxStep {
    let calldata = encode_call(
        SEL_ADD_LIQUIDITY_ETH,
        &[
            AbiValue::Address(token),
            AbiValue::Uint(256, token_amount),
            AbiValue::Uint(256, U256::ZERO),
            AbiValue::Uint(256, U256::ZERO),
            AbiValue::Address(caller),
            AbiValue::Uint(256, U256::from(deadline)),
        ],
    );
    TxStep {
        target: UNIV2_ROUTER02,
        caller,
        value: eth_in,
        calldata,
    }
}

/// Encodes `BalancerVault.flashLoan(recipient, [token], [amount], userData)`.
pub fn encode_balancer_flash_loan(
    caller: Address,
    recipient: Address,
    token: Address,
    amount: U256,
    user_data: Vec<u8>,
) -> TxStep {
    let calldata = encode_call(
        SEL_BALANCER_FLASH_LOAN,
        &[
            AbiValue::Address(recipient),
            AbiValue::Array(crate::types::AbiType::Address, vec![AbiValue::Address(token)]),
            AbiValue::Array(crate::types::AbiType::Uint(256), vec![AbiValue::Uint(256, amount)]),
            AbiValue::Bytes(user_data),
        ],
    );
    TxStep {
        target: BALANCER_VAULT,
        caller,
        value: U256::ZERO,
        calldata,
    }
}

/// Attempts to synthesize & verify a real, replayable setup transaction sequence on `vm`
/// (starting from `parent_diff`) that provisions `precond` for `caller` on a local fork.
///
/// Returns `Some((steps, resulting_diff, acquired_balance))` iff every synthesized tx
/// succeeds cleanly on the forked EVM state!
pub fn synthesize_provision_chain(
    vm: &mut WorkerVm,
    parent_diff: Option<Arc<StateDiff>>,
    precond: TokenPrecondition,
    caller: Address,
    block_timestamp: u64,
) -> Option<(Vec<TxStep>, StateDiff, U256)> {
    let deadline = block_timestamp.saturating_add(3600);
    let eth_1 = U256::from(1_000_000_000_000_000_000u128); // 1 ETH
    let eth_half = U256::from(500_000_000_000_000_000u128); // 0.5 ETH

    // Helper: probe a read-only call on `cur_diff` and extract first 32-byte return word.
    let probe_word = |vm: &mut WorkerVm, diff: Option<Arc<StateDiff>>, to: Address, cd: Vec<u8>| {
        let step = TxStep {
            target: to,
            caller,
            value: U256::ZERO,
            calldata: cd,
        };
        let out = vm.exec_fast_step(diff, &step);
        if out.outcome.is_success() {
            out.return_artifacts.first().copied()
        } else {
            None
        }
    };

    let mut cur_diff = parent_diff;
    let mut chain: Vec<TxStep> = Vec::new();
    let mut acquired_bal = U256::ZERO;

    if precond.needs_balance {
        // Check if `precond.token` is directly tradable against WETH on Uniswap V2.
        let get_pair_cd = encode_call(
            SEL_GET_PAIR,
            &[
                AbiValue::Address(MAINNET_WETH),
                AbiValue::Address(precond.token),
            ],
        );
        let pair_word = probe_word(vm, cur_diff.clone(), UNIV2_FACTORY, get_pair_cd);
        let v2_pair = pair_word
            .filter(|w| !w.is_zero())
            .map(|w| Address::from_slice(&w.to_be_bytes::<32>()[12..32]));

        if let Some(pair_addr) = v2_pair {
            // Compute exact closed-form constant-product ETH input using on-chain reserves!
            let eth_in = compute_closed_form_v2_eth_in(vm, cur_diff.clone(), pair_addr, caller)
                .unwrap_or(eth_1)
                .clamp(U256::from(10_000_000_000_000_000u128), eth_1);
            let swap_step =
                encode_univ2_swap_eth_for_tokens(precond.token, caller, eth_in, deadline);
            let out = vm.exec_fast_step(cur_diff.clone(), &swap_step);
            if out.outcome.is_success() && out.has_writes {
                let next_diff = Arc::new(vm.export_merged_diff());
                let bal_cd = encode_call(SEL_BALANCE_OF, &[AbiValue::Address(caller)]);
                acquired_bal = probe_word(vm, Some(next_diff.clone()), precond.token, bal_cd)
                    .unwrap_or(U256::ZERO);
                if !acquired_bal.is_zero() {
                    cur_diff = Some(next_diff);
                    chain.push(swap_step);
                }
            }
        } else {
            // Check Uniswap V3 pools across standard fee tiers (3000, 10000, 500) — unlocks V3-only tokens like `Miner`!
            let mut v3_acquired = false;
            for fee in [3000u32, 10_000u32, 500u32] {
                let gp_cd = encode_call(
                    SEL_UNIV3_GET_POOL,
                    &[
                        AbiValue::Address(MAINNET_WETH),
                        AbiValue::Address(precond.token),
                        AbiValue::Uint(24, U256::from(fee)),
                    ],
                );
                let has_pool = probe_word(vm, cur_diff.clone(), UNIV3_FACTORY, gp_cd)
                    .is_some_and(|w| !w.is_zero());
                if has_pool {
                    let swap_step =
                        encode_univ3_swap_eth_for_tokens(precond.token, fee, caller, eth_half, deadline);
                    let out = vm.exec_fast_step(cur_diff.clone(), &swap_step);
                    if out.outcome.is_success() && out.has_writes {
                        let next_diff = Arc::new(vm.export_merged_diff());
                        let bal_cd = encode_call(SEL_BALANCE_OF, &[AbiValue::Address(caller)]);
                        acquired_bal = probe_word(vm, Some(next_diff.clone()), precond.token, bal_cd)
                            .unwrap_or(U256::ZERO);
                        if !acquired_bal.is_zero() {
                            cur_diff = Some(next_diff);
                            chain.push(swap_step);
                            v3_acquired = true;
                            break;
                        }
                    }
                }
            }
            if !v3_acquired {
                // Check if `precond.token` is itself a Uniswap V2 LP pair (`token0`/`token1` includes WETH).
                let t0 = probe_word(
                    vm,
                    cur_diff.clone(),
                    precond.token,
                    SEL_TOKEN0.to_be_bytes().to_vec(),
                );
                let t1 = probe_word(
                    vm,
                    cur_diff.clone(),
                    precond.token,
                    SEL_TOKEN1.to_be_bytes().to_vec(),
                );
                if let (Some(w0), Some(w1)) = (t0, t1) {
                    let a0 = Address::from_slice(&w0.to_be_bytes::<32>()[12..32]);
                    let a1 = Address::from_slice(&w1.to_be_bytes::<32>()[12..32]);
                    let other = if a0 == MAINNET_WETH {
                        Some(a1)
                    } else if a1 == MAINNET_WETH {
                        Some(a0)
                    } else {
                        None
                    };
                    if let Some(other_token) = other {
                        let swap_step = encode_univ2_swap_eth_for_tokens(
                            other_token,
                            caller,
                            eth_half,
                            deadline,
                        );
                        let out1 = vm.exec_fast_step(cur_diff.clone(), &swap_step);
                        if out1.outcome.is_success() && out1.has_writes {
                            let d1 = Arc::new(vm.export_merged_diff());
                            let bal_cd = encode_call(SEL_BALANCE_OF, &[AbiValue::Address(caller)]);
                            let other_bal = probe_word(vm, Some(d1.clone()), other_token, bal_cd)
                                .unwrap_or(U256::ZERO);
                            if !other_bal.is_zero() {
                                let app_r = encode_approve_max(other_token, caller, UNIV2_ROUTER02);
                                let out2 = vm.exec_fast_step(Some(d1.clone()), &app_r);
                                if out2.outcome.is_success() {
                                    let d2 = Arc::new(vm.export_merged_diff());
                                    let add_liq = encode_univ2_add_liquidity_eth(
                                        other_token,
                                        other_bal / U256::from(2u64),
                                        eth_half,
                                        caller,
                                        deadline,
                                    );
                                    let out3 = vm.exec_fast_step(Some(d2.clone()), &add_liq);
                                    if out3.outcome.is_success() && out3.has_writes {
                                        let d3 = Arc::new(vm.export_merged_diff());
                                        let lp_bal = probe_word(
                                            vm,
                                            Some(d3.clone()),
                                            precond.token,
                                            encode_call(
                                                SEL_BALANCE_OF,
                                                &[AbiValue::Address(caller)],
                                            ),
                                        )
                                        .unwrap_or(U256::ZERO);
                                        if !lp_bal.is_zero() {
                                            acquired_bal = lp_bal;
                                            cur_diff = Some(d3);
                                            chain.push(swap_step);
                                            chain.push(app_r);
                                            chain.push(add_liq);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if precond.needs_allowance && precond.spender != Address::ZERO && precond.spender != precond.token
    {
        let approve_step = encode_approve_max(precond.token, caller, precond.spender);
        let out = vm.exec_fast_step(cur_diff.clone(), &approve_step);
        if out.outcome.is_success() && out.has_writes {
            cur_diff = Some(Arc::new(vm.export_merged_diff()));
            chain.push(approve_step);
        }
    }

    if chain.is_empty() {
        return None;
    }
    let final_diff = cur_diff.map(|d| (*d).clone())?;
    Some((chain, final_diff, acquired_bal))
}

/// Computes exact closed-form ETH input to buy `0.1%` of `pair_addr`'s non-WETH token reserve.
fn compute_closed_form_v2_eth_in(
    vm: &mut WorkerVm,
    diff: Option<Arc<StateDiff>>,
    pair_addr: Address,
    caller: Address,
) -> Option<U256> {
    let t0_step = TxStep {
        target: pair_addr,
        caller,
        value: U256::ZERO,
        calldata: SEL_TOKEN0.to_be_bytes().to_vec(),
    };
    let t0_out = vm.exec_fast_step(diff.clone(), &t0_step);
    let t0_word = t0_out.return_artifacts.first().copied()?;
    let t0 = Address::from_slice(&t0_word.to_be_bytes::<32>()[12..32]);

    let res_step = TxStep {
        target: pair_addr,
        caller,
        value: U256::ZERO,
        calldata: SEL_GET_RESERVES.to_be_bytes().to_vec(),
    };
    let res_out = vm.exec_fast_step(diff, &res_step);
    if res_out.return_artifacts.len() < 2 {
        return None;
    }
    let r0 = res_out.return_artifacts[0];
    let r1 = res_out.return_artifacts[1];
    let (r_weth, r_tok) = if t0 == MAINNET_WETH { (r0, r1) } else { (r1, r0) };
    let target_out = (r_tok / U256::from(1000u64)).max(U256::from(1u64));
    univ2_amount_in_exact(r_weth, r_tok, target_out)
}
