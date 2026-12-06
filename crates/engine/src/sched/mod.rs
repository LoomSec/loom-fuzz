//! Stateful CoW snapshot corpus, UCB1/RAW bandit power schedule, and multi-core runner.

pub mod bandit;
pub mod corpus;
pub mod multi;
pub mod precond;
pub mod runner;

pub use bandit::{ArmKey, ArmStats, UcbBandit};
pub use corpus::{CorpusEntry, SnapshotCorpus};
pub use multi::{run_multi_target_campaign, MultiTargetConfig};
pub use precond::{
    detect_token_preconditions, encode_approve_max, encode_balancer_flash_loan,
    encode_univ2_add_liquidity_eth, encode_univ2_swap_eth_for_tokens,
    encode_univ3_swap_eth_for_tokens, synthesize_provision_chain, univ2_amount_in_exact,
    TokenPrecondition, BALANCER_VAULT, MAINNET_WETH, UNIV2_FACTORY, UNIV2_ROUTER02, UNIV3_FACTORY,
    UNIV3_ROUTER,
};
pub use runner::{
    exec_diagnostic_sequence, run_campaign, CampaignSession, FastStepOut, SliceStats, WorkerVm,
};
