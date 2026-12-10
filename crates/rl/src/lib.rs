//! `loom-fuzz-rl`: Indigenous Single-Process RL Core for `loom-fuzz v0.4`.
//!
//! Strictly implements `docs/design.md` §6 with zero Python daemon, zero HTTP IPC,
//! zero magic reward-shaping weights, and zero external C++/CUDA linker dependencies:
//! - [`mpnn`]: ~1.59M-param Static/Dynamic Quotiented `.lep` Hypergraph Pointer-Value MPNN
//!   (`RelMpnn`), exact analytical backprop, AdamW optimizer, and `.loom_mpnn` binary checkpoints.
//! - [`gumbel_puct`]: Closed-Loop Gumbel-PUCT (`N = 16–32`) + Day-0 zero-parameter prior
//!   (`log P = -d + ell`) + Sound Cross-Contract UNSAT Sibling Masking (`UnsatMaskState`).
//! - [`her_replay`]: Depth-`>= 2` Cross-Morphism Causal-Cone HER Replay Buffer (`HerReplayBuffer`).
//! - [`rng`]: Deterministic zero-dependency SplitMix64 / Xoshiro256++ PRNG.

pub mod gumbel_puct;
pub mod her_replay;
pub mod mpnn;
pub mod rng;

pub use gumbel_puct::{
    compute_improved_policy, compute_log_prior, hop_distances_to_neg_prior, masked_softmax,
    GumbelPuct, GumbelPuctConfig, GumbelSearchResult, UnsatCoreCone, UnsatMaskState,
    DEFAULT_UNREACHABLE_PENALTY,
};
pub use her_replay::{
    EpisodeStep, EpisodeTrajectory, GuardNodeId, HerConfig, HerReplayBuffer, IngestStats,
    SampleSource, SlotFamilyId, TrainingSample,
};
pub use mpnn::{
    ActionTarget, AdamWConfig, AdamWOptimizer, DynamicForwardCache, DynamicOutput, EdgeRel,
    GoalSpec, LossBreakdown, NodeClass, RelMpnn, StaticEmbedding, StaticForwardCache, D_CTX,
    D_DYN_HID, D_DYN_IN, D_HEAD, D_MODEL, D_STATIC_IN, NUM_EDGE_RELS, NUM_LAYERS, NUM_NODE_TYPES,
};
pub use rng::{DeterministicRng, SplitMix64};
