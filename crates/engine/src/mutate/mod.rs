//! ABI-typed calldata generation, dynamic ring-buffer pools, and taint/value-aware mutators.

pub mod abi;
pub mod mutator;
pub mod pools;

pub use abi::{
    encode_call, interesting_u256, parse_signature, random_abi_value, random_calldata_for_schema,
    AbiValue,
};
pub use mutator::mutate_step;
pub use pools::{extract_push_immediates, DynamicPools, RingPool};
