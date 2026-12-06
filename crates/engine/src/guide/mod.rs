//! Program-analysis guidance: context-sensitive ICFG harmonic distance &
//! storage-slot Read-After-Write (RAW) backward slicing.

pub mod icfg;
pub mod raw;

pub use icfg::{build_fast_guidance_from_bytecode, build_fast_guidance_from_cfg};
pub use raw::{extract_slot_roots, parse_keccak_slot_preimage, parse_selector_name, RawDepGraph, RawSlice};
