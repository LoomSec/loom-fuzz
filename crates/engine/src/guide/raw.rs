//! Storage-slot Read-After-Write (RAW) dependency graph & backward slicer.
//!
//! Extracts `(writer_selector -> SlotRoot -> reader_selector)` edges from
//! `loom_evm::ep::Program` (or explicit facts provided by `crates/bridge`) and
//! computes the minimal backward slice of producer functions needed to satisfy
//! a target hit's storage guards (e.g. `lockToken -> extendLockDuration -> migrate`).

use alloy_primitives::U256;
use loom_evm::ep::graph::NodeOp;
use loom_evm::ep::model::EffectKind;
use loom_evm::term::model::Term;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, VecDeque};

use crate::types::{SlotRoot, FALLBACK_SELECTOR};

/// Directed storage-slot Read-After-Write (RAW) dependency graph over function selectors.
#[derive(Clone, Debug, Default)]
pub struct RawDepGraph {
    pub read_slots: FxHashMap<u32, FxHashSet<SlotRoot>>,
    pub write_slots: FxHashMap<u32, FxHashSet<SlotRoot>>,
    /// Inverted index: `SlotRoot -> set of writer function selectors`.
    pub writers_of_slot: FxHashMap<SlotRoot, Vec<u32>>,
    /// All known function selectors in the contract.
    pub all_selectors: Vec<u32>,
}

/// Backward slice of producer functions and storage slots relevant to a target hit.
#[derive(Clone, Debug, Default)]
pub struct RawSlice {
    pub target_selector: u32,
    /// Storage-slot roots read by the target or its transitive producers.
    pub relevant_slots: FxHashSet<SlotRoot>,
    /// `SlotRoot -> producer selectors` that write to it.
    pub producers_by_slot: FxHashMap<SlotRoot, Vec<u32>>,
    /// Minimum causal distance from each producer selector to the target (`1` = direct writer).
    pub producer_depth: FxHashMap<u32, u8>,
    /// Producer selectors sorted by causal priority (direct guard writers first).
    pub ranked_writers: Vec<u32>,
}

impl RawSlice {
    /// Priority weight $W_{\text{RAW}}(f) \ge 1.0$ for bandit scheduling.
    #[inline]
    pub fn writer_priority(&self, selector: u32) -> f32 {
        if selector == self.target_selector {
            return 3.0;
        }
        match self.producer_depth.get(&selector).copied() {
            Some(1) => 2.5,
            Some(2) => 1.8,
            Some(d) => 1.0 + 1.0 / (d as f32),
            None => 0.4,
        }
    }

    /// Whether `slot_root` belongs to the backward slice of the target's guards.
    #[inline]
    pub fn is_relevant_slot(&self, root: SlotRoot) -> bool {
        self.relevant_slots.contains(&root)
    }
}

impl RawDepGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_read(&mut self, selector: u32, slot: SlotRoot) {
        self.read_slots.entry(selector).or_default().insert(slot);
        if !self.all_selectors.contains(&selector) {
            self.all_selectors.push(selector);
        }
    }

    pub fn add_write(&mut self, selector: u32, slot: SlotRoot) {
        self.write_slots.entry(selector).or_default().insert(slot);
        let writers = self.writers_of_slot.entry(slot).or_default();
        if !writers.contains(&selector) {
            writers.push(selector);
        }
        if !self.all_selectors.contains(&selector) {
            self.all_selectors.push(selector);
        }
    }

    /// Extracts a `RawDepGraph` directly from a `loom_evm::ep::Program`.
    pub fn from_ep_program(program: &loom_evm::ep::Program) -> Self {
        let mut graph = Self::new();
        let g = program.graph();
        for (entry_name, &_region_id) in &g.entries {
            let selector = parse_selector_name(entry_name);
            if !graph.all_selectors.contains(&selector) {
                graph.all_selectors.push(selector);
            }
            for node in loom_evm::ep::graph::views::entry_nodes(g, entry_name) {
                match &node.op {
                    NodeOp::Read { slot, .. } => {
                        for root in extract_slot_roots(slot, &g.terms) {
                            graph.add_read(selector, root);
                        }
                    }
                    NodeOp::Effect {
                        kind: EffectKind::Sstore,
                        args,
                        ..
                    } => {
                        if let Some(slot_term) = args.get("slot").or_else(|| args.get("key")) {
                            for root in extract_slot_roots(slot_term, &g.terms) {
                                graph.add_write(selector, root);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        graph
    }

    /// Computes a reverse BFS backward slice from `guard_slots` up to `max_depth` steps.
    pub fn backward_slice(
        &self,
        target_selector: u32,
        guard_slots: &[SlotRoot],
        max_depth: usize,
    ) -> RawSlice {
        let mut slice = RawSlice {
            target_selector,
            ..Default::default()
        };

        let mut seed_slots: Vec<SlotRoot> = guard_slots.to_vec();
        if seed_slots.is_empty() {
            if let Some(reads) = self.read_slots.get(&target_selector) {
                seed_slots.extend(reads.iter().copied());
            }
        }

        let mut queue: VecDeque<(SlotRoot, u8)> = VecDeque::new();
        for s in seed_slots {
            if slice.relevant_slots.insert(s) {
                queue.push_back((s, 1));
            }
        }

        while let Some((slot, depth)) = queue.pop_front() {
            if usize::from(depth) > max_depth {
                continue;
            }
            let Some(writers) = self.writers_of_slot.get(&slot) else {
                continue;
            };
            slice.producers_by_slot.insert(slot, writers.clone());
            for &w in writers {
                let prev = slice.producer_depth.get(&w).copied().unwrap_or(u8::MAX);
                if depth < prev {
                    slice.producer_depth.insert(w, depth);
                    if usize::from(depth) < max_depth {
                        if let Some(w_reads) = self.read_slots.get(&w) {
                            for &rs in w_reads {
                                if slice.relevant_slots.insert(rs) {
                                    queue.push_back((rs, depth + 1));
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut writers: Vec<(u8, u32)> = slice
            .producer_depth
            .iter()
            .map(|(&sel, &d)| (d, sel))
            .collect();
        writers.sort_unstable();
        slice.ranked_writers = writers.into_iter().map(|(_, sel)| sel).collect();
        slice
    }
}

/// Parses `"0xdeadbeef"` into `u32` (or `FALLBACK_SELECTOR` for fallback/receive).
pub fn parse_selector_name(name: &str) -> u32 {
    let trimmed = name.strip_prefix("0x").unwrap_or(name);
    if trimmed.len() == 8 {
        u32::from_str_radix(trimmed, 16).unwrap_or(FALLBACK_SELECTOR)
    } else {
        FALLBACK_SELECTOR
    }
}

/// Extracts canonical `SlotRoot`s from a `loom_evm::term::model::Term` representing a storage slot.
///
/// Recognizes:
/// - `Const(c)` -> `SlotRoot::Scalar(c)`
/// - `Keccak(Concat([..., Const(base)]))` or `Add(Keccak(base), offset)` -> `SlotRoot::Mapping(base)`
/// - `Add(Const(off), Keccak(...))` -> base slot of the inner mapping/array
pub fn extract_slot_roots(term: &Term, terms: &BTreeMap<u32, Term>) -> Vec<SlotRoot> {
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();
    extract_slot_roots_rec(term, terms, 0, &mut seen, &mut out);
    out
}

fn word_to_u256(w: loom_evm::word::Word) -> U256 {
    U256::from_be_bytes(w.0)
}

fn extract_slot_roots_rec(
    term: &Term,
    terms: &BTreeMap<u32, Term>,
    depth: usize,
    seen: &mut FxHashSet<u32>,
    out: &mut Vec<SlotRoot>,
) {
    if depth > 12 {
        return;
    }
    match term {
        Term::Ref { id } => {
            if seen.insert(*id) {
                if let Some(inner) = terms.get(id) {
                    extract_slot_roots_rec(inner, terms, depth + 1, seen, out);
                }
            }
        }
        Term::Const { value } => {
            let root = SlotRoot::Scalar(word_to_u256(*value));
            if !out.contains(&root) {
                out.push(root);
            }
        }
        Term::Keccak { value } => {
            if let Some(base) = extract_mapping_base(value, terms, depth + 1) {
                let root = SlotRoot::Mapping(base);
                if !out.contains(&root) {
                    out.push(root);
                }
            }
        }
        Term::Binary { left, right, .. } => {
            // Struct field offset: `keccak(k || base) + field_offset`.
            extract_slot_roots_rec(left, terms, depth + 1, seen, out);
            extract_slot_roots_rec(right, terms, depth + 1, seen, out);
        }
        Term::Ite {
            then, otherwise, ..
        } => {
            extract_slot_roots_rec(then, terms, depth + 1, seen, out);
            extract_slot_roots_rec(otherwise, terms, depth + 1, seen, out);
        }
        _ => {}
    }
}

fn extract_mapping_base(
    term: &Term,
    terms: &BTreeMap<u32, Term>,
    depth: usize,
) -> Option<U256> {
    if depth > 12 {
        return None;
    }
    match term {
        Term::Ref { id } => terms
            .get(id)
            .and_then(|t| extract_mapping_base(t, terms, depth + 1)),
        Term::Const { value } => Some(word_to_u256(*value)),
        Term::Bytes { value } if value.len() >= 32 => {
            // Last 32-byte word of Solidity `abi.encode(key, baseSlot)` is `baseSlot`.
            let tail = &value[value.len() - 32..];
            Some(U256::from_be_slice(tail))
        }
        Term::Concat { parts } => {
            // Solidity mapping: `Concat([key, base_slot])` — check last part first (or recurse on nested Keccak).
            if let Some(last) = parts.last() {
                if let Some(base) = extract_mapping_base(last, terms, depth + 1) {
                    return Some(base);
                }
            }
            for p in parts.iter().rev() {
                if let Some(base) = extract_mapping_base(p, terms, depth + 1) {
                    return Some(base);
                }
            }
            None
        }
        Term::Keccak { value } => extract_mapping_base(value, terms, depth + 1),
        _ => None,
    }
}

/// Resolves a runtime `KECCAK256` preimage (64 bytes = `key || base_slot`, or 32 bytes = dynamic array `base_slot`)
/// into its canonical `(SlotRoot::Mapping(base_slot), Option<key>)`.
pub fn parse_keccak_slot_preimage(preimage: &[u8]) -> Option<(SlotRoot, Option<U256>)> {
    if preimage.len() == 64 {
        let key = U256::from_be_slice(&preimage[0..32]);
        let base = U256::from_be_slice(&preimage[32..64]);
        // Heuristic sanity: Solidity base slots are small integers (< 1 << 24) or EIP-1967 hashes.
        Some((SlotRoot::Mapping(base), Some(key)))
    } else if preimage.len() == 32 {
        let base = U256::from_be_slice(preimage);
        Some((SlotRoot::Mapping(base), None))
    } else {
        None
    }
}
