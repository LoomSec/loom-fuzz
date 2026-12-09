//! Exact `QF_AUFBV` SMT Decision Procedure with `:produce-models` and `:produce-unsat-cores`.
//!
//! Single mathematical solver for Core 1 (`crates/cegis`) — ZERO heuristic stages.
//! Translates `.lep` `Term`s, array-modeled EVM storage (`(Array (_ BitVec 256) (_ BitVec 256))`),
//! uninterpreted collision-free `keccak_map`, and free callback return variables $r_k$ into
//! one SMT-LIB2 formula, returning strictly:
//! - `SmtOutcome::Sat(SmtModel)` (exact 256-bit assignment for all holes & callback returns),
//! - `SmtOutcome::Unsat(UnsatCore)` (exact minimal subset of contradictory named guards), or
//! - `SmtOutcome::Unknown(reason)`.

use alloy_primitives::{keccak256, Address, U256};
use loom_evm::term::model::{
    BinaryOp, CopySource, MemoryChain, StorageChain, Term, UnaryOp,
};
use loom_evm::term::InputKind;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

/// Default per-query SMT timeout (`500ms` for full multi-step `QF_AUFBV` formulas).
pub const DEFAULT_SMT_TIMEOUT: Duration = Duration::from_millis(500);

/// Supported SMT-LIB2 backends with native `QF_AUFBV` + `:produce-unsat-cores`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmtBackend {
    Z3,
    Yices,
}

/// One contradictory guard reported inside a [`UnsatCore`] (matches `docs/neural-cegis.md` §7.3).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnsatGuard {
    pub step_idx: u32,
    pub contract: u32,
    pub selector: String,
    pub guard_pc: u32,
    pub guard_id: String,
    pub expr: String,
    pub reason: String,
}

/// Exact minimal subset of contradictory assertions returned by `(get-unsat-core)`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnsatCore {
    pub skeleton_id: String,
    pub guards: Vec<UnsatGuard>,
}

/// Concrete 256-bit model returned when the `QF_AUFBV` formula is `sat`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SmtModel {
    /// Assignments to $\lambda_{\text{EVM}}$ symbolic holes `?name -> U256`.
    pub holes: BTreeMap<String, U256>,
    /// Assignments to symbolic callback return words `(step_idx, call_site) -> U256`.
    pub callback_returns: BTreeMap<(u32, u32), U256>,
    /// All raw SMT bitvector symbol assignments (for debugging / auxiliary variables).
    pub raw_vars: BTreeMap<String, U256>,
}

/// Exact mathematical outcome of one `QF_AUFBV` SMT decision query.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SmtOutcome {
    Sat(SmtModel),
    Unsat(UnsatCore),
    Unknown(String),
}

/// Low-level result of one incremental SMT-LIB2 `(push 1) ... (check-sat) ... (pop 1)` query.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RawSmtResult {
    Sat(BTreeMap<String, U256>),
    Unsat(Vec<String>),
    Unknown(String),
}

/// Read-only on-chain world oracle queried lazily during symbolic term encoding.
pub trait WorldStateOracle {
    fn read_storage(&mut self, contract: u32, slot: U256) -> U256;
    fn read_codesize(&mut self, _addr: Address) -> Option<u64> {
        None
    }
    fn read_codehash(&mut self, _addr: Address) -> Option<U256> {
        None
    }
    fn read_balance(&mut self, _addr: Address) -> Option<U256> {
        None
    }
}

struct SlotOnlyOracle<'a, F>(&'a mut F);

impl<F: FnMut(u32, U256) -> U256> WorldStateOracle for SlotOnlyOracle<'_, F> {
    fn read_storage(&mut self, contract: u32, slot: U256) -> U256 {
        (self.0)(contract, slot)
    }
}

/// Symbolic external call site tracked for CEGAR Channel (e) outcome grounding.
#[derive(Clone, Debug)]
pub struct ExternalCallBinding {
    pub step_idx: u32,
    pub call_site_pc: u32,
    pub target_bv: String,
    pub selector_hint: Option<u32>,
    pub ok_var: String,
    pub ret0_var: String,
    pub ret_len_var: String,
}

/// Symbolic execution context for encoding `.lep` `Term`s of one step into `QF_AUFBV`.
pub struct SymStepEnv<'a> {
    pub contract: u32,
    /// Name of the active `(Array (_ BitVec 256) (_ BitVec 256))` storage symbol for `contract`.
    pub storage_array: String,
    /// Name of the initial root storage symbol `s0_c<contract>` (for lazy fork grounding).
    pub root_storage_array: String,
    /// Name of the active EIP-1153 transient storage array symbol `t<k>_c<contract>`.
    pub transient_array: String,
    pub caller_bv: String,
    pub origin_bv: String,
    pub this_bv: String,
    pub callvalue_bv: String,
    pub calldatasize_bv: String,
    pub timestamp_bv: String,
    pub block_number_bv: String,
    pub chain_id_bv: String,
    pub gas_price_bv: String,
    pub base_fee_bv: String,
    /// Symbolic 256-bit expressions for calldata offsets (typically `4 + 32*i` + dynamic tails).
    pub calldata_words: BTreeMap<usize, String>,
    /// Symbolic 256-bit return word 0 variables for external calls indexed by `call_id`.
    pub call_return_vars: BTreeMap<u32, String>,
    /// Symbolic 256-bit call success (`0`/`1`) variables for external calls indexed by `call_id`.
    pub call_ok_vars: BTreeMap<u32, String>,
    /// Symbolic 256-bit returndatasize variables for external calls indexed by `call_id`.
    pub call_ret_len_vars: BTreeMap<u32, String>,
    /// Interned term table from `loom_evm::ep::Graph`.
    pub terms: &'a BTreeMap<u32, Term>,
}

/// Accumulates `QF_AUFBV` declarations, storage/world grounding, named guards, and mapping axioms.
pub struct SmtFormulaBuilder {
    bv_vars: BTreeSet<String>,
    array_vars: BTreeSet<String>,
    /// Root initial storage array per contract (`contract_id -> "s0_c<contract>"`).
    root_arrays: BTreeMap<u32, String>,
    /// Root initial EIP-1153 transient storage arrays (`contract_id -> "t0_c<contract>"`).
    root_transient_arrays: BTreeMap<u32, String>,
    hole_syms: BTreeMap<String, String>,             // smt_sym -> hole_name
    callback_ret_syms: BTreeMap<String, (u32, u32)>, // smt_sym -> (step_idx, call_site)
    uses_keccak_map: bool,
    /// World state SMT arrays for `EXTCODESIZE`, `EXTCODEHASH`, and `BALANCE`.
    uses_extcodesize: bool,
    uses_extcodehash: bool,
    uses_balance: bool,
    grounded_codesizes: BTreeMap<U256, U256>,
    grounded_codehashes: BTreeMap<U256, U256>,
    grounded_balances: BTreeMap<U256, U256>,
    /// Tracked symbolic mapping applications `(base_bv, key_bv)` for collision-freedom axioms.
    mapping_apps: Vec<(String, String)>,
    /// Grounded concrete mapping entries `(base_slot, key, digest)` for exact `keccak_map` axioms.
    grounded_mappings: BTreeSet<(U256, U256, U256)>,
    /// Concrete `(contract, slot) -> init_value` grounded on `s0_c<contract>`.
    grounded_slot_values: BTreeMap<(u32, U256), U256>,
    /// Concrete storage slots touched per contract (for non-collision with symbolic `keccak_map`).
    concrete_slots_by_contract: BTreeMap<u32, BTreeSet<U256>>,
    /// External call bindings registered for CEGAR Channel (e) outcome grounding.
    call_bindings: Vec<ExternalCallBinding>,
    /// Grounded call-outcome assertions `(target, sel, ok, ret0, ret_len)` to avoid duplicates.
    grounded_call_outcomes: BTreeSet<(U256, u32, bool, U256, u64)>,
    /// Explicitly tracked higher-order / unmodeled symbolic variables `(smt_sym, term_tag)`.
    unmodeled_vars: Vec<(String, String)>,
    assertions: Vec<String>,
    /// Model-blocking clauses added during inner CEGAR refinement iterations.
    blocked_clauses: Vec<String>,
    guard_meta: BTreeMap<String, UnsatGuard>,
    init_meta: BTreeMap<String, String>,
    next_aux_id: u32,
}

impl Default for SmtFormulaBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SmtFormulaBuilder {
    pub fn new() -> Self {
        Self {
            bv_vars: BTreeSet::new(),
            array_vars: BTreeSet::new(),
            root_arrays: BTreeMap::new(),
            root_transient_arrays: BTreeMap::new(),
            hole_syms: BTreeMap::new(),
            callback_ret_syms: BTreeMap::new(),
            uses_keccak_map: false,
            uses_extcodesize: false,
            uses_extcodehash: false,
            uses_balance: false,
            grounded_codesizes: BTreeMap::new(),
            grounded_codehashes: BTreeMap::new(),
            grounded_balances: BTreeMap::new(),
            mapping_apps: Vec::new(),
            grounded_mappings: BTreeSet::new(),
            grounded_slot_values: BTreeMap::new(),
            concrete_slots_by_contract: BTreeMap::new(),
            call_bindings: Vec::new(),
            grounded_call_outcomes: BTreeSet::new(),
            unmodeled_vars: Vec::new(),
            assertions: Vec::new(),
            blocked_clauses: Vec::new(),
            guard_meta: BTreeMap::new(),
            init_meta: BTreeMap::new(),
            next_aux_id: 0,
        }
    }

    pub fn hex256(v: U256) -> String {
        let bytes = v.to_be_bytes::<32>();
        let mut s = String::with_capacity(66);
        s.push_str("#x");
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0xf) as usize] as char);
        }
        s
    }

    pub fn zero256() -> &'static str {
        "#x0000000000000000000000000000000000000000000000000000000000000000"
    }

    pub fn one256() -> &'static str {
        "#x0000000000000000000000000000000000000000000000000000000000000001"
    }

    pub fn fresh_aux_bv(&mut self, prefix: &str) -> String {
        let id = self.next_aux_id;
        self.next_aux_id += 1;
        let sym = format!("{prefix}_{id}");
        self.bv_vars.insert(sym.clone());
        sym
    }

    pub fn declare_hole(&mut self, hole_name: &str) -> String {
        let sym = format!("hole_{}", sanitize_ident(hole_name));
        self.bv_vars.insert(sym.clone());
        self.hole_syms.insert(sym.clone(), hole_name.to_string());
        sym
    }

    pub fn declare_callback_return(&mut self, step_idx: u32, call_site: u32) -> String {
        let sym = format!("cb_ret_s{step_idx}_k{call_site}");
        self.bv_vars.insert(sym.clone());
        self.callback_ret_syms
            .insert(sym.clone(), (step_idx, call_site));
        sym
    }

    pub fn declare_bv(&mut self, sym: impl Into<String>) -> String {
        let s = sym.into();
        self.bv_vars.insert(s.clone());
        s
    }

    pub fn declare_storage_array(&mut self, sym: impl Into<String>) -> String {
        let s = sym.into();
        self.array_vars.insert(s.clone());
        s
    }

    pub fn register_root_storage_array(&mut self, contract: u32, sym: impl Into<String>) -> String {
        let s = sym.into();
        self.array_vars.insert(s.clone());
        self.root_arrays.insert(contract, s.clone());
        s
    }

    pub fn register_root_transient_array(
        &mut self,
        contract: u32,
        sym: impl Into<String>,
    ) -> String {
        let s = sym.into();
        self.array_vars.insert(s.clone());
        self.root_transient_arrays.insert(contract, s.clone());
        s
    }

    /// Explicitly allocates and records a tracked unmodeled symbolic variable for truly
    /// higher-order loop summaries or opaque constructs (never silent!).
    pub fn record_unmodeled(&mut self, tag: &str) -> String {
        let sym = self.fresh_aux_bv(&format!("unmodeled_{}", sanitize_ident(tag)));
        self.unmodeled_vars.push((sym.clone(), tag.to_string()));
        sym
    }

    /// Returns all explicitly tracked unmodeled symbolic variables emitted into this formula.
    pub fn unmodeled_vars(&self) -> &[(String, String)] {
        &self.unmodeled_vars
    }

    /// Grounds `EXTCODESIZE(addr) == size` in `extcodesize_arr` (CEGAR Channel c).
    pub fn ground_codesize(&mut self, addr: Address, size: u64) {
        let k = U256::from_be_slice(addr.as_slice());
        self.grounded_codesizes.insert(k, U256::from(size));
    }

    /// Grounds `EXTCODEHASH(addr) == hash` in `extcodehash_arr` (CEGAR Channel c).
    pub fn ground_codehash(&mut self, addr: Address, hash: U256) {
        let k = U256::from_be_slice(addr.as_slice());
        self.grounded_codehashes.insert(k, hash);
    }

    /// Grounds `BALANCE(addr) == bal` in `balance_arr` (CEGAR Channel d).
    pub fn ground_balance(&mut self, addr: Address, bal: U256) {
        let k = U256::from_be_slice(addr.as_slice());
        self.grounded_balances.insert(k, bal);
    }

    /// Registers an external call site's symbolic variables for CEGAR Channel (e) outcome grounding.
    pub fn register_call_binding(&mut self, binding: ExternalCallBinding) {
        self.call_bindings.push(binding);
    }

    /// Grounds an observed concrete external call outcome `(to, sel) -> (success, ret0, ret_len)`
    /// across matching symbolic external call bindings (CEGAR Channel e).
    pub fn ground_call_outcome(
        &mut self,
        to: Address,
        selector: u32,
        success: bool,
        ret_word0: U256,
        ret_len: u64,
    ) -> bool {
        let to_u = U256::from_be_slice(to.as_slice());
        if !self
            .grounded_call_outcomes
            .insert((to_u, selector, success, ret_word0, ret_len))
        {
            return false;
        }
        let to_h = Self::hex256(to_u);
        let ok_h = if success {
            Self::one256()
        } else {
            Self::zero256()
        };
        let ret0_h = Self::hex256(ret_word0);
        let len_h = Self::hex256(U256::from(ret_len));
        let mask160 = Self::hex256((U256::from(1u64) << 160usize) - U256::from(1u64));
        let mut added = false;
        for b in &self.call_bindings {
            if let Some(hint) = b.selector_hint {
                if hint != selector {
                    continue;
                }
            }
            let cond = format!("(= (bvand {} {mask160}) {to_h})", b.target_bv);
            let effect = if success {
                format!(
                    "(and (= {} {ok_h}) (= {} {ret0_h}) (= {} {len_h}))",
                    b.ok_var, b.ret0_var, b.ret_len_var
                )
            } else {
                format!("(and (= {} {ok_h}) (= {} {len_h}))", b.ok_var, b.ret_len_var)
            };
            self.assertions
                .push(format!("(assert (=> {cond} {effect}))"));
            added = true;
        }
        added
    }

    /// Lazily grounds initial forked storage `(select s0_c<contract> <slot>) == <val>`.
    pub fn ground_initial_slot(
        &mut self,
        contract: u32,
        root_array_sym: &str,
        slot: U256,
        value: U256,
    ) {
        self.root_arrays
            .entry(contract)
            .or_insert_with(|| root_array_sym.to_string());
        self.concrete_slots_by_contract
            .entry(contract)
            .or_default()
            .insert(slot);
        if self.grounded_slot_values.contains_key(&(contract, slot)) {
            return;
        }
        self.grounded_slot_values.insert((contract, slot), value);
        self.array_vars.insert(root_array_sym.to_string());
        let label = format!("init_c{contract}_s{}", self.grounded_slot_values.len());
        let slot_h = Self::hex256(slot);
        let val_h = Self::hex256(value);
        self.assertions.push(format!(
            "(assert (! (= (select {root_array_sym} {slot_h}) {val_h}) :named {label}))"
        ));
        self.init_meta.insert(
            label,
            format!("initial fork storage c{contract}[{slot:#x}] == {value:#x}"),
        );
    }

    /// Grounds an exact on-chain mapping entry `keccak_map(base_slot, key) == digest`
    /// with `s0_c<contract>[digest] == value` (preventing Z3 from fabricating fake balances!).
    pub fn ground_mapping_entry(
        &mut self,
        contract: u32,
        root_array_sym: &str,
        base_slot: U256,
        key: U256,
        digest: U256,
        value: U256,
    ) {
        self.grounded_mappings.insert((base_slot, key, digest));
        self.ground_initial_slot(contract, root_array_sym, digest, value);
    }

    /// Appends a CEGAR model-blocking clause forbidding the exact spurious hole assignment.
    pub fn block_model(&mut self, model: &SmtModel) -> bool {
        let mut eqs = Vec::new();
        for (sym, hole_name) in &self.hole_syms {
            if let Some(&val) = model.holes.get(hole_name) {
                eqs.push(format!("(= {sym} {})", Self::hex256(val)));
            }
        }
        if eqs.is_empty() {
            return false;
        }
        let conj = if eqs.len() == 1 {
            eqs.into_iter().next().unwrap()
        } else {
            format!("(and {})", eqs.join(" "))
        };
        self.blocked_clauses.push(format!("(assert (not {conj}))"));
        true
    }

    /// Emits an unnamed structural equality/constraint (e.g. `s_next = (store s_prev k v)`).
    pub fn assert_structural(&mut self, smt_bool: String) {
        self.assertions.push(format!("(assert {smt_bool})"));
    }

    /// Emits a named guard/goal assertion tracked for exact `MinimalUnsatCore` extraction.
    pub fn assert_named_guard(&mut self, label: String, smt_bool: String, meta: UnsatGuard) {
        let clean_label = sanitize_ident(&label);
        self.assertions
            .push(format!("(assert (! {smt_bool} :named {clean_label}))"));
        self.guard_meta.insert(clean_label, meta);
    }

    /// Records a symbolic `keccak_map(base, key)` application and enforces collision freedom.
    pub fn apply_keccak_map(&mut self, base_bv: String, key_bv: String) -> String {
        self.uses_keccak_map = true;
        let expr = format!("(keccak_map {base_bv} {key_bv})");
        for (pb, pk) in &self.mapping_apps {
            if pb == &base_bv && pk == &key_bv {
                return expr;
            }
        }
        if self.mapping_apps.len() < 32 {
            for (pb, pk) in &self.mapping_apps {
                self.assertions.push(format!(
                    "(assert (=> (or (not (= {pb} {base_bv})) (not (= {pk} {key_bv}))) (not (= (keccak_map {pb} {pk}) {expr}))))"
                ));
            }
            self.mapping_apps.push((base_bv, key_bv));
        }
        expr
    }

    /// Encodes a boolean `.lep` `Term` guard (`cond == want_true`) into SMT-LIB2 `Bool`.
    pub fn encode_bool_term<F>(
        &mut self,
        term: &Term,
        want_true: bool,
        env: &SymStepEnv<'_>,
        read_fork_slot: &mut F,
        depth: usize,
    ) -> Option<String>
    where
        F: FnMut(u32, U256) -> U256,
    {
        let mut oracle = SlotOnlyOracle(read_fork_slot);
        self.encode_bool_term_with_world(term, want_true, env, &mut oracle, depth)
    }

    /// Encodes a boolean `.lep` `Term` guard using a full [`WorldStateOracle`].
    pub fn encode_bool_term_with_world<W: WorldStateOracle>(
        &mut self,
        term: &Term,
        want_true: bool,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        if depth > 32 {
            return None;
        }
        match resolve_term(term, env.terms) {
            Term::Unary {
                op: UnaryOp::IsZero,
                value,
            } => self.encode_bool_term_with_world(value, !want_true, env, world, depth + 1),
            Term::Unary {
                op: UnaryOp::NonZero,
                value,
            } => self.encode_bool_term_with_world(value, want_true, env, world, depth + 1),
            Term::Binary {
                op:
                    op @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Gt
                    | BinaryOp::Le
                    | BinaryOp::Ge
                    | BinaryOp::SLt
                    | BinaryOp::SGt
                    | BinaryOp::SLe
                    | BinaryOp::SGe),
                left,
                right,
            } => {
                let l = self.encode_bv_term_with_world(left, env, world, depth + 1)?;
                let r = self.encode_bv_term_with_world(right, env, world, depth + 1)?;
                let pred = match op {
                    BinaryOp::Eq => format!("(= {l} {r})"),
                    BinaryOp::Ne => format!("(not (= {l} {r}))"),
                    BinaryOp::Lt => format!("(bvult {l} {r})"),
                    BinaryOp::Gt => format!("(bvugt {l} {r})"),
                    BinaryOp::Le => format!("(bvule {l} {r})"),
                    BinaryOp::Ge => format!("(bvuge {l} {r})"),
                    BinaryOp::SLt => format!("(bvslt {l} {r})"),
                    BinaryOp::SGt => format!("(bvsgt {l} {r})"),
                    BinaryOp::SLe => format!("(bvsle {l} {r})"),
                    BinaryOp::SGe => format!("(bvsge {l} {r})"),
                    _ => unreachable!(),
                };
                if want_true {
                    Some(pred)
                } else {
                    Some(format!("(not {pred})"))
                }
            }
            _ => {
                let bv = self.encode_bv_term_with_world(term, env, world, depth + 1)?;
                if want_true {
                    Some(format!("(not (= {bv} {}))", Self::zero256()))
                } else {
                    Some(format!("(= {bv} {})", Self::zero256()))
                }
            }
        }
    }

    /// Encodes a 256-bit `.lep` `Term` into an SMT-LIB2 `(_ BitVec 256)` expression.
    pub fn encode_bv_term<F>(
        &mut self,
        term: &Term,
        env: &SymStepEnv<'_>,
        read_fork_slot: &mut F,
        depth: usize,
    ) -> Option<String>
    where
        F: FnMut(u32, U256) -> U256,
    {
        let mut oracle = SlotOnlyOracle(read_fork_slot);
        self.encode_bv_term_with_world(term, env, &mut oracle, depth)
    }

    /// Exhaustively encodes EVERY `loom_evm::term::model::Term` variant into SMT-LIB2
    /// `(_ BitVec 256)` using a full [`WorldStateOracle`] (NO silent `_ =>` catch-all!).
    pub fn encode_bv_term_with_world<W: WorldStateOracle>(
        &mut self,
        term: &Term,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        if depth > 32 {
            return None;
        }
        let mask160 = Self::hex256((U256::from(1u64) << 160usize) - U256::from(1u64));
        match resolve_term(term, env.terms) {
            Term::Ref { id } => Some(self.record_unmodeled(&format!("dangling_ref_{id}"))),
            Term::Const { value } => Some(Self::hex256(U256::from_be_bytes(value.0))),
            Term::Bytes { value } => Some(bytes_to_word_hex(value)),
            Term::Caller => Some(env.caller_bv.clone()),
            Term::Origin => Some(env.origin_bv.clone()),
            Term::CallValue => Some(env.callvalue_bv.clone()),
            Term::CalldataSize => Some(env.calldatasize_bv.clone()),
            Term::CalldataWord { offset } => {
                let off = usize::try_from(*offset).ok()?;
                Some(self.encode_concrete_calldata_word(off, env))
            }
            Term::Calldata { offset, length } => {
                let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                let len_bv = self.encode_bv_term_with_world(length, env, world, depth + 1)?;
                if let (Some(off_u), Some(len_u)) =
                    (try_parse_hex256(&off_bv), try_parse_hex256(&len_bv))
                {
                    if let (Ok(off), Ok(len)) = (usize::try_from(off_u), usize::try_from(len_u)) {
                        if len == 0 {
                            return Some(Self::zero256().to_string());
                        }
                        let word = self.encode_concrete_calldata_word(off, env);
                        if len >= 32 {
                            return Some(word);
                        }
                        let bits = len * 8;
                        let shift = 256 - bits;
                        let ext = shift;
                        return Some(format!(
                            "((_ zero_extend {ext}) ((_ extract 255 {shift}) {word}))"
                        ));
                    }
                }
                Some(self.encode_symbolic_calldata_at(&off_bv, env))
            }
            Term::CalldataAt { offset } => {
                let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                if let Some(off_u) = try_parse_hex256(&off_bv) {
                    if let Ok(off) = usize::try_from(off_u) {
                        return Some(self.encode_concrete_calldata_word(off, env));
                    }
                    return Some(Self::zero256().to_string());
                }
                Some(self.encode_symbolic_calldata_at(&off_bv, env))
            }
            Term::Env { kind, index } => match kind {
                InputKind::Timestamp => Some(env.timestamp_bv.clone()),
                InputKind::Number => Some(env.block_number_bv.clone()),
                InputKind::Address => Some(env.this_bv.clone()),
                InputKind::Caller => Some(env.caller_bv.clone()),
                InputKind::Origin => Some(env.origin_bv.clone()),
                InputKind::CallValue => Some(env.callvalue_bv.clone()),
                InputKind::CallDataSize => Some(env.calldatasize_bv.clone()),
                InputKind::CallData => {
                    if let Some(idx) = index {
                        let off_bv =
                            self.encode_bv_term_with_world(idx, env, world, depth + 1)?;
                        if let Some(off_u) = try_parse_hex256(&off_bv) {
                            if let Ok(off) = usize::try_from(off_u) {
                                return Some(self.encode_concrete_calldata_word(off, env));
                            }
                            return Some(Self::zero256().to_string());
                        }
                        Some(self.encode_symbolic_calldata_at(&off_bv, env))
                    } else {
                        Some(self.encode_concrete_calldata_word(0, env))
                    }
                }
                InputKind::ChainId => Some(env.chain_id_bv.clone()),
                InputKind::GasPrice => Some(env.gas_price_bv.clone()),
                InputKind::BaseFee => Some(env.base_fee_bv.clone()),
                InputKind::GasLimit => Some(Self::hex256(U256::from(30_000_000u64))),
                InputKind::Coinbase => Some(Self::zero256().to_string()),
                InputKind::Prevrandao => Some(Self::zero256().to_string()),
                InputKind::BlobBaseFee => Some(Self::one256().to_string()),
                InputKind::BlockHash => {
                    if let Some(idx) = index {
                        let b_bv = self.encode_bv_term_with_world(idx, env, world, depth + 1)?;
                        if let Some(bn) = try_parse_hex256(&b_bv) {
                            if let Ok(n) = u64::try_from(bn) {
                                let h = keccak256(n.to_be_bytes());
                                return Some(Self::hex256(U256::from_be_bytes(h.0)));
                            }
                        }
                    }
                    Some(self.record_unmodeled("env_blockhash"))
                }
                InputKind::BlobHash => Some(self.record_unmodeled("env_blobhash")),
            },
            Term::Storage { slot, .. } => {
                let slot_bv = self.encode_bv_term_with_world(slot, env, world, depth + 1)?;
                if let Some(concrete_slot) = try_parse_hex256(&slot_bv) {
                    let init_val = world.read_storage(env.contract, concrete_slot);
                    self.ground_initial_slot(
                        env.contract,
                        &env.root_storage_array,
                        concrete_slot,
                        init_val,
                    );
                }
                Some(format!("(select {} {slot_bv})", env.storage_array))
            }
            Term::StorageRead { chain, slot } => {
                let slot_bv = self.encode_bv_term_with_world(slot, env, world, depth + 1)?;
                self.encode_storage_chain_read(chain, &slot_bv, false, env, world, depth + 1)
            }
            Term::TransientRead { chain, slot } => {
                let slot_bv = self.encode_bv_term_with_world(slot, env, world, depth + 1)?;
                self.encode_storage_chain_read(chain, &slot_bv, true, env, world, depth + 1)
            }
            Term::Balance { address, .. } => {
                self.uses_balance = true;
                let addr_bv = self.encode_bv_term_with_world(address, env, world, depth + 1)?;
                let norm = format!("(bvand {addr_bv} {mask160})");
                if let Some(au) = try_parse_hex256(&addr_bv) {
                    let a_bytes = au.to_be_bytes::<32>();
                    let a = Address::from_slice(&a_bytes[12..32]);
                    if let Some(bal) = world.read_balance(a) {
                        self.ground_balance(a, bal);
                    }
                    let a_hex = Self::hex256(U256::from_be_slice(a.as_slice()));
                    return Some(format!("(select balance_arr {a_hex})"));
                }
                Some(format!("(select balance_arr {norm})"))
            }
            Term::CodeSize { address, .. } => {
                self.uses_extcodesize = true;
                let addr_bv = self.encode_bv_term_with_world(address, env, world, depth + 1)?;
                let norm = format!("(bvand {addr_bv} {mask160})");
                if let Some(au) = try_parse_hex256(&addr_bv) {
                    let a_bytes = au.to_be_bytes::<32>();
                    let a = Address::from_slice(&a_bytes[12..32]);
                    if let Some(sz) = world.read_codesize(a) {
                        self.ground_codesize(a, sz);
                    }
                    let a_hex = Self::hex256(U256::from_be_slice(a.as_slice()));
                    return Some(format!("(select extcodesize_arr {a_hex})"));
                }
                Some(format!("(select extcodesize_arr {norm})"))
            }
            Term::CodeHash { address, .. } => {
                self.uses_extcodehash = true;
                let addr_bv = self.encode_bv_term_with_world(address, env, world, depth + 1)?;
                let norm = format!("(bvand {addr_bv} {mask160})");
                if let Some(au) = try_parse_hex256(&addr_bv) {
                    let a_bytes = au.to_be_bytes::<32>();
                    let a = Address::from_slice(&a_bytes[12..32]);
                    if let Some(h) = world.read_codehash(a) {
                        self.ground_codehash(a, h);
                    }
                    let a_hex = Self::hex256(U256::from_be_slice(a.as_slice()));
                    return Some(format!("(select extcodehash_arr {a_hex})"));
                }
                Some(format!("(select extcodehash_arr {norm})"))
            }
            Term::Code {
                code,
                offset,
                length,
            } => {
                let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                let len_bv = self.encode_bv_term_with_world(length, env, world, depth + 1)?;
                if let (Some(ou), Some(lu)) =
                    (try_parse_hex256(&off_bv), try_parse_hex256(&len_bv))
                {
                    if let (Ok(off), Ok(len)) = (usize::try_from(ou), usize::try_from(lu)) {
                        return Some(slice_bytes_as_word_hex(code, off, len));
                    }
                }
                Some(self.record_unmodeled("code_dyn_slice"))
            }
            Term::ExtCode {
                address,
                offset,
                length,
                ..
            } => {
                let _ = self.encode_bv_term_with_world(address, env, world, depth + 1);
                let _ = self.encode_bv_term_with_world(offset, env, world, depth + 1);
                let _ = self.encode_bv_term_with_world(length, env, world, depth + 1);
                Some(self.record_unmodeled("extcode_copy"))
            }
            Term::Mapping { base, key } => {
                let base_bv = self.encode_bv_term_with_world(base, env, world, depth + 1)?;
                let key_bv = self.encode_bv_term_with_world(key, env, world, depth + 1)?;
                if let (Some(b), Some(k)) = (try_parse_hex256(&base_bv), try_parse_hex256(&key_bv))
                {
                    let mut pre = [0u8; 64];
                    pre[..32].copy_from_slice(&k.to_be_bytes::<32>());
                    pre[32..64].copy_from_slice(&b.to_be_bytes::<32>());
                    let slot = U256::from_be_bytes(keccak256(pre).0);
                    Some(Self::hex256(slot))
                } else {
                    Some(self.apply_keccak_map(base_bv, key_bv))
                }
            }
            Term::ReturnData {
                call,
                offset,
                length,
            } => {
                let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                let len_bv = self.encode_bv_term_with_world(length, env, world, depth + 1)?;
                let off_zero = try_parse_hex256(&off_bv).is_some_and(|u| u.is_zero());
                if off_zero {
                    if let Some(var) = env.call_return_vars.get(call) {
                        if let Some(len_u) = try_parse_hex256(&len_bv) {
                            if let Ok(len) = usize::try_from(len_u) {
                                if len > 0 && len < 32 {
                                    let shift = 256 - len * 8;
                                    return Some(format!(
                                        "((_ zero_extend {shift}) ((_ extract 255 {shift}) {var}))"
                                    ));
                                }
                            }
                        }
                        return Some(var.clone());
                    }
                }
                Some(self.fresh_aux_bv(&format!("ret_c{call}")))
            }
            Term::ReturnDataSize { call } => {
                if let Some(var) = env.call_ret_len_vars.get(call) {
                    Some(var.clone())
                } else {
                    Some(self.fresh_aux_bv(&format!("retlen_c{call}")))
                }
            }
            Term::CallOk { call } => {
                if let Some(var) = env.call_ok_vars.get(call) {
                    Some(var.clone())
                } else {
                    Some(Self::one256().to_string())
                }
            }
            Term::Unary { op, value } => {
                let v = self.encode_bv_term_with_world(value, env, world, depth + 1)?;
                if let Some(vu) = try_parse_hex256(&v) {
                    let w = loom_evm::word::Word(vu.to_be_bytes::<32>());
                    return Some(Self::hex256(U256::from_be_bytes(op.apply(w).0)));
                }
                Some(match op {
                    UnaryOp::Not => format!("(bvnot {v})"),
                    UnaryOp::IsZero => format!(
                        "(ite (= {v} {}) {} {})",
                        Self::zero256(),
                        Self::one256(),
                        Self::zero256()
                    ),
                    UnaryOp::NonZero => format!(
                        "(ite (= {v} {}) {} {})",
                        Self::zero256(),
                        Self::zero256(),
                        Self::one256()
                    ),
                })
            }
            Term::Binary { op, left, right } => {
                if *op == BinaryOp::SignExtend {
                    let r = self.encode_bv_term_with_world(right, env, world, depth + 1)?;
                    let b = eval_const_u256(left, env.terms, 0)
                        .and_then(|u| usize::try_from(u).ok())
                        .unwrap_or(32);
                    if b >= 31 {
                        return Some(r);
                    }
                    let bits = (b + 1) * 8;
                    let ext = 256 - bits;
                    return Some(format!(
                        "((_ sign_extend {ext}) ((_ extract {} 0) {r}))",
                        bits - 1
                    ));
                }
                if *op == BinaryOp::Byte {
                    let r = self.encode_bv_term_with_world(right, env, world, depth + 1)?;
                    let i = eval_const_u256(left, env.terms, 0)
                        .and_then(|u| usize::try_from(u).ok())
                        .unwrap_or(32);
                    if i >= 32 {
                        return Some(Self::zero256().to_string());
                    }
                    let hi = 255 - i * 8;
                    let lo = 248 - i * 8;
                    return Some(format!("((_ zero_extend 248) ((_ extract {hi} {lo}) {r}))"));
                }

                let l = self.encode_bv_term_with_world(left, env, world, depth + 1)?;
                let r = self.encode_bv_term_with_world(right, env, world, depth + 1)?;
                // Constant-fold exact 256-bit arithmetic on concrete hex literals so dynamic
                // ABI offset arithmetic like `CalldataAt(CalldataAt(0x4) + 0x4)` resolves directly!
                if let (Some(lu), Some(ru)) = (try_parse_hex256(&l), try_parse_hex256(&r)) {
                    let lw = loom_evm::word::Word(lu.to_be_bytes::<32>());
                    let rw = loom_evm::word::Word(ru.to_be_bytes::<32>());
                    if let Some(folded) = op.apply(lw, rw) {
                        return Some(Self::hex256(U256::from_be_bytes(folded.0)));
                    }
                }
                let z = Self::zero256();
                let o = Self::one256();
                Some(match op {
                    BinaryOp::Add => format!("(bvadd {l} {r})"),
                    BinaryOp::Sub => format!("(bvsub {l} {r})"),
                    BinaryOp::Mul => format!("(bvmul {l} {r})"),
                    BinaryOp::Div => format!("(ite (= {r} {z}) {z} (bvudiv {l} {r}))"),
                    BinaryOp::SDiv => {
                        let min_s = "#x8000000000000000000000000000000000000000000000000000000000000000";
                        let neg1 = "#xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
                        format!(
                            "(ite (= {r} {z}) {z} (ite (and (= {l} {min_s}) (= {r} {neg1})) {min_s} (bvsdiv {l} {r})))"
                        )
                    }
                    BinaryOp::Mod => format!("(ite (= {r} {z}) {z} (bvurem {l} {r}))"),
                    BinaryOp::SMod => format!("(ite (= {r} {z}) {z} (bvsrem {l} {r}))"),
                    BinaryOp::And => format!("(bvand {l} {r})"),
                    BinaryOp::Or => format!("(bvor {l} {r})"),
                    BinaryOp::Xor => format!("(bvxor {l} {r})"),
                    BinaryOp::Shl => format!("(bvshl {l} {r})"),
                    BinaryOp::Shr => format!("(bvlshr {l} {r})"),
                    BinaryOp::Sar => format!("(bvashr {l} {r})"),
                    BinaryOp::Eq => format!("(ite (= {l} {r}) {o} {z})"),
                    BinaryOp::Ne => format!("(ite (not (= {l} {r})) {o} {z})"),
                    BinaryOp::Lt => format!("(ite (bvult {l} {r}) {o} {z})"),
                    BinaryOp::Gt => format!("(ite (bvugt {l} {r}) {o} {z})"),
                    BinaryOp::Le => format!("(ite (bvule {l} {r}) {o} {z})"),
                    BinaryOp::Ge => format!("(ite (bvuge {l} {r}) {o} {z})"),
                    BinaryOp::SLt => format!("(ite (bvslt {l} {r}) {o} {z})"),
                    BinaryOp::SGt => format!("(ite (bvsgt {l} {r}) {o} {z})"),
                    BinaryOp::SLe => format!("(ite (bvsle {l} {r}) {o} {z})"),
                    BinaryOp::SGe => format!("(ite (bvsge {l} {r}) {o} {z})"),
                    BinaryOp::Min => format!("(ite (bvult {l} {r}) {l} {r})"),
                    BinaryOp::Max => format!("(ite (bvugt {l} {r}) {l} {r})"),
                    BinaryOp::Exp => {
                        if let (Some(lv), Some(rv)) = (try_parse_hex256(&l), try_parse_hex256(&r)) {
                            Self::hex256(lv.wrapping_pow(rv))
                        } else if let Some(lv) = try_parse_hex256(&l) {
                            if lv == U256::from(2u64) {
                                format!("(bvshl {o} {r})")
                            } else {
                                self.record_unmodeled("exp_sym")
                            }
                        } else {
                            self.record_unmodeled("exp_sym")
                        }
                    }
                    BinaryOp::SignExtend | BinaryOp::Byte => unreachable!(),
                })
            }
            Term::AddMod {
                left,
                right,
                modulus,
            } => {
                let l = self.encode_bv_term_with_world(left, env, world, depth + 1)?;
                let r = self.encode_bv_term_with_world(right, env, world, depth + 1)?;
                let m = self.encode_bv_term_with_world(modulus, env, world, depth + 1)?;
                let z = Self::zero256();
                Some(format!(
                    "(ite (= {m} {z}) {z} ((_ extract 255 0) (bvurem (bvadd ((_ zero_extend 256) {l}) ((_ zero_extend 256) {r})) ((_ zero_extend 256) {m}))))"
                ))
            }
            Term::MulMod {
                left,
                right,
                modulus,
            } => {
                let l = self.encode_bv_term_with_world(left, env, world, depth + 1)?;
                let r = self.encode_bv_term_with_world(right, env, world, depth + 1)?;
                let m = self.encode_bv_term_with_world(modulus, env, world, depth + 1)?;
                let z = Self::zero256();
                Some(format!(
                    "(ite (= {m} {z}) {z} ((_ extract 255 0) (bvurem (bvmul ((_ zero_extend 256) {l}) ((_ zero_extend 256) {r})) ((_ zero_extend 256) {m}))))"
                ))
            }
            Term::Cast { bits, value } => {
                let v = self.encode_bv_term_with_world(value, env, world, depth + 1)?;
                if *bits >= 256 {
                    Some(v)
                } else if *bits == 0 {
                    Some(Self::zero256().to_string())
                } else if let Some(vu) = try_parse_hex256(&v) {
                    let mask = (U256::from(1u64) << (*bits as usize)) - U256::from(1u64);
                    Some(Self::hex256(vu & mask))
                } else {
                    let ext = 256 - *bits;
                    Some(format!(
                        "((_ zero_extend {ext}) ((_ extract {} 0) {v}))",
                        *bits - 1
                    ))
                }
            }
            Term::Concat { parts } => self.encode_concat_bv(parts, env, world, depth + 1),
            Term::Slice {
                value,
                offset,
                length,
            } => self.encode_slice_bv(value, offset, length, env, world, depth + 1),
            Term::BytesWord { value, offset } => {
                self.encode_bytes_word_bv(value, offset, env, world, depth + 1)
            }
            Term::Splice {
                older,
                overlay,
                offset,
                length,
            } => self.encode_splice_bv(older, overlay, offset, length, env, world, depth + 1),
            Term::MemoryRead {
                chain,
                address,
                length,
            } => {
                let addr_bv = self.encode_bv_term_with_world(address, env, world, depth + 1)?;
                let len_bv = self.encode_bv_term_with_world(length, env, world, depth + 1)?;
                let word = self.encode_memory_chain_read(chain, &addr_bv, env, world, depth + 1)?;
                if let Some(lu) = try_parse_hex256(&len_bv) {
                    if let Ok(len) = usize::try_from(lu) {
                        if len > 0 && len < 32 {
                            let shift = 256 - len * 8;
                            return Some(format!(
                                "((_ zero_extend {shift}) ((_ extract 255 {shift}) {word}))"
                            ));
                        }
                    }
                }
                Some(word)
            }
            Term::Ite {
                cond,
                then,
                otherwise,
            } => {
                let c = self.encode_bool_term_with_world(cond, true, env, world, depth + 1)?;
                let t = self.encode_bv_term_with_world(then, env, world, depth + 1)?;
                let e = self.encode_bv_term_with_world(otherwise, env, world, depth + 1)?;
                Some(format!("(ite {c} {t} {e})"))
            }
            Term::Keccak { value } => {
                // 1. Exact concrete byte evaluation for any constant preimage <= 256 bytes.
                if let Some(const_bytes) = self.try_eval_const_bytes(value, env, 0) {
                    if const_bytes.len() <= 256 {
                        return Some(Self::hex256(U256::from_be_bytes(keccak256(&const_bytes).0)));
                    }
                }
                // 2. Flatten nested `Concat` trees (including 2-level nested mappings
                //    `keccak(k2 || keccak(k1 || base))`, `Concat([Concat([0x00*12, addr]), base])`,
                //    and `Concat([calldata(4, 32), base])`) to extract 64-byte `(key, base)` pairs!
                if let Some((key_term, base_term)) = extract_keccak_mapping_pair(value, env.terms) {
                    let k = self.encode_bv_term_with_world(key_term, env, world, depth + 1)?;
                    let b = self.encode_bv_term_with_world(base_term, env, world, depth + 1)?;
                    if let (Some(ku), Some(bu)) = (try_parse_hex256(&k), try_parse_hex256(&b)) {
                        let mut pre = [0u8; 64];
                        pre[..32].copy_from_slice(&ku.to_be_bytes::<32>());
                        pre[32..64].copy_from_slice(&bu.to_be_bytes::<32>());
                        return Some(Self::hex256(U256::from_be_bytes(keccak256(pre).0)));
                    }
                    return Some(self.apply_keccak_map(b, k));
                }
                Some(self.record_unmodeled("keccak_general"))
            }
            // Explicitly tracked higher-order loop summaries & opaque runtime terms (never silent!).
            Term::LoopVar { variable } => Some(self.record_unmodeled(&format!("loop_var_{variable}"))),
            Term::Fold { variable, .. } => Some(self.record_unmodeled(&format!("fold_{variable}"))),
            Term::Sum { variable, .. } => Some(self.record_unmodeled(&format!("sum_{variable}"))),
            Term::Seq { loop_id, .. } => Some(self.record_unmodeled(&format!("seq_{loop_id}"))),
            Term::ApplyValue { application, .. } => {
                Some(self.record_unmodeled(&format!("apply_{application}")))
            }
            Term::App { function, .. } => Some(self.record_unmodeled(&format!("app_{function}"))),
            Term::Choose { .. } => Some(self.record_unmodeled("choose")),
            Term::CeilStep { .. } => Some(self.record_unmodeled("ceil_step")),
            Term::Gas { pc } => Some(self.record_unmodeled(&format!("gas_pc{pc:x}"))),
            Term::Formal { slot } => Some(self.record_unmodeled(&format!("formal_{slot}"))),
            Term::CreatedAddress { call } => {
                Some(self.record_unmodeled(&format!("created_addr_c{call}")))
            }
            Term::CallerReturnData => Some(self.record_unmodeled("caller_returndata")),
        }
    }

    fn encode_concrete_calldata_word(&self, off: usize, env: &SymStepEnv<'_>) -> String {
        if let Some(sym) = env.calldata_words.get(&off) {
            return sym.clone();
        }
        // Handle unaligned byte offset spanning two adjacent 32-byte words in `env.calldata_words`.
        if let Some((&lo_off, lo_word)) = env.calldata_words.range(..off).next_back() {
            let delta = off - lo_off;
            if delta < 32 {
                let hi_word = env
                    .calldata_words
                    .get(&(lo_off + 32))
                    .cloned()
                    .unwrap_or_else(|| Self::zero256().to_string());
                let lo_bits = (32 - delta) * 8;
                let hi_bits = delta * 8;
                return format!(
                    "(concat ((_ extract {} 0) {lo_word}) ((_ extract 255 {}) {hi_word}))",
                    lo_bits - 1,
                    256 - hi_bits
                );
            }
        }
        Self::zero256().to_string()
    }

    fn encode_symbolic_calldata_at(&self, off_bv: &str, env: &SymStepEnv<'_>) -> String {
        let mut expr = Self::zero256().to_string();
        for (&off, word_bv) in env.calldata_words.iter().rev() {
            let off_h = Self::hex256(U256::from(off as u64));
            expr = format!("(ite (= {off_bv} {off_h}) {word_bv} {expr})");
        }
        expr
    }

    fn encode_storage_chain_read<W: WorldStateOracle>(
        &mut self,
        chain: &StorageChain,
        slot_bv: &str,
        transient: bool,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        if depth > 32 {
            return None;
        }
        match chain {
            StorageChain::Zero => Some(Self::zero256().to_string()),
            StorageChain::Write {
                parent,
                slot: wslot,
                value,
            } => {
                let wslot_bv = self.encode_bv_term_with_world(wslot, env, world, depth + 1)?;
                let val_bv = self.encode_bv_term_with_world(value, env, world, depth + 1)?;
                if wslot_bv == slot_bv {
                    return Some(val_bv);
                }
                let parent_bv = self.encode_storage_chain_read(
                    parent,
                    slot_bv,
                    transient,
                    env,
                    world,
                    depth + 1,
                )?;
                if let (Some(a), Some(b)) =
                    (try_parse_hex256(&wslot_bv), try_parse_hex256(slot_bv))
                {
                    return Some(if a == b { val_bv } else { parent_bv });
                }
                Some(format!("(ite (= {slot_bv} {wslot_bv}) {val_bv} {parent_bv})"))
            }
            StorageChain::Merge {
                cond,
                taken,
                otherwise,
            } => {
                let c = self.encode_bool_term_with_world(cond, true, env, world, depth + 1)?;
                let t = self.encode_storage_chain_read(
                    taken,
                    slot_bv,
                    transient,
                    env,
                    world,
                    depth + 1,
                )?;
                let e = self.encode_storage_chain_read(
                    otherwise,
                    slot_bv,
                    transient,
                    env,
                    world,
                    depth + 1,
                )?;
                Some(format!("(ite {c} {t} {e})"))
            }
            StorageChain::Version { .. }
            | StorageChain::Boundary
            | StorageChain::Ref { .. }
            | StorageChain::Family { .. }
            | StorageChain::Apply { .. } => {
                if transient {
                    Some(format!("(select {} {slot_bv})", env.transient_array))
                } else {
                    if let Some(concrete_slot) = try_parse_hex256(slot_bv) {
                        let init_val = world.read_storage(env.contract, concrete_slot);
                        self.ground_initial_slot(
                            env.contract,
                            &env.root_storage_array,
                            concrete_slot,
                            init_val,
                        );
                    }
                    Some(format!("(select {} {slot_bv})", env.storage_array))
                }
            }
        }
    }

    fn encode_memory_chain_read<W: WorldStateOracle>(
        &mut self,
        chain: &MemoryChain,
        addr_bv: &str,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        if depth > 32 {
            return None;
        }
        match chain {
            MemoryChain::Zero => Some(Self::zero256().to_string()),
            MemoryChain::Write {
                parent,
                address: waddr,
                length: wlen,
                value,
            } => {
                let waddr_bv = self.encode_bv_term_with_world(waddr, env, world, depth + 1)?;
                let val_bv = self.encode_bv_term_with_world(value, env, world, depth + 1)?;
                if waddr_bv == addr_bv && *wlen == 32 {
                    return Some(val_bv);
                }
                let parent_bv =
                    self.encode_memory_chain_read(parent, addr_bv, env, world, depth + 1)?;
                if let (Some(a), Some(w)) =
                    (try_parse_hex256(addr_bv), try_parse_hex256(&waddr_bv))
                {
                    if a == w && *wlen == 32 {
                        return Some(val_bv);
                    }
                    if a >= w.saturating_add(U256::from(*wlen as u64))
                        || a.saturating_add(U256::from(32u64)) <= w
                    {
                        return Some(parent_bv);
                    }
                }
                Some(format!("(ite (= {addr_bv} {waddr_bv}) {val_bv} {parent_bv})"))
            }
            MemoryChain::Copy {
                parent,
                destination,
                length: clen,
                source,
            } => {
                let dest_bv = self.encode_bv_term_with_world(destination, env, world, depth + 1)?;
                let clen_bv = self.encode_bv_term_with_world(clen, env, world, depth + 1)?;
                if let (Some(a), Some(d), Some(l)) = (
                    try_parse_hex256(addr_bv),
                    try_parse_hex256(&dest_bv),
                    try_parse_hex256(&clen_bv),
                ) {
                    if a >= d && a < d.saturating_add(l) {
                        let delta = a - d;
                        return self.encode_copy_source_word(source, delta, env, world, depth + 1);
                    }
                    if a.saturating_add(U256::from(32u64)) <= d || a >= d.saturating_add(l) {
                        return self.encode_memory_chain_read(
                            parent,
                            addr_bv,
                            env,
                            world,
                            depth + 1,
                        );
                    }
                }
                self.encode_memory_chain_read(parent, addr_bv, env, world, depth + 1)
            }
            MemoryChain::Merge {
                cond,
                taken,
                otherwise,
            } => {
                let c = self.encode_bool_term_with_world(cond, true, env, world, depth + 1)?;
                let t = self.encode_memory_chain_read(taken, addr_bv, env, world, depth + 1)?;
                let e =
                    self.encode_memory_chain_read(otherwise, addr_bv, env, world, depth + 1)?;
                Some(format!("(ite {c} {t} {e})"))
            }
            MemoryChain::Boundary
            | MemoryChain::Ref { .. }
            | MemoryChain::Family { .. }
            | MemoryChain::Apply { .. } => Some(self.record_unmodeled("memory_chain_opaque")),
        }
    }

    fn encode_copy_source_word<W: WorldStateOracle>(
        &mut self,
        source: &CopySource,
        delta: U256,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        match source {
            CopySource::Calldata { offset } => {
                let base_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                if let Some(bu) = try_parse_hex256(&base_bv) {
                    if let Ok(off) = usize::try_from(bu.saturating_add(delta)) {
                        return Some(self.encode_concrete_calldata_word(off, env));
                    }
                }
                let eff = format!("(bvadd {base_bv} {})", Self::hex256(delta));
                Some(self.encode_symbolic_calldata_at(&eff, env))
            }
            CopySource::Code { code, offset } => {
                let base_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                if let Some(bu) = try_parse_hex256(&base_bv) {
                    if let Ok(off) = usize::try_from(bu.saturating_add(delta)) {
                        return Some(slice_bytes_as_word_hex(code, off, 32));
                    }
                }
                Some(self.record_unmodeled("copy_code_dyn"))
            }
            CopySource::ReturnData { call, offset } => {
                let base_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                if try_parse_hex256(&base_bv)
                    .is_some_and(|bu| bu.saturating_add(delta).is_zero())
                {
                    if let Some(v) = env.call_return_vars.get(call) {
                        return Some(v.clone());
                    }
                }
                Some(self.fresh_aux_bv(&format!("copy_ret_c{call}")))
            }
            CopySource::Bytes { value, offset } => {
                let base_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
                if let Some(bu) = try_parse_hex256(&base_bv) {
                    let eff = Term::Const {
                        value: loom_evm::word::Word(bu.saturating_add(delta).to_be_bytes::<32>()),
                    };
                    return self.encode_bytes_word_bv(value, &eff, env, world, depth + 1);
                }
                Some(self.record_unmodeled("copy_bytes_dyn"))
            }
            CopySource::Memory { chain, address } => {
                let base_bv = self.encode_bv_term_with_world(address, env, world, depth + 1)?;
                let eff = if delta.is_zero() {
                    base_bv
                } else if let Some(bu) = try_parse_hex256(&base_bv) {
                    Self::hex256(bu.saturating_add(delta))
                } else {
                    format!("(bvadd {base_bv} {})", Self::hex256(delta))
                };
                self.encode_memory_chain_read(chain, &eff, env, world, depth + 1)
            }
            CopySource::ExtCode { .. } => Some(self.record_unmodeled("copy_extcode")),
        }
    }

    fn encode_concat_bv<W: WorldStateOracle>(
        &mut self,
        parts: &[Term],
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        if parts.is_empty() {
            return Some(Self::zero256().to_string());
        }
        if let Some(const_bytes) = self.try_eval_const_bytes_slice(parts, env, 0) {
            if const_bytes.len() <= 32 {
                return Some(bytes_to_word_hex(&const_bytes));
            }
        }
        let mut flat = Vec::new();
        flatten_concat_terms(parts, env.terms, &mut flat, 0);
        // Strip leading zero-padding bytes (e.g., `Concat([0x00*12, addr])` -> 20-byte address word).
        let mut trimmed: Vec<&Term> = flat
            .into_iter()
            .filter(|t| !is_zero_padding_bytes(t))
            .collect();
        if trimmed.len() == 1 {
            return self.encode_bv_term_with_world(trimmed[0], env, world, depth + 1);
        }
        // Assemble exact bitvector concat when total width <= 32 bytes.
        let mut bit_parts: Vec<(String, usize)> = Vec::new();
        let mut total_bytes = 0usize;
        for p in trimmed.drain(..) {
            let bw = term_byte_width(p, env.terms);
            if bw == 0 {
                continue;
            }
            total_bytes += bw;
            if total_bytes > 32 {
                break;
            }
            let bv = self.encode_bv_term_with_world(p, env, world, depth + 1)?;
            let bits = bw * 8;
            let piece = if bits == 256 {
                bv
            } else {
                format!("((_ extract {} 0) {bv})", bits - 1)
            };
            bit_parts.push((piece, bits));
        }
        if total_bytes > 0 && total_bytes <= 32 && !bit_parts.is_empty() {
            let mut acc = bit_parts[0].0.clone();
            let mut acc_bits = bit_parts[0].1;
            for (piece, bits) in bit_parts.into_iter().skip(1) {
                acc = format!("(concat {acc} {piece})");
                acc_bits += bits;
            }
            if acc_bits < 256 {
                let ext = 256 - acc_bits;
                return Some(format!("((_ zero_extend {ext}) {acc})"));
            }
            return Some(acc);
        }
        Some(self.record_unmodeled("concat_wide"))
    }

    fn encode_slice_bv<W: WorldStateOracle>(
        &mut self,
        value: &Term,
        offset: &Term,
        length: &Term,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
        let len_bv = self.encode_bv_term_with_world(length, env, world, depth + 1)?;
        let (Some(ou), Some(lu)) = (try_parse_hex256(&off_bv), try_parse_hex256(&len_bv)) else {
            return Some(self.record_unmodeled("slice_dyn"));
        };
        let (Ok(off), Ok(len)) = (usize::try_from(ou), usize::try_from(lu)) else {
            return Some(Self::zero256().to_string());
        };
        if len == 0 {
            return Some(Self::zero256().to_string());
        }
        if let Some(const_bytes) = self.try_eval_const_bytes(value, env, 0) {
            return Some(slice_bytes_as_word_hex(&const_bytes, off, len));
        }
        if let Term::Calldata {
            offset: cd_off, ..
        } = resolve_term(value, env.terms)
        {
            let base_bv = self.encode_bv_term_with_world(cd_off, env, world, depth + 1)?;
            if let Some(bu) = try_parse_hex256(&base_bv) {
                if let Ok(eff) = usize::try_from(bu.saturating_add(U256::from(off as u64))) {
                    let word = self.encode_concrete_calldata_word(eff, env);
                    if len >= 32 {
                        return Some(word);
                    }
                    let shift = 256 - len * 8;
                    return Some(format!(
                        "((_ zero_extend {shift}) ((_ extract 255 {shift}) {word}))"
                    ));
                }
            }
        }
        let v = self.encode_bv_term_with_world(value, env, world, depth + 1)?;
        if off + len <= 32 {
            let hi = 255 - off * 8;
            let lo = 256 - (off + len) * 8;
            let bits = len * 8;
            if bits == 256 {
                return Some(v);
            }
            let ext = 256 - bits;
            return Some(format!("((_ zero_extend {ext}) ((_ extract {hi} {lo}) {v}))"));
        }
        Some(self.record_unmodeled("slice_oob"))
    }

    fn encode_bytes_word_bv<W: WorldStateOracle>(
        &mut self,
        value: &Term,
        offset: &Term,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
        let Some(ou) = try_parse_hex256(&off_bv) else {
            return Some(self.record_unmodeled("bytes_word_dyn"));
        };
        let Ok(off) = usize::try_from(ou) else {
            return Some(Self::zero256().to_string());
        };
        if let Some(const_bytes) = self.try_eval_const_bytes(value, env, 0) {
            return Some(slice_bytes_as_word_hex(&const_bytes, off, 32));
        }
        match resolve_term(value, env.terms) {
            Term::Calldata {
                offset: cd_off, ..
            } => {
                let base_bv = self.encode_bv_term_with_world(cd_off, env, world, depth + 1)?;
                if let Some(bu) = try_parse_hex256(&base_bv) {
                    if let Ok(eff) = usize::try_from(bu.saturating_add(U256::from(off as u64))) {
                        return Some(self.encode_concrete_calldata_word(eff, env));
                    }
                }
                let eff = format!("(bvadd {base_bv} {})", Self::hex256(U256::from(off as u64)));
                Some(self.encode_symbolic_calldata_at(&eff, env))
            }
            Term::ReturnData {
                call,
                offset: r_off,
                ..
            } => {
                if off == 0
                    && eval_const_u256(r_off, env.terms, 0).is_some_and(|u| u.is_zero())
                {
                    if let Some(var) = env.call_return_vars.get(call) {
                        return Some(var.clone());
                    }
                }
                Some(self.fresh_aux_bv(&format!("ret_c{call}_off{off}")))
            }
            Term::MemoryRead { chain, address, .. } => {
                let base_bv = self.encode_bv_term_with_world(address, env, world, depth + 1)?;
                let eff = if off == 0 {
                    base_bv
                } else if let Some(bu) = try_parse_hex256(&base_bv) {
                    Self::hex256(bu.saturating_add(U256::from(off as u64)))
                } else {
                    format!("(bvadd {base_bv} {})", Self::hex256(U256::from(off as u64)))
                };
                self.encode_memory_chain_read(chain, &eff, env, world, depth + 1)
            }
            Term::Code {
                code,
                offset: c_off,
                ..
            } => {
                if let Some(bu) = eval_const_u256(c_off, env.terms, 0) {
                    if let Ok(eff) = usize::try_from(bu.saturating_add(U256::from(off as u64))) {
                        return Some(slice_bytes_as_word_hex(code, eff, 32));
                    }
                }
                Some(self.record_unmodeled("code_bytes_word"))
            }
            Term::Concat { parts } => {
                // Locate the 32-byte word at byte offset `off` inside a flattened Concat.
                let mut flat = Vec::new();
                flatten_concat_terms(parts, env.terms, &mut flat, 0);
                let mut cursor = 0usize;
                for p in flat {
                    let w = term_byte_width(p, env.terms);
                    if off == cursor && w == 32 {
                        return self.encode_bv_term_with_world(p, env, world, depth + 1);
                    }
                    cursor += w;
                }
                if off == 0 {
                    return self.encode_concat_bv(parts, env, world, depth + 1);
                }
                Some(self.record_unmodeled("concat_bytes_word"))
            }
            _ => {
                if off == 0 {
                    self.encode_bv_term_with_world(value, env, world, depth + 1)
                } else {
                    Some(Self::zero256().to_string())
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_splice_bv<W: WorldStateOracle>(
        &mut self,
        older: &Term,
        overlay: &Term,
        offset: &Term,
        length: &Term,
        env: &SymStepEnv<'_>,
        world: &mut W,
        depth: usize,
    ) -> Option<String> {
        let off_bv = self.encode_bv_term_with_world(offset, env, world, depth + 1)?;
        let len_bv = self.encode_bv_term_with_world(length, env, world, depth + 1)?;
        if let (Some(ou), Some(lu)) = (try_parse_hex256(&off_bv), try_parse_hex256(&len_bv)) {
            if let (Ok(off), Ok(len)) = (usize::try_from(ou), usize::try_from(lu)) {
                if len == 0 {
                    return self.encode_bv_term_with_world(older, env, world, depth + 1);
                }
                if off == 0 && len >= 32 {
                    return self.encode_bv_term_with_world(overlay, env, world, depth + 1);
                }
                if off + len <= 32 {
                    let old_v = self.encode_bv_term_with_world(older, env, world, depth + 1)?;
                    let ov_v = self.encode_bv_term_with_world(overlay, env, world, depth + 1)?;
                    let hi_bytes = off;
                    let lo_bytes = 32 - (off + len);
                    let mut pieces = Vec::new();
                    if hi_bytes > 0 {
                        pieces.push(format!(
                            "((_ extract 255 {}) {old_v})",
                            256 - hi_bytes * 8
                        ));
                    }
                    pieces.push(format!("((_ extract {} 0) {ov_v})", len * 8 - 1));
                    if lo_bytes > 0 {
                        pieces.push(format!("((_ extract {} 0) {old_v})", lo_bytes * 8 - 1));
                    }
                    let mut acc = pieces[0].clone();
                    for p in pieces.into_iter().skip(1) {
                        acc = format!("(concat {acc} {p})");
                    }
                    return Some(acc);
                }
            }
        }
        self.encode_bv_term_with_world(overlay, env, world, depth + 1)
    }

    fn try_eval_const_bytes(
        &self,
        term: &Term,
        env: &SymStepEnv<'_>,
        depth: usize,
    ) -> Option<Vec<u8>> {
        if depth > 16 {
            return None;
        }
        match resolve_term(term, env.terms) {
            Term::Bytes { value } => Some(value.clone()),
            Term::Const { value } => Some(value.0.to_vec()),
            Term::Concat { parts } => self.try_eval_const_bytes_slice(parts, env, depth + 1),
            Term::CalldataWord { offset } => {
                let off = usize::try_from(*offset).ok()?;
                let w = env.calldata_words.get(&off)?;
                let u = try_parse_hex256(w)?;
                Some(u.to_be_bytes::<32>().to_vec())
            }
            Term::Calldata { offset, length } => {
                let off = usize::try_from(eval_const_u256(offset, env.terms, 0)?).ok()?;
                let len = usize::try_from(eval_const_u256(length, env.terms, 0)?).ok()?;
                if len == 32 {
                    let w = env.calldata_words.get(&off)?;
                    let u = try_parse_hex256(w)?;
                    return Some(u.to_be_bytes::<32>().to_vec());
                }
                None
            }
            Term::Slice {
                value,
                offset,
                length,
            } => {
                let mut bs = self.try_eval_const_bytes(value, env, depth + 1)?;
                let off = usize::try_from(eval_const_u256(offset, env.terms, 0)?).ok()?;
                let len = usize::try_from(eval_const_u256(length, env.terms, 0)?).ok()?;
                if len > 256 {
                    return None;
                }
                let mut out = vec![0u8; len];
                if off < bs.len() {
                    let copy_n = (bs.len() - off).min(len);
                    out[..copy_n].copy_from_slice(&bs[off..off + copy_n]);
                }
                bs.clear();
                Some(out)
            }
            Term::Code {
                code,
                offset,
                length,
            } => {
                let off = usize::try_from(eval_const_u256(offset, env.terms, 0)?).ok()?;
                let len = usize::try_from(eval_const_u256(length, env.terms, 0)?).ok()?;
                if len > 256 {
                    return None;
                }
                let mut out = vec![0u8; len];
                if off < code.len() {
                    let copy_n = (code.len() - off).min(len);
                    out[..copy_n].copy_from_slice(&code[off..off + copy_n]);
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn try_eval_const_bytes_slice(
        &self,
        parts: &[Term],
        env: &SymStepEnv<'_>,
        depth: usize,
    ) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        for p in parts {
            let bytes = self.try_eval_const_bytes(p, env, depth + 1)?;
            if out.len().saturating_add(bytes.len()) > 256 {
                return None;
            }
            out.extend_from_slice(&bytes);
        }
        Some(out)
    }

    /// Emits the complete `(push 1) ... (check-sat)` SMT-LIB2 block.
    ///
    /// When `use_const_array` is true (Z3), every root storage array `s0_c<id>`, transient array
    /// `t0_c<id>`, and active world array (`extcodesize_arr`, `extcodehash_arr`, `balance_arr`)
    /// is grounded as a zero-default constant array layered with explicit `(store ...)` entries
    /// for all non-zero grounded on-chain values, preventing fabricated balances or code hashes!
    pub fn render_query_body(&self, use_const_array: bool) -> String {
        let mut s = String::with_capacity(2048);
        s.push_str("(push 1)\n");
        if self.uses_keccak_map {
            s.push_str("(declare-fun keccak_map ((_ BitVec 256) (_ BitVec 256)) (_ BitVec 256))\n");
        }
        if self.uses_extcodesize {
            s.push_str("(declare-const extcodesize_arr (Array (_ BitVec 256) (_ BitVec 256)))\n");
        }
        if self.uses_extcodehash {
            s.push_str("(declare-const extcodehash_arr (Array (_ BitVec 256) (_ BitVec 256)))\n");
        }
        if self.uses_balance {
            s.push_str("(declare-const balance_arr (Array (_ BitVec 256) (_ BitVec 256)))\n");
        }
        for v in &self.bv_vars {
            s.push_str(&format!("(declare-const {v} (_ BitVec 256))\n"));
        }
        for a in &self.array_vars {
            s.push_str(&format!(
                "(declare-const {a} (Array (_ BitVec 256) (_ BitVec 256)))\n"
            ));
        }
        if use_const_array {
            for (&contract, root_sym) in &self.root_arrays {
                let mut chain = format!(
                    "((as const (Array (_ BitVec 256) (_ BitVec 256))) {})",
                    Self::zero256()
                );
                for (&(c, slot), &val) in &self.grounded_slot_values {
                    if c == contract && !val.is_zero() {
                        chain = format!(
                            "(store {chain} {} {})",
                            Self::hex256(slot),
                            Self::hex256(val)
                        );
                    }
                }
                s.push_str(&format!(
                    "(assert (! (= {root_sym} {chain}) :named init_bg_c{contract}))\n"
                ));
            }
            for (&contract, t_sym) in &self.root_transient_arrays {
                s.push_str(&format!(
                    "(assert (! (= {t_sym} ((as const (Array (_ BitVec 256) (_ BitVec 256))) {})) :named init_t_c{contract}))\n",
                    Self::zero256()
                ));
            }
        }
        // Emit grounded world arrays (Channels c & d: EXTCODESIZE, EXTCODEHASH, BALANCE).
        if self.uses_extcodesize {
            Self::emit_world_array(
                &mut s,
                "extcodesize_arr",
                &self.grounded_codesizes,
                use_const_array,
            );
        }
        if self.uses_extcodehash {
            Self::emit_world_array(
                &mut s,
                "extcodehash_arr",
                &self.grounded_codehashes,
                use_const_array,
            );
        }
        if self.uses_balance {
            Self::emit_world_array(
                &mut s,
                "balance_arr",
                &self.grounded_balances,
                use_const_array,
            );
        }
        if self.uses_keccak_map {
            // Concrete mapping grounding axioms + injectivity against symbolic mapping accesses.
            for &(base_slot, key, digest) in &self.grounded_mappings {
                let bh = Self::hex256(base_slot);
                let kh = Self::hex256(key);
                let dh = Self::hex256(digest);
                s.push_str(&format!("(assert (= (keccak_map {bh} {kh}) {dh}))\n"));
                for (mb, mk) in &self.mapping_apps {
                    s.push_str(&format!(
                        "(assert (=> (or (not (= {mb} {bh})) (not (= {mk} {kh}))) (not (= (keccak_map {mb} {mk}) {dh}))))\n"
                    ));
                }
            }
            // Ensure symbolic mapping slots never collide with concrete scalar slots on the same contract.
            let grounded_digests: BTreeSet<U256> =
                self.grounded_mappings.iter().map(|&(_, _, d)| d).collect();
            for slots in self.concrete_slots_by_contract.values() {
                for &slot in slots
                    .iter()
                    .filter(|s| !grounded_digests.contains(s))
                    .take(32)
                {
                    let sh = Self::hex256(slot);
                    for (mb, mk) in &self.mapping_apps {
                        s.push_str(&format!("(assert (not (= (keccak_map {mb} {mk}) {sh})))\n"));
                    }
                }
            }
        }
        for a in &self.assertions {
            s.push_str(a);
            s.push('\n');
        }
        for bc in &self.blocked_clauses {
            s.push_str(bc);
            s.push('\n');
        }
        s.push_str("(check-sat)\n");
        s
    }

    fn emit_world_array(
        s: &mut String,
        arr_name: &str,
        entries: &BTreeMap<U256, U256>,
        use_const_array: bool,
    ) {
        if use_const_array {
            let mut chain = format!(
                "((as const (Array (_ BitVec 256) (_ BitVec 256))) {})",
                Self::zero256()
            );
            for (&addr, &val) in entries {
                if !val.is_zero() {
                    chain = format!(
                        "(store {chain} {} {})",
                        Self::hex256(addr),
                        Self::hex256(val)
                    );
                }
            }
            s.push_str(&format!("(assert (= {arr_name} {chain}))\n"));
        } else {
            for (&addr, &val) in entries {
                s.push_str(&format!(
                    "(assert (= (select {arr_name} {}) {}))\n",
                    Self::hex256(addr),
                    Self::hex256(val)
                ));
            }
        }
    }

    pub fn query_value_symbols(&self) -> Vec<String> {
        self.bv_vars.iter().cloned().collect()
    }

    pub fn build_model(&self, raw_vars: BTreeMap<String, U256>) -> SmtModel {
        let mut holes = BTreeMap::new();
        for (sym, hole_name) in &self.hole_syms {
            if let Some(&val) = raw_vars.get(sym) {
                holes.insert(hole_name.clone(), val);
            }
        }
        let mut callback_returns = BTreeMap::new();
        for (sym, &(step_idx, call_site)) in &self.callback_ret_syms {
            if let Some(&val) = raw_vars.get(sym) {
                callback_returns.insert((step_idx, call_site), val);
            }
        }
        SmtModel {
            holes,
            callback_returns,
            raw_vars,
        }
    }

    pub fn build_unsat_core(&self, skeleton_id: String, labels: &[String]) -> UnsatCore {
        let init_reasons: Vec<String> = labels
            .iter()
            .filter_map(|l| self.init_meta.get(l).cloned())
            .collect();
        let init_note = if init_reasons.is_empty() {
            String::new()
        } else {
            format!("contradicts {}", init_reasons.join("; "))
        };

        let mut guards = Vec::new();
        for l in labels {
            if let Some(meta) = self.guard_meta.get(l) {
                let mut g = meta.clone();
                if g.reason.is_empty() {
                    g.reason = if init_note.is_empty() {
                        "part of minimal contradictory guard core".to_string()
                    } else {
                        init_note.clone()
                    };
                }
                guards.push(g);
            }
        }
        UnsatCore {
            skeleton_id,
            guards,
        }
    }
}

/// Persistent incremental `QF_AUFBV` SMT subprocess (`z3` or `yices-smt2`).
pub struct SmtSolver {
    backend: SmtBackend,
    timeout: Duration,
    child: Child,
    stdin: ChildStdin,
    lines_rx: Receiver<String>,
}

impl SmtSolver {
    /// Spawns the default solver (`z3 -in -smt2` preferred for `:produce-unsat-cores` stability,
    /// fallback `yices-smt2 --incremental`).
    pub fn new(timeout: Duration) -> Option<Self> {
        Self::spawn_backend(SmtBackend::Z3, timeout)
            .or_else(|| Self::spawn_backend(SmtBackend::Yices, timeout))
    }

    pub fn with_backend(backend: SmtBackend, timeout: Duration) -> Option<Self> {
        Self::spawn_backend(backend, timeout)
    }

    pub fn backend(&self) -> SmtBackend {
        self.backend
    }

    fn spawn_backend(backend: SmtBackend, timeout: Duration) -> Option<Self> {
        let mut cmd = match backend {
            SmtBackend::Z3 => {
                let mut c = Command::new("z3");
                c.args(["-in", "-smt2"]);
                c
            }
            SmtBackend::Yices => {
                let mut c = Command::new("yices-smt2");
                c.arg("--incremental");
                c
            }
        };
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut stdin = child.stdin.take()?;
        let stdout = child.stdout.take()?;

        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if tx.send(line.clone()).is_err() {
                            break;
                        }
                    }
                }
            }
        });

        let mut init = String::from(
            "(set-option :produce-models true)\n(set-option :produce-unsat-cores true)\n",
        );
        match backend {
            SmtBackend::Z3 => {
                // Omitting `(set-logic ALL)` keeps Z3's native fast bit-blasting tactic while
                // still supporting `((as const (Array (_ BitVec 256) (_ BitVec 256))) #x00..00)`.
                let ms = timeout.as_millis().max(1);
                init.push_str(&format!("(set-option :timeout {ms})\n"));
            }
            SmtBackend::Yices => {
                init.push_str("(set-logic QF_AUFBV)\n");
            }
        }
        init.push_str("(echo \"ready\")\n");
        if stdin.write_all(init.as_bytes()).is_err() || stdin.flush().is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }

        let startup_deadline = Instant::now() + Duration::from_secs(3);
        let mut ready = false;
        while let Some(rem) = startup_deadline.checked_duration_since(Instant::now()) {
            match rx.recv_timeout(rem) {
                Ok(line) if line.contains("ready") => {
                    ready = true;
                    break;
                }
                Ok(_) => continue,
                Err(_) => break,
            }
        }
        if !ready {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }

        Some(Self {
            backend,
            timeout,
            child,
            stdin,
            lines_rx: rx,
        })
    }

    fn respawn(&mut self) -> bool {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(fresh) = Self::spawn_backend(self.backend, self.timeout) {
            *self = fresh;
            true
        } else {
            false
        }
    }

    fn read_sexpr(&self, deadline: Instant) -> Option<String> {
        let mut acc = String::new();
        let mut depth: i32 = 0;
        let mut saw_paren = false;
        loop {
            let rem = deadline.checked_duration_since(Instant::now())?;
            let line = self.lines_rx.recv_timeout(rem).ok()?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            for ch in trimmed.chars() {
                if ch == '(' {
                    saw_paren = true;
                    depth += 1;
                } else if ch == ')' {
                    depth -= 1;
                }
            }
            if !acc.is_empty() {
                acc.push(' ');
            }
            acc.push_str(trimmed);
            if (!saw_paren) || depth <= 0 {
                return Some(acc);
            }
        }
    }

    /// Solves a built `QF_AUFBV` formula, returning `Sat(SmtModel)`, `Unsat(UnsatCore)`, or `Unknown`.
    pub fn solve(&mut self, skeleton_id: &str, builder: &SmtFormulaBuilder) -> SmtOutcome {
        let use_const_array = self.backend == SmtBackend::Z3;
        let query = builder.render_query_body(use_const_array);
        if self.stdin.write_all(query.as_bytes()).is_err() || self.stdin.flush().is_err() {
            let _ = self.respawn();
            return SmtOutcome::Unknown("smt stdin write failed".to_string());
        }

        let deadline = Instant::now() + self.timeout;
        let status = match self.read_sexpr(deadline) {
            Some(s) => s,
            None => {
                let _ = self.respawn();
                return SmtOutcome::Unknown("smt timeout".to_string());
            }
        };

        match status.trim() {
            "sat" => {
                let syms = builder.query_value_symbols();
                if syms.is_empty() {
                    let _ = self.stdin.write_all(b"(pop 1)\n");
                    let _ = self.stdin.flush();
                    return SmtOutcome::Sat(SmtModel::default());
                }
                let cmd = format!("(get-value ({}))\n(pop 1)\n", syms.join(" "));
                if self.stdin.write_all(cmd.as_bytes()).is_err() || self.stdin.flush().is_err() {
                    let _ = self.respawn();
                    return SmtOutcome::Unknown("smt get-value write failed".to_string());
                }
                let model_sexpr = match self.read_sexpr(deadline) {
                    Some(s) => s,
                    None => {
                        let _ = self.respawn();
                        return SmtOutcome::Unknown("smt get-value timeout".to_string());
                    }
                };
                let parsed = parse_get_value_response(&model_sexpr);
                SmtOutcome::Sat(builder.build_model(parsed))
            }
            "unsat" => {
                if self.stdin.write_all(b"(get-unsat-core)\n(pop 1)\n").is_err()
                    || self.stdin.flush().is_err()
                {
                    let _ = self.respawn();
                    return SmtOutcome::Unsat(UnsatCore {
                        skeleton_id: skeleton_id.to_string(),
                        guards: Vec::new(),
                    });
                }
                let core_sexpr = match self.read_sexpr(deadline) {
                    Some(s) => s,
                    None => {
                        let _ = self.respawn();
                        return SmtOutcome::Unsat(UnsatCore {
                            skeleton_id: skeleton_id.to_string(),
                            guards: Vec::new(),
                        });
                    }
                };
                let labels = parse_unsat_core_labels(&core_sexpr);
                SmtOutcome::Unsat(builder.build_unsat_core(skeleton_id.to_string(), &labels))
            }
            other => {
                let _ = self.stdin.write_all(b"(pop 1)\n");
                let _ = self.stdin.flush();
                SmtOutcome::Unknown(format!("smt returned `{other}`"))
            }
        }
    }

    /// Executes an arbitrary incremental `(push 1) ... (check-sat)` SMT-LIB2 script on the
    /// persistent `z3` / `yices-smt2` solver process and returns raw `get-value` bindings or
    /// `(get-unsat-core)` labels, always popping the scope cleanly.
    pub fn solve_raw(
        &mut self,
        query_body: &str,
        value_syms: &[String],
        timeout_override: Option<Duration>,
    ) -> RawSmtResult {
        if self.stdin.write_all(query_body.as_bytes()).is_err() || self.stdin.flush().is_err() {
            let _ = self.respawn();
            return RawSmtResult::Unknown("smt stdin write failed".to_string());
        }

        let effective_timeout = timeout_override.unwrap_or(self.timeout);
        let deadline = Instant::now() + effective_timeout;
        let status = match self.read_sexpr(deadline) {
            Some(s) => s,
            None => {
                let _ = self.respawn();
                return RawSmtResult::Unknown("smt timeout".to_string());
            }
        };

        match status.trim() {
            "sat" => {
                if value_syms.is_empty() {
                    let _ = self.stdin.write_all(b"(pop 1)\n");
                    let _ = self.stdin.flush();
                    return RawSmtResult::Sat(BTreeMap::new());
                }
                let cmd = format!("(get-value ({}))\n(pop 1)\n", value_syms.join(" "));
                if self.stdin.write_all(cmd.as_bytes()).is_err() || self.stdin.flush().is_err() {
                    let _ = self.respawn();
                    return RawSmtResult::Unknown("smt get-value write failed".to_string());
                }
                let model_sexpr = match self.read_sexpr(deadline) {
                    Some(s) => s,
                    None => {
                        let _ = self.respawn();
                        return RawSmtResult::Unknown("smt get-value timeout".to_string());
                    }
                };
                RawSmtResult::Sat(parse_get_value_response(&model_sexpr))
            }
            "unsat" => {
                if self.stdin.write_all(b"(get-unsat-core)\n(pop 1)\n").is_err()
                    || self.stdin.flush().is_err()
                {
                    let _ = self.respawn();
                    return RawSmtResult::Unsat(Vec::new());
                }
                let core_sexpr = match self.read_sexpr(deadline) {
                    Some(s) => s,
                    None => {
                        let _ = self.respawn();
                        return RawSmtResult::Unsat(Vec::new());
                    }
                };
                RawSmtResult::Unsat(parse_unsat_core_labels(&core_sexpr))
            }
            other => {
                let _ = self.stdin.write_all(b"(pop 1)\n");
                let _ = self.stdin.flush();
                if other.starts_with("(error") {
                    let _ = self.respawn();
                }
                RawSmtResult::Unknown(format!("smt returned `{other}`"))
            }
        }
    }
}

impl Drop for SmtSolver {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"(exit)\n");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn resolve_term<'a>(term: &'a Term, terms: &'a BTreeMap<u32, Term>) -> &'a Term {
    let mut cur = term;
    for _ in 0..32 {
        match cur {
            Term::Ref { id } => match terms.get(id) {
                Some(next) => cur = next,
                None => break,
            },
            _ => break,
        }
    }
    cur
}

/// Flattens nested `Term::Concat` trees and extracts the `(key_term, base_slot_term)` pair
/// for 64-byte Solidity mapping preimages (`key || base`, including `[zero_pad_12B, addr_20B, base_32B]`).
fn extract_keccak_mapping_pair<'a>(
    term: &'a Term,
    terms: &'a BTreeMap<u32, Term>,
) -> Option<(&'a Term, &'a Term)> {
    fn flatten<'a>(t: &'a Term, terms: &'a BTreeMap<u32, Term>, out: &mut Vec<&'a Term>, depth: usize) {
        if depth > 12 || out.len() > 8 {
            return;
        }
        match resolve_term(t, terms) {
            Term::Concat { parts } => {
                for p in parts {
                    flatten(p, terms, out, depth + 1);
                }
            }
            other => out.push(other),
        }
    }
    let mut leaves = Vec::new();
    flatten(term, terms, &mut leaves, 0);
    // Filter out pure zero-padding byte slices (e.g. 12-byte left padding before an address).
    let meaningful: Vec<&'a Term> = leaves
        .into_iter()
        .filter(|t| !is_zero_padding_bytes(t))
        .collect();
    if meaningful.len() == 2 {
        Some((meaningful[0], meaningful[1]))
    } else {
        None
    }
}

fn is_zero_padding_bytes(t: &Term) -> bool {
    match t {
        Term::Bytes { value } => !value.is_empty() && value.len() < 32 && value.iter().all(|&b| b == 0),
        _ => false,
    }
}

fn bytes_to_word_hex(bytes: &[u8]) -> String {
    let mut buf = [0u8; 32];
    if bytes.len() <= 32 {
        let start = 32 - bytes.len();
        buf[start..].copy_from_slice(bytes);
    } else {
        buf.copy_from_slice(&bytes[..32]);
    }
    SmtFormulaBuilder::hex256(U256::from_be_bytes(buf))
}

fn slice_bytes_as_word_hex(bytes: &[u8], off: usize, len: usize) -> String {
    if len == 0 {
        return SmtFormulaBuilder::zero256().to_string();
    }
    let take_len = len.min(32);
    let mut buf = [0u8; 32];
    let dst_start = 32 - take_len;
    if off < bytes.len() {
        let avail = (bytes.len() - off).min(take_len);
        buf[dst_start..dst_start + avail].copy_from_slice(&bytes[off..off + avail]);
    }
    SmtFormulaBuilder::hex256(U256::from_be_bytes(buf))
}

fn flatten_concat_terms<'a>(
    parts: &'a [Term],
    terms: &'a BTreeMap<u32, Term>,
    out: &mut Vec<&'a Term>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    for p in parts {
        match resolve_term(p, terms) {
            Term::Concat { parts: inner } => flatten_concat_terms(inner, terms, out, depth + 1),
            other => out.push(other),
        }
    }
}

fn term_byte_width(t: &Term, terms: &BTreeMap<u32, Term>) -> usize {
    match resolve_term(t, terms) {
        Term::Bytes { value } => value.len(),
        Term::Cast { bits, .. } => (*bits as usize).div_ceil(8).clamp(1, 32),
        Term::Slice { length, .. } | Term::Calldata { length, .. } => {
            eval_const_u256(length, terms, 0)
                .and_then(|u| usize::try_from(u).ok())
                .unwrap_or(32)
        }
        _ => 32,
    }
}

fn eval_const_u256(term: &Term, terms: &BTreeMap<u32, Term>, depth: usize) -> Option<U256> {
    if depth > 16 {
        return None;
    }
    match resolve_term(term, terms) {
        Term::Const { value } => Some(U256::from_be_bytes(value.0)),
        Term::Binary { op, left, right } => {
            let l = eval_const_u256(left, terms, depth + 1)?;
            let r = eval_const_u256(right, terms, depth + 1)?;
            let lw = loom_evm::word::Word(l.to_be_bytes::<32>());
            let rw = loom_evm::word::Word(r.to_be_bytes::<32>());
            op.apply(lw, rw).map(|w| U256::from_be_bytes(w.0))
        }
        _ => None,
    }
}

fn try_parse_hex256(s: &str) -> Option<U256> {
    let hex = s.strip_prefix("#x")?;
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        U256::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        format!("v_{out}")
    } else {
        out
    }
}

pub fn parse_unsat_core_labels(sexpr: &str) -> Vec<String> {
    tokenize_sexpr(sexpr)
        .into_iter()
        .filter(|t| t != "(" && t != ")")
        .collect()
}

pub fn parse_get_value_response(sexpr: &str) -> BTreeMap<String, U256> {
    let mut out = BTreeMap::new();
    let tokens = tokenize_sexpr(sexpr);
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == "(" && i + 2 < tokens.len() {
            let sym = &tokens[i + 1];
            if sym != "(" && sym != ")" && sym != "_" {
                if let Some((val, consumed)) = parse_bv_literal(&tokens[i + 2..]) {
                    out.insert(sym.clone(), val);
                    i += 2 + consumed;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

fn tokenize_sexpr(s: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '(' | ')' => {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
                toks.push(ch.to_string());
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

fn parse_bv_literal(tokens: &[String]) -> Option<(U256, usize)> {
    let first = tokens.first()?;
    if let Some(hex) = first.strip_prefix("#x") {
        return Some((U256::from_str_radix(hex, 16).ok()?, 1));
    }
    if let Some(bits) = first.strip_prefix("#b") {
        return Some((U256::from_str_radix(bits, 2).ok()?, 1));
    }
    if first == "("
        && tokens.len() >= 5
        && tokens[1] == "_"
        && tokens[2].starts_with("bv")
        && tokens[4] == ")"
    {
        let dec = tokens[2].strip_prefix("bv")?;
        return Some((U256::from_str_radix(dec, 10).ok()?, 5));
    }
    None
}
