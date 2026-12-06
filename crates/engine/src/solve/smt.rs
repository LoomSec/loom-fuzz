//! Stage C: Incremental `QF_BV` Exact SMT Solver over `loom_evm::term::Term`.
//!
//! Translates 256-bit EVM path constraints into exact SMT-LIB2 `QF_BV` bitvector
//! formulas and queries a persistent incremental subprocess (`yices-smt2 --incremental`
//! preferred, fallback `z3 -in -smt2`) using `(push 1)` / `(check-sat)` / `(get-value ...)`
//! / `(pop 1)` with a strict wall-clock per-query timeout (default `150ms`).
//!
//! Invoked ONLY when Stage A (`ReducedProduct` + Hensel) and Stage B (Taint-Jacobian
//! discrete secant) stall on coupled multi-variable 256-bit constraints. Gracefully
//! degrades to a zero-overhead no-op if no solver binary is installed on `PATH`.

use alloy_primitives::U256;
use loom_evm::term::model::{BinaryOp, Term, UnaryOp};
use loom_evm::term::InputKind;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use crate::solve::algebraic::{eval_concolic, Assignment, ConcolicEnv};

/// Default strict per-query timeout for Stage C SMT solving.
pub const DEFAULT_SMT_TIMEOUT: Duration = Duration::from_millis(150);

/// Detected SMT-LIB2 solver backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmtBackend {
    Yices,
    Z3,
}

/// One boolean path constraint (`cond == want_true`) submitted to Stage C.
#[derive(Clone, Copy, Debug)]
pub struct SmtConstraint<'a> {
    pub cond: &'a Term,
    pub want_true: bool,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum SmtVar {
    CalldataWord(usize),
    CallValue,
}

impl SmtVar {
    fn symbol(self) -> String {
        match self {
            Self::CalldataWord(off) => format!("cd_{off}"),
            Self::CallValue => "msg_value".to_string(),
        }
    }
}

struct SmtEncoder<'a> {
    terms: &'a BTreeMap<u32, Term>,
    env: &'a ConcolicEnv,
    vars: BTreeMap<String, SmtVar>,
}

impl<'a> SmtEncoder<'a> {
    fn new(terms: &'a BTreeMap<u32, Term>, env: &'a ConcolicEnv) -> Self {
        Self {
            terms,
            env,
            vars: BTreeMap::new(),
        }
    }

    fn resolve(&self, term: &'a Term) -> &'a Term {
        let mut cur = term;
        for _ in 0..32 {
            match cur {
                Term::Ref { id } => match self.terms.get(id) {
                    Some(next) => cur = next,
                    None => break,
                },
                _ => break,
            }
        }
        cur
    }

    fn hex256(v: U256) -> String {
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

    fn zero256() -> &'static str {
        "#x0000000000000000000000000000000000000000000000000000000000000000"
    }

    fn one256() -> &'static str {
        "#x0000000000000000000000000000000000000000000000000000000000000001"
    }

    fn encode_bool(&mut self, term: &'a Term, want_true: bool, depth: usize) -> Option<String> {
        if depth > 28 {
            return None;
        }
        match self.resolve(term) {
            Term::Unary {
                op: UnaryOp::IsZero,
                value,
            } => self.encode_bool(value, !want_true, depth + 1),
            Term::Unary {
                op: UnaryOp::NonZero,
                value,
            } => self.encode_bool(value, want_true, depth + 1),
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
                let l = self.encode_bv(left, depth + 1)?;
                let r = self.encode_bv(right, depth + 1)?;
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
                let bv = self.encode_bv(term, depth + 1)?;
                if want_true {
                    Some(format!("(not (= {bv} {}))", Self::zero256()))
                } else {
                    Some(format!("(= {bv} {})", Self::zero256()))
                }
            }
        }
    }

    fn encode_bv(&mut self, term: &'a Term, depth: usize) -> Option<String> {
        if depth > 28 {
            return None;
        }
        match self.resolve(term) {
            Term::Const { value } => Some(Self::hex256(U256::from_be_bytes(value.0))),
            Term::CalldataWord { offset } => {
                let off = usize::try_from(*offset).ok()?;
                if off > 4096 {
                    return None;
                }
                let var = SmtVar::CalldataWord(off);
                let sym = var.symbol();
                self.vars.insert(sym.clone(), var);
                Some(sym)
            }
            Term::CalldataAt { offset } => {
                let off_u = eval_concolic(offset, self.terms, self.env, 0)?;
                let off = usize::try_from(off_u).ok()?;
                if off > 4096 {
                    return None;
                }
                let var = SmtVar::CalldataWord(off);
                let sym = var.symbol();
                self.vars.insert(sym.clone(), var);
                Some(sym)
            }
            Term::CallValue => {
                let var = SmtVar::CallValue;
                let sym = var.symbol();
                self.vars.insert(sym.clone(), var);
                Some(sym)
            }
            Term::Caller | Term::Origin => Some(Self::hex256(U256::from_be_slice(
                self.env.caller.as_slice(),
            ))),
            Term::CalldataSize => Some(Self::hex256(U256::from(self.env.calldata.len() as u64))),
            Term::Env { kind, .. } => match kind {
                InputKind::Timestamp => Some(Self::hex256(self.env.timestamp)),
                InputKind::Number => Some(Self::hex256(self.env.block_number)),
                InputKind::Address => Some(Self::hex256(U256::from_be_slice(
                    self.env.this_addr.as_slice(),
                ))),
                InputKind::Caller | InputKind::Origin => Some(Self::hex256(U256::from_be_slice(
                    self.env.caller.as_slice(),
                ))),
                InputKind::CallValue => {
                    let var = SmtVar::CallValue;
                    let sym = var.symbol();
                    self.vars.insert(sym.clone(), var);
                    Some(sym)
                }
                _ => None,
            },
            Term::Storage { slot, .. } => {
                let s = eval_concolic(slot, self.terms, self.env, 0)?;
                let v = self.env.storage.get(&s).copied().unwrap_or(U256::ZERO);
                Some(Self::hex256(v))
            }
            Term::Unary { op, value } => {
                let v = self.encode_bv(value, depth + 1)?;
                Some(match op {
                    UnaryOp::Not => format!("(bvnot {v})"),
                    UnaryOp::IsZero => {
                        format!("(ite (= {v} {}) {} {})", Self::zero256(), Self::one256(), Self::zero256())
                    }
                    UnaryOp::NonZero => {
                        format!("(ite (= {v} {}) {} {})", Self::zero256(), Self::zero256(), Self::one256())
                    }
                })
            }
            Term::Binary { op, left, right } => {
                // Handle SignExtend & Byte specially when their index operand is concrete.
                if *op == BinaryOp::SignExtend {
                    let r = self.encode_bv(right, depth + 1)?;
                    let byte_idx = eval_concolic(left, self.terms, self.env, 0)?;
                    let b = usize::try_from(byte_idx).unwrap_or(32);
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
                    let r = self.encode_bv(right, depth + 1)?;
                    let idx = eval_concolic(left, self.terms, self.env, 0)?;
                    let i = usize::try_from(idx).unwrap_or(32);
                    if i >= 32 {
                        return Some(Self::zero256().to_string());
                    }
                    let hi = 255 - i * 8;
                    let lo = 248 - i * 8;
                    return Some(format!("((_ zero_extend 248) ((_ extract {hi} {lo}) {r}))"));
                }

                let l = self.encode_bv(left, depth + 1)?;
                let r = self.encode_bv(right, depth + 1)?;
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
                        let concrete = eval_concolic(term, self.terms, self.env, 0)?;
                        Self::hex256(concrete)
                    }
                    BinaryOp::SignExtend | BinaryOp::Byte => unreachable!(),
                })
            }
            Term::AddMod {
                left,
                right,
                modulus,
            } => {
                let l = self.encode_bv(left, depth + 1)?;
                let r = self.encode_bv(right, depth + 1)?;
                let m = self.encode_bv(modulus, depth + 1)?;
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
                let l = self.encode_bv(left, depth + 1)?;
                let r = self.encode_bv(right, depth + 1)?;
                let m = self.encode_bv(modulus, depth + 1)?;
                let z = Self::zero256();
                Some(format!(
                    "(ite (= {m} {z}) {z} ((_ extract 255 0) (bvurem (bvmul ((_ zero_extend 256) {l}) ((_ zero_extend 256) {r})) ((_ zero_extend 256) {m}))))"
                ))
            }
            Term::Cast { bits, value } => {
                let v = self.encode_bv(value, depth + 1)?;
                if *bits >= 256 {
                    Some(v)
                } else if *bits == 0 {
                    Some(Self::zero256().to_string())
                } else {
                    let ext = 256 - *bits;
                    Some(format!(
                        "((_ zero_extend {ext}) ((_ extract {} 0) {v}))",
                        *bits - 1
                    ))
                }
            }
            Term::Ite {
                cond,
                then,
                otherwise,
            } => {
                let c = self.encode_bool(cond, true, depth + 1)?;
                let t = self.encode_bv(then, depth + 1)?;
                let e = self.encode_bv(otherwise, depth + 1)?;
                Some(format!("(ite {c} {t} {e})"))
            }
            other => eval_concolic(other, self.terms, self.env, 0).map(Self::hex256),
        }
    }
}

/// Persistent incremental `QF_BV` SMT-LIB2 solver subprocess (`yices-smt2` or `z3`).
pub struct SmtSolver {
    backend: SmtBackend,
    timeout: Duration,
    child: Child,
    stdin: ChildStdin,
    lines_rx: Receiver<String>,
}

impl SmtSolver {
    /// Spawns a persistent incremental SMT subprocess (`yices-smt2 --incremental` preferred,
    /// fallback `z3 -in -smt2`). Returns `None` if neither solver binary is available.
    pub fn new(timeout: Duration) -> Option<Self> {
        Self::spawn_backend(SmtBackend::Yices, timeout)
            .or_else(|| Self::spawn_backend(SmtBackend::Z3, timeout))
    }

    /// Spawns a specific backend (useful for testing both backends explicitly).
    pub fn with_backend(backend: SmtBackend, timeout: Duration) -> Option<Self> {
        Self::spawn_backend(backend, timeout)
    }

    pub fn backend(&self) -> SmtBackend {
        self.backend
    }

    fn spawn_backend(backend: SmtBackend, timeout: Duration) -> Option<Self> {
        let mut cmd = match backend {
            SmtBackend::Yices => {
                let mut c = Command::new("yices-smt2");
                c.arg("--incremental");
                c
            }
            SmtBackend::Z3 => {
                let mut c = Command::new("z3");
                c.args(["-in", "-smt2"]);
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

        let mut init = String::from("(set-option :produce-models true)\n(set-logic QF_BV)\n");
        if backend == SmtBackend::Z3 {
            let ms = timeout.as_millis().max(1);
            init.push_str(&format!("(set-option :timeout {ms})\n"));
        }
        init.push_str("(echo \"ready\")\n");
        if stdin.write_all(init.as_bytes()).is_err() || stdin.flush().is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        // Complete one-time process startup handshake (absorbs shim launch latency so
        // per-query `timeout` measures pure incremental solving time).
        let startup_deadline = Instant::now() + Duration::from_secs(2);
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

    /// Reads one complete S-expression (single token line or balanced `(...)`) before `deadline`.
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

    /// Solves a conjunction of `constraints` over 256-bit EVM bitvectors, returning exact
    /// `Assignment`s if `sat` within `self.timeout`.
    pub fn solve_terms(
        &mut self,
        constraints: &[SmtConstraint<'_>],
        terms: &BTreeMap<u32, Term>,
        env: &ConcolicEnv,
    ) -> Option<Vec<Assignment>> {
        if constraints.is_empty() {
            return None;
        }
        let mut enc = SmtEncoder::new(terms, env);
        let mut assertions = Vec::with_capacity(constraints.len());
        for c in constraints {
            assertions.push(enc.encode_bool(c.cond, c.want_true, 0)?);
        }
        if enc.vars.is_empty() {
            return None;
        }

        let mut query = String::with_capacity(512);
        query.push_str("(push 1)\n");
        for sym in enc.vars.keys() {
            query.push_str(&format!("(declare-const {sym} (_ BitVec 256))\n"));
        }
        for a in &assertions {
            query.push_str(&format!("(assert {a})\n"));
        }
        query.push_str("(check-sat)\n");

        if self.stdin.write_all(query.as_bytes()).is_err() || self.stdin.flush().is_err() {
            let _ = self.respawn();
            return None;
        }

        let deadline = Instant::now() + self.timeout;
        let status = match self.read_sexpr(deadline) {
            Some(s) => s,
            None => {
                let _ = self.respawn();
                return None;
            }
        };

        if status.trim() != "sat" {
            let _ = self.stdin.write_all(b"(pop 1)\n");
            let _ = self.stdin.flush();
            return None;
        }

        let var_list: Vec<&str> = enc.vars.keys().map(String::as_str).collect();
        let get_val_cmd = format!("(get-value ({}))\n(pop 1)\n", var_list.join(" "));
        if self.stdin.write_all(get_val_cmd.as_bytes()).is_err() || self.stdin.flush().is_err() {
            let _ = self.respawn();
            return None;
        }

        let model_sexpr = match self.read_sexpr(deadline) {
            Some(s) => s,
            None => {
                let _ = self.respawn();
                return None;
            }
        };

        let parsed = parse_get_value_response(&model_sexpr);
        let mut out = Vec::with_capacity(enc.vars.len());
        for (sym, var) in &enc.vars {
            if let Some(&val) = parsed.get(sym.as_str()) {
                match *var {
                    SmtVar::CalldataWord(offset) => {
                        out.push(Assignment::CalldataWord { offset, value: val });
                    }
                    SmtVar::CallValue => {
                        out.push(Assignment::CallValue(val));
                    }
                }
            }
        }
        (!out.is_empty()).then_some(out)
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

/// Parses an SMT-LIB2 `(get-value (...))` response into `symbol -> U256`.
/// Handles `#x<hex>`, `#b<bits>`, and `(_ bv<dec> 256)` formats from both Yices and Z3.
pub fn parse_get_value_response(sexpr: &str) -> BTreeMap<String, U256> {
    let mut out = BTreeMap::new();
    let tokens: Vec<String> = tokenize_sexpr(sexpr);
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
        let val = U256::from_str_radix(hex, 16).ok()?;
        return Some((val, 1));
    }
    if let Some(bits) = first.strip_prefix("#b") {
        let val = U256::from_str_radix(bits, 2).ok()?;
        return Some((val, 1));
    }
    // `(_ bv<dec> 256)`
    if first == "("
        && tokens.len() >= 5
        && tokens[1] == "_"
        && tokens[2].starts_with("bv")
        && tokens[4] == ")"
    {
        let dec = tokens[2].strip_prefix("bv")?;
        let val = U256::from_str_radix(dec, 10).ok()?;
        return Some((val, 5));
    }
    None
}

thread_local! {
    /// Per-worker persistent incremental `QF_BV` solver (`None` if no solver binary on PATH).
    static TL_SMT: RefCell<Option<Option<SmtSolver>>> = const { RefCell::new(None) };
}

/// Solves a coupled system of `loom_evm::term::Term` constraints using the calling thread's
/// persistent incremental `QF_BV` SMT subprocess (`yices-smt2 --incremental` / `z3 -in -smt2`).
///
/// Gracefully returns `None` if neither solver binary is installed or if UNSAT/timeout.
pub fn solve_terms_smt(
    constraints: &[SmtConstraint<'_>],
    terms: &BTreeMap<u32, Term>,
    env: &ConcolicEnv,
    timeout: Duration,
) -> Option<Vec<Assignment>> {
    TL_SMT.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(SmtSolver::new(timeout));
        }
        let solver = slot.as_mut()?.as_mut()?;
        solver.timeout = timeout;
        solver.solve_terms(constraints, terms, env)
    })
}
