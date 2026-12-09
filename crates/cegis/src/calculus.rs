//! Formal $\lambda_{\text{EVM}}$ Skeleton Calculus: AST, EBNF parser, renderer,
//! canonical JSON serialization, and ABI arity/type validator.
//!
//! Matches `docs/neural-cegis.md` §4 & §7.2 1-to-1:
//! - `call(c<idx>, 0x<sel>, [args...], value=<expr>)`
//! - `splice(c<idx>.0x<sel>@<call_site> <= [steps...], args=[...], value=<expr>)`
//! - `let <ident> = ret(<step>) | log(<step>, 0x<topic32>, <idx>)`
//! - `warp(<expr>)` / `roll(<expr>)`
//! - `expr ::= ?hole | ident | attacker | callback | zero | c<idx> | 0x<hex> | <nat>`

use alloy_primitives::{B256, U256};
use loom_fuzz_bridge::FunctionAbi;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Unified goal specification $\varphi$ evaluated by Core 1 (`crates/cegis`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GoalSpec {
    /// Primary mainnet goal: terminal net liquidation value delta $\Delta V_{\text{net}} > \tau$.
    Econ {
        #[serde(default = "default_min_profit_wei")]
        min_profit_wei: String,
    },
    /// Optional formal property goal from `loom-evm` LoomQL detection.
    LoomHit {
        contract: u32,
        selector: String,
        target_pcs: Vec<u32>,
        family: String,
    },
}

fn default_min_profit_wei() -> String {
    "10000000000000000".to_string() // 0.01 ETH
}

impl GoalSpec {
    pub fn min_profit_u256(&self) -> Option<U256> {
        match self {
            Self::Econ { min_profit_wei } => parse_u256_str(min_profit_wei).ok(),
            Self::LoomHit { .. } => None,
        }
    }

    pub fn loom_selector_u32(&self) -> Option<u32> {
        match self {
            Self::LoomHit { selector, .. } => parse_selector_hex(selector).ok(),
            Self::Econ { .. } => None,
        }
    }
}

/// Complete $\lambda_{\text{EVM}}$ discrete control skeleton paired with a goal $\varphi$.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SkeletonProgram {
    pub goal: GoalSpec,
    pub steps: Vec<Step>,
}

/// A single step in a $\lambda_{\text{EVM}}$ control skeleton.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Step {
    /// Standard external transaction call to contract `c<contract>` selector `selector`.
    Call {
        contract: u32,
        selector: String,
        #[serde(default)]
        args: Vec<Expr>,
        #[serde(default = "Expr::zero_uint")]
        value: Expr,
    },
    /// Non-commutative callback splice: invokes `c<contract>.<selector>`, intercepts callback
    /// site `call_site`, executes `body` in the half-committed mid-state, and lets SMT solve
    /// the callback return word(s) $r_k$ symbolically!
    Splice {
        contract: u32,
        selector: String,
        call_site: u32,
        #[serde(default)]
        args: Vec<Expr>,
        #[serde(default = "Expr::zero_uint")]
        value: Expr,
        body: Vec<Step>,
    },
    /// Dataflow binding `let name = ret(step)` or `let name = log(step, topic, idx)`.
    Let {
        name: String,
        source: LetSource,
    },
    /// Advance `block.timestamp` by `delta` seconds.
    Warp { delta: Expr },
    /// Advance `block.number` by `delta` blocks.
    Roll { delta: Expr },
}

/// Right-hand side of a `let` causal binding.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LetSource {
    /// First (or word-indexed) return word from prior step `step`.
    Ret {
        step: u32,
        #[serde(default)]
        word_idx: u32,
    },
    /// Decoded event topic/data field emitted by prior step `step`.
    Log {
        step: u32,
        topic: String,
        idx: u32,
    },
}

/// Canonical role placeholder inside a $\lambda_{\text{EVM}}$ expression.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Attacker,
    Callback,
    Zero,
}

/// Expression appearing in call arguments, `value=`, `warp(...)`, or `roll(...)`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Expr {
    /// Typed symbolic hole `?name` solved exactly by the `QF_AUFBV` SMT kernel.
    Hole { name: String },
    /// Reference to a prior `let <name> = ...` causal binding.
    Ref { name: String },
    /// Built-in address role (`attacker`, `callback`, `zero`).
    Role { role: Role },
    /// Address of contract `c<id>` in the topology closure.
    Contract { id: u32 },
    /// Hex literal `0x...` (up to 32 bytes).
    Hex { value: String },
    /// Decimal unsigned integer literal.
    Uint { value: String },
}

impl Expr {
    pub fn zero_uint() -> Self {
        Self::Uint {
            value: "0".to_string(),
        }
    }

    pub fn hole(name: impl Into<String>) -> Self {
        Self::Hole { name: name.into() }
    }

    pub fn uint(v: u64) -> Self {
        Self::Uint {
            value: v.to_string(),
        }
    }

    /// Parses literal `Hex` or `Uint` into `U256`.
    pub fn as_u256_lit(&self) -> Option<U256> {
        match self {
            Self::Hex { value } => parse_u256_hex(value).ok(),
            Self::Uint { value } => U256::from_str_radix(value, 10).ok(),
            _ => None,
        }
    }
}

/// Parses `"0x12345678"` (or `"12345678"`) into a `u32` selector.
pub fn parse_selector_hex(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.len() != 8 {
        return Err(format!("selector `{s}` must be 8 hex digits"));
    }
    u32::from_str_radix(hex, 16).map_err(|e| format!("invalid selector `{s}`: {e}"))
}

/// Formats a `u32` selector as `"0x0123abcd"`.
pub fn format_selector_hex(sel: u32) -> String {
    format!("0x{sel:08x}")
}

/// Parses `"0x..."` or decimal string into `U256`.
pub fn parse_u256_str(s: &str) -> Result<U256, String> {
    let t = s.trim();
    if t.starts_with("0x") || t.starts_with("0X") {
        parse_u256_hex(t)
    } else {
        U256::from_str_radix(t, 10).map_err(|e| format!("invalid decimal uint `{s}`: {e}"))
    }
}

pub fn parse_u256_hex(s: &str) -> Result<U256, String> {
    let hex = s
        .trim()
        .strip_prefix("0x")
        .or_else(|| s.trim().strip_prefix("0X"))
        .ok_or_else(|| format!("hex literal `{s}` missing 0x prefix"))?;
    if hex.is_empty() || hex.len() > 64 {
        return Err(format!("hex literal `{s}` must be 1..=64 hex digits"));
    }
    U256::from_str_radix(hex, 16).map_err(|e| format!("invalid hex `{s}`: {e}"))
}

pub fn parse_b256_hex(s: &str) -> Result<B256, String> {
    let u = parse_u256_hex(s)?;
    Ok(B256::from(u.to_be_bytes::<32>()))
}

/// Validates a `SkeletonProgram` against discovered contract count and recovered ABI schemas.
pub fn validate_skeleton(
    prog: &SkeletonProgram,
    num_contracts: usize,
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
) -> Result<(), String> {
    if prog.steps.is_empty() {
        return Err("skeleton program must contain at least one step".to_string());
    }
    let mut defined_vars: Vec<String> = Vec::new();
    validate_steps(&prog.steps, num_contracts, abis, &mut defined_vars)
}

fn validate_steps(
    steps: &[Step],
    num_contracts: usize,
    abis: &BTreeMap<(u32, u32), FunctionAbi>,
    defined_vars: &mut Vec<String>,
) -> Result<(), String> {
    for (idx, step) in steps.iter().enumerate() {
        match step {
            Step::Call {
                contract,
                selector,
                args,
                value,
            } => {
                if (*contract as usize) >= num_contracts {
                    return Err(format!(
                        "step {idx}: contract c{contract} out of range (num_contracts={num_contracts})"
                    ));
                }
                let sel = parse_selector_hex(selector)?;
                for a in args {
                    validate_expr(a, num_contracts, defined_vars)?;
                }
                validate_expr(value, num_contracts, defined_vars)?;
                if let Some(abi) = abis.get(&(*contract, sel)) {
                    if !abi.params.is_empty() && args.len() != abi.params.len() {
                        return Err(format!(
                            "step {idx}: c{contract}.{selector} expects {} args per ABI, got {}",
                            abi.params.len(),
                            args.len()
                        ));
                    }
                }
            }
            Step::Splice {
                contract,
                selector,
                args,
                value,
                body,
                ..
            } => {
                if (*contract as usize) >= num_contracts {
                    return Err(format!(
                        "step {idx}: splice contract c{contract} out of range"
                    ));
                }
                let sel = parse_selector_hex(selector)?;
                for a in args {
                    validate_expr(a, num_contracts, defined_vars)?;
                }
                validate_expr(value, num_contracts, defined_vars)?;
                if let Some(abi) = abis.get(&(*contract, sel)) {
                    if !abi.params.is_empty() && !args.is_empty() && args.len() != abi.params.len()
                    {
                        return Err(format!(
                            "step {idx}: splice c{contract}.{selector} expects {} args per ABI, got {}",
                            abi.params.len(),
                            args.len()
                        ));
                    }
                }
                if !body.is_empty() {
                    validate_steps(body, num_contracts, abis, defined_vars)?;
                }
            }
            Step::Let { name, source } => {
                if name.is_empty() {
                    return Err(format!("step {idx}: empty let binding name"));
                }
                match source {
                    LetSource::Ret { step: s, .. } => {
                        if (*s as usize) >= idx {
                            return Err(format!(
                                "step {idx}: let {name} references future/self step {s}"
                            ));
                        }
                    }
                    LetSource::Log { step: s, topic, .. } => {
                        if (*s as usize) >= idx {
                            return Err(format!(
                                "step {idx}: let {name} references future/self step {s}"
                            ));
                        }
                        parse_b256_hex(topic)?;
                    }
                }
                defined_vars.push(name.clone());
            }
            Step::Warp { delta } | Step::Roll { delta } => {
                validate_expr(delta, num_contracts, defined_vars)?;
            }
        }
    }
    Ok(())
}

fn validate_expr(expr: &Expr, num_contracts: usize, defined_vars: &[String]) -> Result<(), String> {
    match expr {
        Expr::Hole { name } => {
            if name.is_empty() {
                return Err("empty hole name".to_string());
            }
        }
        Expr::Ref { name } => {
            if !defined_vars.contains(name) {
                return Err(format!("undefined let reference `{name}`"));
            }
        }
        Expr::Contract { id } => {
            if (*id as usize) >= num_contracts {
                return Err(format!("contract ref c{id} out of range"));
            }
        }
        Expr::Hex { value } => {
            parse_u256_hex(value)?;
        }
        Expr::Uint { value } => {
            U256::from_str_radix(value, 10)
                .map_err(|e| format!("invalid uint `{value}`: {e}"))?;
        }
        Expr::Role { .. } => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Strict EBNF Text Parser & Canonical Renderer (`lambda_evm.ebnf`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
enum Tok {
    Ident(String),
    Hole(String),
    Hex(String),
    Nat(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    At,
    Eq,
    LArrow, // <=
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            b'.' => {
                out.push(Tok::Dot);
                i += 1;
            }
            b'@' => {
                out.push(Tok::At);
                i += 1;
            }
            b'=' => {
                out.push(Tok::Eq);
                i += 1;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::LArrow);
                    i += 2;
                } else {
                    return Err(format!("unexpected `<` at byte {i}, expected `<=`"));
                }
            }
            b'?' => {
                i += 1;
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if i == start {
                    return Err(format!("empty `?` hole name at byte {start}"));
                }
                out.push(Tok::Hole(src[start..i].to_string()));
            }
            b'0' if i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') => {
                let start = i;
                i += 2;
                let hex_start = i;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                if i == hex_start {
                    return Err(format!("empty hex literal at byte {start}"));
                }
                out.push(Tok::Hex(src[start..i].to_ascii_lowercase()));
            }
            c if c.is_ascii_digit() => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                out.push(Tok::Nat(src[start..i].to_string()));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(src[start..i].to_string()));
            }
            other => {
                return Err(format!(
                    "unexpected character `{}` at byte {i}",
                    other as char
                ));
            }
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        match self.next() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(format!("expected {expected:?}, got {other:?}")),
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(format!("expected identifier, got {other:?}")),
        }
    }

    fn expect_keyword(&mut self, kw: &str) -> Result<(), String> {
        let id = self.expect_ident()?;
        if id == kw {
            Ok(())
        } else {
            Err(format!("expected keyword `{kw}`, got `{id}`"))
        }
    }

    fn expect_contract(&mut self) -> Result<u32, String> {
        let id = self.expect_ident()?;
        parse_contract_ident(&id)
            .ok_or_else(|| format!("expected contract `c<idx>`, got `{id}`"))
    }

    fn expect_selector(&mut self) -> Result<String, String> {
        match self.next() {
            Some(Tok::Hex(h)) => {
                let sel = parse_selector_hex(&h)?;
                Ok(format_selector_hex(sel))
            }
            other => Err(format!("expected 4-byte selector `0x...`, got {other:?}")),
        }
    }

    fn expect_nat_u32(&mut self) -> Result<u32, String> {
        match self.next() {
            Some(Tok::Nat(n)) => n
                .parse::<u32>()
                .map_err(|e| format!("invalid u32 `{n}`: {e}")),
            other => Err(format!("expected integer, got {other:?}")),
        }
    }

    fn parse_step_list(&mut self) -> Result<Vec<Step>, String> {
        let mut steps = vec![self.parse_step()?];
        while self.peek() == Some(&Tok::Semi) {
            self.next();
            if matches!(self.peek(), None | Some(Tok::RBracket)) {
                break;
            }
            steps.push(self.parse_step()?);
        }
        Ok(steps)
    }

    fn parse_step(&mut self) -> Result<Step, String> {
        let kw = self.expect_ident()?;
        match kw.as_str() {
            "call" => {
                self.expect(&Tok::LParen)?;
                let contract = self.expect_contract()?;
                self.expect(&Tok::Comma)?;
                let selector = self.expect_selector()?;
                self.expect(&Tok::Comma)?;
                let args = self.parse_bracketed_exprs()?;
                let value = if self.peek() == Some(&Tok::Comma) {
                    self.next();
                    self.expect_keyword("value")?;
                    self.expect(&Tok::Eq)?;
                    self.parse_expr()?
                } else {
                    Expr::zero_uint()
                };
                self.expect(&Tok::RParen)?;
                Ok(Step::Call {
                    contract,
                    selector,
                    args,
                    value,
                })
            }
            "splice" => {
                self.expect(&Tok::LParen)?;
                let contract = self.expect_contract()?;
                self.expect(&Tok::Dot)?;
                let selector = self.expect_selector()?;
                self.expect(&Tok::At)?;
                let call_site = self.expect_nat_u32()?;
                self.expect(&Tok::LArrow)?;
                self.expect(&Tok::LBracket)?;
                let body = if self.peek() == Some(&Tok::RBracket) {
                    Vec::new()
                } else {
                    self.parse_step_list()?
                };
                self.expect(&Tok::RBracket)?;
                let mut args = Vec::new();
                let mut value = Expr::zero_uint();
                while self.peek() == Some(&Tok::Comma) {
                    self.next();
                    let field = self.expect_ident()?;
                    self.expect(&Tok::Eq)?;
                    match field.as_str() {
                        "args" => args = self.parse_bracketed_exprs()?,
                        "value" => value = self.parse_expr()?,
                        other => {
                            return Err(format!("unknown splice option `{other}`"));
                        }
                    }
                }
                self.expect(&Tok::RParen)?;
                Ok(Step::Splice {
                    contract,
                    selector,
                    call_site,
                    args,
                    value,
                    body,
                })
            }
            "let" => {
                let name = self.expect_ident()?;
                self.expect(&Tok::Eq)?;
                let src_kw = self.expect_ident()?;
                self.expect(&Tok::LParen)?;
                let source = match src_kw.as_str() {
                    "ret" => {
                        let step = self.expect_nat_u32()?;
                        let word_idx = if self.peek() == Some(&Tok::Comma) {
                            self.next();
                            self.expect_nat_u32()?
                        } else {
                            0
                        };
                        LetSource::Ret { step, word_idx }
                    }
                    "log" => {
                        let step = self.expect_nat_u32()?;
                        self.expect(&Tok::Comma)?;
                        let topic = match self.next() {
                            Some(Tok::Hex(h)) => {
                                parse_b256_hex(&h)?;
                                h
                            }
                            other => return Err(format!("expected hex topic, got {other:?}")),
                        };
                        self.expect(&Tok::Comma)?;
                        let idx = self.expect_nat_u32()?;
                        LetSource::Log { step, topic, idx }
                    }
                    other => {
                        return Err(format!("expected `ret` or `log` in let, got `{other}`"));
                    }
                };
                self.expect(&Tok::RParen)?;
                Ok(Step::Let { name, source })
            }
            "warp" => {
                self.expect(&Tok::LParen)?;
                let delta = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(Step::Warp { delta })
            }
            "roll" => {
                self.expect(&Tok::LParen)?;
                let delta = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(Step::Roll { delta })
            }
            other => Err(format!("unexpected step keyword `{other}`")),
        }
    }

    fn parse_bracketed_exprs(&mut self) -> Result<Vec<Expr>, String> {
        self.expect(&Tok::LBracket)?;
        let mut args = Vec::new();
        if self.peek() != Some(&Tok::RBracket) {
            args.push(self.parse_expr()?);
            while self.peek() == Some(&Tok::Comma) {
                self.next();
                if self.peek() == Some(&Tok::RBracket) {
                    break;
                }
                args.push(self.parse_expr()?);
            }
        }
        self.expect(&Tok::RBracket)?;
        Ok(args)
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Hole(name)) => Ok(Expr::Hole { name }),
            Some(Tok::Hex(value)) => {
                parse_u256_hex(&value)?;
                Ok(Expr::Hex { value })
            }
            Some(Tok::Nat(value)) => {
                U256::from_str_radix(&value, 10)
                    .map_err(|e| format!("invalid nat `{value}`: {e}"))?;
                Ok(Expr::Uint { value })
            }
            Some(Tok::Ident(s)) => match s.as_str() {
                "attacker" => Ok(Expr::Role {
                    role: Role::Attacker,
                }),
                "callback" => Ok(Expr::Role {
                    role: Role::Callback,
                }),
                "zero" => Ok(Expr::Role { role: Role::Zero }),
                _ => {
                    if let Some(id) = parse_contract_ident(&s) {
                        Ok(Expr::Contract { id })
                    } else {
                        Ok(Expr::Ref { name: s })
                    }
                }
            },
            other => Err(format!("expected expression, got {other:?}")),
        }
    }
}

fn parse_contract_ident(s: &str) -> Option<u32> {
    let rest = s.strip_prefix('c')?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        rest.parse::<u32>().ok()
    } else {
        None
    }
}

/// Parses a $\lambda_{\text{EVM}}$ program string into `Vec<Step>`.
pub fn parse_lambda_evm(src: &str) -> Result<Vec<Step>, String> {
    let toks = tokenize(src)?;
    if toks.is_empty() {
        return Err("empty λ_EVM program".to_string());
    }
    let mut p = Parser { toks, pos: 0 };
    let steps = p.parse_step_list()?;
    if p.pos != p.toks.len() {
        return Err(format!(
            "trailing tokens starting at {:?}",
            p.toks[p.pos]
        ));
    }
    Ok(steps)
}

/// Renders `steps` in canonical $\lambda_{\text{EVM}}$ EBNF syntax.
pub fn render_lambda_evm(steps: &[Step]) -> String {
    steps
        .iter()
        .map(render_step)
        .collect::<Vec<_>>()
        .join("; ")
}

fn render_step(step: &Step) -> String {
    match step {
        Step::Call {
            contract,
            selector,
            args,
            value,
        } => {
            let args_s = args.iter().map(render_expr).collect::<Vec<_>>().join(", ");
            format!(
                "call(c{contract}, {selector}, [{args_s}], value={})",
                render_expr(value)
            )
        }
        Step::Splice {
            contract,
            selector,
            call_site,
            args,
            value,
            body,
        } => {
            let body_s = render_lambda_evm(body);
            let mut s = format!("splice(c{contract}.{selector}@{call_site} <= [{body_s}]");
            if !args.is_empty() {
                let args_s = args.iter().map(render_expr).collect::<Vec<_>>().join(", ");
                s.push_str(&format!(", args=[{args_s}]"));
            }
            if *value != Expr::zero_uint() {
                s.push_str(&format!(", value={}", render_expr(value)));
            }
            s.push(')');
            s
        }
        Step::Let { name, source } => match source {
            LetSource::Ret { step, word_idx } => {
                if *word_idx == 0 {
                    format!("let {name} = ret({step})")
                } else {
                    format!("let {name} = ret({step}, {word_idx})")
                }
            }
            LetSource::Log { step, topic, idx } => {
                format!("let {name} = log({step}, {topic}, {idx})")
            }
        },
        Step::Warp { delta } => format!("warp({})", render_expr(delta)),
        Step::Roll { delta } => format!("roll({})", render_expr(delta)),
    }
}

fn render_expr(expr: &Expr) -> String {
    match expr {
        Expr::Hole { name } => format!("?{name}"),
        Expr::Ref { name } => name.clone(),
        Expr::Role { role } => match role {
            Role::Attacker => "attacker".to_string(),
            Role::Callback => "callback".to_string(),
            Role::Zero => "zero".to_string(),
        },
        Expr::Contract { id } => format!("c{id}"),
        Expr::Hex { value } => value.clone(),
        Expr::Uint { value } => value.clone(),
    }
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&render_step(self))
    }
}
