//! Compact hash-consed symbolic EVM value arena (`SymArena`, `SymId`, `SymExpr`).
//!
//! Concrete values fold in O(1) directly to `SymExpr::Const(U256)` so concrete EVM
//! instructions incur zero symbolic graph overhead.

use alloy_primitives::{keccak256, Address, I256, U256};
use rustc_hash::FxHashMap;

/// Compact interned index into [`SymArena`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SymId(pub u32);

impl SymId {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Unary 256-bit EVM bitvector operator.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SymUnOp {
    IsZero,
    Not,
}

/// Binary 256-bit EVM bitvector operator (operand order matches EVM stack `[top0, top1]`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SymBinOp {
    Add,
    Sub,
    Mul,
    Div,
    SDiv,
    Mod,
    SMod,
    Exp,
    SignExtend,
    Lt,
    Gt,
    SLt,
    SGt,
    Eq,
    And,
    Or,
    Xor,
    Byte,
    Shl,
    Shr,
    Sar,
}

/// Ternary 256-bit EVM modular arithmetic operator.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SymTernOp {
    AddMod,
    MulMod,
}

/// Node in the hash-consed symbolic EVM expression DAG.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum SymExpr {
    /// Concrete 256-bit EVM word.
    Const(U256),
    /// Single byte of transaction `step` calldata at concrete byte `offset` (zero-extended to 256-bit).
    CalldataByte { step: u32, offset: usize },
    /// Single byte of transaction `step` calldata at symbolic byte `offset` (`(select cd_step offset)`).
    CalldataByteAt { step: u32, offset: SymId },
    /// Symbolic `CALLDATASIZE` for transaction `step`.
    CalldataSize { step: u32 },
    /// Symbolic `CALLVALUE` for transaction `step`.
    CallValue { step: u32 },
    /// Symbolic `TIMESTAMP` for transaction `step` (used when `warp(?dt)` has a symbolic hole).
    Timestamp { step: u32 },
    /// Symbolic `NUMBER` for transaction `step` (used when `roll(?db)` has a symbolic hole).
    BlockNumber { step: u32 },
    /// Symbolic 256-bit word returned by the controlled callback contract at `(step, call_site, word_idx)`.
    CallbackRetWord {
        step: u32,
        call_site: u32,
        word_idx: u32,
    },
    /// Storage read from `contract` at symbolic `slot`, preserving its concrete observed value
    /// and optional Solidity mapping `(key_sym, base_slot)` preimage for exact `ForkDb` grounding.
    SymbolicSload {
        contract: Address,
        slot: SymId,
        concrete_val: U256,
        mapping_preimage: Option<(SymId, U256)>,
    },
    /// Big-endian concatenation of 32 byte-level expressions into a 256-bit word.
    Concat32([SymId; 32]),
    /// Big-endian byte extraction `byte_idx in 0..32` (zero-extended to 256-bit).
    ExtractByte { word: SymId, byte_idx: u8 },
    /// Symbolic `KECCAK256` over a byte vector, retaining its concrete digest and optional
    /// 64-byte Solidity mapping `(key_sym, base_slot)` decomposition.
    Keccak {
        bytes: Vec<SymId>,
        concrete_digest: U256,
        mapping_pair: Option<(SymId, U256)>,
    },
    Unary(SymUnOp, SymId),
    Binary(SymBinOp, SymId, SymId),
    Ternary(SymTernOp, SymId, SymId, SymId),
    Ite {
        cond: SymId,
        then_val: SymId,
        else_val: SymId,
    },
}

/// Hash-consed symbolic expression arena with immediate O(1) constant folding.
#[derive(Clone, Debug)]
pub struct SymArena {
    exprs: Vec<SymExpr>,
    const_intern: FxHashMap<U256, SymId>,
    expr_intern: FxHashMap<SymExpr, SymId>,
}

impl Default for SymArena {
    fn default() -> Self {
        Self::new()
    }
}

impl SymArena {
    pub fn new() -> Self {
        let mut arena = Self {
            exprs: Vec::with_capacity(256),
            const_intern: FxHashMap::default(),
            expr_intern: FxHashMap::default(),
        };
        let z = arena.intern_const(U256::ZERO);
        debug_assert_eq!(z, SymId::ZERO);
        let o = arena.intern_const(U256::from(1u64));
        debug_assert_eq!(o, SymId::ONE);
        arena
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.exprs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.exprs.is_empty()
    }

    #[inline]
    pub fn get(&self, id: SymId) -> &SymExpr {
        &self.exprs[id.index()]
    }

    #[inline]
    pub fn as_const(&self, id: SymId) -> Option<U256> {
        match &self.exprs[id.index()] {
            SymExpr::Const(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn is_symbolic(&self, id: SymId) -> bool {
        !matches!(self.exprs[id.index()], SymExpr::Const(_))
    }

    #[inline]
    pub fn const_u256(&mut self, val: U256) -> SymId {
        self.intern_const(val)
    }

    #[inline]
    pub fn const_u8(&mut self, byte: u8) -> SymId {
        self.intern_const(U256::from(byte))
    }

    fn intern_const(&mut self, val: U256) -> SymId {
        if let Some(&id) = self.const_intern.get(&val) {
            return id;
        }
        let id = SymId(self.exprs.len() as u32);
        self.exprs.push(SymExpr::Const(val));
        self.const_intern.insert(val, id);
        id
    }

    fn intern_expr(&mut self, expr: SymExpr) -> SymId {
        if let SymExpr::Const(v) = expr {
            return self.intern_const(v);
        }
        if let Some(&id) = self.expr_intern.get(&expr) {
            return id;
        }
        let id = SymId(self.exprs.len() as u32);
        self.expr_intern.insert(expr.clone(), id);
        self.exprs.push(expr);
        id
    }

    pub fn calldata_byte(&mut self, step: u32, offset: usize) -> SymId {
        self.intern_expr(SymExpr::CalldataByte { step, offset })
    }

    pub fn calldata_byte_at(&mut self, step: u32, offset: SymId) -> SymId {
        if let Some(off_u) = self.as_const(offset) {
            if let Ok(off) = usize::try_from(off_u) {
                return self.calldata_byte(step, off);
            }
        }
        self.intern_expr(SymExpr::CalldataByteAt { step, offset })
    }

    pub fn calldata_size(&mut self, step: u32) -> SymId {
        self.intern_expr(SymExpr::CalldataSize { step })
    }

    pub fn call_value(&mut self, step: u32) -> SymId {
        self.intern_expr(SymExpr::CallValue { step })
    }

    pub fn timestamp(&mut self, step: u32) -> SymId {
        self.intern_expr(SymExpr::Timestamp { step })
    }

    pub fn block_number(&mut self, step: u32) -> SymId {
        self.intern_expr(SymExpr::BlockNumber { step })
    }

    pub fn callback_ret_word(&mut self, step: u32, call_site: u32, word_idx: u32) -> SymId {
        self.intern_expr(SymExpr::CallbackRetWord {
            step,
            call_site,
            word_idx,
        })
    }

    pub fn symbolic_sload(
        &mut self,
        contract: Address,
        slot: SymId,
        concrete_val: U256,
        mapping_preimage: Option<(SymId, U256)>,
    ) -> SymId {
        self.intern_expr(SymExpr::SymbolicSload {
            contract,
            slot,
            concrete_val,
            mapping_preimage,
        })
    }

    /// Extracts big-endian byte `byte_idx` (`0..32`) from a 256-bit word, constant folding
    /// and simplifying `ExtractByte(Concat32(arr), i) -> arr[i]` immediately.
    pub fn extract_byte(&mut self, word: SymId, byte_idx: u8) -> SymId {
        debug_assert!(byte_idx < 32);
        match self.exprs[word.index()].clone() {
            SymExpr::Const(v) => {
                let b = v.to_be_bytes::<32>()[byte_idx as usize];
                self.const_u8(b)
            }
            SymExpr::Concat32(arr) => arr[byte_idx as usize],
            SymExpr::CalldataByte { .. }
            | SymExpr::CalldataByteAt { .. }
            | SymExpr::ExtractByte { .. } => {
                if byte_idx == 31 {
                    word
                } else {
                    SymId::ZERO
                }
            }
            _ => self.intern_expr(SymExpr::ExtractByte { word, byte_idx }),
        }
    }

    /// Concatenates 32 big-endian byte expressions into one 256-bit word, folding immediately
    /// when all 32 bytes are concrete or when they are `ExtractByte(w, 0..32)`.
    pub fn concat32(&mut self, bytes: [SymId; 32]) -> SymId {
        // Fast path 1: all concrete -> fold directly to Const(U256).
        let mut all_const = true;
        let mut raw = [0u8; 32];
        for (i, &b_id) in bytes.iter().enumerate() {
            if let Some(v) = self.as_const(b_id) {
                raw[i] = v.byte(0);
            } else {
                all_const = false;
                break;
            }
        }
        if all_const {
            return self.const_u256(U256::from_be_bytes(raw));
        }

        // Fast path 2: [ExtractByte(w, 0), ..., ExtractByte(w, 31)] -> w.
        if let SymExpr::ExtractByte { word, byte_idx: 0 } = self.exprs[bytes[0].index()] {
            let mut same_word = true;
            for (i, &b_id) in bytes.iter().enumerate().skip(1) {
                if !matches!(
                    self.exprs[b_id.index()],
                    SymExpr::ExtractByte { word: w2, byte_idx } if w2 == word && byte_idx == i as u8
                ) {
                    same_word = false;
                    break;
                }
            }
            if same_word {
                return word;
            }
        }

        // Fast path 3: 31 leading zeros + single byte expression -> that byte expression (already 0-extended).
        if bytes[..31].iter().all(|&b| b == SymId::ZERO) {
            match self.exprs[bytes[31].index()] {
                SymExpr::CalldataByte { .. }
                | SymExpr::CalldataByteAt { .. }
                | SymExpr::ExtractByte { .. } => return bytes[31],
                _ => {}
            }
        }

        self.intern_expr(SymExpr::Concat32(bytes))
    }

    /// Creates a `Keccak` expression from byte-level `SymId`s. Folds immediately if all bytes are concrete.
    pub fn keccak(&mut self, bytes: Vec<SymId>, concrete_digest: U256) -> SymId {
        let mut all_const = true;
        let mut raw = Vec::with_capacity(bytes.len());
        for &b_id in &bytes {
            if let Some(v) = self.as_const(b_id) {
                raw.push(v.byte(0));
            } else {
                all_const = false;
                break;
            }
        }
        if all_const {
            let digest = U256::from_be_bytes(keccak256(&raw).0);
            return self.const_u256(digest);
        }

        // Detect standard 64-byte Solidity mapping preimage `keccak256(key_word || base_slot_const)`.
        let mapping_pair = if bytes.len() == 64 {
            let mut base_bytes = [0u8; 32];
            let mut base_const = true;
            for (i, &b_id) in bytes[32..64].iter().enumerate() {
                if let Some(v) = self.as_const(b_id) {
                    base_bytes[i] = v.byte(0);
                } else {
                    base_const = false;
                    break;
                }
            }
            if base_const {
                let mut key_arr = [SymId::ZERO; 32];
                key_arr.copy_from_slice(&bytes[0..32]);
                let key_sym = self.concat32(key_arr);
                Some((key_sym, U256::from_be_bytes(base_bytes)))
            } else {
                None
            }
        } else {
            None
        };

        self.intern_expr(SymExpr::Keccak {
            bytes,
            concrete_digest,
            mapping_pair,
        })
    }

    /// Unary operation with immediate O(1) constant folding and simplification.
    pub fn unary(&mut self, op: SymUnOp, x: SymId) -> SymId {
        if let Some(v) = self.as_const(x) {
            let res = match op {
                SymUnOp::IsZero => U256::from(u64::from(v.is_zero())),
                SymUnOp::Not => !v,
            };
            return self.const_u256(res);
        }
        if op == SymUnOp::Not {
            if let SymExpr::Unary(SymUnOp::Not, inner) = self.exprs[x.index()] {
                return inner;
            }
        }
        self.intern_expr(SymExpr::Unary(op, x))
    }

    /// Binary operation with exact 256-bit EVM constant folding and algebraic identities.
    pub fn binary(&mut self, op: SymBinOp, a: SymId, b: SymId) -> SymId {
        if let (Some(va), Some(vb)) = (self.as_const(a), self.as_const(b)) {
            return self.const_u256(eval_evm_binop(op, va, vb));
        }

        // Cheap O(1) algebraic identities that keep SMT formulas compact.
        match op {
            SymBinOp::Add => {
                if a == SymId::ZERO {
                    return b;
                }
                if b == SymId::ZERO {
                    return a;
                }
            }
            SymBinOp::Sub => {
                if b == SymId::ZERO {
                    return a;
                }
                if a == b {
                    return SymId::ZERO;
                }
            }
            SymBinOp::Mul => {
                if a == SymId::ZERO || b == SymId::ZERO {
                    return SymId::ZERO;
                }
                if a == SymId::ONE {
                    return b;
                }
                if b == SymId::ONE {
                    return a;
                }
            }
            SymBinOp::Div => {
                if b == SymId::ZERO {
                    return SymId::ZERO;
                }
                if b == SymId::ONE {
                    return a;
                }
                // Exact byte-aligned power-of-2 division (e.g. Solidity 0.4/0.5 selector `cd[0] / 2**224`).
                if let Some(d) = self.as_const(b) {
                    if d.is_power_of_two() {
                        let tz = d.trailing_zeros();
                        if tz > 0 && tz < 256 && tz.is_multiple_of(8) {
                            if let SymExpr::Concat32(bytes) = self.exprs[a.index()] {
                                let shift_bytes = tz / 8;
                                let mut shifted = [SymId::ZERO; 32];
                                shifted[shift_bytes..32]
                                    .copy_from_slice(&bytes[0..32 - shift_bytes]);
                                return self.concat32(shifted);
                            }
                        }
                    }
                }
            }
            SymBinOp::SDiv => {
                if b == SymId::ZERO {
                    return SymId::ZERO;
                }
                if b == SymId::ONE {
                    return a;
                }
            }
            SymBinOp::Mod | SymBinOp::SMod => {
                if b == SymId::ZERO || b == SymId::ONE {
                    return SymId::ZERO;
                }
            }
            SymBinOp::Exp => {
                if b == SymId::ZERO {
                    return SymId::ONE;
                }
                if b == SymId::ONE {
                    return a;
                }
            }
            SymBinOp::And => {
                if a == SymId::ZERO || b == SymId::ZERO {
                    return SymId::ZERO;
                }
                if self.as_const(a) == Some(U256::MAX) {
                    return b;
                }
                if self.as_const(b) == Some(U256::MAX) {
                    return a;
                }
                if a == b {
                    return a;
                }
                // Exact byte-aligned bitmask folding on `Concat32` (address / bytes4 / uintN masks).
                let mask_pair = if let Some(m) = self.as_const(b) {
                    Some((a, m))
                } else {
                    self.as_const(a).map(|m| (b, m))
                };
                if let Some((word_id, mask)) = mask_pair {
                    if let SymExpr::Concat32(bytes) = self.exprs[word_id.index()] {
                        let mb = mask.to_be_bytes::<32>();
                        if mb.iter().all(|&x| x == 0x00 || x == 0xff) {
                            let mut out = [SymId::ZERO; 32];
                            for i in 0..32 {
                                out[i] = if mb[i] == 0xff { bytes[i] } else { SymId::ZERO };
                            }
                            return self.concat32(out);
                        }
                    }
                }
            }
            SymBinOp::Or => {
                if a == SymId::ZERO {
                    return b;
                }
                if b == SymId::ZERO {
                    return a;
                }
                if self.as_const(a) == Some(U256::MAX) || self.as_const(b) == Some(U256::MAX) {
                    return self.const_u256(U256::MAX);
                }
                if a == b {
                    return a;
                }
            }
            SymBinOp::Xor => {
                if a == SymId::ZERO {
                    return b;
                }
                if b == SymId::ZERO {
                    return a;
                }
                if a == b {
                    return SymId::ZERO;
                }
            }
            SymBinOp::Eq => {
                if a == b {
                    return SymId::ONE;
                }
            }
            SymBinOp::Lt | SymBinOp::Gt | SymBinOp::SLt | SymBinOp::SGt => {
                if a == b {
                    return SymId::ZERO;
                }
            }
            SymBinOp::Shl => {
                // EVM operand order: a = shift, b = value.
                if a == SymId::ZERO {
                    return b;
                }
                if b == SymId::ZERO {
                    return SymId::ZERO;
                }
                if let Some(sh) = self.as_const(a) {
                    if sh >= U256::from(256u64) {
                        return SymId::ZERO;
                    }
                    let bits = sh.as_limbs()[0] as usize;
                    if bits.is_multiple_of(8) {
                        if let SymExpr::Concat32(bytes) = self.exprs[b.index()] {
                            let sb = bits / 8;
                            let mut out = [SymId::ZERO; 32];
                            out[0..32 - sb].copy_from_slice(&bytes[sb..32]);
                            return self.concat32(out);
                        }
                    }
                }
            }
            SymBinOp::Shr => {
                // EVM operand order: a = shift, b = value.
                if a == SymId::ZERO {
                    return b;
                }
                if b == SymId::ZERO {
                    return SymId::ZERO;
                }
                if let Some(sh) = self.as_const(a) {
                    if sh >= U256::from(256u64) {
                        return SymId::ZERO;
                    }
                    let bits = sh.as_limbs()[0] as usize;
                    if bits.is_multiple_of(8) {
                        if let SymExpr::Concat32(bytes) = self.exprs[b.index()] {
                            let sb = bits / 8;
                            let mut out = [SymId::ZERO; 32];
                            out[sb..32].copy_from_slice(&bytes[0..32 - sb]);
                            return self.concat32(out);
                        }
                    }
                }
            }
            SymBinOp::Sar => {
                if a == SymId::ZERO {
                    return b;
                }
                if b == SymId::ZERO {
                    return SymId::ZERO;
                }
            }
            SymBinOp::Byte => {
                // EVM operand order: a = byte index, b = word.
                if let Some(idx_u) = self.as_const(a) {
                    if idx_u >= U256::from(32u64) {
                        return SymId::ZERO;
                    }
                    return self.extract_byte(b, idx_u.byte(0));
                }
            }
            SymBinOp::SignExtend => {
                if let Some(pos) = self.as_const(a) {
                    if pos >= U256::from(31u64) {
                        return b;
                    }
                }
            }
        }

        self.intern_expr(SymExpr::Binary(op, a, b))
    }

    /// Ternary operation (`ADDMOD`, `MULMOD`) with immediate O(1) constant folding.
    pub fn ternary(&mut self, op: SymTernOp, a: SymId, b: SymId, n: SymId) -> SymId {
        if n == SymId::ZERO {
            return SymId::ZERO;
        }
        if let (Some(va), Some(vb), Some(vn)) =
            (self.as_const(a), self.as_const(b), self.as_const(n))
        {
            let res = match op {
                SymTernOp::AddMod => va.add_mod(vb, vn),
                SymTernOp::MulMod => va.mul_mod(vb, vn),
            };
            return self.const_u256(res);
        }
        self.intern_expr(SymExpr::Ternary(op, a, b, n))
    }

    pub fn ite(&mut self, cond: SymId, then_val: SymId, else_val: SymId) -> SymId {
        if let Some(c) = self.as_const(cond) {
            return if c.is_zero() { else_val } else { then_val };
        }
        if then_val == else_val {
            return then_val;
        }
        self.intern_expr(SymExpr::Ite {
            cond,
            then_val,
            else_val,
        })
    }
}

/// Evaluates an EVM 256-bit binary operator on concrete `U256` operands with exact Yellow Paper semantics.
pub fn eval_evm_binop(op: SymBinOp, a: U256, b: U256) -> U256 {
    match op {
        SymBinOp::Add => a.wrapping_add(b),
        SymBinOp::Sub => a.wrapping_sub(b),
        SymBinOp::Mul => a.wrapping_mul(b),
        SymBinOp::Div => {
            if b.is_zero() {
                U256::ZERO
            } else {
                a / b
            }
        }
        SymBinOp::SDiv => {
            if b.is_zero() {
                U256::ZERO
            } else {
                let sa = I256::from_raw(a);
                let sb = I256::from_raw(b);
                if sa == I256::MIN && sb == I256::MINUS_ONE {
                    I256::MIN.into_raw()
                } else {
                    sa.wrapping_div(sb).into_raw()
                }
            }
        }
        SymBinOp::Mod => {
            if b.is_zero() {
                U256::ZERO
            } else {
                a % b
            }
        }
        SymBinOp::SMod => {
            if b.is_zero() {
                U256::ZERO
            } else {
                let sa = I256::from_raw(a);
                let sb = I256::from_raw(b);
                if sa == I256::MIN && sb == I256::MINUS_ONE {
                    U256::ZERO
                } else {
                    sa.wrapping_rem(sb).into_raw()
                }
            }
        }
        SymBinOp::Exp => a.wrapping_pow(b),
        SymBinOp::SignExtend => {
            if a >= U256::from(31u64) {
                b
            } else {
                let bit_index = (a.byte(0) as usize) * 8 + 7;
                let sign_bit = U256::from(1u64) << bit_index;
                let low_mask: U256 = (sign_bit << 1usize) - U256::from(1u64);
                if (b & sign_bit).is_zero() {
                    b & low_mask
                } else {
                    b | !low_mask
                }
            }
        }
        SymBinOp::Lt => U256::from(u64::from(a < b)),
        SymBinOp::Gt => U256::from(u64::from(a > b)),
        SymBinOp::SLt => U256::from(u64::from(I256::from_raw(a) < I256::from_raw(b))),
        SymBinOp::SGt => U256::from(u64::from(I256::from_raw(a) > I256::from_raw(b))),
        SymBinOp::Eq => U256::from(u64::from(a == b)),
        SymBinOp::And => a & b,
        SymBinOp::Or => a | b,
        SymBinOp::Xor => a ^ b,
        SymBinOp::Byte => {
            if a >= U256::from(32u64) {
                U256::ZERO
            } else {
                U256::from(b.to_be_bytes::<32>()[a.byte(0) as usize])
            }
        }
        SymBinOp::Shl => {
            if a >= U256::from(256u64) {
                U256::ZERO
            } else {
                b.wrapping_shl(a.as_limbs()[0] as usize)
            }
        }
        SymBinOp::Shr => {
            if a >= U256::from(256u64) {
                U256::ZERO
            } else {
                b.wrapping_shr(a.as_limbs()[0] as usize)
            }
        }
        SymBinOp::Sar => {
            let sb = I256::from_raw(b);
            if a >= U256::from(256u64) {
                if sb.is_negative() {
                    U256::MAX
                } else {
                    U256::ZERO
                }
            } else {
                (sb >> (a.as_limbs()[0] as usize)).into_raw()
            }
        }
    }
}
