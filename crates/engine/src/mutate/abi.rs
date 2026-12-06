//! Exact Solidity ABI value model, signature parser, and offset-accurate encoder.
//!
//! Eliminates heuristic `abifix` by generating and mutating structured `AbiValue`s
//! (including arbitrarily nested tuples, dynamic arrays, and `bytes` payloads such as
//! LiFi's `LibSwap.SwapData[]`) and re-encoding exact 32-byte head/tail offsets.

use alloy_primitives::{Address, U256};

use crate::mutate::pools::DynamicPools;
use crate::rng::Rng;
use crate::types::{AbiSchema, AbiType, FALLBACK_SELECTOR};

/// Concrete typed Solidity ABI value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AbiValue {
    Uint(u16, U256),
    Int(u16, U256),
    Address(Address),
    Bool(bool),
    BytesFixed(u8, [u8; 32]),
    Bytes(Vec<u8>),
    String(Vec<u8>),
    Array(AbiType, Vec<AbiValue>),
    FixedArray(AbiType, Vec<AbiValue>),
    Tuple(Vec<AbiValue>),
}

impl AbiValue {
    pub fn abi_type(&self) -> AbiType {
        match self {
            Self::Uint(b, _) => AbiType::Uint(*b),
            Self::Int(b, _) => AbiType::Int(*b),
            Self::Address(_) => AbiType::Address,
            Self::Bool(_) => AbiType::Bool,
            Self::BytesFixed(n, _) => AbiType::BytesFixed(*n),
            Self::Bytes(_) => AbiType::Bytes,
            Self::String(_) => AbiType::String,
            Self::Array(inner, _) => AbiType::Array(Box::new(inner.clone())),
            Self::FixedArray(inner, elems) => AbiType::FixedArray(Box::new(inner.clone()), elems.len()),
            Self::Tuple(elems) => AbiType::Tuple(elems.iter().map(Self::abi_type).collect()),
        }
    }

    pub fn is_dynamic(&self) -> bool {
        self.abi_type().is_dynamic()
    }
}

/// Encodes `selector || abi.encode(values...)` with exact Solidity ABI head/tail offsets.
pub fn encode_call(selector: u32, values: &[AbiValue]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + values.len() * 32);
    if selector != FALLBACK_SELECTOR {
        out.extend_from_slice(&selector.to_be_bytes());
    }
    let encoded = encode_tuple_body(values);
    out.extend_from_slice(&encoded);
    out
}

fn encode_tuple_body(values: &[AbiValue]) -> Vec<u8> {
    let head_len: usize = values.iter().map(|v| v.abi_type().head_words() * 32).sum();
    let mut head = Vec::with_capacity(head_len);
    let mut tail = Vec::new();

    for val in values {
        if val.is_dynamic() {
            let offset = head_len + tail.len();
            head.extend_from_slice(&U256::from(offset as u64).to_be_bytes::<32>());
            encode_dynamic_tail(val, &mut tail);
        } else {
            encode_static(val, &mut head);
        }
    }
    head.extend_from_slice(&tail);
    head
}

fn encode_static(val: &AbiValue, out: &mut Vec<u8>) {
    match val {
        AbiValue::Uint(bits, v) => {
            let masked = if *bits >= 256 {
                *v
            } else {
                let mask = (U256::from(1u64) << (*bits as usize)) - U256::from(1u64);
                *v & mask
            };
            out.extend_from_slice(&masked.to_be_bytes::<32>());
        }
        AbiValue::Int(bits, v) => {
            let ext = sign_extend_u256(*v, *bits);
            out.extend_from_slice(&ext.to_be_bytes::<32>());
        }
        AbiValue::Address(addr) => {
            let mut word = [0u8; 32];
            word[12..32].copy_from_slice(addr.as_slice());
            out.extend_from_slice(&word);
        }
        AbiValue::Bool(b) => {
            let mut word = [0u8; 32];
            word[31] = u8::from(*b);
            out.extend_from_slice(&word);
        }
        AbiValue::BytesFixed(n, raw) => {
            let mut word = [0u8; 32];
            let len = usize::from(*n).min(32);
            word[..len].copy_from_slice(&raw[..len]);
            out.extend_from_slice(&word);
        }
        AbiValue::FixedArray(_, elems) | AbiValue::Tuple(elems) => {
            for e in elems {
                encode_static(e, out);
            }
        }
        _ => {
            // Unreachable for static values, safe zero-word fallback.
            out.extend_from_slice(&[0u8; 32]);
        }
    }
}

fn encode_dynamic_tail(val: &AbiValue, out: &mut Vec<u8>) {
    match val {
        AbiValue::Bytes(bytes) | AbiValue::String(bytes) => {
            out.extend_from_slice(&U256::from(bytes.len() as u64).to_be_bytes::<32>());
            out.extend_from_slice(bytes);
            let rem = bytes.len() % 32;
            if rem != 0 {
                out.resize(out.len() + (32 - rem), 0);
            }
        }
        AbiValue::Array(_, elems) => {
            out.extend_from_slice(&U256::from(elems.len() as u64).to_be_bytes::<32>());
            let body = encode_tuple_body(elems);
            out.extend_from_slice(&body);
        }
        AbiValue::FixedArray(_, elems) | AbiValue::Tuple(elems) => {
            let body = encode_tuple_body(elems);
            out.extend_from_slice(&body);
        }
        other => encode_static(other, out),
    }
}

/// Parses a Solidity signature string (e.g. `"foo(address,(uint256,bytes)[])"`)
/// into an `AbiSchema`.
pub fn parse_signature(selector: u32, sig: &str) -> Option<AbiSchema> {
    let open = sig.find('(')?;
    let close = sig.rfind(')')?;
    if close < open {
        return None;
    }
    let name = sig[..open].trim().to_string();
    let inner = &sig[open + 1..close];
    let params = parse_type_list(inner)?;
    Some(AbiSchema {
        selector,
        name: (!name.is_empty()).then_some(name),
        params,
        payable: true,
    })
}

fn parse_type_list(s: &str) -> Option<Vec<AbiType>> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Some(Vec::new());
    }
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in trimmed.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(trimmed[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(trimmed[start..].trim());
    parts.into_iter().map(parse_type).collect()
}

fn parse_type(s: &str) -> Option<AbiType> {
    let s = s.trim();
    if let Some(base) = s.strip_suffix("[]") {
        return Some(AbiType::Array(Box::new(parse_type(base)?)));
    }
    if s.ends_with(']') {
        if let Some(open) = s.rfind('[') {
            if let Ok(len) = s[open + 1..s.len() - 1].parse::<usize>() {
                let inner = parse_type(&s[..open])?;
                return Some(AbiType::FixedArray(Box::new(inner), len));
            }
        }
    }
    if s.starts_with('(') && s.ends_with(')') {
        let elems = parse_type_list(&s[1..s.len() - 1])?;
        return Some(AbiType::Tuple(elems));
    }
    match s {
        "address" => Some(AbiType::Address),
        "bool" => Some(AbiType::Bool),
        "bytes" => Some(AbiType::Bytes),
        "string" => Some(AbiType::String),
        "uint" => Some(AbiType::Uint(256)),
        "int" => Some(AbiType::Int(256)),
        _ if s.starts_with("uint") => {
            let bits = s[4..].parse::<u16>().ok()?;
            Some(AbiType::Uint(bits))
        }
        _ if s.starts_with("int") => {
            let bits = s[3..].parse::<u16>().ok()?;
            Some(AbiType::Int(bits))
        }
        _ if s.starts_with("bytes") => {
            let n = s[5..].parse::<u8>().ok()?;
            Some(AbiType::BytesFixed(n.clamp(1, 32)))
        }
        _ => None,
    }
}

/// Generates a structured, ABI-valid random `AbiValue` biased toward pool constants,
/// live addresses, and harvested artifacts.
pub fn random_abi_value(
    ty: &AbiType,
    rng: &mut Rng,
    pools: &DynamicPools,
    depth: usize,
) -> AbiValue {
    match ty {
        AbiType::Uint(bits) => {
            let v = sample_scalar(rng, pools);
            let masked = if *bits >= 256 {
                v
            } else {
                v & ((U256::from(1u64) << (*bits as usize)) - U256::from(1u64))
            };
            AbiValue::Uint(*bits, masked)
        }
        AbiType::Int(bits) => {
            let v = sample_scalar(rng, pools);
            AbiValue::Int(*bits, sign_extend_u256(v, *bits))
        }
        AbiType::Address => AbiValue::Address(sample_address(rng, pools)),
        AbiType::Bool => AbiValue::Bool(rng.coin(1, 2)),
        AbiType::BytesFixed(n) => {
            let raw = if let Some(w) = pools.sample_word(rng) {
                w.to_be_bytes::<32>()
            } else {
                rng.next_bytes::<32>()
            };
            AbiValue::BytesFixed(*n, raw)
        }
        AbiType::Bytes | AbiType::String => {
            let payload = sample_bytes_payload(rng, pools);
            if matches!(ty, AbiType::String) {
                AbiValue::String(payload)
            } else {
                AbiValue::Bytes(payload)
            }
        }
        AbiType::Array(inner) => {
            // Include empty arrays (`len == 0`, ~35% chance) as well as 1..=2 populated elements
            // (satisfies empty-array guards like RuggedArt `_tokenIds = []` AND populated `SwapData[]`).
            let len = if depth >= 3 || rng.coin(35, 100) {
                0
            } else {
                1 + rng.below_usize(2)
            };
            let elems = (0..len)
                .map(|_| random_abi_value(inner, rng, pools, depth + 1))
                .collect();
            AbiValue::Array((**inner).clone(), elems)
        }
        AbiType::FixedArray(inner, len) => {
            let cap = (*len).min(8);
            let elems = (0..cap)
                .map(|_| random_abi_value(inner, rng, pools, depth + 1))
                .collect();
            AbiValue::FixedArray((**inner).clone(), elems)
        }
        AbiType::Tuple(fields) => {
            let elems = fields
                .iter()
                .map(|f| random_abi_value(f, rng, pools, depth + 1))
                .collect();
            AbiValue::Tuple(elems)
        }
    }
}

/// Generates a structured ABI-valid calldata buffer for `schema`.
pub fn random_calldata_for_schema(
    schema: &AbiSchema,
    rng: &mut Rng,
    pools: &DynamicPools,
) -> Vec<u8> {
    let vals: Vec<AbiValue> = schema
        .params
        .iter()
        .map(|ty| random_abi_value(ty, rng, pools, 0))
        .collect();
    encode_call(schema.selector, &vals)
}

fn sample_scalar(rng: &mut Rng, pools: &DynamicPools) -> U256 {
    match rng.below(10) {
        0..=5 => pools.sample_word(rng).unwrap_or_else(|| interesting_u256(rng)),
        6..=7 => interesting_u256(rng),
        _ => U256::from_be_bytes(rng.next_bytes::<32>()),
    }
}

fn sample_address(rng: &mut Rng, pools: &DynamicPools) -> Address {
    // 12% native ETH / zero-address sentinel (e.g. LiFi `sendingAssetId == address(0)`).
    if rng.coin(12, 100) {
        return Address::ZERO;
    }
    if !pools.addresses.is_empty() && (pools.fork_mode || rng.coin(98, 100)) {
        return pools.addresses[rng.below_usize(pools.addresses.len())];
    }
    if let Some(w) = pools.sample_word(rng) {
        let bytes = w.to_be_bytes::<32>();
        return Address::from_slice(&bytes[12..32]);
    }
    Address::from(rng.next_bytes::<20>())
}

/// Exact Solidity `signextend` of the low `bits` of `v` into a valid two's-complement `int<bits>` word.
#[inline]
pub fn sign_extend_u256(v: U256, bits: u16) -> U256 {
    if bits == 0 || bits >= 256 {
        return v;
    }
    let b = bits as usize;
    let mask = (U256::from(1u64) << b) - U256::from(1u64);
    let low = v & mask;
    let sign_bit = U256::from(1u64) << (b - 1);
    if !(low & sign_bit).is_zero() {
        low | !mask
    } else {
        low
    }
}

/// Enforces exact Solidity >=0.8 ABI bitwidth / sign-extension validity for a single 32-byte word.
#[inline]
pub fn mask_word_for_abi_type(v: U256, ty: &AbiType) -> U256 {
    match *ty {
        AbiType::Bool => U256::from(u64::from((v.as_limbs()[0] & 1) != 0)),
        AbiType::Address => {
            let mask = (U256::from(1u64) << 160) - U256::from(1u64);
            v & mask
        }
        AbiType::Uint(bits) if bits > 0 && bits < 256 => {
            let mask = (U256::from(1u64) << (bits as usize)) - U256::from(1u64);
            v & mask
        }
        AbiType::Int(bits) if bits > 0 && bits < 256 => sign_extend_u256(v, bits),
        AbiType::BytesFixed(n) if n > 0 && n < 32 => {
            let mut b = v.to_be_bytes::<32>();
            b[usize::from(n)..].fill(0);
            U256::from_be_bytes(b)
        }
        _ => v,
    }
}

fn sample_bytes_payload(rng: &mut Rng, pools: &DynamicPools) -> Vec<u8> {
    match rng.below(4) {
        // Synthesize an ERC20-like call payload (`transferFrom` / `transfer`) for arbitrary_call probes!
        0 => {
            let mut out = Vec::with_capacity(100);
            out.extend_from_slice(&[0x23, 0xb8, 0x72, 0xdd]); // transferFrom(address,address,uint256)
            for _ in 0..2 {
                let addr = sample_address(rng, pools);
                out.extend_from_slice(&[0u8; 12]);
                out.extend_from_slice(addr.as_slice());
            }
            out.extend_from_slice(&U256::from(1_000_000u64).to_be_bytes::<32>());
            out
        }
        1 => {
            let mut out = Vec::with_capacity(68);
            out.extend_from_slice(&[0xa9, 0x05, 0x9c, 0xbb]); // transfer(address,uint256)
            let addr = sample_address(rng, pools);
            out.extend_from_slice(&[0u8; 12]);
            out.extend_from_slice(addr.as_slice());
            out.extend_from_slice(&U256::from(1_000_000u64).to_be_bytes::<32>());
            out
        }
        2 => Vec::new(),
        _ => {
            let words = 1 + rng.below_usize(3);
            let mut out = Vec::with_capacity(4 + words * 32);
            out.extend_from_slice(&rng.next_bytes::<4>());
            for _ in 0..words {
                let w = pools.sample_word(rng).unwrap_or(U256::ZERO);
                out.extend_from_slice(&w.to_be_bytes::<32>());
            }
            out
        }
    }
}

pub fn interesting_u256(rng: &mut Rng) -> U256 {
    const VALS: [u64; 14] = [
        0,
        1,
        2,
        10,
        100,
        1_000,
        10_000,
        1_000_000,
        1_000_000_000,
        1_000_000_000_000_000_000,
        u32::MAX as u64,
        u64::MAX,
        500_000_000_000_000_000,
        40_000,
    ];
    match rng.below(16) {
        0..=13 => U256::from(VALS[rng.below_usize(VALS.len())]),
        14 => U256::MAX,
        _ => U256::from(1u64) << (rng.below(256) as usize),
    }
}
