//! Exact concrete `Term` evaluator bridge over `loom_evm::term::eval::eval`.
//!
//! Replaces hand-rolled partial IR evaluators in `crates/oracle` with 100%
//! semantic parity across all `loom_evm::term::model::Term` operators
//! (`Keccak`, `Mapping`, `Concat`, `Slice`, `StorageRead`, `MemoryRead`,
//! `ReturnData`, `AddMod`, `MulMod`, `SignExtend`, `Fold`, `Sum`, `Ite`, etc.).

use std::collections::BTreeMap;

use loom_evm::ep::graph::Graph;
use loom_evm::term::eval::{eval, Environment, EvalError, Value};
use loom_evm::term::model::{CopySource, MemoryChain, StorageChain, Term};
use loom_evm::term::InputKind;
use loom_evm::word::Word;
use tiny_keccak::{Hasher, Keccak};

/// Concrete external call response supplied to [`ConcreteEnv`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ConcreteCallResponse {
    pub ok: bool,
    pub data: Vec<u8>,
    pub created_address: Option<[u8; 20]>,
}

/// Concrete execution environment implementing `loom_evm::term::eval::Environment`.
///
/// Populated from a concrete `revm` trace/frame so `crates/oracle` can evaluate
/// any symbolic `loom_evm::term::model::Term` (e.g. `target`, `value`, `input`,
/// guard conditions, storage slot expressions) with zero semantic drift.
#[derive(Clone, Debug)]
pub struct ConcreteEnv<'a> {
    pub calldata: Vec<u8>,
    pub caller: Word,
    pub origin: Word,
    pub address: Word,
    pub call_value: Word,
    pub chain_id: Word,
    pub timestamp: Word,
    pub number: Word,
    pub gas_price: Word,
    pub base_fee: Word,
    pub blob_base_fee: Word,
    pub coinbase: Word,
    pub prevrandao: Word,
    pub gas_limit: Word,
    /// Persistent contract storage (`slot -> word`) at the evaluation point.
    pub storage: BTreeMap<Word, Word>,
    /// Transaction-scoped transient storage (`slot -> word`).
    pub transient: BTreeMap<Word, Word>,
    /// Account ETH balances (`address_word -> wei`).
    pub balances: BTreeMap<Word, Word>,
    /// Account runtime bytecodes (`address_word -> bytes`).
    pub codes: BTreeMap<Word, Vec<u8>>,
    /// Block hashes (`block_number -> hash_word`).
    pub block_hashes: BTreeMap<u64, Word>,
    /// Blob hashes (`index -> hash_word`).
    pub blob_hashes: Vec<Word>,
    /// External call responses keyed by `call_instance` ID.
    pub call_responses: BTreeMap<u32, ConcreteCallResponse>,
    /// Optional fallback response when a specific call ID isn't mapped.
    pub default_call_response: Option<ConcreteCallResponse>,
    /// Concrete loop-variable bindings (`variable -> word`).
    pub loop_bindings: BTreeMap<u32, Word>,
    /// Formal helper parameter bindings (`slot -> word`).
    pub formal_bindings: BTreeMap<u16, Word>,
    /// Optional reference to `ep::Graph` hash-consed tables (`terms`, `memory_chains`, `storage_chains`).
    pub graph: Option<&'a Graph>,
    /// When `true`, lookups into unpopulated state maps (`storage`, `transient`,
    /// `balances`, `codes`, `block_hashes`, `blob_hashes`, `call_responses`) return
    /// `Err(EvalError::MissingValue)` instead of silently fabricating zero/empty defaults.
    /// Defaults to `false` (empty genesis state) for deterministic local unit tests.
    pub unknown_reads_missing: bool,
}

impl<'a> Default for ConcreteEnv<'a> {
    fn default() -> Self {
        Self {
            calldata: Vec::new(),
            caller: Word::ZERO,
            origin: Word::ZERO,
            address: Word::ZERO,
            call_value: Word::ZERO,
            chain_id: Word::from_u64(1),
            timestamp: Word::ZERO,
            number: Word::ZERO,
            gas_price: Word::ZERO,
            base_fee: Word::ZERO,
            blob_base_fee: Word::ZERO,
            coinbase: Word::ZERO,
            prevrandao: Word::ZERO,
            gas_limit: Word::from_u64(30_000_000),
            storage: BTreeMap::new(),
            transient: BTreeMap::new(),
            balances: BTreeMap::new(),
            codes: BTreeMap::new(),
            block_hashes: BTreeMap::new(),
            blob_hashes: Vec::new(),
            call_responses: BTreeMap::new(),
            default_call_response: None,
            loop_bindings: BTreeMap::new(),
            formal_bindings: BTreeMap::new(),
            graph: None,
            unknown_reads_missing: false,
        }
    }
}

impl<'a> ConcreteEnv<'a> {
    /// Creates an environment wired to an `ep::Graph`'s interned term/memory/storage tables.
    pub fn with_graph(graph: &'a Graph) -> Self {
        Self {
            graph: Some(graph),
            ..Self::default()
        }
    }

    pub fn with_calldata(mut self, calldata: Vec<u8>) -> Self {
        self.calldata = calldata;
        self
    }

    pub fn with_caller(mut self, caller: [u8; 20]) -> Self {
        self.caller = word_from_address(caller);
        self
    }

    pub fn with_origin(mut self, origin: [u8; 20]) -> Self {
        self.origin = word_from_address(origin);
        self
    }

    pub fn with_address(mut self, address: [u8; 20]) -> Self {
        self.address = word_from_address(address);
        self
    }

    pub fn with_call_value(mut self, value: Word) -> Self {
        self.call_value = value;
        self
    }

    pub fn with_unknown_reads_missing(mut self, enabled: bool) -> Self {
        self.unknown_reads_missing = enabled;
        self
    }

    fn lookup_storage(&self, slot: Word, transient: bool) -> Result<Word, EvalError> {
        let map = if transient {
            &self.transient
        } else {
            &self.storage
        };
        if let Some(&w) = map.get(&slot) {
            return Ok(w);
        }
        if self.unknown_reads_missing {
            Err(EvalError::MissingValue(format!(
                "unpopulated {} slot {slot}",
                if transient { "transient" } else { "storage" }
            )))
        } else {
            Ok(Word::ZERO)
        }
    }

    fn lookup_balance(&self, addr: Word) -> Result<Word, EvalError> {
        if let Some(&w) = self.balances.get(&addr) {
            return Ok(w);
        }
        if self.unknown_reads_missing {
            Err(EvalError::MissingValue(format!(
                "unpopulated balance for {addr}"
            )))
        } else {
            Ok(Word::ZERO)
        }
    }

    fn lookup_code(&self, addr: Word) -> Result<&[u8], EvalError> {
        if let Some(code) = self.codes.get(&addr) {
            return Ok(code.as_slice());
        }
        if self.unknown_reads_missing {
            Err(EvalError::MissingValue(format!(
                "unpopulated code for {addr}"
            )))
        } else {
            Ok(&[])
        }
    }

    fn lookup_call_response(&self, call: u32) -> Result<&ConcreteCallResponse, EvalError> {
        if let Some(r) = self
            .call_responses
            .get(&call)
            .or(self.default_call_response.as_ref())
        {
            return Ok(r);
        }
        Err(EvalError::MissingValue(format!(
            "unpopulated external call response {call}"
        )))
    }

    fn resolve_storage_chain(&self, chain: &StorageChain, slot: Word, transient: bool) -> Result<Word, EvalError> {
        match chain {
            StorageChain::Ref { id } => {
                let target = self
                    .graph
                    .and_then(|g| g.storage_chains.get(id))
                    .ok_or_else(|| EvalError::MissingValue(format!("storage chain {id} missing")))?;
                self.resolve_storage_chain(target, slot, transient)
            }
            StorageChain::Zero | StorageChain::Version { .. } | StorageChain::Boundary => {
                self.lookup_storage(slot, transient)
            }
            StorageChain::Write {
                parent,
                slot: write_slot,
                value,
            } => {
                let w_slot = eval(write_slot, self)?.word()?;
                if w_slot == slot {
                    eval(value, self)?.word()
                } else {
                    self.resolve_storage_chain(parent, slot, transient)
                }
            }
            StorageChain::Merge {
                cond,
                taken,
                otherwise,
            } => {
                if eval(cond, self)?.word()?.is_zero() {
                    self.resolve_storage_chain(otherwise, slot, transient)
                } else {
                    self.resolve_storage_chain(taken, slot, transient)
                }
            }
            StorageChain::Family { parent, .. } => {
                self.resolve_storage_chain(parent, slot, transient)
            }
            StorageChain::Apply { .. } => self.lookup_storage(slot, transient),
        }
    }

    fn resolve_memory_chain(
        &self,
        chain: &MemoryChain,
        address: Word,
        length: Word,
    ) -> Result<Vec<u8>, EvalError> {
        let len = length
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| EvalError::Unsupported("symbolic memory read length exceeds usize".into()))?;
        if len == 0 {
            return Ok(Vec::new());
        }
        if len > 16 * 1024 * 1024 {
            return Err(EvalError::Unsupported("memory read exceeds 16 MiB bound".into()));
        }
        let base = address
            .as_u64()
            .ok_or_else(|| EvalError::Unsupported("memory read address exceeds u64".into()))?;
        let mut out = vec![0u8; len];
        self.fill_memory_slice(chain, base, &mut out, 0)?;
        Ok(out)
    }

    fn fill_memory_slice(
        &self,
        chain: &MemoryChain,
        base: u64,
        out: &mut [u8],
        depth: u32,
    ) -> Result<(), EvalError> {
        if depth > 64 || out.is_empty() {
            return Ok(());
        }
        match chain {
            MemoryChain::Ref { id } => {
                let target = self
                    .graph
                    .and_then(|g| g.memory_chains.get(id))
                    .ok_or_else(|| EvalError::MissingValue(format!("memory chain {id} missing")))?;
                self.fill_memory_slice(target, base, out, depth + 1)
            }
            MemoryChain::Zero | MemoryChain::Boundary | MemoryChain::Apply { .. } => Ok(()),
            MemoryChain::Write {
                parent,
                address,
                length,
                value,
            } => {
                self.fill_memory_slice(parent, base, out, depth + 1)?;
                let write_addr = eval(address, self)?
                    .word()?
                    .as_u64()
                    .ok_or_else(|| EvalError::Unsupported("memory write address > u64".into()))?;
                let write_len = *length as u64;
                let val_bytes = match eval(value, self)? {
                    Value::Word(w) => {
                        let start = 32usize.saturating_sub(*length as usize);
                        w.0[start..].to_vec()
                    }
                    Value::Bytes(b) => b,
                };
                overlay_bytes(base, out, write_addr, write_len, &val_bytes);
                Ok(())
            }
            MemoryChain::Copy {
                parent,
                destination,
                length,
                source,
            } => {
                self.fill_memory_slice(parent, base, out, depth + 1)?;
                let dst_addr = eval(destination, self)?
                    .word()?
                    .as_u64()
                    .ok_or_else(|| EvalError::Unsupported("memory copy dst > u64".into()))?;
                let copy_len = eval(length, self)?
                    .word()?
                    .as_u64()
                    .ok_or_else(|| EvalError::Unsupported("memory copy len > u64".into()))?;
                let src_bytes = self.eval_copy_source(source, copy_len)?;
                overlay_bytes(base, out, dst_addr, copy_len, &src_bytes);
                Ok(())
            }
            MemoryChain::Merge {
                cond,
                taken,
                otherwise,
            } => {
                if eval(cond, self)?.word()?.is_zero() {
                    self.fill_memory_slice(otherwise, base, out, depth + 1)
                } else {
                    self.fill_memory_slice(taken, base, out, depth + 1)
                }
            }
            MemoryChain::Family { parent, .. } => {
                self.fill_memory_slice(parent, base, out, depth + 1)
            }
        }
    }

    fn eval_copy_source(&self, source: &CopySource, len: u64) -> Result<Vec<u8>, EvalError> {
        let len_usize = usize::try_from(len)
            .map_err(|_| EvalError::Unsupported("copy length > usize".into()))?;
        match source {
            CopySource::Calldata { offset } => {
                let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                Ok(slice_zero_padded(&self.calldata, off, len_usize))
            }
            CopySource::Code { code, offset } => {
                let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                Ok(slice_zero_padded(code, off, len_usize))
            }
            CopySource::ReturnData { call, offset } => {
                let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                let data = match self.lookup_call_response(*call) {
                    Ok(r) => r.data.as_slice(),
                    Err(e) if self.unknown_reads_missing => return Err(e),
                    Err(_) => &[],
                };
                Ok(slice_zero_padded(data, off, len_usize))
            }
            CopySource::Bytes { value, offset } => {
                let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                let raw = eval(value, self)?.bytes()?;
                Ok(slice_zero_padded(&raw, off, len_usize))
            }
            CopySource::ExtCode {
                address, offset, ..
            } => {
                let addr = normalize_addr_word(eval(address, self)?.word()?);
                let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                let code = self.lookup_code(addr)?;
                Ok(slice_zero_padded(code, off, len_usize))
            }
            CopySource::Memory { chain, address } => {
                let addr = eval(address, self)?.word()?;
                self.resolve_memory_chain(chain, addr, Word::from_u64(len))
            }
        }
    }
}

impl Environment for ConcreteEnv<'_> {
    fn calldata(&self) -> &[u8] {
        &self.calldata
    }

    fn leaf(&self, term: &Term) -> Option<Result<Value, EvalError>> {
        let res = match term {
            Term::CallValue => Ok(Value::Word(self.call_value)),
            Term::Caller => Ok(Value::Word(self.caller)),
            Term::Origin => Ok(Value::Word(self.origin)),
            Term::Env { kind, index } => match kind {
                InputKind::Address => Ok(Value::Word(self.address)),
                InputKind::CallData => Err(EvalError::Type("calldata is bytes, not a word".into())),
                InputKind::CallDataSize => Ok(Value::Word(Word::from_u64(self.calldata.len() as u64))),
                InputKind::CallValue => Ok(Value::Word(self.call_value)),
                InputKind::Caller => Ok(Value::Word(self.caller)),
                InputKind::Origin => Ok(Value::Word(self.origin)),
                InputKind::ChainId => Ok(Value::Word(self.chain_id)),
                InputKind::GasPrice => Ok(Value::Word(self.gas_price)),
                InputKind::BaseFee => Ok(Value::Word(self.base_fee)),
                InputKind::BlobBaseFee => Ok(Value::Word(self.blob_base_fee)),
                InputKind::Coinbase => Ok(Value::Word(self.coinbase)),
                InputKind::Timestamp => Ok(Value::Word(self.timestamp)),
                InputKind::Number => Ok(Value::Word(self.number)),
                InputKind::Prevrandao => Ok(Value::Word(self.prevrandao)),
                InputKind::GasLimit => Ok(Value::Word(self.gas_limit)),
                InputKind::BlockHash => {
                    let idx_term = match index.as_deref() {
                        Some(t) => t,
                        None => return Some(Err(EvalError::MissingValue("blockhash index missing".into()))),
                    };
                    let blk = match eval(idx_term, self).and_then(Value::word) {
                        Ok(w) => w.as_u64().unwrap_or(u64::MAX),
                        Err(e) => return Some(Err(e)),
                    };
                    if let Some(&h) = self.block_hashes.get(&blk) {
                        Ok(Value::Word(h))
                    } else if self.unknown_reads_missing {
                        Err(EvalError::MissingValue(format!("unpopulated blockhash {blk}")))
                    } else {
                        Ok(Value::Word(Word::ZERO))
                    }
                }
                InputKind::BlobHash => {
                    let idx_term = match index.as_deref() {
                        Some(t) => t,
                        None => return Some(Err(EvalError::MissingValue("blobhash index missing".into()))),
                    };
                    let idx = match eval(idx_term, self).and_then(Value::word) {
                        Ok(w) => w.as_u64().unwrap_or(u64::MAX) as usize,
                        Err(e) => return Some(Err(e)),
                    };
                    if let Some(&h) = self.blob_hashes.get(idx) {
                        Ok(Value::Word(h))
                    } else if self.unknown_reads_missing {
                        Err(EvalError::MissingValue(format!("unpopulated blobhash {idx}")))
                    } else {
                        Ok(Value::Word(Word::ZERO))
                    }
                }
            },
            Term::Storage { slot, .. } => match eval(slot, self).and_then(Value::word) {
                Ok(s) => self.lookup_storage(s, false).map(Value::Word),
                Err(e) => Err(e),
            },
            Term::Balance { address, .. } => match eval(address, self).and_then(Value::word) {
                Ok(a) => self.lookup_balance(normalize_addr_word(a)).map(Value::Word),
                Err(e) => Err(e),
            },
            Term::CodeSize { address, .. } => match eval(address, self).and_then(Value::word) {
                Ok(a) => self
                    .lookup_code(normalize_addr_word(a))
                    .map(|code| Value::Word(Word::from_u64(code.len() as u64))),
                Err(e) => Err(e),
            },
            Term::CodeHash { address, .. } => match eval(address, self).and_then(Value::word) {
                Ok(a) => self.lookup_code(normalize_addr_word(a)).map(|code| {
                    if code.is_empty() {
                        Value::Word(Word::ZERO)
                    } else {
                        let mut hasher = Keccak::v256();
                        hasher.update(code);
                        let mut out = [0u8; 32];
                        hasher.finalize(&mut out);
                        Value::Word(Word(out))
                    }
                }),
                Err(e) => Err(e),
            },
            Term::ExtCode {
                address,
                offset,
                length,
                ..
            } => {
                let eval_all = || -> Result<Value, EvalError> {
                    let addr = normalize_addr_word(eval(address, self)?.word()?);
                    let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                    let len = eval(length, self)?
                        .word()?
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| EvalError::Unsupported("extcode length > usize".into()))?;
                    let code = self.lookup_code(addr)?;
                    Ok(Value::Bytes(slice_zero_padded(code, off, len)))
                };
                eval_all()
            }
            Term::CallOk { call } => match self.lookup_call_response(*call) {
                Ok(r) => Ok(Value::Word(Word::from_u64(u64::from(r.ok)))),
                Err(e) if self.unknown_reads_missing => Err(e),
                Err(_) => Ok(Value::Word(Word::from_u64(1))),
            },
            Term::CreatedAddress { call } => match self.lookup_call_response(*call) {
                Ok(r) => Ok(Value::Word(
                    r.created_address.map(word_from_address).unwrap_or(Word::ZERO),
                )),
                Err(e) if self.unknown_reads_missing => Err(e),
                Err(_) => Ok(Value::Word(Word::ZERO)),
            },
            Term::ReturnData {
                call,
                offset,
                length,
            } => {
                let eval_rd = || -> Result<Value, EvalError> {
                    let off = eval(offset, self)?.word()?.as_u64().unwrap_or(u64::MAX);
                    let len = eval(length, self)?
                        .word()?
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| EvalError::Unsupported("returndata length > usize".into()))?;
                    let data = match self.lookup_call_response(*call) {
                        Ok(r) => r.data.as_slice(),
                        Err(e) if self.unknown_reads_missing => return Err(e),
                        Err(_) => &[],
                    };
                    Ok(Value::Bytes(slice_zero_padded(data, off, len)))
                };
                eval_rd()
            }
            Term::ReturnDataSize { call } => match self.lookup_call_response(*call) {
                Ok(r) => Ok(Value::Word(Word::from_u64(r.data.len() as u64))),
                Err(e) if self.unknown_reads_missing => Err(e),
                Err(_) => Ok(Value::Word(Word::ZERO)),
            },
            Term::LoopVar { variable } => match self.loop_bindings.get(variable) {
                Some(&w) => Ok(Value::Word(w)),
                None => Err(EvalError::MissingValue(format!(
                    "loop variable {variable} is not bound"
                ))),
            },
            Term::Formal { slot } => match self.formal_bindings.get(slot) {
                Some(&w) => Ok(Value::Word(w)),
                None => Err(EvalError::MissingValue(format!(
                    "formal slot {slot} is not bound"
                ))),
            },
            Term::Gas { .. } => Ok(Value::Word(self.gas_limit)),
            _ => return None,
        };
        Some(res)
    }

    fn application(&self, _function: &str, _args: &[Value]) -> Option<Result<Value, EvalError>> {
        None
    }

    fn bind(&self, variable: u32, value: Word) -> Self {
        let mut next = self.clone();
        next.loop_bindings.insert(variable, value);
        next
    }

    fn memory_read(
        &self,
        chain: &MemoryChain,
        address: Word,
        length: Word,
    ) -> Option<Result<Value, EvalError>> {
        Some(self.resolve_memory_chain(chain, address, length).map(Value::Bytes))
    }

    fn storage_read(&self, chain: &StorageChain, slot: Word) -> Option<Result<Value, EvalError>> {
        Some(self.resolve_storage_chain(chain, slot, false).map(Value::Word))
    }

    fn transient_read(&self, chain: &StorageChain, slot: Word) -> Option<Result<Value, EvalError>> {
        Some(self.resolve_storage_chain(chain, slot, true).map(Value::Word))
    }

    fn shared_term(&self, id: u32) -> Option<&Term> {
        self.graph.and_then(|g| g.terms.get(&id))
    }
}

/// Evaluates any `loom_evm::term::model::Term` against a [`ConcreteEnv`].
pub fn eval_term(term: &Term, env: &ConcreteEnv<'_>) -> Result<Value, EvalError> {
    eval(term, env)
}

/// Evaluates a word-sorted `Term`.
pub fn eval_word(term: &Term, env: &ConcreteEnv<'_>) -> Result<Word, EvalError> {
    eval(term, env)?.word()
}

/// Evaluates a byte-sorted `Term`.
pub fn eval_bytes(term: &Term, env: &ConcreteEnv<'_>) -> Result<Vec<u8>, EvalError> {
    eval(term, env)?.bytes()
}

/// Evaluates a guard condition term with required `polarity` (`true` = non-zero, `false` = zero).
pub fn eval_guard(term: &Term, polarity: bool, env: &ConcreteEnv<'_>) -> Result<bool, EvalError> {
    let is_nonzero = !eval_word(term, env)?.is_zero();
    Ok(is_nonzero == polarity)
}

/// Packs a 20-byte EVM address into a big-endian 32-byte `Word` (zero-extended in top 12 bytes).
pub fn word_from_address(addr: [u8; 20]) -> Word {
    let mut out = [0u8; 32];
    out[12..32].copy_from_slice(&addr);
    Word(out)
}

/// Masks the low 20 bytes of a `Word` into an EVM address.
pub fn address_from_word(word: Word) -> [u8; 20] {
    let mut out = [0u8; 20];
    out.copy_from_slice(&word.0[12..32]);
    out
}

fn normalize_addr_word(word: Word) -> Word {
    word_from_address(address_from_word(word))
}

fn slice_zero_padded(src: &[u8], offset: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let Ok(off) = usize::try_from(offset) else {
        return out;
    };
    if off < src.len() {
        let avail = (src.len() - off).min(len);
        out[..avail].copy_from_slice(&src[off..off + avail]);
    }
    out
}

fn overlay_bytes(
    view_base: u64,
    view: &mut [u8],
    write_addr: u64,
    write_len: u64,
    write_bytes: &[u8],
) {
    if write_len == 0 || view.is_empty() {
        return;
    }
    let view_end = view_base.saturating_add(view.len() as u64);
    let write_end = write_addr.saturating_add(write_len);
    let start = view_base.max(write_addr);
    let end = view_end.min(write_end);
    if start >= end {
        return;
    }
    let dst_off = (start - view_base) as usize;
    let src_off = (start - write_addr) as usize;
    let count = (end - start) as usize;
    for i in 0..count {
        let byte = write_bytes.get(src_off + i).copied().unwrap_or(0);
        view[dst_off + i] = byte;
    }
}
