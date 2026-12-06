//! Fixed-size zero-alloc EVM call-frame & internal-call disambiguation stack.
//!
//! Solves both cross-contract and cross-function PC collisions:
//! - Tracks external frames (`CALL`/`DELEGATECALL`/`STATICCALL`/`CALLCODE`/`CREATE`)
//!   recording both `code_addr` (executing bytecode) and `storage_addr` (state context).
//! - Tracks Solidity internal helper call stack (`internal_ret: [u32; 16]`) using
//!   exact `CallSite { pc, continuation }` edges from `loom_evm::cfg::Program`.

use alloy_primitives::Address;

use crate::types::FALLBACK_SELECTOR;

pub const MAX_EXTERNAL_DEPTH: usize = 64;
pub const MAX_INTERNAL_DEPTH: usize = 16;

/// One active external EVM call frame (zero heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct FrameCtx {
    pub code_addr: Address,
    pub storage_addr: Address,
    pub caller: Address,
    pub selector: u32,
    pub is_victim_code: bool,
    pub last_pc: Option<u32>,
    pub internal_sp: u8,
    pub internal_ret: [u32; MAX_INTERNAL_DEPTH],
    pub internal_ctx_hash: u16,
}

impl Default for FrameCtx {
    fn default() -> Self {
        Self {
            code_addr: Address::ZERO,
            storage_addr: Address::ZERO,
            caller: Address::ZERO,
            selector: FALLBACK_SELECTOR,
            is_victim_code: false,
            last_pc: None,
            internal_sp: 0,
            internal_ret: [0; MAX_INTERNAL_DEPTH],
            internal_ctx_hash: 0,
        }
    }
}

impl FrameCtx {
    /// Checks whether this frame matches `hit_selector` (`FALLBACK_SELECTOR` matches any).
    #[inline]
    pub fn matches_selector(&self, hit_selector: u32) -> bool {
        hit_selector == FALLBACK_SELECTOR || self.selector == hit_selector
    }

    /// Pushes an internal Solidity helper return continuation PC.
    #[inline]
    pub fn push_internal(&mut self, continuation_pc: u32) {
        let sp = self.internal_sp as usize;
        if sp < MAX_INTERNAL_DEPTH {
            self.internal_ret[sp] = continuation_pc;
            self.internal_sp += 1;
            self.recompute_hash();
        }
    }

    /// Pops internal return continuation PC if `pc` matches the top continuation.
    #[inline]
    pub fn maybe_pop_internal(&mut self, pc: u32) {
        let sp = self.internal_sp as usize;
        if sp > 0 && self.internal_ret[sp - 1] == pc {
            self.internal_sp -= 1;
            self.recompute_hash();
        }
    }

    #[inline]
    fn recompute_hash(&mut self) {
        let mut h: u32 = 0x811c_9dc5;
        for &ret_pc in &self.internal_ret[..(self.internal_sp as usize)] {
            h ^= ret_pc;
            h = h.wrapping_mul(0x0100_0193);
        }
        self.internal_ctx_hash = (h ^ (h >> 16)) as u16;
    }
}

/// Inline stack of active external frames.
#[derive(Clone, Debug)]
pub struct FrameStack {
    frames: [FrameCtx; MAX_EXTERNAL_DEPTH],
    depth: usize,
}

impl Default for FrameStack {
    fn default() -> Self {
        Self {
            frames: [FrameCtx::default(); MAX_EXTERNAL_DEPTH],
            depth: 0,
        }
    }
}

impl FrameStack {
    #[inline]
    pub fn reset(&mut self) {
        self.depth = 0;
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.depth
    }

    #[inline]
    pub fn push(&mut self, ctx: FrameCtx) {
        if self.depth < MAX_EXTERNAL_DEPTH {
            self.frames[self.depth] = ctx;
            self.depth += 1;
        }
    }

    #[inline]
    pub fn pop(&mut self) {
        if self.depth > 0 {
            self.depth -= 1;
        }
    }

    #[inline]
    pub fn top(&self) -> Option<&FrameCtx> {
        if self.depth > 0 {
            Some(&self.frames[self.depth - 1])
        } else {
            None
        }
    }

    #[inline]
    pub fn top_mut(&mut self) -> Option<&mut FrameCtx> {
        if self.depth > 0 {
            Some(&mut self.frames[self.depth - 1])
        } else {
            None
        }
    }
}

/// Extracts the 4-byte selector from call input bytes (or `FALLBACK_SELECTOR`).
#[inline]
pub fn selector_from_bytes(input: &[u8]) -> u32 {
    if input.len() >= 4 {
        u32::from_be_bytes([input[0], input[1], input[2], input[3]])
    } else {
        FALLBACK_SELECTOR
    }
}
