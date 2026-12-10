//! ~1.59M-Parameter Static/Dynamic Quotiented `.lep` Hypergraph Pointer-Value MPNN
//! with exact analytical reverse-mode backpropagation, AdamW optimizer, and
//! deterministic `.loom_mpnn` binary checkpoint serialization.
//!
//! Architecture strictly follows `docs/design.md` §6.1 & §6.4:
//! - Compile-once Static Encoder (`E_static`):
//!   - 4 typed node classes (`RegionMorphism=0, SlotFamily=1, CallSite=2, FrontierGuard=3`)
//!   - 16-dim static node features projected to `D = 256`
//!   - `L = 3` relational message-passing layers over `6` edge relations
//!     (`Read=0, Write=1, Call=2, Guard=3, PostWrite=4, Conflict=5`) with residual LayerNorm + SiLU
//!   - ~1.384M parameters
//! - Incremental Dirty-Slot Dynamic Head (`forward_dynamic`):
//!   - Takes `&StaticEmbedding`, sparse dirty node deltas `(node_idx, [f32; 12])`, and `GoalSpec`
//!   - Updates ONLY affected dirty nodes + their 1-hop neighborhood + O(|affected|) incremental mean pool
//!   - Zero-initialized pointer logit head `ell_theta(a | s, g) == 0.0` at Day-0
//!   - Value head `V_theta(s, g) = sigmoid(z_V) in (0, 1)` (`0.5` at Day-0)
//!   - ~0.203M parameters -> **1,587,778 total f32 parameters (~6.06 MiB checkpoint)**

use crate::rng::DeterministicRng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

pub const D_MODEL: usize = 256;
pub const D_STATIC_IN: usize = 16;
pub const D_DYN_IN: usize = 12;
pub const D_DYN_HID: usize = 32;
pub const D_CTX: usize = 64;
pub const D_HEAD: usize = 64;
pub const NUM_LAYERS: usize = 3;
pub const NUM_NODE_TYPES: usize = 4;
pub const NUM_EDGE_RELS: usize = 6;
pub const NUM_DIR_RELS: usize = NUM_EDGE_RELS * 2;
pub const LN_EPS: f32 = 1e-5;

const CHECKPOINT_MAGIC: &[u8; 8] = b"LOOMMPNN";
const CHECKPOINT_VERSION: u32 = 1;

/// Four typed quotiented node classes in `H_lep(s)`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NodeClass {
    RegionMorphism = 0,
    SlotFamily = 1,
    CallSite = 2,
    FrontierGuard = 3,
}

/// Six typed relational edge classes in `H_lep(s)`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeRel {
    Read = 0,
    Write = 1,
    Call = 2,
    Guard = 3,
    PostWrite = 4,
    Conflict = 5,
}

/// Goal conditioning for `f_theta(H_lep(s), g)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GoalSpec {
    /// Primary economic conservation objective `phi_econ`.
    Econ,
    /// Specific graph node goal (e.g., a `FrontierGuard` node for Depth>=2 HER).
    Node(u32),
}

/// Target action scored by the pointer logit head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionTarget {
    /// Pointer to a node in `H_lep` (e.g., `RegionMorphism` or `CallSite`).
    Node(u32),
    /// Special `CommitTx` action closing the intra-tx router frame.
    CommitTx,
}

/// Output of `RelMpnn::forward_dynamic`.
#[derive(Debug, Clone)]
pub struct DynamicOutput {
    /// Pointer residual logits `ell_theta(a | s, g)` aligned 1-to-1 with input `actions`.
    /// Guaranteed identically `0.0` at Day-0 initialization.
    pub action_logits: Vec<f32>,
    /// Pre-sigmoid value logit `z_V`.
    pub value_logit: f32,
    /// Value probability `V_theta(s, g) = sigmoid(z_V) in (0, 1)`.
    pub value: f32,
}

/// Zero-magic-weight loss breakdown: `L = BCE(V_theta, z) + D_KL(pi_Gumbel || pi_theta)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LossBreakdown {
    pub total: f32,
    pub total_f64: f64,
    pub bce: f32,
    pub kl: f32,
    pub pred_v: f32,
}

/// Deterministic byte/index layout of the flat parameter vector.
#[derive(Debug, Clone, Copy)]
struct ParamLayout {
    node_type_emb: usize,
    static_proj_w: usize,
    static_proj_b: usize,
    in_ln_gamma: usize,
    in_ln_beta: usize,
    layer_rel_w: [[usize; NUM_EDGE_RELS]; NUM_LAYERS],
    layer_self_w: [usize; NUM_LAYERS],
    layer_self_b: [usize; NUM_LAYERS],
    layer_ln_gamma: [usize; NUM_LAYERS],
    layer_ln_beta: [usize; NUM_LAYERS],
    dyn_in_w: usize,
    dyn_static_w: usize,
    dyn_in_b: usize,
    dyn_self_w: usize,
    dyn_self_b: usize,
    dyn_msg_w: usize,
    dyn_rel_gate: usize,
    dyn_ln_gamma: usize,
    dyn_ln_beta: usize,
    econ_goal_emb: usize,
    node_goal_bias: usize,
    commit_tx_emb: usize,
    ctx_w_global: usize,
    ctx_w_goal: usize,
    ctx_b: usize,
    ptr_q_w: usize,
    ptr_q_b: usize,
    ptr_k_w: usize,
    ptr_k_b: usize,
    ptr_out_w: usize,
    ptr_bias: usize,
    val_h_w: usize,
    val_h_b: usize,
    val_out_w: usize,
    val_out_b: usize,
    total_params: usize,
}

impl ParamLayout {
    const fn alloc(off: &mut usize, len: usize) -> usize {
        let start = *off;
        *off += len;
        start
    }

    const fn build() -> Self {
        let mut off = 0usize;

        let node_type_emb = Self::alloc(&mut off, NUM_NODE_TYPES * D_MODEL);
        let static_proj_w = Self::alloc(&mut off, D_MODEL * D_STATIC_IN);
        let static_proj_b = Self::alloc(&mut off, D_MODEL);
        let in_ln_gamma = Self::alloc(&mut off, D_MODEL);
        let in_ln_beta = Self::alloc(&mut off, D_MODEL);

        let mut layer_rel_w = [[0usize; NUM_EDGE_RELS]; NUM_LAYERS];
        let mut layer_self_w = [0usize; NUM_LAYERS];
        let mut layer_self_b = [0usize; NUM_LAYERS];
        let mut layer_ln_gamma = [0usize; NUM_LAYERS];
        let mut layer_ln_beta = [0usize; NUM_LAYERS];

        let mut l = 0;
        while l < NUM_LAYERS {
            let mut r = 0;
            while r < NUM_EDGE_RELS {
                layer_rel_w[l][r] = Self::alloc(&mut off, D_MODEL * D_MODEL);
                r += 1;
            }
            layer_self_w[l] = Self::alloc(&mut off, D_MODEL * D_MODEL);
            layer_self_b[l] = Self::alloc(&mut off, D_MODEL);
            layer_ln_gamma[l] = Self::alloc(&mut off, D_MODEL);
            layer_ln_beta[l] = Self::alloc(&mut off, D_MODEL);
            l += 1;
        }

        let dyn_in_w = Self::alloc(&mut off, D_DYN_HID * D_DYN_IN);
        let dyn_static_w = Self::alloc(&mut off, D_DYN_HID * D_MODEL);
        let dyn_in_b = Self::alloc(&mut off, D_DYN_HID);
        let dyn_self_w = Self::alloc(&mut off, D_MODEL * D_DYN_HID);
        let dyn_self_b = Self::alloc(&mut off, D_MODEL);
        let dyn_msg_w = Self::alloc(&mut off, D_MODEL * D_DYN_HID);
        let dyn_rel_gate = Self::alloc(&mut off, NUM_DIR_RELS * D_MODEL);
        let dyn_ln_gamma = Self::alloc(&mut off, D_MODEL);
        let dyn_ln_beta = Self::alloc(&mut off, D_MODEL);

        let econ_goal_emb = Self::alloc(&mut off, D_MODEL);
        let node_goal_bias = Self::alloc(&mut off, D_MODEL);
        let commit_tx_emb = Self::alloc(&mut off, D_MODEL);
        let ctx_w_global = Self::alloc(&mut off, D_CTX * D_MODEL);
        let ctx_w_goal = Self::alloc(&mut off, D_CTX * D_MODEL);
        let ctx_b = Self::alloc(&mut off, D_CTX);

        let ptr_q_w = Self::alloc(&mut off, D_HEAD * D_CTX);
        let ptr_q_b = Self::alloc(&mut off, D_HEAD);
        let ptr_k_w = Self::alloc(&mut off, D_HEAD * D_MODEL);
        let ptr_k_b = Self::alloc(&mut off, D_HEAD);
        let ptr_out_w = Self::alloc(&mut off, D_HEAD);
        let ptr_bias = Self::alloc(&mut off, 1);

        let val_h_w = Self::alloc(&mut off, D_HEAD * D_CTX);
        let val_h_b = Self::alloc(&mut off, D_HEAD);
        let val_out_w = Self::alloc(&mut off, D_HEAD);
        let val_out_b = Self::alloc(&mut off, 1);

        Self {
            node_type_emb,
            static_proj_w,
            static_proj_b,
            in_ln_gamma,
            in_ln_beta,
            layer_rel_w,
            layer_self_w,
            layer_self_b,
            layer_ln_gamma,
            layer_ln_beta,
            dyn_in_w,
            dyn_static_w,
            dyn_in_b,
            dyn_self_w,
            dyn_self_b,
            dyn_msg_w,
            dyn_rel_gate,
            dyn_ln_gamma,
            dyn_ln_beta,
            econ_goal_emb,
            node_goal_bias,
            commit_tx_emb,
            ctx_w_global,
            ctx_w_goal,
            ctx_b,
            ptr_q_w,
            ptr_q_b,
            ptr_k_w,
            ptr_k_b,
            ptr_out_w,
            ptr_bias,
            val_h_w,
            val_h_b,
            val_out_w,
            val_out_b,
            total_params: off,
        }
    }
}

const LAYOUT: ParamLayout = ParamLayout::build();

/// Compile-once static embedding `E_static` of a quotiented `.lep` hypergraph.
#[derive(Debug, Clone)]
pub struct StaticEmbedding {
    pub num_nodes: usize,
    pub node_types: Vec<u8>,
    /// Final static node embeddings, flattened `[num_nodes * D_MODEL]`.
    pub node_emb: Vec<f32>,
    /// Precomputed mean of `node_emb` across all nodes `[D_MODEL]`.
    pub static_mean: [f32; D_MODEL],
    /// Precomputed `ctx_w_global * static_mean + ctx_b` (`[D_CTX]`).
    static_ctx_mean: [f32; D_CTX],
    /// Precomputed `ctx_w_goal * econ_goal_emb` (`[D_CTX]`).
    static_ctx_econ: [f32; D_CTX],
    /// Precomputed `dyn_static_w * e_static[v] + dyn_in_b` for every node `[num_nodes * D_DYN_HID]`.
    static_dyn_proj: Vec<f32>,
    /// Precomputed `ptr_k_w * e_static[v] + ptr_k_b` for every node `[num_nodes * D_HEAD]`.
    static_ptr_k: Vec<f32>,
    /// Precomputed `ptr_k_w * commit_tx_emb + ptr_k_b` (`[D_HEAD]`).
    static_commit_k: [f32; D_HEAD],
    /// CSR offsets (`len = num_nodes + 1`) for undirected incident edges used by 1-hop dynamic head.
    inc_offsets: Vec<usize>,
    /// Incident edges `(neighbor_idx, dir_rel)` where `dir_rel = 2*r` (outgoing) or `2*r + 1` (incoming).
    inc_edges: Vec<(u32, u8)>,
}

/// Reusable scratch buffers for zero-allocation inference in `forward_dynamic`.
#[derive(Default)]
struct DynamicScratch {
    node_to_dirty: Vec<i32>,
    node_to_affected: Vec<i32>,
    dirty_list: Vec<(usize, [f32; D_DYN_IN])>,
    dirty_z: Vec<f32>,
    dirty_self: Vec<f32>,
    dirty_q: Vec<f32>,
    affected_nodes: Vec<usize>,
    aff_msg_sum: Vec<f32>,
    aff_msg_counts: Vec<u32>,
    affected_h: Vec<f32>,
}

thread_local! {
    static DYN_SCRATCH: RefCell<DynamicScratch> = RefCell::new(DynamicScratch::default());
}

impl StaticEmbedding {
    #[inline]
    pub fn node_slice(&self, node: usize) -> &[f32] {
        let base = node * D_MODEL;
        &self.node_emb[base..base + D_MODEL]
    }
}

/// Cached activations of `E_static` required for full end-to-end static+dynamic backpropagation.
#[derive(Debug, Clone)]
pub struct StaticForwardCache {
    node_types: Vec<u8>,
    node_features: Vec<[f32; D_STATIC_IN]>,
    /// Incoming edges per `(dst, rel)` in CSR form for static message passing.
    in_rel_offsets: Vec<usize>, // len = num_nodes * NUM_EDGE_RELS + 1
    in_rel_srcs: Vec<u32>,
    /// Input LayerNorm cached normalized inputs and inv_std.
    in_ln_xhat: Vec<f32>,
    in_ln_inv_std: Vec<f32>,
    /// Layer input embeddings `x[l]` for `l in 0..NUM_LAYERS`, each `[num_nodes * D_MODEL]`.
    layer_inputs: [Vec<f32>; NUM_LAYERS],
    /// Mean-aggregated neighbor features per `(node, rel)` at each layer (only populated where degree > 0).
    layer_rel_means: [Vec<([f32; D_MODEL], u32, u8)>; NUM_LAYERS],
    /// Pre-SiLU activations `m[l]` for each layer `[num_nodes * D_MODEL]`.
    layer_pre_silu: [Vec<f32>; NUM_LAYERS],
    /// Post-residual LayerNorm normalized inputs and inv_std per layer.
    layer_ln_xhat: [Vec<f32>; NUM_LAYERS],
    layer_ln_inv_std: [Vec<f32>; NUM_LAYERS],
}

/// Cached activations of `forward_dynamic` for analytical reverse-mode backpropagation.
#[derive(Debug, Clone)]
pub struct DynamicForwardCache {
    /// Deduplicated dirty nodes `(node_idx, delta)` in canonical order.
    dirty_list: Vec<(usize, [f32; D_DYN_IN])>,
    /// Pre-SiLU `z_pre` for each dirty node `[dirty_len * D_DYN_HID]`.
    dirty_z_pre: Vec<f32>,
    /// Post-SiLU `z` for each dirty node `[dirty_len * D_DYN_HID]`.
    dirty_z: Vec<f32>,
    /// `q_u = W_dyn_msg * z_u` for each dirty node `[dirty_len * D_MODEL]`.
    dirty_q: Vec<f32>,
    /// Affected nodes (`dirty U 1-hop neighbors`), each with unique index in `0..affected.len()`.
    affected_nodes: Vec<usize>,
    /// Mapping `node_idx -> affected_pos` (`-1` if unaffected).
    node_to_affected: Vec<i32>,
    /// Number of incoming 1-hop dynamic messages per affected node.
    affected_msg_counts: Vec<u32>,
    /// Pre-SiLU dynamic delta `Delta_self + a_v` per affected node `[affected_len * D_MODEL]`.
    affected_pre_silu: Vec<f32>,
    /// Dynamic LayerNorm `xhat` per affected node `[affected_len * D_MODEL]`.
    affected_ln_xhat: Vec<f32>,
    /// Dynamic LayerNorm `inv_std` per affected node `[affected_len]`.
    affected_ln_inv_std: Vec<f32>,
    /// Updated node embeddings `h_v` for affected nodes `[affected_len * D_MODEL]`.
    affected_h: Vec<f32>,
    /// Updated global mean embedding `[D_MODEL]`.
    global_mean: [f32; D_MODEL],
    /// Resolved goal embedding `[D_MODEL]`.
    goal_emb: [f32; D_MODEL],
    goal: GoalSpec,
    /// Pre-SiLU context `[D_CTX]` and post-SiLU context `[D_CTX]`.
    ctx_pre: [f32; D_CTX],
    ctx: [f32; D_CTX],
    /// Pointer query `q` `[D_HEAD]`.
    ptr_q: [f32; D_HEAD],
    /// Per-action cached keys `k_a`, pre-SiLU `u_a`, post-SiLU `v_a`.
    actions: Vec<ActionTarget>,
    ptr_k: Vec<[f32; D_HEAD]>,
    ptr_u: Vec<[f32; D_HEAD]>,
    ptr_v: Vec<[f32; D_HEAD]>,
    /// Value head pre-SiLU & post-SiLU hidden `[D_HEAD]`.
    val_h_pre: [f32; D_HEAD],
    val_h: [f32; D_HEAD],
}

/// ~1.59M-parameter Relational Pointer-Value MPNN operating on quotiented `.lep` hypergraphs.
#[derive(Debug, Clone)]
pub struct RelMpnn {
    params: Vec<f32>,
}

impl RelMpnn {
    /// Initialize a Day-0 `RelMpnn` with deterministic Xavier/He hidden layers and
    /// **strictly zero-initialized** pointer and value output heads (`ell == 0.0`, `V == 0.5`).
    pub fn new(seed: u64) -> Self {
        let mut rng = DeterministicRng::from_seed(seed);
        let mut params = vec![0.0f32; LAYOUT.total_params];

        // Helper for Xavier uniform initialization.
        let init_xavier = |params: &mut [f32], off: usize, fan_out: usize, fan_in: usize, rng: &mut DeterministicRng| {
            let limit = (6.0f64 / (fan_in + fan_out) as f64).sqrt() as f32;
            for v in &mut params[off..off + fan_out * fan_in] {
                *v = rng.next_sym_f32() * limit;
            }
        };
        let init_uniform = |params: &mut [f32], off: usize, len: usize, scale: f32, rng: &mut DeterministicRng| {
            for v in &mut params[off..off + len] {
                *v = rng.next_sym_f32() * scale;
            }
        };
        let init_ones = |params: &mut [f32], off: usize, len: usize| {
            for v in &mut params[off..off + len] {
                *v = 1.0;
            }
        };

        // Static input projection
        init_uniform(&mut params, LAYOUT.node_type_emb, NUM_NODE_TYPES * D_MODEL, 0.1, &mut rng);
        init_xavier(&mut params, LAYOUT.static_proj_w, D_MODEL, D_STATIC_IN, &mut rng);
        init_ones(&mut params, LAYOUT.in_ln_gamma, D_MODEL);

        // L = 3 static message-passing layers (scaled by 1/sqrt(NUM_EDGE_RELS+1) for residual stability)
        let mp_scale = 1.0 / ((NUM_EDGE_RELS + 1) as f32).sqrt();
        for l in 0..NUM_LAYERS {
            for r in 0..NUM_EDGE_RELS {
                init_xavier(&mut params, LAYOUT.layer_rel_w[l][r], D_MODEL, D_MODEL, &mut rng);
                for v in &mut params[LAYOUT.layer_rel_w[l][r]..LAYOUT.layer_rel_w[l][r] + D_MODEL * D_MODEL] {
                    *v *= mp_scale;
                }
            }
            init_xavier(&mut params, LAYOUT.layer_self_w[l], D_MODEL, D_MODEL, &mut rng);
            for v in &mut params[LAYOUT.layer_self_w[l]..LAYOUT.layer_self_w[l] + D_MODEL * D_MODEL] {
                *v *= mp_scale;
            }
            init_ones(&mut params, LAYOUT.layer_ln_gamma[l], D_MODEL);
        }

        // Dynamic head
        init_xavier(&mut params, LAYOUT.dyn_in_w, D_DYN_HID, D_DYN_IN, &mut rng);
        init_xavier(&mut params, LAYOUT.dyn_static_w, D_DYN_HID, D_MODEL, &mut rng);
        init_xavier(&mut params, LAYOUT.dyn_self_w, D_MODEL, D_DYN_HID, &mut rng);
        init_xavier(&mut params, LAYOUT.dyn_msg_w, D_MODEL, D_DYN_HID, &mut rng);
        init_uniform(&mut params, LAYOUT.dyn_rel_gate, NUM_DIR_RELS * D_MODEL, 0.25, &mut rng);
        init_ones(&mut params, LAYOUT.dyn_ln_gamma, D_MODEL);

        // Goal & context encoder (unit-scale embeddings match LayerNorm output scale)
        init_uniform(&mut params, LAYOUT.econ_goal_emb, D_MODEL, 0.5, &mut rng);
        init_uniform(&mut params, LAYOUT.commit_tx_emb, D_MODEL, 0.5, &mut rng);
        init_xavier(&mut params, LAYOUT.ctx_w_global, D_CTX, D_MODEL, &mut rng);
        init_xavier(&mut params, LAYOUT.ctx_w_goal, D_CTX, D_MODEL, &mut rng);

        // Pointer & Value hidden projections (non-zero so Day-0 step 1 has immediate gradients on out_w)
        init_xavier(&mut params, LAYOUT.ptr_q_w, D_HEAD, D_CTX, &mut rng);
        init_xavier(&mut params, LAYOUT.ptr_k_w, D_HEAD, D_MODEL, &mut rng);
        init_xavier(&mut params, LAYOUT.val_h_w, D_HEAD, D_CTX, &mut rng);

        // Zero-initialized residual output heads:
        // ptr_out_w, ptr_bias, val_out_w, val_out_b remain exact 0.0 -> ell_theta0 == 0.0, V_theta0 == 0.5!
        Self { params }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn total_param_count() -> usize {
        LAYOUT.total_params
    }

    #[inline]
    pub fn params(&self) -> &[f32] {
        &self.params
    }

    #[inline]
    pub fn params_mut(&mut self) -> &mut [f32] {
        &mut self.params
    }

    /// Returns a per-parameter boolean mask (`true` = apply weight decay in AdamW).
    /// Excludes biases, LayerNorm `gamma`/`beta`, and embedding lookup vectors.
    pub fn weight_decay_mask() -> Vec<bool> {
        let mut mask = vec![false; LAYOUT.total_params];
        let mut mark = |off: usize, len: usize| {
            for b in &mut mask[off..off + len] {
                *b = true;
            }
        };
        mark(LAYOUT.static_proj_w, D_MODEL * D_STATIC_IN);
        for l in 0..NUM_LAYERS {
            for r in 0..NUM_EDGE_RELS {
                mark(LAYOUT.layer_rel_w[l][r], D_MODEL * D_MODEL);
            }
            mark(LAYOUT.layer_self_w[l], D_MODEL * D_MODEL);
        }
        mark(LAYOUT.dyn_in_w, D_DYN_HID * D_DYN_IN);
        mark(LAYOUT.dyn_static_w, D_DYN_HID * D_MODEL);
        mark(LAYOUT.dyn_self_w, D_MODEL * D_DYN_HID);
        mark(LAYOUT.dyn_msg_w, D_MODEL * D_DYN_HID);
        mark(LAYOUT.dyn_rel_gate, NUM_DIR_RELS * D_MODEL);
        mark(LAYOUT.ctx_w_global, D_CTX * D_MODEL);
        mark(LAYOUT.ctx_w_goal, D_CTX * D_MODEL);
        mark(LAYOUT.ptr_q_w, D_HEAD * D_CTX);
        mark(LAYOUT.ptr_k_w, D_HEAD * D_MODEL);
        mark(LAYOUT.ptr_out_w, D_HEAD);
        mark(LAYOUT.val_h_w, D_HEAD * D_CTX);
        mark(LAYOUT.val_out_w, D_HEAD);
        mask
    }

    /// Compile-once Static Encoder `E_static` (inference mode, without training cache).
    pub fn encode_static(
        &self,
        node_types: &[u8],
        node_features: &[[f32; D_STATIC_IN]],
        edges: &[(u32, u32, u8)],
    ) -> StaticEmbedding {
        self.encode_static_impl(node_types, node_features, edges, false).0
    }

    /// Compile-once Static Encoder `E_static` returning both `StaticEmbedding` and
    /// `StaticForwardCache` for full static+dynamic backpropagation during mini-batch training.
    pub fn encode_static_with_cache(
        &self,
        node_types: &[u8],
        node_features: &[[f32; D_STATIC_IN]],
        edges: &[(u32, u32, u8)],
    ) -> (StaticEmbedding, StaticForwardCache) {
        let (emb, cache) = self.encode_static_impl(node_types, node_features, edges, true);
        (emb, cache.expect("cache requested"))
    }

    fn encode_static_impl(
        &self,
        node_types: &[u8],
        node_features: &[[f32; D_STATIC_IN]],
        edges: &[(u32, u32, u8)],
        save_cache: bool,
    ) -> (StaticEmbedding, Option<StaticForwardCache>) {
        assert_eq!(
            node_types.len(),
            node_features.len(),
            "node_types and node_features length mismatch"
        );
        let n = node_types.len();

        // Build incoming CSR indexed by (dst * NUM_EDGE_RELS + rel) for static MP,
        // and undirected incident CSR for 1-hop dynamic propagation.
        let mut in_rel_counts = vec![0usize; n * NUM_EDGE_RELS];
        let mut inc_counts = vec![0usize; n];
        for &(src, dst, rel) in edges {
            let s = src as usize;
            let d = dst as usize;
            let r = rel as usize;
            if s < n && d < n && r < NUM_EDGE_RELS {
                in_rel_counts[d * NUM_EDGE_RELS + r] += 1;
                inc_counts[s] += 1;
                inc_counts[d] += 1;
            }
        }

        let mut in_rel_offsets = vec![0usize; n * NUM_EDGE_RELS + 1];
        for i in 0..n * NUM_EDGE_RELS {
            in_rel_offsets[i + 1] = in_rel_offsets[i] + in_rel_counts[i];
        }
        let mut in_rel_srcs = vec![0u32; in_rel_offsets[n * NUM_EDGE_RELS]];
        let mut cursor = in_rel_offsets[..n * NUM_EDGE_RELS].to_vec();

        let mut inc_offsets = vec![0usize; n + 1];
        for i in 0..n {
            inc_offsets[i + 1] = inc_offsets[i] + inc_counts[i];
        }
        let mut inc_edges = vec![(0u32, 0u8); inc_offsets[n]];
        let mut inc_cur = inc_offsets[..n].to_vec();

        for &(src, dst, rel) in edges {
            let s = src as usize;
            let d = dst as usize;
            let r = rel as usize;
            if s < n && d < n && r < NUM_EDGE_RELS {
                let bucket = d * NUM_EDGE_RELS + r;
                in_rel_srcs[cursor[bucket]] = src;
                cursor[bucket] += 1;

                inc_edges[inc_cur[s]] = (dst, (r * 2) as u8);
                inc_cur[s] += 1;
                inc_edges[inc_cur[d]] = (src, (r * 2 + 1) as u8);
                inc_cur[d] += 1;
            }
        }

        // Step 0: Static input projection + type embedding + LayerNorm.
        let type_emb = &self.params[LAYOUT.node_type_emb..LAYOUT.node_type_emb + NUM_NODE_TYPES * D_MODEL];
        let proj_w = &self.params[LAYOUT.static_proj_w..LAYOUT.static_proj_w + D_MODEL * D_STATIC_IN];
        let proj_b = &self.params[LAYOUT.static_proj_b..LAYOUT.static_proj_b + D_MODEL];
        let in_gamma = &self.params[LAYOUT.in_ln_gamma..LAYOUT.in_ln_gamma + D_MODEL];
        let in_beta = &self.params[LAYOUT.in_ln_beta..LAYOUT.in_ln_beta + D_MODEL];

        let mut x = vec![0.0f32; n * D_MODEL];
        let mut in_ln_xhat = if save_cache { vec![0.0f32; n * D_MODEL] } else { Vec::new() };
        let mut in_ln_inv_std = if save_cache { vec![0.0f32; n] } else { Vec::new() };

        let mut tmp = [0.0f32; D_MODEL];
        for v in 0..n {
            let ty = (node_types[v] as usize).min(NUM_NODE_TYPES - 1);
            let te = &type_emb[ty * D_MODEL..(ty + 1) * D_MODEL];
            for i in 0..D_MODEL {
                tmp[i] = te[i] + proj_b[i];
            }
            matvec_add(proj_w, D_MODEL, D_STATIC_IN, &node_features[v], &mut tmp);
            let out_slice = &mut x[v * D_MODEL..(v + 1) * D_MODEL];
            if save_cache {
                let xhat_slice = &mut in_ln_xhat[v * D_MODEL..(v + 1) * D_MODEL];
                in_ln_inv_std[v] = layernorm_fwd(&tmp, in_gamma, in_beta, out_slice, Some(xhat_slice));
            } else {
                layernorm_fwd(&tmp, in_gamma, in_beta, out_slice, None);
            }
        }

        // Step 1..L: Relational message-passing layers.
        let mut layer_inputs: [Vec<f32>; NUM_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];
        let mut layer_rel_means: [Vec<([f32; D_MODEL], u32, u8)>; NUM_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];
        let mut layer_pre_silu: [Vec<f32>; NUM_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];
        let mut layer_ln_xhat: [Vec<f32>; NUM_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];
        let mut layer_ln_inv_std: [Vec<f32>; NUM_LAYERS] = [Vec::new(), Vec::new(), Vec::new()];

        let mut next_x = vec![0.0f32; n * D_MODEL];
        let mut rel_mean = [0.0f32; D_MODEL];
        let mut msg = [0.0f32; D_MODEL];

        for l in 0..NUM_LAYERS {
            if save_cache {
                layer_inputs[l] = x.clone();
                layer_pre_silu[l] = vec![0.0f32; n * D_MODEL];
                layer_ln_xhat[l] = vec![0.0f32; n * D_MODEL];
                layer_ln_inv_std[l] = vec![0.0f32; n];
            }

            let self_w = &self.params[LAYOUT.layer_self_w[l]..LAYOUT.layer_self_w[l] + D_MODEL * D_MODEL];
            let self_b = &self.params[LAYOUT.layer_self_b[l]..LAYOUT.layer_self_b[l] + D_MODEL];
            let gamma = &self.params[LAYOUT.layer_ln_gamma[l]..LAYOUT.layer_ln_gamma[l] + D_MODEL];
            let beta = &self.params[LAYOUT.layer_ln_beta[l]..LAYOUT.layer_ln_beta[l] + D_MODEL];

            for v in 0..n {
                let xv = &x[v * D_MODEL..(v + 1) * D_MODEL];
                msg.copy_from_slice(self_b);
                matvec_add(self_w, D_MODEL, D_MODEL, xv, &mut msg);

                for r in 0..NUM_EDGE_RELS {
                    let bucket = v * NUM_EDGE_RELS + r;
                    let start = in_rel_offsets[bucket];
                    let end = in_rel_offsets[bucket + 1];
                    let deg = end - start;
                    if deg == 0 {
                        continue;
                    }
                    rel_mean.fill(0.0);
                    for &src in &in_rel_srcs[start..end] {
                        let xu = &x[src as usize * D_MODEL..(src as usize + 1) * D_MODEL];
                        for i in 0..D_MODEL {
                            rel_mean[i] += xu[i];
                        }
                    }
                    let inv_deg = 1.0 / (deg as f32);
                    for i in 0..D_MODEL {
                        rel_mean[i] *= inv_deg;
                    }
                    let rw = &self.params
                        [LAYOUT.layer_rel_w[l][r]..LAYOUT.layer_rel_w[l][r] + D_MODEL * D_MODEL];
                    matvec_add(rw, D_MODEL, D_MODEL, &rel_mean, &mut msg);
                    if save_cache {
                        layer_rel_means[l].push((rel_mean, v as u32, r as u8));
                    }
                }

                if save_cache {
                    layer_pre_silu[l][v * D_MODEL..(v + 1) * D_MODEL].copy_from_slice(&msg);
                }

                // Residual + SiLU + LayerNorm
                for i in 0..D_MODEL {
                    tmp[i] = xv[i] + silu(msg[i]);
                }
                let out_slice = &mut next_x[v * D_MODEL..(v + 1) * D_MODEL];
                if save_cache {
                    let xhat_slice = &mut layer_ln_xhat[l][v * D_MODEL..(v + 1) * D_MODEL];
                    layer_ln_inv_std[l][v] = layernorm_fwd(&tmp, gamma, beta, out_slice, Some(xhat_slice));
                } else {
                    layernorm_fwd(&tmp, gamma, beta, out_slice, None);
                }
            }
            std::mem::swap(&mut x, &mut next_x);
        }

        // Precompute static global mean + compile-once static projections for dynamic/pointer heads.
        let mut static_mean = [0.0f32; D_MODEL];
        let mut static_dyn_proj = vec![0.0f32; n * D_DYN_HID];
        let mut static_ptr_k = vec![0.0f32; n * D_HEAD];
        let dyn_static_w = &self.params[LAYOUT.dyn_static_w..LAYOUT.dyn_static_w + D_DYN_HID * D_MODEL];
        let dyn_in_b = &self.params[LAYOUT.dyn_in_b..LAYOUT.dyn_in_b + D_DYN_HID];
        let ptr_k_w = &self.params[LAYOUT.ptr_k_w..LAYOUT.ptr_k_w + D_HEAD * D_MODEL];
        let ptr_k_b = &self.params[LAYOUT.ptr_k_b..LAYOUT.ptr_k_b + D_HEAD];

        if n > 0 {
            for v in 0..n {
                let xv = &x[v * D_MODEL..(v + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    static_mean[i] += xv[i];
                }
                let dp = &mut static_dyn_proj[v * D_DYN_HID..(v + 1) * D_DYN_HID];
                dp.copy_from_slice(dyn_in_b);
                matvec_add(dyn_static_w, D_DYN_HID, D_MODEL, xv, dp);

                let pk = &mut static_ptr_k[v * D_HEAD..(v + 1) * D_HEAD];
                pk.copy_from_slice(ptr_k_b);
                matvec_add(ptr_k_w, D_HEAD, D_MODEL, xv, pk);
            }
            let inv_n = 1.0 / (n as f32);
            for i in 0..D_MODEL {
                static_mean[i] *= inv_n;
            }
        }

        let ctx_w_global = &self.params[LAYOUT.ctx_w_global..LAYOUT.ctx_w_global + D_CTX * D_MODEL];
        let ctx_w_goal = &self.params[LAYOUT.ctx_w_goal..LAYOUT.ctx_w_goal + D_CTX * D_MODEL];
        let ctx_b = &self.params[LAYOUT.ctx_b..LAYOUT.ctx_b + D_CTX];
        let econ_emb = &self.params[LAYOUT.econ_goal_emb..LAYOUT.econ_goal_emb + D_MODEL];
        let commit_emb = &self.params[LAYOUT.commit_tx_emb..LAYOUT.commit_tx_emb + D_MODEL];

        let mut static_ctx_mean = [0.0f32; D_CTX];
        static_ctx_mean.copy_from_slice(ctx_b);
        matvec_add(ctx_w_global, D_CTX, D_MODEL, &static_mean, &mut static_ctx_mean);

        let mut static_ctx_econ = [0.0f32; D_CTX];
        matvec_add(ctx_w_goal, D_CTX, D_MODEL, econ_emb, &mut static_ctx_econ);

        let mut static_commit_k = [0.0f32; D_HEAD];
        static_commit_k.copy_from_slice(ptr_k_b);
        matvec_add(ptr_k_w, D_HEAD, D_MODEL, commit_emb, &mut static_commit_k);

        let static_emb = StaticEmbedding {
            num_nodes: n,
            node_types: node_types.to_vec(),
            node_emb: x,
            static_mean,
            static_ctx_mean,
            static_ctx_econ,
            static_dyn_proj,
            static_ptr_k,
            static_commit_k,
            inc_offsets,
            inc_edges,
        };

        let cache = if save_cache {
            Some(StaticForwardCache {
                node_types: node_types.to_vec(),
                node_features: node_features.to_vec(),
                in_rel_offsets,
                in_rel_srcs,
                in_ln_xhat,
                in_ln_inv_std,
                layer_inputs,
                layer_rel_means,
                layer_pre_silu,
                layer_ln_xhat,
                layer_ln_inv_std,
            })
        } else {
            None
        };

        (static_emb, cache)
    }

    /// Incremental Dirty-Slot Dynamic Head forward pass (`< 250 µs` on 200-node hypergraph).
    ///
    /// Updates ONLY the dirty nodes and their 1-hop neighborhood, leaving unaffected static
    /// embeddings untouched, reusing thread-local scratch buffers (zero hot-path allocations),
    /// and computing the exact global mean pool in `O(|affected| * D)`.
    ///
    /// Automatically dispatches to the AVX2+FMA monolith at runtime on x86_64 CPUs even when
    /// built without `-C target-cpu=x86-64-v3`.
    pub fn forward_dynamic(
        &self,
        static_emb: &StaticEmbedding,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        actions: &[ActionTarget],
    ) -> DynamicOutput {
        DYN_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: runtime feature detection verified both AVX2 and FMA support.
                    return unsafe {
                        self.forward_dynamic_fast_avx2(
                            static_emb,
                            dirty_deltas,
                            goal,
                            actions,
                            &mut sc,
                        )
                    };
                }
            }
            self.forward_dynamic_fast_scalar(static_emb, dirty_deltas, goal, actions, &mut sc)
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_dynamic_fast_avx2(
        &self,
        static_emb: &StaticEmbedding,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        actions: &[ActionTarget],
        sc: &mut DynamicScratch,
    ) -> DynamicOutput {
        let n = static_emb.num_nodes;
        if sc.node_to_dirty.len() < n {
            sc.node_to_dirty.resize(n, -1);
            sc.node_to_affected.resize(n, -1);
        }
        sc.dirty_list.clear();
        sc.affected_nodes.clear();

        // 1. Canonicalize dirty updates.
        for &(node_u32, delta) in dirty_deltas {
            let idx = node_u32 as usize;
            if idx >= n {
                continue;
            }
            let existing = sc.node_to_dirty[idx];
            if existing >= 0 {
                sc.dirty_list[existing as usize].1 = delta;
            } else {
                sc.node_to_dirty[idx] = sc.dirty_list.len() as i32;
                sc.dirty_list.push((idx, delta));
            }
        }

        // 2. Collect affected set = dirty U 1-hop neighbors.
        for i in 0..sc.dirty_list.len() {
            let u = sc.dirty_list[i].0;
            if sc.node_to_affected[u] < 0 {
                sc.node_to_affected[u] = sc.affected_nodes.len() as i32;
                sc.affected_nodes.push(u);
            }
            let start = static_emb.inc_offsets[u];
            let end = static_emb.inc_offsets[u + 1];
            for &(nb, _) in &static_emb.inc_edges[start..end] {
                let v = nb as usize;
                if sc.node_to_affected[v] < 0 {
                    sc.node_to_affected[v] = sc.affected_nodes.len() as i32;
                    sc.affected_nodes.push(v);
                }
            }
        }

        let num_dirty = sc.dirty_list.len();
        let num_aff = sc.affected_nodes.len();

        if sc.dirty_z.len() < num_dirty * D_DYN_HID {
            sc.dirty_z.resize(num_dirty * D_DYN_HID, 0.0);
        }
        if sc.dirty_self.len() < num_dirty * D_MODEL {
            sc.dirty_self.resize(num_dirty * D_MODEL, 0.0);
        }
        if sc.dirty_q.len() < num_dirty * D_MODEL {
            sc.dirty_q.resize(num_dirty * D_MODEL, 0.0);
        }
        if sc.aff_msg_sum.len() < num_aff * D_MODEL {
            sc.aff_msg_sum.resize(num_aff * D_MODEL, 0.0);
        }
        if sc.aff_msg_counts.len() < num_aff {
            sc.aff_msg_counts.resize(num_aff, 0);
        }
        if sc.affected_h.len() < num_aff * D_MODEL {
            sc.affected_h.resize(num_aff * D_MODEL, 0.0);
        }
        for c in &mut sc.aff_msg_counts[..num_aff] {
            *c = 0;
        }

        let dyn_in_w = &self.params[LAYOUT.dyn_in_w..LAYOUT.dyn_in_w + D_DYN_HID * D_DYN_IN];
        let dyn_self_w = &self.params[LAYOUT.dyn_self_w..LAYOUT.dyn_self_w + D_MODEL * D_DYN_HID];
        let dyn_self_b = &self.params[LAYOUT.dyn_self_b..LAYOUT.dyn_self_b + D_MODEL];
        let dyn_msg_w = &self.params[LAYOUT.dyn_msg_w..LAYOUT.dyn_msg_w + D_MODEL * D_DYN_HID];
        let dyn_rel_gate = &self.params[LAYOUT.dyn_rel_gate..LAYOUT.dyn_rel_gate + NUM_DIR_RELS * D_MODEL];
        let dyn_gamma = &self.params[LAYOUT.dyn_ln_gamma..LAYOUT.dyn_ln_gamma + D_MODEL];
        let dyn_beta = &self.params[LAYOUT.dyn_ln_beta..LAYOUT.dyn_ln_beta + D_MODEL];

        // 3. Compute dirty z_u = SiLU(static_dyn_proj[u] + dyn_in_w * delta_u).
        for di in 0..num_dirty {
            let (u, ref delta) = sc.dirty_list[di];
            let z_dst = &mut sc.dirty_z[di * D_DYN_HID..(di + 1) * D_DYN_HID];
            z_dst.copy_from_slice(&static_emb.static_dyn_proj[u * D_DYN_HID..(u + 1) * D_DYN_HID]);
            matvec_add_avx2(dyn_in_w, D_DYN_HID, D_DYN_IN, delta, z_dst);
            silu_inplace_avx2(z_dst);
        }

        // 4. Register-tiled AVX2 GEMM for dirty_self and dirty_q (cols = D_DYN_HID = 32 fits in 4 YMMs!).
        if num_dirty > 0 {
            batched_matvec_cols32_avx2(
                dyn_self_w,
                Some(dyn_self_b),
                D_MODEL,
                &sc.dirty_z[..num_dirty * D_DYN_HID],
                num_dirty,
                &mut sc.dirty_self[..num_dirty * D_MODEL],
            );
            batched_matvec_cols32_avx2(
                dyn_msg_w,
                None,
                D_MODEL,
                &sc.dirty_z[..num_dirty * D_DYN_HID],
                num_dirty,
                &mut sc.dirty_q[..num_dirty * D_MODEL],
            );

            for di in 0..num_dirty {
                let u = sc.dirty_list[di].0;
                let q_u = &sc.dirty_q[di * D_MODEL..(di + 1) * D_MODEL];
                let start = static_emb.inc_offsets[u];
                let end = static_emb.inc_offsets[u + 1];
                for &(nb, dir_rel) in &static_emb.inc_edges[start..end] {
                    let aff_v = sc.node_to_affected[nb as usize] as usize;
                    let gate = &dyn_rel_gate[dir_rel as usize * D_MODEL..(dir_rel as usize + 1) * D_MODEL];
                    let dst = &mut sc.aff_msg_sum[aff_v * D_MODEL..(aff_v + 1) * D_MODEL];
                    if sc.aff_msg_counts[aff_v] == 0 {
                        mul_store_avx2(gate, q_u, dst);
                    } else {
                        fmadd_store_avx2(gate, q_u, dst);
                    }
                    sc.aff_msg_counts[aff_v] += 1;
                }
            }
        }

        // 5. Update affected nodes (fused residual + SiLU + LayerNorm + delta_mean).
        let mut delta_mean = [0.0f32; D_MODEL];
        let inv_n = if n > 0 { 1.0 / (n as f32) } else { 0.0 };
        let zero_vec = [0.0f32; D_MODEL];

        for ai in 0..num_aff {
            let v = sc.affected_nodes[ai];
            let ev = static_emb.node_slice(v);
            let di = sc.node_to_dirty[v];
            let sd: &[f32] = if di >= 0 {
                let b = di as usize * D_MODEL;
                &sc.dirty_self[b..b + D_MODEL]
            } else {
                &zero_vec
            };
            let cnt = sc.aff_msg_counts[ai];
            let hv = &mut sc.affected_h[ai * D_MODEL..(ai + 1) * D_MODEL];
            if cnt > 0 {
                let ms = &sc.aff_msg_sum[ai * D_MODEL..(ai + 1) * D_MODEL];
                let inv_c = 1.0 / (cnt as f32);
                fused_res_silu_ln_delta_avx2(
                    ev,
                    if di >= 0 { Some(sd) } else { None },
                    Some((ms, inv_c)),
                    dyn_gamma,
                    dyn_beta,
                    hv,
                    &mut delta_mean,
                );
            } else {
                fused_res_silu_ln_delta_avx2(
                    ev,
                    Some(sd),
                    None,
                    dyn_gamma,
                    dyn_beta,
                    hv,
                    &mut delta_mean,
                );
            }
        }
        if num_aff > 0 {
            for i in 0..D_MODEL {
                delta_mean[i] *= inv_n;
            }
        }

        // 6. Goal + Global Context Encoding.
        let ctx_w_global = &self.params[LAYOUT.ctx_w_global..LAYOUT.ctx_w_global + D_CTX * D_MODEL];
        let ctx_w_goal = &self.params[LAYOUT.ctx_w_goal..LAYOUT.ctx_w_goal + D_CTX * D_MODEL];
        let mut ctx_pre = static_emb.static_ctx_mean;
        if num_aff > 0 {
            matvec_add_avx2(ctx_w_global, D_CTX, D_MODEL, &delta_mean, &mut ctx_pre);
        }
        match goal {
            GoalSpec::Econ => {
                for i in 0..D_CTX {
                    ctx_pre[i] += static_emb.static_ctx_econ[i];
                }
            }
            GoalSpec::Node(g_idx) => {
                let bias = &self.params[LAYOUT.node_goal_bias..LAYOUT.node_goal_bias + D_MODEL];
                let mut goal_emb = [0.0f32; D_MODEL];
                if (g_idx as usize) < n {
                    let ai = sc.node_to_affected[g_idx as usize];
                    let gh = if ai >= 0 {
                        &sc.affected_h[ai as usize * D_MODEL..(ai as usize + 1) * D_MODEL]
                    } else {
                        static_emb.node_slice(g_idx as usize)
                    };
                    for i in 0..D_MODEL {
                        goal_emb[i] = gh[i] + bias[i];
                    }
                } else {
                    let econ = &self.params[LAYOUT.econ_goal_emb..LAYOUT.econ_goal_emb + D_MODEL];
                    for i in 0..D_MODEL {
                        goal_emb[i] = econ[i] + bias[i];
                    }
                }
                matvec_add_avx2(ctx_w_goal, D_CTX, D_MODEL, &goal_emb, &mut ctx_pre);
            }
        }
        let mut ctx = ctx_pre;
        silu_inplace_avx2(&mut ctx);

        // 7. Zero-initialized Pointer Logit Head.
        let ptr_q_w = &self.params[LAYOUT.ptr_q_w..LAYOUT.ptr_q_w + D_HEAD * D_CTX];
        let ptr_q_b = &self.params[LAYOUT.ptr_q_b..LAYOUT.ptr_q_b + D_HEAD];
        let ptr_k_w = &self.params[LAYOUT.ptr_k_w..LAYOUT.ptr_k_w + D_HEAD * D_MODEL];
        let ptr_k_b = &self.params[LAYOUT.ptr_k_b..LAYOUT.ptr_k_b + D_HEAD];
        let ptr_out_w = &self.params[LAYOUT.ptr_out_w..LAYOUT.ptr_out_w + D_HEAD];
        let ptr_bias = self.params[LAYOUT.ptr_bias];

        let mut ptr_q = [0.0f32; D_HEAD];
        ptr_q.copy_from_slice(ptr_q_b);
        matvec_add_avx2(ptr_q_w, D_HEAD, D_CTX, &ctx, &mut ptr_q);

        let mut action_logits = vec![0.0f32; actions.len()];
        let mut u_buf = [0.0f32; D_HEAD];
        let mut aff_act_indices: [usize; 64] = [0; 64];
        let mut aff_act_pos: [usize; 64] = [0; 64];
        let mut aff_act_len = 0usize;

        for (i, &act) in actions.iter().enumerate() {
            let k_static: Option<&[f32]> = match act {
                ActionTarget::Node(idx) if (idx as usize) < n => {
                    let u = idx as usize;
                    let ai = sc.node_to_affected[u];
                    if ai < 0 {
                        Some(&static_emb.static_ptr_k[u * D_HEAD..(u + 1) * D_HEAD])
                    } else if aff_act_len < 64 {
                        aff_act_indices[aff_act_len] = i;
                        aff_act_pos[aff_act_len] = ai as usize;
                        aff_act_len += 1;
                        None
                    } else {
                        let ha = &sc.affected_h[ai as usize * D_MODEL..(ai as usize + 1) * D_MODEL];
                        let mut k_buf = [0.0f32; D_HEAD];
                        k_buf.copy_from_slice(ptr_k_b);
                        matvec_add_avx2(ptr_k_w, D_HEAD, D_MODEL, ha, &mut k_buf);
                        action_logits[i] = score_ptr_key_avx2(&k_buf, &ptr_q, ptr_out_w, ptr_bias, &mut u_buf);
                        None
                    }
                }
                ActionTarget::Node(_) | ActionTarget::CommitTx => Some(&static_emb.static_commit_k),
            };
            if let Some(k) = k_static {
                action_logits[i] = score_ptr_key_avx2(k, &ptr_q, ptr_out_w, ptr_bias, &mut u_buf);
            }
        }

        if aff_act_len > 0 {
            let mut k_batch = [0.0f32; 64 * D_HEAD];
            batched_indexed_matvec_with_bias_avx2(
                ptr_k_w,
                ptr_k_b,
                D_HEAD,
                D_MODEL,
                &sc.affected_h,
                &aff_act_pos[..aff_act_len],
                &mut k_batch[..aff_act_len * D_HEAD],
            );
            for b in 0..aff_act_len {
                let k = &k_batch[b * D_HEAD..(b + 1) * D_HEAD];
                action_logits[aff_act_indices[b]] =
                    score_ptr_key_avx2(k, &ptr_q, ptr_out_w, ptr_bias, &mut u_buf);
            }
        }

        // 8. Value Head.
        let val_h_w = &self.params[LAYOUT.val_h_w..LAYOUT.val_h_w + D_HEAD * D_CTX];
        let val_h_b = &self.params[LAYOUT.val_h_b..LAYOUT.val_h_b + D_HEAD];
        let val_out_w = &self.params[LAYOUT.val_out_w..LAYOUT.val_out_w + D_HEAD];
        let val_out_b = self.params[LAYOUT.val_out_b];

        let mut val_h = [0.0f32; D_HEAD];
        val_h.copy_from_slice(val_h_b);
        matvec_add_avx2(val_h_w, D_HEAD, D_CTX, &ctx, &mut val_h);
        silu_inplace_avx2(&mut val_h);
        let mut value_logit = val_out_b;
        for j in 0..D_HEAD {
            value_logit += val_out_w[j] * val_h[j];
        }
        let value = sigmoid(value_logit);

        // 9. O(|affected|) clean reset.
        for &(u, _) in &sc.dirty_list {
            sc.node_to_dirty[u] = -1;
        }
        for &v in &sc.affected_nodes {
            sc.node_to_affected[v] = -1;
        }

        DynamicOutput {
            action_logits,
            value_logit,
            value,
        }
    }

    fn forward_dynamic_fast_scalar(
        &self,
        static_emb: &StaticEmbedding,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        actions: &[ActionTarget],
        sc: &mut DynamicScratch,
    ) -> DynamicOutput {
        let n = static_emb.num_nodes;
        if sc.node_to_dirty.len() < n {
            sc.node_to_dirty.resize(n, -1);
            sc.node_to_affected.resize(n, -1);
        }
        sc.dirty_list.clear();
        sc.affected_nodes.clear();

        // 1. Canonicalize dirty updates.
        for &(node_u32, delta) in dirty_deltas {
            let idx = node_u32 as usize;
            if idx >= n {
                continue;
            }
            let existing = sc.node_to_dirty[idx];
            if existing >= 0 {
                sc.dirty_list[existing as usize].1 = delta;
            } else {
                sc.node_to_dirty[idx] = sc.dirty_list.len() as i32;
                sc.dirty_list.push((idx, delta));
            }
        }

        // 2. Collect affected set = dirty U 1-hop neighbors.
        for i in 0..sc.dirty_list.len() {
            let u = sc.dirty_list[i].0;
            if sc.node_to_affected[u] < 0 {
                sc.node_to_affected[u] = sc.affected_nodes.len() as i32;
                sc.affected_nodes.push(u);
            }
            let start = static_emb.inc_offsets[u];
            let end = static_emb.inc_offsets[u + 1];
            for &(nb, _) in &static_emb.inc_edges[start..end] {
                let v = nb as usize;
                if sc.node_to_affected[v] < 0 {
                    sc.node_to_affected[v] = sc.affected_nodes.len() as i32;
                    sc.affected_nodes.push(v);
                }
            }
        }

        let num_dirty = sc.dirty_list.len();
        let num_aff = sc.affected_nodes.len();

        // Ensure scratch buffers have sufficient capacity (zero-cost once warmed up).
        if sc.dirty_z.len() < num_dirty * D_DYN_HID {
            sc.dirty_z.resize(num_dirty * D_DYN_HID, 0.0);
        }
        if sc.dirty_self.len() < num_dirty * D_MODEL {
            sc.dirty_self.resize(num_dirty * D_MODEL, 0.0);
        }
        if sc.dirty_q.len() < num_dirty * D_MODEL {
            sc.dirty_q.resize(num_dirty * D_MODEL, 0.0);
        }
        if sc.aff_msg_sum.len() < num_aff * D_MODEL {
            sc.aff_msg_sum.resize(num_aff * D_MODEL, 0.0);
        }
        if sc.aff_msg_counts.len() < num_aff {
            sc.aff_msg_counts.resize(num_aff, 0);
        }
        if sc.affected_h.len() < num_aff * D_MODEL {
            sc.affected_h.resize(num_aff * D_MODEL, 0.0);
        }
        for c in &mut sc.aff_msg_counts[..num_aff] {
            *c = 0;
        }

        let dyn_in_w = &self.params[LAYOUT.dyn_in_w..LAYOUT.dyn_in_w + D_DYN_HID * D_DYN_IN];
        let dyn_self_w = &self.params[LAYOUT.dyn_self_w..LAYOUT.dyn_self_w + D_MODEL * D_DYN_HID];
        let dyn_self_b = &self.params[LAYOUT.dyn_self_b..LAYOUT.dyn_self_b + D_MODEL];
        let dyn_msg_w = &self.params[LAYOUT.dyn_msg_w..LAYOUT.dyn_msg_w + D_MODEL * D_DYN_HID];
        let dyn_rel_gate = &self.params[LAYOUT.dyn_rel_gate..LAYOUT.dyn_rel_gate + NUM_DIR_RELS * D_MODEL];
        let dyn_gamma = &self.params[LAYOUT.dyn_ln_gamma..LAYOUT.dyn_ln_gamma + D_MODEL];
        let dyn_beta = &self.params[LAYOUT.dyn_ln_beta..LAYOUT.dyn_ln_beta + D_MODEL];

        // 3. Compute dirty z_u = SiLU(static_dyn_proj[u] + dyn_in_w * delta_u).
        for di in 0..num_dirty {
            let (u, ref delta) = sc.dirty_list[di];
            let z_dst = &mut sc.dirty_z[di * D_DYN_HID..(di + 1) * D_DYN_HID];
            z_dst.copy_from_slice(&static_emb.static_dyn_proj[u * D_DYN_HID..(u + 1) * D_DYN_HID]);
            matvec_add(dyn_in_w, D_DYN_HID, D_DYN_IN, delta, z_dst);
            silu_inplace(z_dst);
        }

        // 4. Batched GEMM for dirty_self = dyn_self_w * dirty_z + dyn_self_b
        //    and dirty_q = dyn_msg_w * dirty_z (reads each 64KB weight matrix ONCE per 4 dirty nodes!).
        if num_dirty > 0 {
            batched_matvec_with_bias(
                dyn_self_w,
                Some(dyn_self_b),
                D_MODEL,
                D_DYN_HID,
                &sc.dirty_z[..num_dirty * D_DYN_HID],
                num_dirty,
                &mut sc.dirty_self[..num_dirty * D_MODEL],
            );
            batched_matvec_with_bias(
                dyn_msg_w,
                None,
                D_MODEL,
                D_DYN_HID,
                &sc.dirty_z[..num_dirty * D_DYN_HID],
                num_dirty,
                &mut sc.dirty_q[..num_dirty * D_MODEL],
            );

            // Scatter 1-hop gated messages with lazy first-touch initialization (no memset!).
            for di in 0..num_dirty {
                let u = sc.dirty_list[di].0;
                let q_u = &sc.dirty_q[di * D_MODEL..(di + 1) * D_MODEL];
                let start = static_emb.inc_offsets[u];
                let end = static_emb.inc_offsets[u + 1];
                for &(nb, dir_rel) in &static_emb.inc_edges[start..end] {
                    let aff_v = sc.node_to_affected[nb as usize] as usize;
                    let gate = &dyn_rel_gate[dir_rel as usize * D_MODEL..(dir_rel as usize + 1) * D_MODEL];
                    let dst = &mut sc.aff_msg_sum[aff_v * D_MODEL..(aff_v + 1) * D_MODEL];
                    if sc.aff_msg_counts[aff_v] == 0 {
                        mul_store(gate, q_u, dst);
                    } else {
                        fmadd_store(gate, q_u, dst);
                    }
                    sc.aff_msg_counts[aff_v] += 1;
                }
            }
        }

        // 5. Update affected nodes (fused residual+SiLU+LayerNorm+delta_mean!)
        let mut delta_mean = [0.0f32; D_MODEL];
        let inv_n = if n > 0 { 1.0 / (n as f32) } else { 0.0 };
        let zero_vec = [0.0f32; D_MODEL];

        for ai in 0..num_aff {
            let v = sc.affected_nodes[ai];
            let ev = static_emb.node_slice(v);
            let di = sc.node_to_dirty[v];
            let sd: &[f32] = if di >= 0 {
                let b = di as usize * D_MODEL;
                &sc.dirty_self[b..b + D_MODEL]
            } else {
                &zero_vec
            };
            let cnt = sc.aff_msg_counts[ai];
            let hv = &mut sc.affected_h[ai * D_MODEL..(ai + 1) * D_MODEL];
            if cnt > 0 {
                let ms = &sc.aff_msg_sum[ai * D_MODEL..(ai + 1) * D_MODEL];
                let inv_c = 1.0 / (cnt as f32);
                fused_res_silu_ln_delta(
                    ev,
                    if di >= 0 { Some(sd) } else { None },
                    Some((ms, inv_c)),
                    dyn_gamma,
                    dyn_beta,
                    hv,
                    &mut delta_mean,
                );
            } else {
                fused_res_silu_ln_delta(
                    ev,
                    Some(sd),
                    None,
                    dyn_gamma,
                    dyn_beta,
                    hv,
                    &mut delta_mean,
                );
            }
        }
        if num_aff > 0 {
            for i in 0..D_MODEL {
                delta_mean[i] *= inv_n;
            }
        }

        // 6. Goal + Global Context Encoding (reusing precomputed static_ctx_mean & static_ctx_econ!).
        let ctx_w_global = &self.params[LAYOUT.ctx_w_global..LAYOUT.ctx_w_global + D_CTX * D_MODEL];
        let ctx_w_goal = &self.params[LAYOUT.ctx_w_goal..LAYOUT.ctx_w_goal + D_CTX * D_MODEL];
        let mut ctx_pre = static_emb.static_ctx_mean;
        if num_aff > 0 {
            matvec_add(ctx_w_global, D_CTX, D_MODEL, &delta_mean, &mut ctx_pre);
        }
        match goal {
            GoalSpec::Econ => {
                for i in 0..D_CTX {
                    ctx_pre[i] += static_emb.static_ctx_econ[i];
                }
            }
            GoalSpec::Node(g_idx) => {
                let bias = &self.params[LAYOUT.node_goal_bias..LAYOUT.node_goal_bias + D_MODEL];
                let mut goal_emb = [0.0f32; D_MODEL];
                if (g_idx as usize) < n {
                    let ai = sc.node_to_affected[g_idx as usize];
                    let gh = if ai >= 0 {
                        &sc.affected_h[ai as usize * D_MODEL..(ai as usize + 1) * D_MODEL]
                    } else {
                        static_emb.node_slice(g_idx as usize)
                    };
                    for i in 0..D_MODEL {
                        goal_emb[i] = gh[i] + bias[i];
                    }
                } else {
                    let econ = &self.params[LAYOUT.econ_goal_emb..LAYOUT.econ_goal_emb + D_MODEL];
                    for i in 0..D_MODEL {
                        goal_emb[i] = econ[i] + bias[i];
                    }
                }
                matvec_add(ctx_w_goal, D_CTX, D_MODEL, &goal_emb, &mut ctx_pre);
            }
        }
        let mut ctx = ctx_pre;
        silu_inplace(&mut ctx);

        // 7. Zero-initialized Pointer Logit Head.
        let ptr_q_w = &self.params[LAYOUT.ptr_q_w..LAYOUT.ptr_q_w + D_HEAD * D_CTX];
        let ptr_q_b = &self.params[LAYOUT.ptr_q_b..LAYOUT.ptr_q_b + D_HEAD];
        let ptr_k_w = &self.params[LAYOUT.ptr_k_w..LAYOUT.ptr_k_w + D_HEAD * D_MODEL];
        let ptr_k_b = &self.params[LAYOUT.ptr_k_b..LAYOUT.ptr_k_b + D_HEAD];
        let ptr_out_w = &self.params[LAYOUT.ptr_out_w..LAYOUT.ptr_out_w + D_HEAD];
        let ptr_bias = self.params[LAYOUT.ptr_bias];

        let mut ptr_q = [0.0f32; D_HEAD];
        ptr_q.copy_from_slice(ptr_q_b);
        matvec_add(ptr_q_w, D_HEAD, D_CTX, &ctx, &mut ptr_q);

        let mut action_logits = vec![0.0f32; actions.len()];
        let mut u_buf = [0.0f32; D_HEAD];
        // Collect affected action nodes so ptr_k_w (64x256) is swept ONCE in a batch!
        let mut aff_act_indices: [usize; 64] = [0; 64];
        let mut aff_act_pos: [usize; 64] = [0; 64];
        let mut aff_act_len = 0usize;

        for (i, &act) in actions.iter().enumerate() {
            let k_static: Option<&[f32]> = match act {
                ActionTarget::Node(idx) if (idx as usize) < n => {
                    let u = idx as usize;
                    let ai = sc.node_to_affected[u];
                    if ai < 0 {
                        Some(&static_emb.static_ptr_k[u * D_HEAD..(u + 1) * D_HEAD])
                    } else if aff_act_len < 64 {
                        aff_act_indices[aff_act_len] = i;
                        aff_act_pos[aff_act_len] = ai as usize;
                        aff_act_len += 1;
                        None
                    } else {
                        let ha = &sc.affected_h[ai as usize * D_MODEL..(ai as usize + 1) * D_MODEL];
                        let mut k_buf = [0.0f32; D_HEAD];
                        k_buf.copy_from_slice(ptr_k_b);
                        matvec_add(ptr_k_w, D_HEAD, D_MODEL, ha, &mut k_buf);
                        action_logits[i] = score_ptr_key(&k_buf, &ptr_q, ptr_out_w, ptr_bias, &mut u_buf);
                        None
                    }
                }
                ActionTarget::Node(_) | ActionTarget::CommitTx => Some(&static_emb.static_commit_k),
            };
            if let Some(k) = k_static {
                action_logits[i] = score_ptr_key(k, &ptr_q, ptr_out_w, ptr_bias, &mut u_buf);
            }
        }

        if aff_act_len > 0 {
            let mut k_batch = [0.0f32; 64 * D_HEAD];
            // Batch-compute ptr_k_w * affected_h[pos] + ptr_k_b (4 actions per sweep of ptr_k_w!).
            batched_indexed_matvec_with_bias(
                ptr_k_w,
                ptr_k_b,
                D_HEAD,
                D_MODEL,
                &sc.affected_h,
                &aff_act_pos[..aff_act_len],
                &mut k_batch[..aff_act_len * D_HEAD],
            );
            for b in 0..aff_act_len {
                let k = &k_batch[b * D_HEAD..(b + 1) * D_HEAD];
                action_logits[aff_act_indices[b]] =
                    score_ptr_key(k, &ptr_q, ptr_out_w, ptr_bias, &mut u_buf);
            }
        }

        // 8. Value Head.
        let val_h_w = &self.params[LAYOUT.val_h_w..LAYOUT.val_h_w + D_HEAD * D_CTX];
        let val_h_b = &self.params[LAYOUT.val_h_b..LAYOUT.val_h_b + D_HEAD];
        let val_out_w = &self.params[LAYOUT.val_out_w..LAYOUT.val_out_w + D_HEAD];
        let val_out_b = self.params[LAYOUT.val_out_b];

        let mut val_h = [0.0f32; D_HEAD];
        val_h.copy_from_slice(val_h_b);
        matvec_add(val_h_w, D_HEAD, D_CTX, &ctx, &mut val_h);
        silu_inplace(&mut val_h);
        let mut value_logit = val_out_b;
        for j in 0..D_HEAD {
            value_logit += val_out_w[j] * val_h[j];
        }
        let value = sigmoid(value_logit);

        // 9. O(|affected|) clean reset of lookup tables for next call.
        for &(u, _) in &sc.dirty_list {
            sc.node_to_dirty[u] = -1;
        }
        for &v in &sc.affected_nodes {
            sc.node_to_affected[v] = -1;
        }

        DynamicOutput {
            action_logits,
            value_logit,
            value,
        }
    }

    /// Convenience wrapper scoring a slice of graph node indices as `ActionTarget::Node`.
    pub fn forward_dynamic_nodes(
        &self,
        static_emb: &StaticEmbedding,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        action_nodes: &[u32],
    ) -> DynamicOutput {
        let targets: Vec<ActionTarget> = action_nodes.iter().copied().map(ActionTarget::Node).collect();
        self.forward_dynamic(static_emb, dirty_deltas, goal, &targets)
    }

    /// Dynamic forward pass returning both `DynamicOutput` and `DynamicForwardCache` for backprop.
    pub fn forward_dynamic_with_cache(
        &self,
        static_emb: &StaticEmbedding,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        actions: &[ActionTarget],
    ) -> (DynamicOutput, DynamicForwardCache) {
        let (out, cache) = self.forward_dynamic_impl(static_emb, dirty_deltas, goal, actions, true);
        (out, cache.expect("cache requested"))
    }

    fn forward_dynamic_impl(
        &self,
        static_emb: &StaticEmbedding,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        actions: &[ActionTarget],
        save_cache: bool,
    ) -> (DynamicOutput, Option<DynamicForwardCache>) {
        let n = static_emb.num_nodes;

        // 1. Canonicalize dirty updates (last-write-wins for duplicate node_idx, ignore OOB).
        let mut node_to_dirty = vec![-1i32; n];
        let mut dirty_list: Vec<(usize, [f32; D_DYN_IN])> = Vec::with_capacity(dirty_deltas.len());
        for &(node_u32, delta) in dirty_deltas {
            let idx = node_u32 as usize;
            if idx >= n {
                continue;
            }
            let existing = node_to_dirty[idx];
            if existing >= 0 {
                dirty_list[existing as usize].1 = delta;
            } else {
                node_to_dirty[idx] = dirty_list.len() as i32;
                dirty_list.push((idx, delta));
            }
        }

        // 2. Collect affected set = dirty U 1-hop neighbors.
        let mut node_to_affected = vec![-1i32; n];
        let mut affected_nodes: Vec<usize> = Vec::with_capacity(dirty_list.len() * 4);
        for &(u, _) in &dirty_list {
            if node_to_affected[u] < 0 {
                node_to_affected[u] = affected_nodes.len() as i32;
                affected_nodes.push(u);
            }
            let start = static_emb.inc_offsets[u];
            let end = static_emb.inc_offsets[u + 1];
            for &(nb, _) in &static_emb.inc_edges[start..end] {
                let v = nb as usize;
                if node_to_affected[v] < 0 {
                    node_to_affected[v] = affected_nodes.len() as i32;
                    affected_nodes.push(v);
                }
            }
        }

        let num_dirty = dirty_list.len();
        let num_aff = affected_nodes.len();

        let dyn_in_w = &self.params[LAYOUT.dyn_in_w..LAYOUT.dyn_in_w + D_DYN_HID * D_DYN_IN];
        let dyn_static_w = &self.params[LAYOUT.dyn_static_w..LAYOUT.dyn_static_w + D_DYN_HID * D_MODEL];
        let dyn_in_b = &self.params[LAYOUT.dyn_in_b..LAYOUT.dyn_in_b + D_DYN_HID];
        let dyn_self_w = &self.params[LAYOUT.dyn_self_w..LAYOUT.dyn_self_w + D_MODEL * D_DYN_HID];
        let dyn_self_b = &self.params[LAYOUT.dyn_self_b..LAYOUT.dyn_self_b + D_MODEL];
        let dyn_msg_w = &self.params[LAYOUT.dyn_msg_w..LAYOUT.dyn_msg_w + D_MODEL * D_DYN_HID];
        let dyn_rel_gate = &self.params[LAYOUT.dyn_rel_gate..LAYOUT.dyn_rel_gate + NUM_DIR_RELS * D_MODEL];
        let dyn_gamma = &self.params[LAYOUT.dyn_ln_gamma..LAYOUT.dyn_ln_gamma + D_MODEL];
        let dyn_beta = &self.params[LAYOUT.dyn_ln_beta..LAYOUT.dyn_ln_beta + D_MODEL];

        let mut dirty_z_pre = if save_cache { vec![0.0f32; num_dirty * D_DYN_HID] } else { Vec::new() };
        let mut dirty_z = if save_cache { vec![0.0f32; num_dirty * D_DYN_HID] } else { Vec::new() };
        let mut dirty_q = if save_cache { vec![0.0f32; num_dirty * D_MODEL] } else { Vec::new() };

        // Accumulate 1-hop messages and self-deltas for affected nodes.
        let mut aff_msg_sum = vec![0.0f32; num_aff * D_MODEL];
        let mut aff_msg_counts = vec![0u32; num_aff];
        let mut aff_self_delta = vec![0.0f32; num_aff * D_MODEL];

        let mut z_pre_buf = [0.0f32; D_DYN_HID];
        let mut z_buf = [0.0f32; D_DYN_HID];
        let mut q_buf = [0.0f32; D_MODEL];

        for (di, &(u, ref delta)) in dirty_list.iter().enumerate() {
            if save_cache {
                let eu = static_emb.node_slice(u);
                z_pre_buf.copy_from_slice(dyn_in_b);
                matvec_add(dyn_in_w, D_DYN_HID, D_DYN_IN, delta, &mut z_pre_buf);
                matvec_add(dyn_static_w, D_DYN_HID, D_MODEL, eu, &mut z_pre_buf);
            } else {
                z_pre_buf.copy_from_slice(&static_emb.static_dyn_proj[u * D_DYN_HID..(u + 1) * D_DYN_HID]);
                matvec_add(dyn_in_w, D_DYN_HID, D_DYN_IN, delta, &mut z_pre_buf);
            }
            for i in 0..D_DYN_HID {
                z_buf[i] = silu(z_pre_buf[i]);
            }

            // Self-update for dirty node u
            let aff_u = node_to_affected[u] as usize;
            let self_dst = &mut aff_self_delta[aff_u * D_MODEL..(aff_u + 1) * D_MODEL];
            self_dst.copy_from_slice(dyn_self_b);
            matvec_add(dyn_self_w, D_MODEL, D_DYN_HID, &z_buf, self_dst);

            // 1-hop message q_u = W_dyn_msg * z_u
            let start = static_emb.inc_offsets[u];
            let end = static_emb.inc_offsets[u + 1];
            if start < end || save_cache {
                q_buf.fill(0.0);
                matvec_add(dyn_msg_w, D_MODEL, D_DYN_HID, &z_buf, &mut q_buf);
                for &(nb, dir_rel) in &static_emb.inc_edges[start..end] {
                    let aff_v = node_to_affected[nb as usize] as usize;
                    let gate = &dyn_rel_gate[dir_rel as usize * D_MODEL..(dir_rel as usize + 1) * D_MODEL];
                    let dst = &mut aff_msg_sum[aff_v * D_MODEL..(aff_v + 1) * D_MODEL];
                    for i in 0..D_MODEL {
                        dst[i] += gate[i] * q_buf[i];
                    }
                    aff_msg_counts[aff_v] += 1;
                }
            }

            if save_cache {
                dirty_z_pre[di * D_DYN_HID..(di + 1) * D_DYN_HID].copy_from_slice(&z_pre_buf);
                dirty_z[di * D_DYN_HID..(di + 1) * D_DYN_HID].copy_from_slice(&z_buf);
                dirty_q[di * D_MODEL..(di + 1) * D_MODEL].copy_from_slice(&q_buf);
            }
        }

        // Compute updated embeddings h_v ONLY for affected nodes + exact incremental global mean.
        let mut affected_h = vec![0.0f32; num_aff * D_MODEL];
        let mut affected_pre_silu = if save_cache { vec![0.0f32; num_aff * D_MODEL] } else { Vec::new() };
        let mut affected_ln_xhat = if save_cache { vec![0.0f32; num_aff * D_MODEL] } else { Vec::new() };
        let mut affected_ln_inv_std = if save_cache { vec![0.0f32; num_aff] } else { Vec::new() };

        let mut global_mean = static_emb.static_mean;
        let inv_n = if n > 0 { 1.0 / (n as f32) } else { 0.0 };
        let mut pre_ln = [0.0f32; D_MODEL];

        for (ai, &v) in affected_nodes.iter().enumerate() {
            let ev = static_emb.node_slice(v);
            let sd = &aff_self_delta[ai * D_MODEL..(ai + 1) * D_MODEL];
            let ms = &aff_msg_sum[ai * D_MODEL..(ai + 1) * D_MODEL];
            let cnt = aff_msg_counts[ai];
            if cnt > 0 {
                let inv_c = 1.0 / (cnt as f32);
                if save_cache {
                    let ps = &mut affected_pre_silu[ai * D_MODEL..(ai + 1) * D_MODEL];
                    for i in 0..D_MODEL {
                        let m = sd[i] + ms[i] * inv_c;
                        ps[i] = m;
                        pre_ln[i] = ev[i] + silu(m);
                    }
                } else {
                    residual_silu_scaled_add(ev, sd, ms, inv_c, &mut pre_ln);
                }
            } else if save_cache {
                let ps = &mut affected_pre_silu[ai * D_MODEL..(ai + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    let m = sd[i];
                    ps[i] = m;
                    pre_ln[i] = ev[i] + silu(m);
                }
            } else {
                residual_silu_add(ev, sd, &mut pre_ln);
            }

            let hv = &mut affected_h[ai * D_MODEL..(ai + 1) * D_MODEL];
            if save_cache {
                let xhat = &mut affected_ln_xhat[ai * D_MODEL..(ai + 1) * D_MODEL];
                affected_ln_inv_std[ai] = layernorm_fwd(&pre_ln, dyn_gamma, dyn_beta, hv, Some(xhat));
            } else {
                layernorm_fwd(&pre_ln, dyn_gamma, dyn_beta, hv, None);
            }

            for i in 0..D_MODEL {
                global_mean[i] += (hv[i] - ev[i]) * inv_n;
            }
        }

        // Helper closure to fetch live embedding h[node] without copying unaffected nodes.
        let get_node_emb = |node_idx: usize| -> &[f32] {
            let ai = node_to_affected[node_idx];
            if ai >= 0 {
                let b = ai as usize * D_MODEL;
                &affected_h[b..b + D_MODEL]
            } else {
                static_emb.node_slice(node_idx)
            }
        };

        // 3. Goal + Global Context Encoding.
        let mut goal_emb = [0.0f32; D_MODEL];
        match goal {
            GoalSpec::Econ => {
                goal_emb.copy_from_slice(&self.params[LAYOUT.econ_goal_emb..LAYOUT.econ_goal_emb + D_MODEL]);
            }
            GoalSpec::Node(g_idx) => {
                let bias = &self.params[LAYOUT.node_goal_bias..LAYOUT.node_goal_bias + D_MODEL];
                if (g_idx as usize) < n {
                    let gh = get_node_emb(g_idx as usize);
                    for i in 0..D_MODEL {
                        goal_emb[i] = gh[i] + bias[i];
                    }
                } else {
                    let econ = &self.params[LAYOUT.econ_goal_emb..LAYOUT.econ_goal_emb + D_MODEL];
                    for i in 0..D_MODEL {
                        goal_emb[i] = econ[i] + bias[i];
                    }
                }
            }
        }

        let ctx_w_global = &self.params[LAYOUT.ctx_w_global..LAYOUT.ctx_w_global + D_CTX * D_MODEL];
        let ctx_w_goal = &self.params[LAYOUT.ctx_w_goal..LAYOUT.ctx_w_goal + D_CTX * D_MODEL];
        let ctx_b = &self.params[LAYOUT.ctx_b..LAYOUT.ctx_b + D_CTX];

        let mut ctx_pre = [0.0f32; D_CTX];
        ctx_pre.copy_from_slice(ctx_b);
        matvec_add(ctx_w_global, D_CTX, D_MODEL, &global_mean, &mut ctx_pre);
        matvec_add(ctx_w_goal, D_CTX, D_MODEL, &goal_emb, &mut ctx_pre);
        let mut ctx = [0.0f32; D_CTX];
        for i in 0..D_CTX {
            ctx[i] = silu(ctx_pre[i]);
        }

        // 4. Zero-initialized Pointer Logit Head.
        let ptr_q_w = &self.params[LAYOUT.ptr_q_w..LAYOUT.ptr_q_w + D_HEAD * D_CTX];
        let ptr_q_b = &self.params[LAYOUT.ptr_q_b..LAYOUT.ptr_q_b + D_HEAD];
        let ptr_k_w = &self.params[LAYOUT.ptr_k_w..LAYOUT.ptr_k_w + D_HEAD * D_MODEL];
        let ptr_k_b = &self.params[LAYOUT.ptr_k_b..LAYOUT.ptr_k_b + D_HEAD];
        let ptr_out_w = &self.params[LAYOUT.ptr_out_w..LAYOUT.ptr_out_w + D_HEAD];
        let ptr_bias = self.params[LAYOUT.ptr_bias];
        let commit_emb = &self.params[LAYOUT.commit_tx_emb..LAYOUT.commit_tx_emb + D_MODEL];

        let mut ptr_q = [0.0f32; D_HEAD];
        ptr_q.copy_from_slice(ptr_q_b);
        matvec_add(ptr_q_w, D_HEAD, D_CTX, &ctx, &mut ptr_q);

        let mut action_logits = Vec::with_capacity(actions.len());
        let mut ptr_k_cache = if save_cache { Vec::with_capacity(actions.len()) } else { Vec::new() };
        let mut ptr_u_cache = if save_cache { Vec::with_capacity(actions.len()) } else { Vec::new() };
        let mut ptr_v_cache = if save_cache { Vec::with_capacity(actions.len()) } else { Vec::new() };

        for &act in actions {
            let mut k = [0.0f32; D_HEAD];
            match act {
                ActionTarget::Node(idx) if (idx as usize) < n => {
                    let u = idx as usize;
                    if !save_cache && node_to_affected[u] < 0 {
                        k.copy_from_slice(&static_emb.static_ptr_k[u * D_HEAD..(u + 1) * D_HEAD]);
                    } else {
                        let ha = get_node_emb(u);
                        k.copy_from_slice(ptr_k_b);
                        matvec_add(ptr_k_w, D_HEAD, D_MODEL, ha, &mut k);
                    }
                }
                ActionTarget::Node(_) | ActionTarget::CommitTx => {
                    k.copy_from_slice(ptr_k_b);
                    matvec_add(ptr_k_w, D_HEAD, D_MODEL, commit_emb, &mut k);
                }
            }

            let mut u = [0.0f32; D_HEAD];
            let mut v_act = [0.0f32; D_HEAD];
            let mut logit = ptr_bias;
            for j in 0..D_HEAD {
                let uj = k[j] + ptr_q[j] + k[j] * ptr_q[j];
                let vj = silu(uj);
                u[j] = uj;
                v_act[j] = vj;
                logit += ptr_out_w[j] * vj;
            }
            action_logits.push(logit);
            if save_cache {
                ptr_k_cache.push(k);
                ptr_u_cache.push(u);
                ptr_v_cache.push(v_act);
            }
        }

        // 5. Value Head.
        let val_h_w = &self.params[LAYOUT.val_h_w..LAYOUT.val_h_w + D_HEAD * D_CTX];
        let val_h_b = &self.params[LAYOUT.val_h_b..LAYOUT.val_h_b + D_HEAD];
        let val_out_w = &self.params[LAYOUT.val_out_w..LAYOUT.val_out_w + D_HEAD];
        let val_out_b = self.params[LAYOUT.val_out_b];

        let mut val_h_pre = [0.0f32; D_HEAD];
        val_h_pre.copy_from_slice(val_h_b);
        matvec_add(val_h_w, D_HEAD, D_CTX, &ctx, &mut val_h_pre);
        let mut val_h = [0.0f32; D_HEAD];
        let mut value_logit = val_out_b;
        for j in 0..D_HEAD {
            let hj = silu(val_h_pre[j]);
            val_h[j] = hj;
            value_logit += val_out_w[j] * hj;
        }
        let value = sigmoid(value_logit);

        let output = DynamicOutput {
            action_logits,
            value_logit,
            value,
        };

        let cache = if save_cache {
            Some(DynamicForwardCache {
                dirty_list,
                dirty_z_pre,
                dirty_z,
                dirty_q,
                affected_nodes,
                node_to_affected,
                affected_msg_counts: aff_msg_counts,
                affected_pre_silu,
                affected_ln_xhat,
                affected_ln_inv_std,
                affected_h,
                global_mean,
                goal_emb,
                goal,
                ctx_pre,
                ctx,
                ptr_q,
                actions: actions.to_vec(),
                ptr_k: ptr_k_cache,
                ptr_u: ptr_u_cache,
                ptr_v: ptr_v_cache,
                val_h_pre,
                val_h,
            })
        } else {
            None
        };

        (output, cache)
    }

    /// Compute the exact zero-magic-weight loss `BCE(V_theta, z) + D_KL(pi_Gumbel || pi_theta)`
    /// and accumulate exact analytical gradients (scaled by `grad_scale`, e.g. `1.0 / batch_size`)
    /// into `grads` (`len == self.param_count()`).
    ///
    /// - Pass `static_cache = Some(&sc)` to backpropagate through BOTH the dynamic head AND all
    ///   `L = 3` static `E_static` message-passing layers.
    /// - Pass `static_cache = None` for fast dynamic-head-only gradient accumulation.
    /// - Pass `prior_neg_dist = Some(&neg_d)` where `neg_d[i] = -d(a_i, g)` so
    ///   `pi_theta = softmax(-d + ell_theta)` matches `design.md` §6.2.
    #[allow(clippy::too_many_arguments)]
    pub fn loss_and_backward(
        &self,
        static_emb: &StaticEmbedding,
        static_cache: Option<&StaticForwardCache>,
        dirty_deltas: &[(u32, [f32; D_DYN_IN])],
        goal: GoalSpec,
        actions: &[ActionTarget],
        prior_neg_dist: Option<&[f32]>,
        target_pi: &[f32],
        target_z: f32,
        grad_scale: f32,
        grads: &mut [f32],
    ) -> LossBreakdown {
        assert_eq!(grads.len(), LAYOUT.total_params, "grads buffer size mismatch");
        assert_eq!(actions.len(), target_pi.len(), "actions and target_pi length mismatch");
        if let Some(pd) = prior_neg_dist {
            assert_eq!(pd.len(), actions.len(), "prior_neg_dist and actions length mismatch");
        }

        let (out, dyn_cache) = self.forward_dynamic_with_cache(static_emb, dirty_deltas, goal, actions);
        let z = target_z.clamp(0.0, 1.0);

        // 1. Value loss: numerically stable BCE(sigmoid(z_V), z) computed in f64 for accuracy
        let zv = out.value_logit as f64;
        let z64 = z as f64;
        let bce64 = zv.max(0.0) - zv * z64 + (-zv.abs()).exp().ln_1p();
        let bce = bce64 as f32;
        let d_zv = (out.value - z) * grad_scale;

        // 2. Policy loss: D_KL(target_pi || softmax(prior_neg_dist + ell_theta))
        let num_act = actions.len();
        let mut kl64 = 0.0f64;
        let mut d_logits = vec![0.0f32; num_act];

        if num_act > 0 {
            let mut sum_pi = 0.0f64;
            for &p in target_pi {
                if p > 0.0 {
                    sum_pi += p as f64;
                }
            }
            if sum_pi > 0.0 {
                let mut total_logits = vec![0.0f64; num_act];
                let mut max_l = f64::NEG_INFINITY;
                for i in 0..num_act {
                    let off = prior_neg_dist.map_or(0.0, |p| p[i] as f64);
                    let tl = off + (out.action_logits[i] as f64);
                    total_logits[i] = tl;
                    if tl > max_l {
                        max_l = tl;
                    }
                }
                let mut log_sum_exp = 0.0f64;
                for &tl in &total_logits {
                    log_sum_exp += (tl - max_l).exp();
                }
                let lse = max_l + log_sum_exp.ln();

                for i in 0..num_act {
                    let log_q = total_logits[i] - lse;
                    let q = log_q.exp();
                    let p = (target_pi[i].max(0.0) as f64) / sum_pi;
                    if p > 0.0 {
                        kl64 += p * (p.ln() - log_q);
                    }
                    d_logits[i] = ((q - p) as f32) * grad_scale;
                }
            }
        }
        let kl = kl64 as f32;

        // Accumulate gradients through dynamic head -> d_e_static.
        let need_static_grad = static_cache.is_some();
        let d_e_static = self.backward_dynamic(
            static_emb,
            &dyn_cache,
            &d_logits,
            d_zv,
            need_static_grad,
            grads,
        );

        if let (Some(sc), Some(de)) = (static_cache, d_e_static) {
            self.backward_static(sc, de, grads);
        }

        LossBreakdown {
            total: (bce64 + kl64) as f32,
            total_f64: bce64 + kl64,
            bce,
            kl,
            pred_v: out.value,
        }
    }

    fn backward_dynamic(
        &self,
        static_emb: &StaticEmbedding,
        cache: &DynamicForwardCache,
        d_logits: &[f32],
        d_zv: f32,
        need_static_grad: bool,
        grads: &mut [f32],
    ) -> Option<Vec<f32>> {
        let n = static_emb.num_nodes;
        let num_aff = cache.affected_nodes.len();

        // Accumulators for gradients flowing into live node embeddings `h`.
        let mut d_aff_h = vec![0.0f32; num_aff * D_MODEL];
        let mut d_e_static = if need_static_grad { vec![0.0f32; n * D_MODEL] } else { Vec::new() };

        // Helper to route a gradient vector into live node embedding `h[node_idx]`.
        let mut add_d_node_emb = |node_idx: usize, g: &[f32; D_MODEL]| {
            let ai = cache.node_to_affected[node_idx];
            if ai >= 0 {
                let dst = &mut d_aff_h[ai as usize * D_MODEL..(ai as usize + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    dst[i] += g[i];
                }
            } else if need_static_grad {
                let dst = &mut d_e_static[node_idx * D_MODEL..(node_idx + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    dst[i] += g[i];
                }
            }
        };

        // --- Backward through Value Head ---
        let mut d_ctx = [0.0f32; D_CTX];
        grads[LAYOUT.val_out_b] += d_zv;
        let mut d_val_h_pre = [0.0f32; D_HEAD];
        for j in 0..D_HEAD {
            grads[LAYOUT.val_out_w + j] += d_zv * cache.val_h[j];
            let d_vh = d_zv * self.params[LAYOUT.val_out_w + j];
            d_val_h_pre[j] = d_vh * silu_grad(cache.val_h_pre[j]);
            grads[LAYOUT.val_h_b + j] += d_val_h_pre[j];
        }
        outer_add(
            &d_val_h_pre,
            &cache.ctx,
            &mut grads[LAYOUT.val_h_w..LAYOUT.val_h_w + D_HEAD * D_CTX],
            D_HEAD,
            D_CTX,
        );
        matvec_t_add(
            &self.params[LAYOUT.val_h_w..LAYOUT.val_h_w + D_HEAD * D_CTX],
            D_HEAD,
            D_CTX,
            &d_val_h_pre,
            &mut d_ctx,
        );

        // --- Backward through Pointer Logit Head ---
        let mut d_ptr_q = [0.0f32; D_HEAD];
        let mut d_ha = [0.0f32; D_MODEL];
        let commit_emb = &self.params[LAYOUT.commit_tx_emb..LAYOUT.commit_tx_emb + D_MODEL];

        for (ai, &act) in cache.actions.iter().enumerate() {
            let dl = d_logits[ai];
            if dl == 0.0 {
                continue;
            }
            grads[LAYOUT.ptr_bias] += dl;
            let k = &cache.ptr_k[ai];
            let u = &cache.ptr_u[ai];
            let v = &cache.ptr_v[ai];

            let mut d_k = [0.0f32; D_HEAD];
            for j in 0..D_HEAD {
                grads[LAYOUT.ptr_out_w + j] += dl * v[j];
                let d_vj = dl * self.params[LAYOUT.ptr_out_w + j];
                let d_uj = d_vj * silu_grad(u[j]);
                d_k[j] = d_uj * (1.0 + cache.ptr_q[j]);
                d_ptr_q[j] += d_uj * (1.0 + k[j]);
                grads[LAYOUT.ptr_k_b + j] += d_k[j];
            }

            let (ha, is_graph_node): (&[f32], Option<usize>) = match act {
                ActionTarget::Node(idx) if (idx as usize) < n => {
                    let pos = cache.node_to_affected[idx as usize];
                    let emb = if pos >= 0 {
                        &cache.affected_h[pos as usize * D_MODEL..(pos as usize + 1) * D_MODEL]
                    } else {
                        static_emb.node_slice(idx as usize)
                    };
                    (emb, Some(idx as usize))
                }
                ActionTarget::Node(_) | ActionTarget::CommitTx => (commit_emb, None),
            };

            outer_add(
                &d_k,
                ha,
                &mut grads[LAYOUT.ptr_k_w..LAYOUT.ptr_k_w + D_HEAD * D_MODEL],
                D_HEAD,
                D_MODEL,
            );
            d_ha.fill(0.0);
            matvec_t_add(
                &self.params[LAYOUT.ptr_k_w..LAYOUT.ptr_k_w + D_HEAD * D_MODEL],
                D_HEAD,
                D_MODEL,
                &d_k,
                &mut d_ha,
            );
            if let Some(node_idx) = is_graph_node {
                add_d_node_emb(node_idx, &d_ha);
            } else {
                for i in 0..D_MODEL {
                    grads[LAYOUT.commit_tx_emb + i] += d_ha[i];
                }
            }
        }

        for j in 0..D_HEAD {
            grads[LAYOUT.ptr_q_b + j] += d_ptr_q[j];
        }
        outer_add(
            &d_ptr_q,
            &cache.ctx,
            &mut grads[LAYOUT.ptr_q_w..LAYOUT.ptr_q_w + D_HEAD * D_CTX],
            D_HEAD,
            D_CTX,
        );
        matvec_t_add(
            &self.params[LAYOUT.ptr_q_w..LAYOUT.ptr_q_w + D_HEAD * D_CTX],
            D_HEAD,
            D_CTX,
            &d_ptr_q,
            &mut d_ctx,
        );

        // --- Backward through Context Encoder ---
        let mut d_ctx_pre = [0.0f32; D_CTX];
        for i in 0..D_CTX {
            d_ctx_pre[i] = d_ctx[i] * silu_grad(cache.ctx_pre[i]);
            grads[LAYOUT.ctx_b + i] += d_ctx_pre[i];
        }
        outer_add(
            &d_ctx_pre,
            &cache.global_mean,
            &mut grads[LAYOUT.ctx_w_global..LAYOUT.ctx_w_global + D_CTX * D_MODEL],
            D_CTX,
            D_MODEL,
        );
        outer_add(
            &d_ctx_pre,
            &cache.goal_emb,
            &mut grads[LAYOUT.ctx_w_goal..LAYOUT.ctx_w_goal + D_CTX * D_MODEL],
            D_CTX,
            D_MODEL,
        );

        let mut d_global_mean = [0.0f32; D_MODEL];
        let mut d_goal_emb = [0.0f32; D_MODEL];
        matvec_t_add(
            &self.params[LAYOUT.ctx_w_global..LAYOUT.ctx_w_global + D_CTX * D_MODEL],
            D_CTX,
            D_MODEL,
            &d_ctx_pre,
            &mut d_global_mean,
        );
        matvec_t_add(
            &self.params[LAYOUT.ctx_w_goal..LAYOUT.ctx_w_goal + D_CTX * D_MODEL],
            D_CTX,
            D_MODEL,
            &d_ctx_pre,
            &mut d_goal_emb,
        );

        // Route d_goal_emb
        match cache.goal {
            GoalSpec::Econ => {
                for i in 0..D_MODEL {
                    grads[LAYOUT.econ_goal_emb + i] += d_goal_emb[i];
                }
            }
            GoalSpec::Node(g_idx) => {
                for i in 0..D_MODEL {
                    grads[LAYOUT.node_goal_bias + i] += d_goal_emb[i];
                }
                if (g_idx as usize) < n {
                    add_d_node_emb(g_idx as usize, &d_goal_emb);
                } else {
                    for i in 0..D_MODEL {
                        grads[LAYOUT.econ_goal_emb + i] += d_goal_emb[i];
                    }
                }
            }
        }

        // Route d_global_mean to all nodes (`h[v]` contributes `1/N` to `global_mean`).
        if n > 0 {
            let inv_n = 1.0 / (n as f32);
            let mut scaled = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                scaled[i] = d_global_mean[i] * inv_n;
            }
            for ai in 0..num_aff {
                let dst = &mut d_aff_h[ai * D_MODEL..(ai + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    dst[i] += scaled[i];
                }
            }
            if need_static_grad {
                for v in 0..n {
                    if cache.node_to_affected[v] < 0 {
                        let dst = &mut d_e_static[v * D_MODEL..(v + 1) * D_MODEL];
                        for i in 0..D_MODEL {
                            dst[i] += scaled[i];
                        }
                    }
                }
            }
        }

        // --- Backward through Dynamic Head (affected nodes + dirty nodes) ---
        let dyn_gamma = &self.params[LAYOUT.dyn_ln_gamma..LAYOUT.dyn_ln_gamma + D_MODEL];
        let mut d_aff_pre_silu = vec![0.0f32; num_aff * D_MODEL];
        let mut d_pre_ln = [0.0f32; D_MODEL];

        for (ai, &v) in cache.affected_nodes.iter().enumerate() {
            let dy = &d_aff_h[ai * D_MODEL..(ai + 1) * D_MODEL];
            let xhat = &cache.affected_ln_xhat[ai * D_MODEL..(ai + 1) * D_MODEL];
            let inv_std = cache.affected_ln_inv_std[ai];

            layernorm_bwd(
                dy,
                xhat,
                inv_std,
                dyn_gamma,
                grads,
                LAYOUT.dyn_ln_gamma,
                LAYOUT.dyn_ln_beta,
                &mut d_pre_ln,
            );

            // pre_ln = e_static[v] + silu(pre_silu[ai])
            if need_static_grad {
                let dst = &mut d_e_static[v * D_MODEL..(v + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    dst[i] += d_pre_ln[i];
                }
            }
            let ps = &cache.affected_pre_silu[ai * D_MODEL..(ai + 1) * D_MODEL];
            let dps = &mut d_aff_pre_silu[ai * D_MODEL..(ai + 1) * D_MODEL];
            for i in 0..D_MODEL {
                dps[i] = d_pre_ln[i] * silu_grad(ps[i]);
            }
        }

        // Backprop from affected nodes to dirty nodes' `z_u`, `q_u`, `dyn_self_w`, `dyn_msg_w`, `dyn_rel_gate`.
        let mut d_q = [0.0f32; D_MODEL];
        let mut d_z = [0.0f32; D_DYN_HID];
        let mut d_z_pre = [0.0f32; D_DYN_HID];

        for (di, &(u, ref delta)) in cache.dirty_list.iter().enumerate() {
            let z_u = &cache.dirty_z[di * D_DYN_HID..(di + 1) * D_DYN_HID];
            let z_pre_u = &cache.dirty_z_pre[di * D_DYN_HID..(di + 1) * D_DYN_HID];
            let q_u = &cache.dirty_q[di * D_MODEL..(di + 1) * D_MODEL];

            // 1. Self branch gradient
            let aff_u = cache.node_to_affected[u] as usize;
            let d_self = &d_aff_pre_silu[aff_u * D_MODEL..(aff_u + 1) * D_MODEL];
            for i in 0..D_MODEL {
                grads[LAYOUT.dyn_self_b + i] += d_self[i];
            }
            outer_add(
                d_self,
                z_u,
                &mut grads[LAYOUT.dyn_self_w..LAYOUT.dyn_self_w + D_MODEL * D_DYN_HID],
                D_MODEL,
                D_DYN_HID,
            );
            d_z.fill(0.0);
            matvec_t_add(
                &self.params[LAYOUT.dyn_self_w..LAYOUT.dyn_self_w + D_MODEL * D_DYN_HID],
                D_MODEL,
                D_DYN_HID,
                d_self,
                &mut d_z,
            );

            // 2. 1-hop message branch gradient
            d_q.fill(0.0);
            let start = static_emb.inc_offsets[u];
            let end = static_emb.inc_offsets[u + 1];
            let mut had_edges = false;
            for &(nb, dir_rel) in &static_emb.inc_edges[start..end] {
                had_edges = true;
                let aff_v = cache.node_to_affected[nb as usize] as usize;
                let inv_c = 1.0 / (cache.affected_msg_counts[aff_v] as f32);
                let d_mv = &d_aff_pre_silu[aff_v * D_MODEL..(aff_v + 1) * D_MODEL];
                let gate_off = LAYOUT.dyn_rel_gate + dir_rel as usize * D_MODEL;
                for i in 0..D_MODEL {
                    let dm = d_mv[i] * inv_c;
                    grads[gate_off + i] += dm * q_u[i];
                    d_q[i] += dm * self.params[gate_off + i];
                }
            }
            if had_edges {
                outer_add(
                    &d_q,
                    z_u,
                    &mut grads[LAYOUT.dyn_msg_w..LAYOUT.dyn_msg_w + D_MODEL * D_DYN_HID],
                    D_MODEL,
                    D_DYN_HID,
                );
                matvec_t_add(
                    &self.params[LAYOUT.dyn_msg_w..LAYOUT.dyn_msg_w + D_MODEL * D_DYN_HID],
                    D_MODEL,
                    D_DYN_HID,
                    &d_q,
                    &mut d_z,
                );
            }

            // 3. Through SiLU -> dyn_in_w, dyn_static_w, dyn_in_b, e_static[u]
            for i in 0..D_DYN_HID {
                d_z_pre[i] = d_z[i] * silu_grad(z_pre_u[i]);
                grads[LAYOUT.dyn_in_b + i] += d_z_pre[i];
            }
            outer_add(
                &d_z_pre,
                delta,
                &mut grads[LAYOUT.dyn_in_w..LAYOUT.dyn_in_w + D_DYN_HID * D_DYN_IN],
                D_DYN_HID,
                D_DYN_IN,
            );
            let eu = static_emb.node_slice(u);
            outer_add(
                &d_z_pre,
                eu,
                &mut grads[LAYOUT.dyn_static_w..LAYOUT.dyn_static_w + D_DYN_HID * D_MODEL],
                D_DYN_HID,
                D_MODEL,
            );
            if need_static_grad {
                matvec_t_add(
                    &self.params[LAYOUT.dyn_static_w..LAYOUT.dyn_static_w + D_DYN_HID * D_MODEL],
                    D_DYN_HID,
                    D_MODEL,
                    &d_z_pre,
                    &mut d_e_static[u * D_MODEL..(u + 1) * D_MODEL],
                );
            }
        }

        if need_static_grad {
            Some(d_e_static)
        } else {
            None
        }
    }

    fn backward_static(
        &self,
        sc: &StaticForwardCache,
        mut d_x: Vec<f32>,
        grads: &mut [f32],
    ) {
        let n = sc.node_types.len();
        let mut d_prev_x = vec![0.0f32; n * D_MODEL];
        let mut d_pre_ln = [0.0f32; D_MODEL];
        let mut d_msg = vec![0.0f32; n * D_MODEL];
        let mut d_rel_mean = [0.0f32; D_MODEL];

        // Reverse through L = 3 static message-passing layers.
        for l in (0..NUM_LAYERS).rev() {
            d_prev_x.fill(0.0);
            let gamma = &self.params[LAYOUT.layer_ln_gamma[l]..LAYOUT.layer_ln_gamma[l] + D_MODEL];
            let self_w = &self.params[LAYOUT.layer_self_w[l]..LAYOUT.layer_self_w[l] + D_MODEL * D_MODEL];

            for v in 0..n {
                let dy = &d_x[v * D_MODEL..(v + 1) * D_MODEL];
                let xhat = &sc.layer_ln_xhat[l][v * D_MODEL..(v + 1) * D_MODEL];
                let inv_std = sc.layer_ln_inv_std[l][v];
                layernorm_bwd(
                    dy,
                    xhat,
                    inv_std,
                    gamma,
                    grads,
                    LAYOUT.layer_ln_gamma[l],
                    LAYOUT.layer_ln_beta[l],
                    &mut d_pre_ln,
                );

                // Residual path: x_next_pre = x_prev + silu(msg)
                let dpx = &mut d_prev_x[v * D_MODEL..(v + 1) * D_MODEL];
                let ps = &sc.layer_pre_silu[l][v * D_MODEL..(v + 1) * D_MODEL];
                let dm = &mut d_msg[v * D_MODEL..(v + 1) * D_MODEL];
                for i in 0..D_MODEL {
                    dpx[i] += d_pre_ln[i];
                    dm[i] = d_pre_ln[i] * silu_grad(ps[i]);
                    grads[LAYOUT.layer_self_b[l] + i] += dm[i];
                }

                // Self weight & input gradient
                let xv = &sc.layer_inputs[l][v * D_MODEL..(v + 1) * D_MODEL];
                outer_add(
                    dm,
                    xv,
                    &mut grads[LAYOUT.layer_self_w[l]..LAYOUT.layer_self_w[l] + D_MODEL * D_MODEL],
                    D_MODEL,
                    D_MODEL,
                );
                matvec_t_add(self_w, D_MODEL, D_MODEL, dm, dpx);
            }

            // Relation message gradients (only active (v, r) pairs!)
            for &(ref rel_mean, v_u32, r_u8) in &sc.layer_rel_means[l] {
                let v = v_u32 as usize;
                let r = r_u8 as usize;
                let dm = &d_msg[v * D_MODEL..(v + 1) * D_MODEL];
                let rw_off = LAYOUT.layer_rel_w[l][r];

                outer_add(
                    dm,
                    rel_mean,
                    &mut grads[rw_off..rw_off + D_MODEL * D_MODEL],
                    D_MODEL,
                    D_MODEL,
                );
                d_rel_mean.fill(0.0);
                matvec_t_add(
                    &self.params[rw_off..rw_off + D_MODEL * D_MODEL],
                    D_MODEL,
                    D_MODEL,
                    dm,
                    &mut d_rel_mean,
                );

                let bucket = v * NUM_EDGE_RELS + r;
                let start = sc.in_rel_offsets[bucket];
                let end = sc.in_rel_offsets[bucket + 1];
                let inv_deg = 1.0 / ((end - start) as f32);
                for &src in &sc.in_rel_srcs[start..end] {
                    let dpu = &mut d_prev_x[src as usize * D_MODEL..(src as usize + 1) * D_MODEL];
                    for i in 0..D_MODEL {
                        dpu[i] += d_rel_mean[i] * inv_deg;
                    }
                }
            }

            std::mem::swap(&mut d_x, &mut d_prev_x);
        }

        // Reverse through static input LayerNorm + linear projection + node_type_emb.
        let in_gamma = &self.params[LAYOUT.in_ln_gamma..LAYOUT.in_ln_gamma + D_MODEL];
        for v in 0..n {
            let dy = &d_x[v * D_MODEL..(v + 1) * D_MODEL];
            let xhat = &sc.in_ln_xhat[v * D_MODEL..(v + 1) * D_MODEL];
            let inv_std = sc.in_ln_inv_std[v];
            layernorm_bwd(
                dy,
                xhat,
                inv_std,
                in_gamma,
                grads,
                LAYOUT.in_ln_gamma,
                LAYOUT.in_ln_beta,
                &mut d_pre_ln,
            );

            let ty = (sc.node_types[v] as usize).min(NUM_NODE_TYPES - 1);
            let te_off = LAYOUT.node_type_emb + ty * D_MODEL;
            for i in 0..D_MODEL {
                grads[te_off + i] += d_pre_ln[i];
                grads[LAYOUT.static_proj_b + i] += d_pre_ln[i];
            }
            outer_add(
                &d_pre_ln,
                &sc.node_features[v],
                &mut grads[LAYOUT.static_proj_w..LAYOUT.static_proj_w + D_MODEL * D_STATIC_IN],
                D_MODEL,
                D_STATIC_IN,
            );
        }
    }

    /// Serialize to deterministic flat binary `.loom_mpnn` format (compatible with PyTorch export).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64 + self.params.len() * 4 + 8);
        buf.extend_from_slice(CHECKPOINT_MAGIC);
        buf.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(D_MODEL as u32).to_le_bytes());
        buf.extend_from_slice(&(D_STATIC_IN as u32).to_le_bytes());
        buf.extend_from_slice(&(D_DYN_IN as u32).to_le_bytes());
        buf.extend_from_slice(&(D_DYN_HID as u32).to_le_bytes());
        buf.extend_from_slice(&(D_CTX as u32).to_le_bytes());
        buf.extend_from_slice(&(D_HEAD as u32).to_le_bytes());
        buf.extend_from_slice(&(NUM_LAYERS as u32).to_le_bytes());
        buf.extend_from_slice(&(NUM_NODE_TYPES as u32).to_le_bytes());
        buf.extend_from_slice(&(NUM_EDGE_RELS as u32).to_le_bytes());
        buf.extend_from_slice(&(self.params.len() as u64).to_le_bytes());
        for &w in &self.params {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let checksum = fnv1a_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserialize from flat binary `.loom_mpnn` bytes with strict header & checksum validation.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let header_len = 8 + 10 * 4 + 8; // magic(8) + 10 u32s(40) + param_count(8) = 56
        if bytes.len() < header_len + 8 {
            return Err(io::Error::new(ErrorKind::InvalidData, "loom_mpnn checkpoint truncated"));
        }
        if &bytes[0..8] != CHECKPOINT_MAGIC {
            return Err(io::Error::new(ErrorKind::InvalidData, "invalid loom_mpnn magic header"));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let read_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };

        let version = read_u32(8);
        if version != CHECKPOINT_VERSION {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unsupported loom_mpnn version {version}"),
            ));
        }
        let dims = [
            (read_u32(12) as usize, D_MODEL, "D_MODEL"),
            (read_u32(16) as usize, D_STATIC_IN, "D_STATIC_IN"),
            (read_u32(20) as usize, D_DYN_IN, "D_DYN_IN"),
            (read_u32(24) as usize, D_DYN_HID, "D_DYN_HID"),
            (read_u32(28) as usize, D_CTX, "D_CTX"),
            (read_u32(32) as usize, D_HEAD, "D_HEAD"),
            (read_u32(36) as usize, NUM_LAYERS, "NUM_LAYERS"),
            (read_u32(40) as usize, NUM_NODE_TYPES, "NUM_NODE_TYPES"),
            (read_u32(44) as usize, NUM_EDGE_RELS, "NUM_EDGE_RELS"),
        ];
        for (got, expected, name) in dims {
            if got != expected {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("loom_mpnn {name} mismatch: got {got}, expected {expected}"),
                ));
            }
        }
        let param_count = read_u64(48) as usize;
        if param_count != LAYOUT.total_params {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "loom_mpnn param_count mismatch: got {param_count}, expected {}",
                    LAYOUT.total_params
                ),
            ));
        }
        let expected_len = header_len + param_count * 4 + 8;
        if bytes.len() != expected_len {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "loom_mpnn byte length mismatch: got {}, expected {expected_len}",
                    bytes.len()
                ),
            ));
        }
        let payload_end = header_len + param_count * 4;
        let stored_checksum = read_u64(payload_end);
        let computed_checksum = fnv1a_64(&bytes[..payload_end]);
        if stored_checksum != computed_checksum {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "loom_mpnn checksum verification failed",
            ));
        }

        let mut params = Vec::with_capacity(param_count);
        for i in 0..param_count {
            let off = header_len + i * 4;
            params.push(f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]));
        }
        Ok(Self { params })
    }

    pub fn save_binary(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let bytes = self.to_bytes();
        fs::write(path, bytes)
    }

    pub fn load_binary(path: impl AsRef<Path>) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

/// Configuration for decoupled weight-decay AdamW optimizer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: Option<f32>,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-2,
            max_grad_norm: Some(1.0),
        }
    }
}

/// Decoupled weight-decay AdamW optimizer for `RelMpnn`.
#[derive(Debug, Clone)]
pub struct AdamWOptimizer {
    pub config: AdamWConfig,
    m: Vec<f32>,
    v: Vec<f32>,
    wd_mask: Vec<bool>,
    step_count: u64,
}

impl AdamWOptimizer {
    pub fn new(config: AdamWConfig) -> Self {
        let n = RelMpnn::total_param_count();
        Self {
            config,
            m: vec![0.0; n],
            v: vec![0.0; n],
            wd_mask: RelMpnn::weight_decay_mask(),
            step_count: 0,
        }
    }

    #[inline]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Global L2 gradient clipping (returns pre-clip L2 norm).
    pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> f32 {
        let mut norm_sq = 0.0f64;
        for &g in grads.iter() {
            norm_sq += (g as f64) * (g as f64);
        }
        let norm = norm_sq.sqrt() as f32;
        if norm > max_norm && norm.is_finite() {
            let scale = max_norm / (norm + 1e-12);
            for g in grads.iter_mut() {
                *g *= scale;
            }
        }
        norm
    }

    /// Apply one AdamW parameter update step using accumulated `grads`.
    pub fn step(&mut self, model: &mut RelMpnn, grads: &mut [f32]) -> f32 {
        assert_eq!(grads.len(), self.m.len(), "grads length mismatch");
        assert_eq!(model.params.len(), self.m.len(), "model length mismatch");

        let pre_clip_norm = if let Some(max_norm) = self.config.max_grad_norm {
            Self::clip_grad_norm(grads, max_norm)
        } else {
            let mut s = 0.0f64;
            for &g in grads.iter() {
                s += (g as f64) * (g as f64);
            }
            s.sqrt() as f32
        };

        self.step_count += 1;
        let t = self.step_count as i32;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let one_m_b1 = 1.0 - b1;
        let one_m_b2 = 1.0 - b2;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        let step_size = self.config.lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
        let lr_wd = self.config.lr * self.config.weight_decay;
        let eps = self.config.eps;

        for i in 0..self.m.len() {
            let g = grads[i];
            if !g.is_finite() {
                continue;
            }
            let mi = b1 * self.m[i] + one_m_b1 * g;
            let vi = b2 * self.v[i] + one_m_b2 * g * g;
            self.m[i] = mi;
            self.v[i] = vi;

            let mut p = model.params[i];
            if self.wd_mask[i] {
                p -= lr_wd * p;
            }
            let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
            p -= step_size * (mi / denom);
            model.params[i] = p;
        }
        pre_clip_norm
    }
}

// ============================================================================
// Internal Auto-Vectorization-Friendly Math Kernels
// ============================================================================

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline(always)]
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// Fast 8-wide AVX2 polynomial approximation of `exp(x)` accurate to `< 2e-6` on `[-20, 20]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(_mm256_set1_ps(-88.0), _mm256_min_ps(_mm256_set1_ps(88.0), x));
    let log2e = _mm256_set1_ps(1.4426950408889634_f32);
    let ln2_hi = _mm256_set1_ps(0.693359375_f32);
    let ln2_lo = _mm256_set1_ps(-2.12194440e-4_f32);

    let fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    let c5 = _mm256_set1_ps(1.9875691500e-4_f32);
    let c4 = _mm256_set1_ps(1.3981999507e-3_f32);
    let c3 = _mm256_set1_ps(8.3334519073e-3_f32);
    let c2 = _mm256_set1_ps(4.1665795894e-2_f32);
    let c1 = _mm256_set1_ps(1.6666665459e-1_f32);
    let c0 = _mm256_set1_ps(5.0000001201e-1_f32);
    let one = _mm256_set1_ps(1.0_f32);

    let mut y = _mm256_fmadd_ps(c5, r, c4);
    y = _mm256_fmadd_ps(y, r, c3);
    y = _mm256_fmadd_ps(y, r, c2);
    y = _mm256_fmadd_ps(y, r, c1);
    y = _mm256_fmadd_ps(y, r, c0);
    let r2 = _mm256_mul_ps(r, r);
    y = _mm256_fmadd_ps(y, r2, _mm256_add_ps(r, one));

    // Scale by 2^fx via IEEE-754 exponent bit shift
    let emm0 = _mm256_cvttps_epi32(fx);
    let emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    _mm256_mul_ps(y, pow2n)
}

#[inline]
fn residual_silu_scaled_add(
    ev: &[f32],
    sd: &[f32],
    ms: &[f32],
    inv_c: f32,
    out: &mut [f32; D_MODEL],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let v_invc = _mm256_set1_ps(inv_c);
            let one = _mm256_set1_ps(1.0);
            let zero = _mm256_setzero_ps();
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let ve = _mm256_loadu_ps(ev.as_ptr().add(off));
                let vs = _mm256_loadu_ps(sd.as_ptr().add(off));
                let vm = _mm256_loadu_ps(ms.as_ptr().add(off));
                let x = _mm256_fmadd_ps(vm, v_invc, vs);
                let neg_x = _mm256_sub_ps(zero, x);
                let ex = fast_exp_avx2(neg_x);
                let silu_x = _mm256_div_ps(x, _mm256_add_ps(one, ex));
                _mm256_storeu_ps(out.as_mut_ptr().add(off), _mm256_add_ps(ve, silu_x));
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..D_MODEL {
            out[i] = ev[i] + silu(sd[i] + ms[i] * inv_c);
        }
    }
}

#[inline]
fn residual_silu_add(ev: &[f32], sd: &[f32], out: &mut [f32; D_MODEL]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let one = _mm256_set1_ps(1.0);
            let zero = _mm256_setzero_ps();
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let ve = _mm256_loadu_ps(ev.as_ptr().add(off));
                let x = _mm256_loadu_ps(sd.as_ptr().add(off));
                let neg_x = _mm256_sub_ps(zero, x);
                let ex = fast_exp_avx2(neg_x);
                let silu_x = _mm256_div_ps(x, _mm256_add_ps(one, ex));
                _mm256_storeu_ps(out.as_mut_ptr().add(off), _mm256_add_ps(ve, silu_x));
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..D_MODEL {
            out[i] = ev[i] + silu(sd[i]);
        }
    }
}

/// Fast 8-wide AVX2 `x / (1 + exp(-x))` using `_mm256_rcp_ps` + 1 Newton-Raphson refinement
/// (~23-bit exact f32 accuracy, 3x higher throughput than `_mm256_div_ps` on Zen 3).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_silu_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let zero = _mm256_setzero_ps();
    let ex = fast_exp_avx2(_mm256_sub_ps(zero, x));
    let d = _mm256_add_ps(one, ex);
    let r0 = _mm256_rcp_ps(d);
    let r1 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(d, r0, two));
    _mm256_mul_ps(x, r1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn silu_inplace_avx2(xs: &mut [f32]) {
    use std::arch::x86_64::*;
    let blocks8 = xs.len() / 8;
    let ptr = xs.as_mut_ptr();
    for b in 0..blocks8 {
        let off = b * 8;
        let x = _mm256_loadu_ps(ptr.add(off));
        _mm256_storeu_ps(ptr.add(off), fast_silu_avx2(x));
    }
    for i in (blocks8 * 8)..xs.len() {
        xs[i] = silu(xs[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn mul_store_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    for k in 0..(D_MODEL / 8) {
        let off = k * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(off));
        let vb = _mm256_loadu_ps(b.as_ptr().add(off));
        _mm256_storeu_ps(dst.as_mut_ptr().add(off), _mm256_mul_ps(va, vb));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fmadd_store_avx2(a: &[f32], b: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    for k in 0..(D_MODEL / 8) {
        let off = k * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(off));
        let vb = _mm256_loadu_ps(b.as_ptr().add(off));
        let vc = _mm256_loadu_ps(dst.as_ptr().add(off));
        _mm256_storeu_ps(dst.as_mut_ptr().add(off), _mm256_fmadd_ps(va, vb, vc));
    }
}

/// Register-tiled AVX2 GEMM for `cols == 32`: keeps `x` vectors in 4 YMM registers across all 256 rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn batched_matvec_cols32_avx2(
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    xs: &[f32],
    batch: usize,
    outs: &mut [f32],
) {
    use std::arch::x86_64::*;
    let w_ptr = w.as_ptr();
    let mut bi = 0;
    // Process 4 batch vectors per single sweep of W (2x fewer L2 reads than 2-col sweep).
    while bi + 4 <= batch {
        let xp0 = xs.as_ptr().add(bi * 32);
        let xp1 = xs.as_ptr().add((bi + 1) * 32);
        let xp2 = xs.as_ptr().add((bi + 2) * 32);
        let xp3 = xs.as_ptr().add((bi + 3) * 32);
        let o0 = outs.as_mut_ptr().add(bi * rows);
        let o1 = outs.as_mut_ptr().add((bi + 1) * rows);
        let o2 = outs.as_mut_ptr().add((bi + 2) * rows);
        let o3 = outs.as_mut_ptr().add((bi + 3) * rows);
        for r in 0..rows {
            let row = w_ptr.add(r * 32);
            let w0 = _mm256_loadu_ps(row);
            let w1 = _mm256_loadu_ps(row.add(8));
            let w2 = _mm256_loadu_ps(row.add(16));
            let w3 = _mm256_loadu_ps(row.add(24));

            let a0 = _mm256_add_ps(
                _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp0), _mm256_mul_ps(w1, _mm256_loadu_ps(xp0.add(8)))),
                _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp0.add(16)), _mm256_mul_ps(w3, _mm256_loadu_ps(xp0.add(24)))),
            );
            let a1 = _mm256_add_ps(
                _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp1), _mm256_mul_ps(w1, _mm256_loadu_ps(xp1.add(8)))),
                _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp1.add(16)), _mm256_mul_ps(w3, _mm256_loadu_ps(xp1.add(24)))),
            );
            let a2 = _mm256_add_ps(
                _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp2), _mm256_mul_ps(w1, _mm256_loadu_ps(xp2.add(8)))),
                _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp2.add(16)), _mm256_mul_ps(w3, _mm256_loadu_ps(xp2.add(24)))),
            );
            let a3 = _mm256_add_ps(
                _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp3), _mm256_mul_ps(w1, _mm256_loadu_ps(xp3.add(8)))),
                _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp3.add(16)), _mm256_mul_ps(w3, _mm256_loadu_ps(xp3.add(24)))),
            );
            let b_val = bias.map_or(0.0, |bv| *bv.get_unchecked(r));
            *o0.add(r) = b_val + hsum256(a0);
            *o1.add(r) = b_val + hsum256(a1);
            *o2.add(r) = b_val + hsum256(a2);
            *o3.add(r) = b_val + hsum256(a3);
        }
        bi += 4;
    }
    while bi + 2 <= batch {
        let xp0 = xs.as_ptr().add(bi * 32);
        let xp1 = xs.as_ptr().add((bi + 1) * 32);
        let x00 = _mm256_loadu_ps(xp0);
        let x01 = _mm256_loadu_ps(xp0.add(8));
        let x02 = _mm256_loadu_ps(xp0.add(16));
        let x03 = _mm256_loadu_ps(xp0.add(24));
        let x10 = _mm256_loadu_ps(xp1);
        let x11 = _mm256_loadu_ps(xp1.add(8));
        let x12 = _mm256_loadu_ps(xp1.add(16));
        let x13 = _mm256_loadu_ps(xp1.add(24));
        let o0 = outs.as_mut_ptr().add(bi * rows);
        let o1 = outs.as_mut_ptr().add((bi + 1) * rows);
        for r in 0..rows {
            let row = w_ptr.add(r * 32);
            let w0 = _mm256_loadu_ps(row);
            let w1 = _mm256_loadu_ps(row.add(8));
            let w2 = _mm256_loadu_ps(row.add(16));
            let w3 = _mm256_loadu_ps(row.add(24));

            let p0 = _mm256_fmadd_ps(w0, x00, _mm256_mul_ps(w1, x01));
            let p1 = _mm256_fmadd_ps(w2, x02, _mm256_mul_ps(w3, x03));
            let q0 = _mm256_fmadd_ps(w0, x10, _mm256_mul_ps(w1, x11));
            let q1 = _mm256_fmadd_ps(w2, x12, _mm256_mul_ps(w3, x13));
            let b_val = bias.map_or(0.0, |bv| *bv.get_unchecked(r));
            *o0.add(r) = b_val + hsum256(_mm256_add_ps(p0, p1));
            *o1.add(r) = b_val + hsum256(_mm256_add_ps(q0, q1));
        }
        bi += 2;
    }
    while bi < batch {
        let xp0 = xs.as_ptr().add(bi * 32);
        let x00 = _mm256_loadu_ps(xp0);
        let x01 = _mm256_loadu_ps(xp0.add(8));
        let x02 = _mm256_loadu_ps(xp0.add(16));
        let x03 = _mm256_loadu_ps(xp0.add(24));
        let o0 = outs.as_mut_ptr().add(bi * rows);
        for r in 0..rows {
            let row = w_ptr.add(r * 32);
            let p0 = _mm256_fmadd_ps(_mm256_loadu_ps(row), x00, _mm256_mul_ps(_mm256_loadu_ps(row.add(8)), x01));
            let p1 = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(16)), x02, _mm256_mul_ps(_mm256_loadu_ps(row.add(24)), x03));
            let b_val = bias.map_or(0.0, |bv| *bv.get_unchecked(r));
            *o0.add(r) = b_val + hsum256(_mm256_add_ps(p0, p1));
        }
        bi += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn score_ptr_key_avx2(
    k: &[f32],
    q: &[f32; D_HEAD],
    ptr_out_w: &[f32],
    ptr_bias: f32,
    u_buf: &mut [f32; D_HEAD],
) -> f32 {
    use std::arch::x86_64::*;
    let kp = k.as_ptr();
    let qp = q.as_ptr();
    let wp = ptr_out_w.as_ptr();
    let mut acc = _mm256_setzero_ps();
    for b in 0..(D_HEAD / 8) {
        let off = b * 8;
        let vk = _mm256_loadu_ps(kp.add(off));
        let vq = _mm256_loadu_ps(qp.add(off));
        let u = _mm256_fmadd_ps(vk, vq, _mm256_add_ps(vk, vq));
        let v = fast_silu_avx2(u);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(off)), v, acc);
    }
    let _ = u_buf;
    ptr_bias + hsum256(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn batched_indexed_matvec_with_bias_avx2(
    w: &[f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    pool: &[f32],
    indices: &[usize],
    outs: &mut [f32],
) {
    use std::arch::x86_64::*;
    let batch = indices.len();
    let w_ptr = w.as_ptr();
    let blocks8 = cols / 8;
    let mut bi = 0;
    while bi + 4 <= batch {
        let x0 = pool.as_ptr().add(indices[bi] * cols);
        let x1 = pool.as_ptr().add(indices[bi + 1] * cols);
        let x2 = pool.as_ptr().add(indices[bi + 2] * cols);
        let x3 = pool.as_ptr().add(indices[bi + 3] * cols);
        let o0 = outs.as_mut_ptr().add(bi * rows);
        let o1 = outs.as_mut_ptr().add((bi + 1) * rows);
        let o2 = outs.as_mut_ptr().add((bi + 2) * rows);
        let o3 = outs.as_mut_ptr().add((bi + 3) * rows);
        for r in 0..rows {
            let row = w_ptr.add(r * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for k in 0..blocks8 {
                let off = k * 8;
                let vw = _mm256_loadu_ps(row.add(off));
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0.add(off)), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1.add(off)), a1);
                a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2.add(off)), a2);
                a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3.add(off)), a3);
            }
            let b_val = *bias.get_unchecked(r);
            *o0.add(r) = b_val + hsum256(a0);
            *o1.add(r) = b_val + hsum256(a1);
            *o2.add(r) = b_val + hsum256(a2);
            *o3.add(r) = b_val + hsum256(a3);
        }
        bi += 4;
    }
    while bi < batch {
        let x = &pool[indices[bi] * cols..(indices[bi] + 1) * cols];
        let o = &mut outs[bi * rows..(bi + 1) * rows];
        o.copy_from_slice(bias);
        matvec_add_avx2(w, rows, cols, x, o);
        bi += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fused_res_silu_ln_delta_avx2(
    ev: &[f32],
    sd: Option<&[f32]>,
    ms_scaled: Option<(&[f32], f32)>,
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    delta_mean: &mut [f32; D_MODEL],
) {
    use std::arch::x86_64::*;
    let mut pre_ln = [0.0f32; D_MODEL];
    let mut sum_v = _mm256_setzero_ps();
    let mut sq_v = _mm256_setzero_ps();
    let ep = ev.as_ptr();
    let pp = pre_ln.as_mut_ptr();

    match (sd, ms_scaled) {
        (Some(s), Some((m, inv_c))) => {
            let sp = s.as_ptr();
            let mp = m.as_ptr();
            let v_invc = _mm256_set1_ps(inv_c);
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let x = _mm256_fmadd_ps(_mm256_loadu_ps(mp.add(off)), v_invc, _mm256_loadu_ps(sp.add(off)));
                let p = _mm256_add_ps(_mm256_loadu_ps(ep.add(off)), fast_silu_avx2(x));
                _mm256_storeu_ps(pp.add(off), p);
                sum_v = _mm256_add_ps(sum_v, p);
                sq_v = _mm256_fmadd_ps(p, p, sq_v);
            }
        }
        (None, Some((m, inv_c))) => {
            let mp = m.as_ptr();
            let v_invc = _mm256_set1_ps(inv_c);
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let x = _mm256_mul_ps(_mm256_loadu_ps(mp.add(off)), v_invc);
                let p = _mm256_add_ps(_mm256_loadu_ps(ep.add(off)), fast_silu_avx2(x));
                _mm256_storeu_ps(pp.add(off), p);
                sum_v = _mm256_add_ps(sum_v, p);
                sq_v = _mm256_fmadd_ps(p, p, sq_v);
            }
        }
        (Some(s), None) => {
            let sp = s.as_ptr();
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let x = _mm256_loadu_ps(sp.add(off));
                let p = _mm256_add_ps(_mm256_loadu_ps(ep.add(off)), fast_silu_avx2(x));
                _mm256_storeu_ps(pp.add(off), p);
                sum_v = _mm256_add_ps(sum_v, p);
                sq_v = _mm256_fmadd_ps(p, p, sq_v);
            }
        }
        (None, None) => {
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let p = _mm256_loadu_ps(ep.add(off));
                _mm256_storeu_ps(pp.add(off), p);
                sum_v = _mm256_add_ps(sum_v, p);
                sq_v = _mm256_fmadd_ps(p, p, sq_v);
            }
        }
    }

    let inv_d = 1.0 / (D_MODEL as f32);
    let mean = hsum256(sum_v) * inv_d;
    let var = (hsum256(sq_v) * inv_d - mean * mean).max(0.0);
    let inv_std = 1.0 / (var + LN_EPS).sqrt();
    let vmean = _mm256_set1_ps(mean);
    let vinv = _mm256_set1_ps(inv_std);
    let gp = gamma.as_ptr();
    let bp = beta.as_ptr();
    let op = out.as_mut_ptr();
    let dp = delta_mean.as_mut_ptr();
    for b in 0..(D_MODEL / 8) {
        let off = b * 8;
        let h = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pp.add(off)), vmean), vinv);
        let y = _mm256_fmadd_ps(_mm256_loadu_ps(gp.add(off)), h, _mm256_loadu_ps(bp.add(off)));
        _mm256_storeu_ps(op.add(off), y);
        let diff = _mm256_sub_ps(y, _mm256_loadu_ps(ep.add(off)));
        _mm256_storeu_ps(dp.add(off), _mm256_add_ps(_mm256_loadu_ps(dp.add(off)), diff));
    }
}

#[inline]
fn silu_inplace(xs: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let blocks8 = xs.len() / 8;
            let ptr = xs.as_mut_ptr();
            for b in 0..blocks8 {
                let off = b * 8;
                let x = _mm256_loadu_ps(ptr.add(off));
                _mm256_storeu_ps(ptr.add(off), fast_silu_avx2(x));
            }
            for i in (blocks8 * 8)..xs.len() {
                xs[i] = silu(xs[i]);
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for v in xs.iter_mut() {
            *v = silu(*v);
        }
    }
}

#[inline]
fn mul_store(a: &[f32], b: &[f32], dst: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            for k in 0..(D_MODEL / 8) {
                let off = k * 8;
                let va = _mm256_loadu_ps(a.as_ptr().add(off));
                let vb = _mm256_loadu_ps(b.as_ptr().add(off));
                _mm256_storeu_ps(dst.as_mut_ptr().add(off), _mm256_mul_ps(va, vb));
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..D_MODEL {
            dst[i] = a[i] * b[i];
        }
    }
}

#[inline]
fn fmadd_store(a: &[f32], b: &[f32], dst: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            for k in 0..(D_MODEL / 8) {
                let off = k * 8;
                let va = _mm256_loadu_ps(a.as_ptr().add(off));
                let vb = _mm256_loadu_ps(b.as_ptr().add(off));
                let vc = _mm256_loadu_ps(dst.as_ptr().add(off));
                _mm256_storeu_ps(dst.as_mut_ptr().add(off), _mm256_fmadd_ps(va, vb, vc));
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..D_MODEL {
            dst[i] += a[i] * b[i];
        }
    }
}

/// Batched matrix-vector multiply: `out[b * rows .. (b+1) * rows] = W * x[b * cols .. (b+1) * cols] (+ bias)`
/// Processes 4 batch columns per single sweep of `W` to cut L2/L3 weight bandwidth by 4x!
#[inline]
fn batched_matvec_with_bias(
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    xs: &[f32],
    batch: usize,
    outs: &mut [f32],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let w_ptr = w.as_ptr();
            let blocks8 = cols / 8;
            let mut bi = 0;
            while bi + 4 <= batch {
                let x0 = xs.as_ptr().add(bi * cols);
                let x1 = xs.as_ptr().add((bi + 1) * cols);
                let x2 = xs.as_ptr().add((bi + 2) * cols);
                let x3 = xs.as_ptr().add((bi + 3) * cols);
                let o0 = outs.as_mut_ptr().add(bi * rows);
                let o1 = outs.as_mut_ptr().add((bi + 1) * rows);
                let o2 = outs.as_mut_ptr().add((bi + 2) * rows);
                let o3 = outs.as_mut_ptr().add((bi + 3) * rows);
                for r in 0..rows {
                    let row = w_ptr.add(r * cols);
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();
                    for k in 0..blocks8 {
                        let off = k * 8;
                        let vw = _mm256_loadu_ps(row.add(off));
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0.add(off)), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1.add(off)), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2.add(off)), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3.add(off)), a3);
                    }
                    let b_val = bias.map_or(0.0, |bv| *bv.get_unchecked(r));
                    *o0.add(r) = b_val + hsum256(a0);
                    *o1.add(r) = b_val + hsum256(a1);
                    *o2.add(r) = b_val + hsum256(a2);
                    *o3.add(r) = b_val + hsum256(a3);
                }
                bi += 4;
            }
            while bi < batch {
                let x = &xs[bi * cols..(bi + 1) * cols];
                let o = &mut outs[bi * rows..(bi + 1) * rows];
                if let Some(bv) = bias {
                    o.copy_from_slice(bv);
                } else {
                    o.fill(0.0);
                }
                matvec_add_avx2(w, rows, cols, x, o);
                bi += 1;
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for bi in 0..batch {
            let x = &xs[bi * cols..(bi + 1) * cols];
            let o = &mut outs[bi * rows..(bi + 1) * rows];
            if let Some(bv) = bias {
                o.copy_from_slice(bv);
            } else {
                o.fill(0.0);
            }
            matvec_add(w, rows, cols, x, o);
        }
    }
}

/// Score a single action key `k` against query `q`: `dot(ptr_out_w, silu(k + q + k*q)) + bias`.
#[inline]
fn score_ptr_key(
    k: &[f32],
    q: &[f32; D_HEAD],
    ptr_out_w: &[f32],
    ptr_bias: f32,
    u_buf: &mut [f32; D_HEAD],
) -> f32 {
    for j in 0..D_HEAD {
        u_buf[j] = k[j] + q[j] + k[j] * q[j];
    }
    silu_inplace(u_buf);
    let mut logit = ptr_bias;
    for j in 0..D_HEAD {
        logit += ptr_out_w[j] * u_buf[j];
    }
    logit
}

/// Batched indexed matvec for affected action keys: reads `W` once per 4 actions.
#[inline]
fn batched_indexed_matvec_with_bias(
    w: &[f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    pool: &[f32],
    indices: &[usize],
    outs: &mut [f32],
) {
    let batch = indices.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let w_ptr = w.as_ptr();
            let blocks8 = cols / 8;
            let mut bi = 0;
            while bi + 4 <= batch {
                let x0 = pool.as_ptr().add(indices[bi] * cols);
                let x1 = pool.as_ptr().add(indices[bi + 1] * cols);
                let x2 = pool.as_ptr().add(indices[bi + 2] * cols);
                let x3 = pool.as_ptr().add(indices[bi + 3] * cols);
                let o0 = outs.as_mut_ptr().add(bi * rows);
                let o1 = outs.as_mut_ptr().add((bi + 1) * rows);
                let o2 = outs.as_mut_ptr().add((bi + 2) * rows);
                let o3 = outs.as_mut_ptr().add((bi + 3) * rows);
                for r in 0..rows {
                    let row = w_ptr.add(r * cols);
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();
                    for k in 0..blocks8 {
                        let off = k * 8;
                        let vw = _mm256_loadu_ps(row.add(off));
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0.add(off)), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1.add(off)), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2.add(off)), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3.add(off)), a3);
                    }
                    let b_val = *bias.get_unchecked(r);
                    *o0.add(r) = b_val + hsum256(a0);
                    *o1.add(r) = b_val + hsum256(a1);
                    *o2.add(r) = b_val + hsum256(a2);
                    *o3.add(r) = b_val + hsum256(a3);
                }
                bi += 4;
            }
            while bi < batch {
                let x = &pool[indices[bi] * cols..(indices[bi] + 1) * cols];
                let o = &mut outs[bi * rows..(bi + 1) * rows];
                o.copy_from_slice(bias);
                matvec_add_avx2(w, rows, cols, x, o);
                bi += 1;
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for bi in 0..batch {
            let x = &pool[indices[bi] * cols..(indices[bi] + 1) * cols];
            let o = &mut outs[bi * rows..(bi + 1) * rows];
            o.copy_from_slice(bias);
            matvec_add(w, rows, cols, x, o);
        }
    }
}

/// Fused AVX2 residual + SiLU + LayerNorm mean/var + delta_mean update in 2 passes over 256 floats
/// (computes `sum(pre_ln)` and `sum(pre_ln^2)` on the fly during residual+SiLU!).
#[inline]
fn fused_res_silu_ln_delta(
    ev: &[f32],
    sd: Option<&[f32]>,
    ms_scaled: Option<(&[f32], f32)>,
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    delta_mean: &mut [f32; D_MODEL],
) {
    let mut pre_ln = [0.0f32; D_MODEL];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let mut sum_v = _mm256_setzero_ps();
            let mut sq_v = _mm256_setzero_ps();
            let ep = ev.as_ptr();
            let pp = pre_ln.as_mut_ptr();

            match (sd, ms_scaled) {
                (Some(s), Some((m, inv_c))) => {
                    let sp = s.as_ptr();
                    let mp = m.as_ptr();
                    let v_invc = _mm256_set1_ps(inv_c);
                    for b in 0..(D_MODEL / 8) {
                        let off = b * 8;
                        let x = _mm256_fmadd_ps(_mm256_loadu_ps(mp.add(off)), v_invc, _mm256_loadu_ps(sp.add(off)));
                        let p = _mm256_add_ps(_mm256_loadu_ps(ep.add(off)), fast_silu_avx2(x));
                        _mm256_storeu_ps(pp.add(off), p);
                        sum_v = _mm256_add_ps(sum_v, p);
                        sq_v = _mm256_fmadd_ps(p, p, sq_v);
                    }
                }
                (None, Some((m, inv_c))) => {
                    let mp = m.as_ptr();
                    let v_invc = _mm256_set1_ps(inv_c);
                    for b in 0..(D_MODEL / 8) {
                        let off = b * 8;
                        let x = _mm256_mul_ps(_mm256_loadu_ps(mp.add(off)), v_invc);
                        let p = _mm256_add_ps(_mm256_loadu_ps(ep.add(off)), fast_silu_avx2(x));
                        _mm256_storeu_ps(pp.add(off), p);
                        sum_v = _mm256_add_ps(sum_v, p);
                        sq_v = _mm256_fmadd_ps(p, p, sq_v);
                    }
                }
                (Some(s), None) => {
                    let sp = s.as_ptr();
                    for b in 0..(D_MODEL / 8) {
                        let off = b * 8;
                        let x = _mm256_loadu_ps(sp.add(off));
                        let p = _mm256_add_ps(_mm256_loadu_ps(ep.add(off)), fast_silu_avx2(x));
                        _mm256_storeu_ps(pp.add(off), p);
                        sum_v = _mm256_add_ps(sum_v, p);
                        sq_v = _mm256_fmadd_ps(p, p, sq_v);
                    }
                }
                (None, None) => {
                    for b in 0..(D_MODEL / 8) {
                        let off = b * 8;
                        let p = _mm256_loadu_ps(ep.add(off));
                        _mm256_storeu_ps(pp.add(off), p);
                        sum_v = _mm256_add_ps(sum_v, p);
                        sq_v = _mm256_fmadd_ps(p, p, sq_v);
                    }
                }
            }

            let inv_d = 1.0 / (D_MODEL as f32);
            let mean = hsum256(sum_v) * inv_d;
            let var = (hsum256(sq_v) * inv_d - mean * mean).max(0.0);
            let inv_std = 1.0 / (var + LN_EPS).sqrt();
            let vmean = _mm256_set1_ps(mean);
            let vinv = _mm256_set1_ps(inv_std);
            let gp = gamma.as_ptr();
            let bp = beta.as_ptr();
            let op = out.as_mut_ptr();
            let dp = delta_mean.as_mut_ptr();
            for b in 0..(D_MODEL / 8) {
                let off = b * 8;
                let h = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pp.add(off)), vmean), vinv);
                let y = _mm256_fmadd_ps(_mm256_loadu_ps(gp.add(off)), h, _mm256_loadu_ps(bp.add(off)));
                _mm256_storeu_ps(op.add(off), y);
                let diff = _mm256_sub_ps(y, _mm256_loadu_ps(ep.add(off)));
                _mm256_storeu_ps(dp.add(off), _mm256_add_ps(_mm256_loadu_ps(dp.add(off)), diff));
            }
        }
        return;
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in 0..D_MODEL {
            let mut m = sd.map_or(0.0, |s| s[i]);
            if let Some((ms, inv_c)) = ms_scaled {
                m += ms[i] * inv_c;
            }
            pre_ln[i] = ev[i] + silu(m);
        }
        layernorm_fwd(&pre_ln, gamma, beta, out, None);
        for i in 0..D_MODEL {
            delta_mean[i] += out[i] - ev[i];
        }
    }
}

#[inline]
fn layernorm_fwd(
    x: &[f32; D_MODEL],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    mut xhat_out: Option<&mut [f32]>,
) -> f32 {
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += v as f64;
    }
    let mean = sum / (D_MODEL as f64);

    let mut var = 0.0f64;
    for &v in x.iter() {
        let d = (v as f64) - mean;
        var += d * d;
    }
    let inv_std = (1.0 / (var / (D_MODEL as f64) + LN_EPS as f64).sqrt()) as f32;
    let mean_f32 = mean as f32;

    if let Some(ref mut xh) = xhat_out {
        for i in 0..D_MODEL {
            let h = (x[i] - mean_f32) * inv_std;
            xh[i] = h;
            out[i] = gamma[i] * h + beta[i];
        }
    } else {
        for i in 0..D_MODEL {
            let h = (x[i] - mean_f32) * inv_std;
            out[i] = gamma[i] * h + beta[i];
        }
    }
    inv_std
}

#[inline]
fn layernorm_bwd(
    dy: &[f32],
    xhat: &[f32],
    inv_std: f32,
    gamma: &[f32],
    grads: &mut [f32],
    gamma_off: usize,
    beta_off: usize,
    dx: &mut [f32; D_MODEL],
) {
    let mut c1 = 0.0f32;
    let mut c2 = 0.0f32;
    let mut gxhat = [0.0f32; D_MODEL];
    for i in 0..D_MODEL {
        let dyi = dy[i];
        grads[beta_off + i] += dyi;
        grads[gamma_off + i] += dyi * xhat[i];
        let g = dyi * gamma[i];
        gxhat[i] = g;
        c1 += g;
        c2 += g * xhat[i];
    }
    let inv_d = 1.0 / (D_MODEL as f32);
    c1 *= inv_d;
    c2 *= inv_d;
    for i in 0..D_MODEL {
        dx[i] = inv_std * (gxhat[i] - c1 - xhat[i] * c2);
    }
}

/// `out[r] += dot(w[r*cols..(r+1)*cols], x)` with AVX2+FMA fast path on x86_64.
#[inline]
fn matvec_add(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: runtime feature detection verified both AVX2 and FMA support.
            unsafe {
                matvec_add_avx2(w, rows, cols, x, out);
            }
            return;
        }
    }

    for (r, o) in out.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = [0.0f32; 8];
        let chunks = cols / 8;
        for c in 0..chunks {
            let b = c * 8;
            for lane in 0..8 {
                acc[lane] += row[b + lane] * x[b + lane];
            }
        }
        let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
            + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for c in (chunks * 8)..cols {
            sum += row[c] * x[c];
        }
        *o += sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn matvec_add_avx2(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let x_ptr = x.as_ptr();
    let w_ptr = w.as_ptr();
    let blocks8 = cols / 8;
    let tail_start = blocks8 * 8;

    // 4-row-unrolled kernel: reuses each loaded x vector across 4 rows simultaneously!
    let mut r = 0;
    while r + 4 <= rows {
        let p0 = w_ptr.add(r * cols);
        let p1 = w_ptr.add((r + 1) * cols);
        let p2 = w_ptr.add((r + 2) * cols);
        let p3 = w_ptr.add((r + 3) * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        for b in 0..blocks8 {
            let off = b * 8;
            let vx = _mm256_loadu_ps(x_ptr.add(off));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(off)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(off)), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(off)), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(off)), vx, a3);
        }
        let mut s0 = hsum256(a0);
        let mut s1 = hsum256(a1);
        let mut s2 = hsum256(a2);
        let mut s3 = hsum256(a3);
        for c in tail_start..cols {
            let xc = *x_ptr.add(c);
            s0 += *p0.add(c) * xc;
            s1 += *p1.add(c) * xc;
            s2 += *p2.add(c) * xc;
            s3 += *p3.add(c) * xc;
        }
        *out.get_unchecked_mut(r) += s0;
        *out.get_unchecked_mut(r + 1) += s1;
        *out.get_unchecked_mut(r + 2) += s2;
        *out.get_unchecked_mut(r + 3) += s3;
        r += 4;
    }

    while r < rows {
        let p0 = w_ptr.add(r * cols);
        let mut a0 = _mm256_setzero_ps();
        for b in 0..blocks8 {
            let off = b * 8;
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(off)), _mm256_loadu_ps(x_ptr.add(off)), a0);
        }
        let mut s0 = hsum256(a0);
        for c in tail_start..cols {
            s0 += *p0.add(c) * *x_ptr.add(c);
        }
        *out.get_unchecked_mut(r) += s0;
        r += 1;
    }
}

/// `out_x[c] += sum_r y[r] * w[r*cols + c]` (contiguous inner loop over `c`, AVX2+FMA fast path).
#[inline]
fn matvec_t_add(w: &[f32], rows: usize, cols: usize, y: &[f32], out_x: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(y.len(), rows);
    debug_assert_eq!(out_x.len(), cols);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let w_ptr = w.as_ptr();
            let out_ptr = out_x.as_mut_ptr();
            let blocks8 = cols / 8;
            let tail = blocks8 * 8;
            for (r, &yr) in y.iter().enumerate().take(rows) {
                if yr == 0.0 {
                    continue;
                }
                let vy = _mm256_set1_ps(yr);
                let row_ptr = w_ptr.add(r * cols);
                for b in 0..blocks8 {
                    let off = b * 8;
                    let cur = _mm256_loadu_ps(out_ptr.add(off));
                    let rw = _mm256_loadu_ps(row_ptr.add(off));
                    _mm256_storeu_ps(out_ptr.add(off), _mm256_fmadd_ps(vy, rw, cur));
                }
                for c in tail..cols {
                    *out_ptr.add(c) += yr * *row_ptr.add(c);
                }
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for (r, &yr) in y.iter().enumerate().take(rows) {
            if yr == 0.0 {
                continue;
            }
            let row = &w[r * cols..(r + 1) * cols];
            for c in 0..cols {
                out_x[c] += yr * row[c];
            }
        }
    }
}

/// `dw[r*cols + c] += dy[r] * x[c]` (contiguous inner loop over `c`, AVX2+FMA fast path).
#[inline]
fn outer_add(dy: &[f32], x: &[f32], dw: &mut [f32], rows: usize, cols: usize) {
    debug_assert_eq!(dw.len(), rows * cols);
    debug_assert_eq!(dy.len(), rows);
    debug_assert_eq!(x.len(), cols);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            use std::arch::x86_64::*;
            let x_ptr = x.as_ptr();
            let dw_ptr = dw.as_mut_ptr();
            let blocks8 = cols / 8;
            let tail = blocks8 * 8;
            for (r, &dyr) in dy.iter().enumerate().take(rows) {
                if dyr == 0.0 {
                    continue;
                }
                let vdy = _mm256_set1_ps(dyr);
                let row_ptr = dw_ptr.add(r * cols);
                for b in 0..blocks8 {
                    let off = b * 8;
                    let cur = _mm256_loadu_ps(row_ptr.add(off));
                    let vx = _mm256_loadu_ps(x_ptr.add(off));
                    _mm256_storeu_ps(row_ptr.add(off), _mm256_fmadd_ps(vdy, vx, cur));
                }
                for c in tail..cols {
                    *row_ptr.add(c) += dyr * *x_ptr.add(c);
                }
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for (r, &dyr) in dy.iter().enumerate().take(rows) {
            if dyr == 0.0 {
                continue;
            }
            let row = &mut dw[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row[c] += dyr * x[c];
            }
        }
    }
}

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

// Note: remove accidental derive macro typo if any — keep clean Default impl for DynamicOutput.
impl Default for DynamicOutput {
    fn default() -> Self {
        Self {
            action_logits: Vec::new(),
            value_logit: 0.0,
            value: 0.5,
        }
    }
}
