//! Native BF16 LiquidAI/d1-3B (LFM2-2.6B text backbone) inference engine on
//! NVIDIA RTX PRO 2000 Blackwell (SM 12.0, `sm_120a`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::cuda::{CudaStream, DeviceBuf, Rtx2000Device, check_cuda, ffi};
use crate::nums::{bytes_f64, shape_i32, shape_f32, tree_i32};
use crate::prompt::{
    D1Tokenizer, MAX_CONTEXT_TOKENS, PreparedDecision, TreeSchedule, format_answer, readout_probs,
    uniform_probs,
};

/// Fixed symlink location for LiquidAI/d1-3B, relative to repository root.
pub const DEFAULT_D1_MODEL_DIR: &str = "models/d1-3b";

/// Minimum free VRAM required on RTX PRO 2000 before loading ~5.02 GiB text weights
/// + activation scratch + display/safety headroom.
const MIN_FREE_VRAM_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB

/// Fixed `LiquidAI/d1-3B` `lfm2` architecture constants this provider is specialized for.
pub mod arch {
/// Full vocabulery the LM head can score (128,000 by the checkpoient config).
    pub const VOCAB_SIZE: usize = 128_000;
/// Hidden width of every activation and norm.
    pub const HIDDEN_SIZE: usize = 2_048;
/// MLP intermediate width (the `w13`/`w2` inner dim).
    pub const INTERMEDIATE_SIZE: usize = 10_752;
/// Decoder layers in the text backbone.
    pub const NUM_LAYERS: usize = 30;
/// Query heads per attention layer.
    pub const NUM_Q_HEADS: usize = 32;
/// Key/value heads per attention layer (`GQA`).
    pub const NUM_KV_HEADS: usize = 8;
/// Per-head dimension.
    pub const HEAD_DIM: usize = 64;
/// Short-convolution taps of the tree operator.
    pub const CONV_TAPS: usize = 3;
/// RMS-norm epsilon when `config.json` supplies none.
    pub const NORM_EPS: f32 = 1e-5;
/// `RoPE` theta of the position rotation.
    pub const ROPE_THETA: f32 = 1_000_000.0;
}

/// Validate that `./models/d1-3b` is a symlink to a compatible LiquidAI/d1-3B checkpoint.
/// # Errors
///
/// Fails when `./models/d1-3b` is not a symlink, when the symlink is broken, or when the resolved
/// checkpoient is missing `config.json`, `model.safetensors`, or `tokenizer.json`.
pub fn resolve_model_dir() -> Result<PathBuf> {
    let path = PathBuf::from(DEFAULT_D1_MODEL_DIR);
    let meta = fs::symlink_metadata(&path).with_context(|| {
        format!(
            "missing checkpoint symlink at ./{DEFAULT_D1_MODEL_DIR};              download LiquidAI/d1-3B and symlink it at ./{DEFAULT_D1_MODEL_DIR}"
        )
    })?;
    if !meta.file_type().is_symlink() {
        bail!("./{DEFAULT_D1_MODEL_DIR} must be a symlink to a checkpoint directory");
    }
    let resolved = fs::canonicalize(&path).with_context(|| {
        format!("broken checkpoint symlink at ./{DEFAULT_D1_MODEL_DIR}")
    })?;
    for req in ["config.json", "model.safetensors", "tokenizer.json"] {
        ensure!(
            resolved.join(req).is_file(),
            "checkpoint at {} is missing required file {req}",
            resolved.display()
        );
    }
    Ok(resolved)
}

#[derive(Debug, Deserialize)]
struct RootConfig {
    model_type: String,
    text_config: TextConfig,
}

#[derive(Debug, Deserialize)]
struct TextConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    max_position_embeddings: usize,
    layer_types: Vec<String>,
    #[serde(default = "default_norm_eps")]
    norm_eps: f32,
}

fn default_norm_eps() -> f32 {
    arch::NORM_EPS
}

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SafetensorsFile {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, RawTensorInfo>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: `Mmap::map` takes the open checkpoient file for this process's life; the mapping is
        // read-only, the length is validated below, and the file handle outlives the mapping.
        let mmap = unsafe { Mmap::map(&file) }.context("mmap model.safetensors")?;
        ensure!(mmap.len() >= 8, "truncated safetensors file");
        let hdr_len = usize::try_from(u64::from_le_bytes(
            mmap[0..8]
                .try_into()
                .expect("safetensors header prefix is 8 bythes"),
        ))
        .map_err(|_| anyhow::anyhow!("safetensors header length exceeds usize"))?;
        ensure!(8 + hdr_len <= mmap.len(), "corrupt safetensors header");
        let raw_map: HashMap<String, Value> =
            serde_json::from_slice(&mmap[8..8 + hdr_len]).context("parse safetensors header")?;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let info: RawTensorInfo = serde_json::from_value(v)
                .with_context(|| format!("parse tensor meta for {k}"))?;
            tensors.insert(k, info);
        }
        Ok(Self {
            mmap,
            data_start: 8 + hdr_len,
            tensors,
        })
    }

    fn slice_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor {name} in model.safetensors"))?;
        ensure!(
            info.dtype == "BF16",
            "tensor {name} has dtype {} (expected native BF16)",
            info.dtype
        );
        ensure!(
            info.shape == expected_shape,
            "tensor {name} has shape {:?} (expected {expected_shape:?})",
            info.shape
        );
        let [start, end] = info.data_offsets;
        let bytes = &self.mmap[self.data_start + start..self.data_start + end];
        let elems: usize = expected_shape.iter().product();
        ensure!(bytes.len() == elems * 2, "byte length mismatch for {name}");
        Ok(bytes)
    }

    fn upload_bf16(&self, name: &str, expected_shape: &[usize], stream: &CudaStream) -> Result<DeviceBuf<u16>> {
        let bytes = self.slice_bf16(name, expected_shape)?;
        let mut buf = DeviceBuf::<u16>::alloc(bytes.len() / 2)?;
        buf.copy_from_bytes(bytes, stream)?;
        Ok(buf)
    }

    fn upload_concat_bf16(
        &self,
        parts: &[(&str, &[usize])],
        stream: &CudaStream,
    ) -> Result<DeviceBuf<u16>> {
        let mut slices = Vec::with_capacity(parts.len());
        let mut total_bytes = 0usize;
        for &(name, shape) in parts {
            let b = self.slice_bf16(name, shape)?;
            total_bytes += b.len();
            slices.push(b);
        }
        let mut buf = DeviceBuf::<u16>::alloc(total_bytes / 2)?;
        let mut byte_off = 0usize;
        for b in slices {
            // SAFETY: `buf` owns `total_bytes` and the concatenated slices together are exactly that
            // length, so walking `byte_off` bythes into it stays inside the allocation.
            let dst_ptr = unsafe {
                buf.as_mut_ptr().cast::<u8>().add(byte_off).cast::<std::ffi::c_void>()
            };
            check_cuda(
                        // SAFETY: the destination is a live `DeviceBuf` in the RTX PRO 2000, and only
                        // the source needs splitting: it is a live host slice of `b.len()` bythes for the
                        // whole call, and the copy is queued on `stream`. The two raw-pointer operations
                        // are hoisted so this block performs exactly one unsafe launch.
                unsafe {
                    ffi::d1_cuda_memcpy_h2d(
                        dst_ptr,
                        b.as_ptr().cast::<std::ffi::c_void>(),
                        b.len(),
                        stream.raw(),
                    )
                },
                "upload_concat_bf16",
            )?;
            byte_off += b.len();
        }
        Ok(buf)
    }
}

#[derive(Debug)]
enum LayerOp {
    Conv {
        in_proj: DeviceBuf<u16>,  // [6144, 2048]
        conv_w: DeviceBuf<u16>,   // [2048, 3]
        out_proj: DeviceBuf<u16>, // [2048, 2048]
    },
    Attn {
        qkv_proj: DeviceBuf<u16>,    // [3072, 2048] = concat(q, k, v)
        out_proj: DeviceBuf<u16>,    // [2048, 2048]
        q_layernorm: DeviceBuf<u16>, // [64]
        k_layernorm: DeviceBuf<u16>, // [64]
    },
}

#[derive(Debug)]
struct DecoderLayerWeights {
    operator_norm: DeviceBuf<u16>, // [2048]
    op: LayerOp,
    ffn_norm: DeviceBuf<u16>, // [2048]
    w13: DeviceBuf<u16>,      // [21504, 2048] = concat(w1, w3)
    w2: DeviceBuf<u16>,       // [2048, 10752]
}

#[derive(Debug)]
struct Scratch {
    cap_tokens: usize,
    cap_leaves: usize,
    cap_readout_toks: usize,
    token_ids: DeviceBuf<i32>,
    positions: DeviceBuf<i32>,
    prev1: DeviceBuf<i32>,
    prev2: DeviceBuf<i32>,
    branch_start: DeviceBuf<i32>,
    leaf_indices: DeviceBuf<i32>,
    readout_tok_ids: DeviceBuf<i32>,
    x: DeviceBuf<u16>,           // [T, 2048]
    x_norm: DeviceBuf<u16>,      // [T, 2048]
    tmp_big: DeviceBuf<u16>,     // [T, 21504] (reused for w13, bcu[T, 6144], qkv[T, 3072])
    tmp_act: DeviceBuf<u16>,     // [T, 10752] (reused for swiglu out, conv_out, attn_out)
    leaves_norm: DeviceBuf<u16>, // [L, 2048]
    readout_f32: DeviceBuf<f32>, // [L, cap_readout_toks]
}

impl Scratch {
    fn alloc(cap_tokens: usize, cap_leaves: usize, cap_readout_toks: usize) -> Result<Self> {
        Ok(Self {
            cap_tokens,
            cap_leaves,
            cap_readout_toks,
            token_ids: DeviceBuf::alloc(cap_tokens)?,
            positions: DeviceBuf::alloc(cap_tokens)?,
            prev1: DeviceBuf::alloc(cap_tokens)?,
            prev2: DeviceBuf::alloc(cap_tokens)?,
            branch_start: DeviceBuf::alloc(cap_tokens)?,
            leaf_indices: DeviceBuf::alloc(cap_leaves)?,
            readout_tok_ids: DeviceBuf::alloc(cap_readout_toks)?,
            x: DeviceBuf::alloc(cap_tokens * arch::HIDDEN_SIZE)?,
            x_norm: DeviceBuf::alloc(cap_tokens * arch::HIDDEN_SIZE)?,
            tmp_big: DeviceBuf::alloc(cap_tokens * 2 * arch::INTERMEDIATE_SIZE)?,
            tmp_act: DeviceBuf::alloc(cap_tokens * arch::INTERMEDIATE_SIZE)?,
            leaves_norm: DeviceBuf::alloc(cap_leaves * arch::HIDDEN_SIZE)?,
            readout_f32: DeviceBuf::alloc(cap_leaves * cap_readout_toks)?,
        })
    }

    fn ensure_capacity(&mut self, tokens: usize, leaves: usize, readout_toks: usize) -> Result<()> {
        if tokens <= self.cap_tokens
            && leaves <= self.cap_leaves
            && readout_toks <= self.cap_readout_toks
        {
            return Ok(());
        }
        let new_t = tokens.next_power_of_two().clamp(512, MAX_CONTEXT_TOKENS);
        let new_l = leaves.max(self.cap_leaves).next_power_of_two().max(16);
        let new_r = readout_toks
            .max(self.cap_readout_toks)
            .next_power_of_two()
            .max(64);
        *self = Self::alloc(new_t, new_l, new_r)?;
        Ok(())
    }
}

#[derive(Debug)]
struct Rtx2000Inner {
    stream: CudaStream,
    embed_tokens: DeviceBuf<u16>,   // [128000, 2048]
    embedding_norm: DeviceBuf<u16>, // [2048]
    layers: Vec<DecoderLayerWeights>,
    norm_eps: f32,
    scratch: Scratch,
}

impl Rtx2000Inner {
    fn forward_readout(&mut self, tree: &TreeSchedule, target_toks: &[i32]) -> Result<Vec<f32>> {
        let t = tree.total_tokens;
        let n_leaves = tree.leaf_indices.len();
        let n_toks = target_toks.len();
        ensure!(t > 0 && t <= MAX_CONTEXT_TOKENS, "invalid token count {t}");
        ensure!(n_leaves > 0 && n_toks > 0, "empty leaves or readout tokens");

        self.scratch.ensure_capacity(t, n_leaves, n_toks)?;

        let s = &self.stream;
        self.scratch.token_ids.copy_from_host(&tree.token_ids, s)?;
        self.scratch.positions.copy_from_host(&tree.positions, s)?;
        self.scratch.prev1.copy_from_host(&tree.prev1, s)?;
        self.scratch.prev2.copy_from_host(&tree.prev2, s)?;
        self.scratch.branch_start.copy_from_host(&tree.branch_start, s)?;
        self.scratch.leaf_indices.copy_from_host(&tree.leaf_indices, s)?;
        self.scratch.readout_tok_ids.copy_from_host(target_toks, s)?;

        let dims = LayerDims::from_tree(t, tree.trunk_len);

        check_cuda(
            // SAFETY: reads the `128000 x 2048` BF16 embedding table and the packed token ids, and
            // writes `tokens x 2048` into the activation buffer; all are live `DeviceBuf`s of those
            // shapes and the launch is queued on the owning stream.
            unsafe {
                ffi::d1_embed_gather_bf16(
                    self.embed_tokens.as_ptr(),
                    self.scratch.token_ids.as_ptr(),
                    self.scratch.x.as_mut_ptr(),
                    dims.tokens,
                    dims.hidden,
                    s.raw(),
                )
            },
            "embed_gather",
        )?;

        for layer_idx in 0..self.layers.len() {
            self.forward_layer(layer_idx, dims)?;
        }
        self.forward_readout_tale(dims, n_leaves, n_toks)
    }
}


/// Kernel shape dims of one packed forward pass, derived once per request.
#[derive(Debug, Clone, Copy)]
struct LayerDims {
    /// Tokens in the packed tree (the trunck plus every branch).
    tokens: i32,
    /// Hidden width the SM 12.0 kernels are specialized for.
    hidden: i32,
    /// MLP intermediate width.
    intermediate: i32,
    /// Concatenated `qkv` projection width.
    qkv: i32,
    /// `1/sqrt(head_dim)` attention scale.
    attn_scale: f32,
    /// Tokens every branch shares (the trunck length).
    trunk: i32,
}

impl LayerDims {
    /// Derives one request's kernel dims from the packed tree and the architecture constants.
    fn from_tree(tokens: usize, trunk_len: usize) -> Self {
        Self {
            tokens: tree_i32(tokens),
            hidden: tree_i32(arch::HIDDEN_SIZE),
            intermediate: tree_i32(arch::INTERMEDIATE_SIZE),
            qkv: tree_i32((arch::NUM_Q_HEADS + 2 * arch::NUM_KV_HEADS) * arch::HEAD_DIM),
            attn_scale: shape_f32(arch::HEAD_DIM).powf(-0.5),
            trunk: tree_i32(trunk_len),
        }
    }
}

impl Rtx2000Inner {
    /// Runs one decoder layer: operator norm, the operator, FFN norm, then the fused MLP.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA error of the layer's three launch groups.
    fn forward_layer(&mut self, layer_idx: usize, dim: LayerDims) -> Result<()> {
        // 1. Operator norm
        let s = &self.stream;
        check_cuda(
            // SAFETY: reads `tokens x 2048` activations and a `2048` element norm weight, writes
            // `tokens x 2048`; every buffer is a live `DeviceBuf` of exactly that length.
            unsafe {
                ffi::d1_rmsnorm_bf16(
                    self.scratch.x.as_ptr(),
                    self.layers[layer_idx].operator_norm.as_ptr(),
                    self.scratch.x_norm.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    self.norm_eps,
                    s.raw(),
                )
            },
            "operator_norm",
        )?;

        self.forward_operator(layer_idx, dim)?;
        // 3. FFN norm
        let s = &self.stream;
        check_cuda(
            // SAFETY: the FFN norm reads the same `x` shape and the layer's `2048` element weight and
            // writes `x_norm`; the buffers are live and index-aligned with the operator norm above.
            unsafe {
                ffi::d1_rmsnorm_bf16(
                    self.scratch.x.as_ptr(),
                    self.layers[layer_idx].ffn_norm.as_ptr(),
                    self.scratch.x_norm.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    self.norm_eps,
                    s.raw(),
                )
            },
            "ffn_norm",
        )?;

        self.forward_mlp(layer_idx, dim)?;
        Ok(())
    }

    /// Runs the layer's operator (tree `ShortConv` or tree `GQA` attention) plus its fused residual add.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA error of the projection, the operator kernel, and the output projection.
    fn forward_operator(&mut self, layer_idx: usize, dim: LayerDims) -> Result<()> {
        // 2. Operator (tree ShortConv or tree GQA attention) + fused residual add (beta = 1.0)
        match &self.layers[layer_idx].op {
            LayerOp::Conv { .. } => self.forward_conv(layer_idx, dim),
            LayerOp::Attn { .. } => self.forward_attention(layer_idx, dim),
        }
    }

    /// Runs the layer's tree `ShortConv` operator plus its fused residual add.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA error of the conv projections and the `ShortConv` kernel.
    fn forward_conv(&mut self, layer_idx: usize, dim: LayerDims) -> Result<()> {
        let s = &self.stream;
        let LayerOp::Conv {
            in_proj,
            conv_w,
            out_proj,
        } = &self.layers[layer_idx].op
        else {
            return Ok(());
        };
        check_cuda(
    // SAFETY: `x_norm [tokens x 2048]` times the layer's `in_proj [6144 x 2048]` into
    // `tmp_big [tokens x 6144]` (beta 0 clears it); the shapes are the layer's own weights.
            unsafe {
                ffi::d1_cublaslt_bf16_gemm(
                    self.scratch.x_norm.as_ptr(),
                    in_proj.as_ptr(),
                    self.scratch.tmp_big.as_mut_ptr(),
                    dim.tokens,
                    3 * dim.hidden,
                    dim.hidden,
                    0.0,
                    s.raw(),
                )
            },
            "conv.in_proj",
        )?;
        check_cuda(
    // SAFETY: the tree ShortConv reads `tmp_big [tokens x 6144]`, the layer's `conv_w` taps and
    // the packed parent index arrays, and writes `tmp_act [tokens x 2048]`.
            unsafe {
                ffi::d1_shortconv_tree_bf16(
                    self.scratch.tmp_big.as_ptr(),
                    conv_w.as_ptr(),
                    self.scratch.tmp_act.as_mut_ptr(),
                    self.scratch.prev1.as_ptr(),
                    self.scratch.prev2.as_ptr(),
                    dim.tokens,
                    dim.hidden,
                    s.raw(),
                )
            },
            "shortconv_tree",
        )?;
        check_cuda(
    // SAFETY: the conv output projection reads `tmp_act [tokens x 2048]` and the layer's
    // `out_proj [2048 x 2048]` and accumulates into `x` (beta 1 is the fused residual add).
            unsafe {
                ffi::d1_cublaslt_bf16_gemm(
                    self.scratch.tmp_act.as_ptr(),
                    out_proj.as_ptr(),
                    self.scratch.x.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    dim.hidden,
                    1.0,
                    s.raw(),
                )
            },
            "conv.out_proj",
        )?;
        Ok(())
    }

    /// Runs the layer's tree `GQA` attention plus its fused residual add.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA error of the qkv projection, the fused `QK` norm plus `RoPE`, the
    /// attention kernel, and the output projection.
    fn forward_attention(&mut self, layer_idx: usize, dim: LayerDims) -> Result<()> {
        let s = &self.stream;
        let LayerOp::Attn {
            qkv_proj,
            out_proj,
            q_layernorm,
            k_layernorm,
        } = &self.layers[layer_idx].op
        else {
            return Ok(());
        };
        check_cuda(
    // SAFETY: the attention `qkv` projection reads `x_norm [tokens x 2048]` and the layer's
    // concatenated `qkv_proj [3072 x 2048]`, writing `tmp_big [tokens x 3072]`.
            unsafe {
                ffi::d1_cublaslt_bf16_gemm(
                    self.scratch.x_norm.as_ptr(),
                    qkv_proj.as_ptr(),
                    self.scratch.tmp_big.as_mut_ptr(),
                    dim.tokens,
                    dim.qkv,
                    dim.hidden,
                    0.0,
                    s.raw(),
                )
            },
            "attn.qkv_proj",
        )?;
        check_cuda(
    // SAFETY: the fused QK norm plus RoPE rewrites `tmp_big` in place at the packed positions,
    // reading the layer's `q`/`k` `64` element norm weights; the buffer is live and writable.
            unsafe {
                ffi::d1_qk_norm_rope_qkv_bf16(
                    self.scratch.tmp_big.as_mut_ptr(),
                    q_layernorm.as_ptr(),
                    k_layernorm.as_ptr(),
                    self.scratch.positions.as_ptr(),
                    dim.tokens,
                    shape_i32(arch::NUM_Q_HEADS),
                    shape_i32(arch::NUM_KV_HEADS),
                    self.norm_eps,
                    arch::ROPE_THETA,
                    s.raw(),
                )
            },
            "qk_norm_rope_qkv",
        )?;
        check_cuda(
    // SAFETY: the tree GQA attention reads the normed `qkv [tokens x 3072]`, the branch start
    // metadata and the trunck split, writing `tmp_act [tokens x 2048]`.
            unsafe {
                ffi::d1_tree_gqa_attn_qkv_bf16(
                    self.scratch.tmp_big.as_ptr(),
                    self.scratch.tmp_act.as_mut_ptr(),
                    self.scratch.branch_start.as_ptr(),
                    dim.trunk,
                    dim.tokens,
                    shape_i32(arch::NUM_Q_HEADS),
                    shape_i32(arch::NUM_KV_HEADS),
                    dim.attn_scale,
                    s.raw(),
                )
            },
            "tree_gqa_attn_qkv",
        )?;
        check_cuda(
    // SAFETY: the attention output projection reads `tmp_act [tokens x 2048]` and the layer's
    // `out_proj [2048 x 2048]` and accumulates into `x` (beta 1 is the fused residual add).
            unsafe {
                ffi::d1_cublaslt_bf16_gemm(
                    self.scratch.tmp_act.as_ptr(),
                    out_proj.as_ptr(),
                    self.scratch.x.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    dim.hidden,
                    1.0,
                    s.raw(),
                )
            },
            "attn.out_proj",
        )?;
        Ok(())
    }
    /// Runs the layer's fused `w13` `SwiGLU` MLP plus its fused residual add.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA error of the `w13` projection, the `SwiGLU` split, and the `w2` projection.
    fn forward_mlp(&mut self, layer_idx: usize, dim: LayerDims) -> Result<()> {
        let s = &self.stream;
        let layer = &self.layers[layer_idx];
        // 4. Fused w13 SwiGLU MLP + fused residual add (beta = 1.0)
        check_cuda(
            // SAFETY: the `w13` projection reads `x_norm [tokens x 2048]` and the layer's
            // `w13 [21504 x 2048]`, writing `tmp_big [tokens x 21504]` (beta 0 clears it).
            unsafe {
                ffi::d1_cublaslt_bf16_gemm(
                    self.scratch.x_norm.as_ptr(),
                    layer.w13.as_ptr(),
                    self.scratch.tmp_big.as_mut_ptr(),
                    dim.tokens,
                    2 * dim.intermediate,
                    dim.hidden,
                    0.0,
                    s.raw(),
                )
            },
            "mlp.w13",
        )?;
        check_cuda(
            // SAFETY: the SwiGLU split reads `tmp_big [tokens x 21504]` and writes
            // `tmp_act [tokens x 10752]`; both are live `DeviceBuf`s of those lengths.
            unsafe {
                ffi::d1_swiglu_split_bf16(
                    self.scratch.tmp_big.as_ptr(),
                    self.scratch.tmp_act.as_mut_ptr(),
                    dim.tokens,
                    dim.intermediate,
                    s.raw(),
                )
            },
            "swiglu_split",
        )?;
        check_cuda(
            // SAFETY: the `w2` projection reads `tmp_act [tokens x 10752]` and the layer's
            // `w2 [2048 x 10752]` and accumulates into `x` (beta 1 is the fused residual add).
            unsafe {
                ffi::d1_cublaslt_bf16_gemm(
                    self.scratch.tmp_act.as_ptr(),
                    layer.w2.as_ptr(),
                    self.scratch.x.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    dim.intermediate,
                    1.0,
                    s.raw(),
                )
            },
            "mlp.w2",
        )?;
        Ok(())
    }

    /// Leaves-only final RMS-norm plus the readout-tokens-only LM head (~13,000x less HBM traffic,
    /// because only the tree's leaf states and the requested readout tokens are touched).
    ///
    /// # Errors
    ///
    /// Propagates every CUDA error of the gather/norm, the logits kernel, and the devic-to-host copy.
    fn forward_readout_tale(
        &mut self,
        dim: LayerDims,
        n_leaves: usize,
        n_toks: usize,
    ) -> Result<Vec<f32>> {
        let s = &self.stream;
    // 5. Leaves-only final RMSNorm + readout-tokens-only LM head (~13,000x less HBM traffic)
    check_cuda(
        // SAFETY: gathers only the tree's leaf states out of `x [tokens x 2048]` by the leaf index
            // array and RMS-norms each with the `2048` element final norm, writing `leaves_norm`.
        unsafe {
            ffi::d1_gather_rmsnorm_bf16(
                self.scratch.x.as_ptr(),
                self.scratch.leaf_indices.as_ptr(),
                self.embedding_norm.as_ptr(),
                self.scratch.leaves_norm.as_mut_ptr(),
                tree_i32(n_leaves),
                dim.hidden,
                self.norm_eps,
                s.raw(),
            )
        },
        "gather_embedding_norm",
    )?;

    check_cuda(
        // SAFETY: the LM head scores only the requested readout tokens from `leaves_norm` against the
            // BF16 embedding table, writing `n_leaves x n_toks` FP32 logits; all buffers are live.
        unsafe {
            ffi::d1_readout_logits_f32(
                self.scratch.leaves_norm.as_ptr(),
                self.embed_tokens.as_ptr(),
                self.scratch.readout_tok_ids.as_ptr(),
                self.scratch.readout_f32.as_mut_ptr(),
                tree_i32(n_leaves),
                tree_i32(n_toks),
                dim.hidden,
                s.raw(),
            )
        },
        "readout_logits_f32",
    )?;

    let mut host_logits = vec![0.0f32; n_leaves * n_toks];
    self.scratch.readout_f32.copy_to_host(&mut host_logits, s)?;
    s.sync()?;
    Ok(host_logits)
    }
}


/// One `d1-3B` decision backend: the real SM 12.0 engine or the deterministic mock.
pub trait DecisionBackend: Send + Sync + std::fmt::Debug {
/// Identifier the health/reciept surface reports for this backend.
    fn backend_name(&self) -> &'static str;
/// Evaluates one prepared decision into per-question calibrated probabilities.
///
/// # Errors
///
/// Propagates every engine/kernel error of the forward pass.
    fn eval_prepared(&self, prepared: &PreparedDecision) -> Result<Vec<Vec<f64>>>;
    /// Pack multiple single-question requests into one zero-padding forward pass.
    ///
    /// # Errors
    ///
    /// Propagates every error of the per-question evaluation, in order.
    fn eval_packed_single(&self, items: &[&PreparedDecision]) -> Result<Vec<Vec<Vec<f64>>>> {
        items.iter().map(|p| self.eval_prepared(p)).collect()
    }
}

#[derive(Debug)]
/// The real RTX PRO 2000 SM 12.0 decision engine and its load-time vitals.
pub struct Rtx2000Engine {
    inner: Mutex<Rtx2000Inner>,
/// Handle proving the isolated RTX PRO 2000 claim.
    pub device: Rtx2000Device,
/// Wall-clock seconds the checkpoient took to load.
    pub load_seconds: f64,
/// VRAM the loaded weights occupy, in MiB (measured, not estimated).
    pub vram_used_mib: f64,
}

impl Rtx2000Engine {
/// Loads from the fixed `./models/d1-3b` symlink, never from a configurable path.
///
/// # Errors
///
/// Fails when the symlink or its checkpoient is missing or incompatible, or when the RTX PRO 2000
/// cannot be claimed or cannot hold the weights.
    pub fn load_from_symlink() -> Result<Self> {
        let model_dir = resolve_model_dir()?;
        Self::load_from_dir(&model_dir)
    }

    /// Loads the whole checkpoient into the RTX PRO 2000 and validates it against the arch
    /// constants before any layer is trusted.
    ///
    /// # Errors
    ///
    /// Fails when the fixed symlink, `config.json`, or `model.safetensors` is missing or
    /// incompatible, when the RTX PRO 2000 lacks the required free VRAM, or when a weight fails
    /// to upload.
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let cfg_text = fs::read_to_string(model_dir.join("config.json"))
            .context("read config.json")?;
        let cfg: RootConfig = serde_json::from_str(&cfg_text).context("parse config.json")?;
        ensure!(cfg.model_type == "lfm2_vl", "unexpected model_type: {}", cfg.model_type);
        let tc = &cfg.text_config;
        ensure!(tc.model_type == "lfm2", "unexpected text_config.model_type: {}", tc.model_type);
        ensure!(tc.vocab_size == arch::VOCAB_SIZE, "vocab_size mismatch");
        ensure!(tc.hidden_size == arch::HIDDEN_SIZE, "hidden_size mismatch");
        ensure!(tc.intermediate_size == arch::INTERMEDIATE_SIZE, "intermediate_size mismatch");
        ensure!(tc.num_hidden_layers == arch::NUM_LAYERS, "num_hidden_layers mismatch");
        ensure!(tc.num_attention_heads == arch::NUM_Q_HEADS, "num_attention_heads mismatch");
        ensure!(tc.num_key_value_heads == arch::NUM_KV_HEADS, "num_key_value_heads mismatch");
        ensure!(tc.max_position_embeddings == MAX_CONTEXT_TOKENS, "max_position_embeddings mismatch");
        ensure!(tc.layer_types.len() == arch::NUM_LAYERS, "layer_types length mismatch");

        let device = Rtx2000Device::init()?;
        ensure!(
            device.initial_free_bytes >= MIN_FREE_VRAM_BYTES,
            "insufficient free VRAM on RTX PRO 2000: {:.2} GiB free (need >= {:.2} GiB)",
            bytes_f64(device.initial_free_bytes) / (1024.0 * 1024.0 * 1024.0),
            bytes_f64(MIN_FREE_VRAM_BYTES) / (1024.0 * 1024.0 * 1024.0)
        );

        let stream = CudaStream::new()?;
        let st = SafetensorsFile::open(&model_dir.join("model.safetensors"))?;

        let embed_tokens = st.upload_bf16(
            "model.language_model.embed_tokens.weight",
            &[arch::VOCAB_SIZE, arch::HIDDEN_SIZE],
            &stream,
        )?;
        let embedding_norm = st.upload_bf16(
            "model.language_model.embedding_norm.weight",
            &[arch::HIDDEN_SIZE],
            &stream,
        )?;

        let layers = load_layers(&st, tc, &stream)?;

        // Initial scratch capacity: 512 tokens, 16 leaves, 64 readout tokens (~36 MiB); grows on demand up to 32,768.
        let scratch = Scratch::alloc(512, 16, 64)?;
        stream.sync()?;

        let (free_after, _) = Rtx2000Device::mem_info()?;
        let vram_used_mib =
            bytes_f64(device.initial_free_bytes.saturating_sub(free_after)) / (1024.0 * 1024.0);
        let load_seconds = t0.elapsed().as_secs_f64();

        Ok(Self {
            inner: Mutex::new(Rtx2000Inner {
                stream,
                embed_tokens,
                embedding_norm,
                layers,
                norm_eps: tc.norm_eps,
                scratch,
            }),
            device,
            load_seconds,
            vram_used_mib,
        })
    }
}

impl DecisionBackend for Rtx2000Engine {
    fn backend_name(&self) -> &'static str {
        "rtx2000_sm120a_bf16"
    }

    fn eval_prepared(&self, prepared: &PreparedDecision) -> Result<Vec<Vec<f64>>> {
        let tree = if prepared.branch_ids.len() == 1 {
            let mut row = prepared.trunk_ids.clone();
            row.extend_from_slice(&prepared.branch_ids[0]);
            TreeSchedule::from_trunk_and_branches(&[], &[row])
        } else {
            TreeSchedule::from_trunk_and_branches(&prepared.trunk_ids, &prepared.branch_ids)
        };
        let (target_toks, remapped) = build_readout_table(&prepared.readout_groups);
        let n_toks = target_toks.len();
        let logits = {
            let mut guard = self.inner.lock();
            guard.forward_readout(&tree, &target_toks)?
        };
        let mut probs = Vec::with_capacity(remapped.len());
        for (i, groups) in remapped.iter().enumerate() {
            let row = &logits[i * n_toks..(i + 1) * n_toks];
            probs.push(readout_probs(row, groups));
        }
        Ok(probs)
    }

    fn eval_packed_single(&self, items: &[&PreparedDecision]) -> Result<Vec<Vec<Vec<f64>>>> {
        if items.len() <= 1 {
            return items.iter().map(|p| self.eval_prepared(p)).collect();
        }
        let rows: Vec<Vec<i32>> = items
            .iter()
            .map(|p| {
                let mut r = p.trunk_ids.clone();
                r.extend_from_slice(&p.branch_ids[0]);
                r
            })
            .collect();
        let all_groups: Vec<Vec<Vec<usize>>> =
            items.iter().map(|p| p.readout_groups[0].clone()).collect();
        let tree = TreeSchedule::from_packed_rows(&rows);
        if tree.total_tokens > MAX_CONTEXT_TOKENS {
            return items.iter().map(|p| self.eval_prepared(p)).collect();
        }
        let (target_toks, remapped) = build_readout_table(&all_groups);
        let n_toks = target_toks.len();
        let logits = {
            let mut guard = self.inner.lock();
            guard.forward_readout(&tree, &target_toks)?
        };
        let mut out = Vec::with_capacity(items.len());
        for (i, groups) in remapped.iter().enumerate() {
            let row = &logits[i * n_toks..(i + 1) * n_toks];
            out.push(vec![readout_probs(row, groups)]);
        }
        Ok(out)
    }
}

/// Deterministic CPU mock backend for fast HTTP/API and TLA+ conform tests.
#[derive(Debug)]
pub struct MockDecisionBackend;

impl DecisionBackend for MockDecisionBackend {
    fn backend_name(&self) -> &'static str {
        "mock"
    }

    fn eval_prepared(&self, prepared: &PreparedDecision) -> Result<Vec<Vec<f64>>> {
        Ok(prepared
            .readout_groups
            .iter()
            .map(|g| uniform_probs(g.len()))
            .collect())
    }
}

/// Format a completed decision response matching LiquidAI/d1-3B's `system_one` output.
pub fn build_decision_response(prepared: &PreparedDecision, probs: &[Vec<f64>]) -> Value {
    let mut answers = Map::new();
    for ((name, q), p) in prepared
        .question_names
        .iter()
        .zip(prepared.questions.iter())
        .zip(probs.iter())
    {
        answers.insert(name.clone(), format_answer(q, p));
    }
    json!({
        "answers": Value::Object(answers),
        "usage": {
            "input_tokens": prepared.input_tokens,
            "output_tokens": 0
        }
    })
}

/// Deduplicate all readout token IDs across questions/leaves into a compact lookup table.
fn build_readout_table(
    groups_per_leaf: &[Vec<Vec<usize>>],
) -> (Vec<i32>, Vec<Vec<Vec<usize>>>) {
    let mut tok_to_idx: HashMap<usize, usize> = HashMap::new();
    let mut target_toks: Vec<i32> = Vec::new();
    let mut remapped = Vec::with_capacity(groups_per_leaf.len());
    for leaf_groups in groups_per_leaf {
        let mut r_leaf = Vec::with_capacity(leaf_groups.len());
        for g in leaf_groups {
            let mut r_g = Vec::with_capacity(g.len());
            for &tid in g {
                let idx = *tok_to_idx.entry(tid).or_insert_with(|| {
                    let next = target_toks.len();
                    target_toks.push(tree_i32(tid));
                    next
                });
                r_g.push(idx);
            }
            r_leaf.push(r_g);
        }
        remapped.push(r_leaf);
    }
    (target_toks, remapped)
}

#[derive(Debug)]
/// Sharing surface of one loaded decision provider: tokenizer, backend, and served model ids.
pub struct DecisionService {
/// Tokenizer the request parser encodes with (shared, never per request).
    pub tokenizer: Arc<D1Tokenizer>,
/// The measured backend every decision runs on.
    pub backend: Arc<dyn DecisionBackend>,
/// Model id the fixed checkpoient is served under.
    pub model_id: String,
/// Model ids `/v1/models` advertises (including the `current` alias).
    pub served_models: Vec<String>,
}

    /// Loads every decoder layer's weights from the checkpoient into the RTX PRO 2000.
    ///
    /// # Errors
    ///
    /// Fails when a layer type is unsupported or when any weight is missing, has the wrong
    /// dtype (`BF16` is required), or has a shape the architecture constants do not allow.
    fn load_layers(
        st: &SafetensorsFile,
        tc: &TextConfig,
        stream: &CudaStream,
    ) -> Result<Vec<DecoderLayerWeights>> {
    let mut layers = Vec::with_capacity(arch::NUM_LAYERS);
    for (i, kind) in tc.layer_types.iter().enumerate() {
        let p = format!("model.language_model.layers.{i}");
        let operator_norm =
            st.upload_bf16(&format!("{p}.operator_norm.weight"), &[arch::HIDDEN_SIZE], stream)?;
        let op = match kind.as_str() {
            "conv" => LayerOp::Conv {
                in_proj: st.upload_bf16(
                    &format!("{p}.conv.in_proj.weight"),
                    &[3 * arch::HIDDEN_SIZE, arch::HIDDEN_SIZE],
                    stream,
                )?,
                conv_w: st.upload_bf16(
                    &format!("{p}.conv.conv.weight"),
                    &[arch::HIDDEN_SIZE, 1, arch::CONV_TAPS],
                    stream,
                )?,
                out_proj: st.upload_bf16(
                    &format!("{p}.conv.out_proj.weight"),
                    &[arch::HIDDEN_SIZE, arch::HIDDEN_SIZE],
                    stream,
                )?,
            },
            "full_attention" => LayerOp::Attn {
                qkv_proj: st.upload_concat_bf16(
                    &[
                        (&format!("{p}.self_attn.q_proj.weight"), &[arch::HIDDEN_SIZE, arch::HIDDEN_SIZE]),
                        (&format!("{p}.self_attn.k_proj.weight"), &[arch::NUM_KV_HEADS * arch::HEAD_DIM, arch::HIDDEN_SIZE]),
                        (&format!("{p}.self_attn.v_proj.weight"), &[arch::NUM_KV_HEADS * arch::HEAD_DIM, arch::HIDDEN_SIZE]),
                    ],
                    stream,
                )?,
                out_proj: st.upload_bf16(
                    &format!("{p}.self_attn.out_proj.weight"),
                    &[arch::HIDDEN_SIZE, arch::HIDDEN_SIZE],
                    stream,
                )?,
                q_layernorm: st.upload_bf16(
                    &format!("{p}.self_attn.q_layernorm.weight"),
                    &[arch::HEAD_DIM],
                    stream,
                )?,
                k_layernorm: st.upload_bf16(
                    &format!("{p}.self_attn.k_layernorm.weight"),
                    &[arch::HEAD_DIM],
                    stream,
                )?,
            },
            other => bail!("unsupported layer type '{other}' at layer {i}"),
        };
        let ffn_norm =
            st.upload_bf16(&format!("{p}.ffn_norm.weight"), &[arch::HIDDEN_SIZE], stream)?;
        let w13 = st.upload_concat_bf16(
            &[
                (&format!("{p}.feed_forward.w1.weight"), &[arch::INTERMEDIATE_SIZE, arch::HIDDEN_SIZE]),
                (&format!("{p}.feed_forward.w3.weight"), &[arch::INTERMEDIATE_SIZE, arch::HIDDEN_SIZE]),
            ],
            stream,
        )?;
        let w2 = st.upload_bf16(
            &format!("{p}.feed_forward.w2.weight"),
            &[arch::HIDDEN_SIZE, arch::INTERMEDIATE_SIZE],
            stream,
        )?;
        layers.push(DecoderLayerWeights {
            operator_norm,
            op,
            ffn_norm,
            w13,
            w2,
        });
    }
        Ok(layers)
    }
