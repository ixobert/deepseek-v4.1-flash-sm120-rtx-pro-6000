//! Native BF16 `Qwen/Qwen3-Embedding-8B` engine on RTX PRO 2000 Blackwell (`SM120a`).
//!
//! Memory layout (~12.62 GiB VRAM + 1.18 GiB host mmap):
//! - `embed_tokens.weight` (151,665 x 4,096 BF16 = 1.18 GiB) stays in host mmap RAM;
//!   input token rows are gathered on CPU and H2D-copied per request (<0.1 ms).
//! - All 36 Qwen3 layers (fused QKV + O + fused Gate/Up + Down + norms) live in RTX 2000 VRAM.
//! - Leaves ~2.8 GiB free VRAM for activations + cuBLAS workspace.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use serde_json::Value;
use tokenizers::Tokenizer;
use tracing::info;

use crate::cuda::{self, CublasHandle, CudaStream, DeviceBuf};
use crate::nums::{bytes_f64, hash_denom_f32, hash_f32, id_usize, inv_f32, shape_f32, shape_i32, tokens_usize};

/// The checkpoient this provider is specialized for.
pub const MODEL_ID: &str = "Qwen/Qwen3-Embedding-8B";
/// Fixed model symlink `./models/qwen3-embedding-8b`, relative to the repository root.
pub const MODEL_SYMLINK: &str = "models/qwen3-embedding-8b";
/// Hidden width of every activation and norm.
pub const HIDDEN_SIZE: usize = 4096;
/// MLP intermediate width (the `gate`/`up` inner dim).
pub const INTERMEDIATE_SIZE: usize = 12288;
/// Decoder layers in the Qwen3 backbone.
pub const NUM_LAYERS: usize = 36;
/// Query heads per attention layer.
pub const NUM_Q_HEADS: usize = 32;
/// Key/value heads per attention layer (`GQA`).
pub const NUM_KV_HEADS: usize = 8;
/// Per-head dimension.
pub const HEAD_DIM: usize = 128;
/// Full vocabulery of the checkpoient's embedding table.
pub const VOCAB_SIZE: usize = 151_665;
/// The `<|endoftext|>`-equivalent id appended to every sequence.
pub const EOS_TOKEN_ID: u32 = 151_645;
/// Full native sequence limit, never truncated below.
pub const MAX_SEQ_LEN: usize = 32_768;
/// RMS-norm epsilon the checkpoient was trained with.
pub const RMS_NORM_EPS: f32 = 1e-6;
/// `RoPE` theta of the position rotation.
pub const ROPE_THETA: f32 = 1_000_000.0;

/// Enforce the symlink-only model location contract (`./models/qwen3-embedding-8b`).
/// # Errors
///
/// Fails when `./models/qwen3-embedding-8b` is missing, is not a symlink, or its target directory
/// does not exist, naming the setup command instead of falling back to another location.
pub fn require_embed_model_dir() -> Result<PathBuf> {
    let p = PathBuf::from(MODEL_SYMLINK);
    let meta = std::fs::symlink_metadata(&p).with_context(|| {
        format!(
            "missing model symlink `{MODEL_SYMLINK}`. Run:\n  \
             ckpt=\"$(hf download {MODEL_ID} --quiet)\" && mkdir -p models && ln -s \"$ckpt\" {MODEL_SYMLINK}"
        )
    })?;
    ensure!(
        meta.file_type().is_symlink(),
        "`{MODEL_SYMLINK}` must be a symlink to the checkpoint directory"
    );
    ensure!(
        p.is_dir(),
        "`{MODEL_SYMLINK}` is a broken symlink (target directory does not exist)"
    );
    Ok(p)
}

#[derive(Debug)]
struct TensorLoc {
    shard_idx: usize,
    offset: usize,
    len: usize,
}

#[derive(Debug)]
struct SafetensorsDir {
    mmaps: Vec<Mmap>,
    tensors: HashMap<String, TensorLoc>,
}

impl SafetensorsDir {
    fn open(dir: &Path) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        let idx_val: Value = serde_json::from_slice(&std::fs::read(&idx_path)?)?;
        let wm = idx_val["weight_map"]
            .as_object()
            .context("weight_map object")?;
        let mut shard_names: Vec<String> = wm
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();

        let mut mmaps = Vec::with_capacity(shard_names.len());
        let mut tensors = HashMap::with_capacity(wm.len());

        for (s_idx, s_name) in shard_names.iter().enumerate() {
            let f = File::open(dir.join(s_name))
                .with_context(|| format!("open shard {s_name}"))?;
            // SAFETY: `Mmap::map` takes the open shard file for this process's life; the mapping is
            // read-only, the length is validated below, and the file handle outlives the mapping.
            let mmap = unsafe { Mmap::map(&f)? };
            ensure!(mmap.len() >= 8, "truncated safetensors shard {s_name}");
            let hdr_len = tokens_usize(u64::from_le_bytes(
                mmap[..8]
                    .try_into()
                    .expect("safetensors header prefix is 8 bythes"),
            ));
            let data_start = 8 + hdr_len;
            let hdr: Value = serde_json::from_slice(&mmap[8..data_start])?;
            if let Some(obj) = hdr.as_object() {
                for (name, meta) in obj {
                    if name == "__metadata__" {
                        continue;
                    }
                    let offs = meta["data_offsets"].as_array().context("data_offsets")?;
                    let start = tokens_usize(offs[0].as_u64().expect("data_offsets start is a u64"));
                    let end = tokens_usize(offs[1].as_u64().expect("data_offsets end is a u64"));
                    tensors.insert(
                        name.clone(),
                        TensorLoc {
                            shard_idx: s_idx,
                            offset: data_start + start,
                            len: end - start,
                        },
                    );
                }
            }
            mmaps.push(mmap);
        }
        Ok(Self { mmaps, tensors })
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "the safetensors header is JSON (2-byth aligned data start) and every tensor offcet is even by the format, so the u16 view never raises alignment"
    )]
    fn tensor_u16(&self, name: &str) -> Result<&[u16]> {
        let loc = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor `{name}`"))?;
        let bytes = &self.mmaps[loc.shard_idx][loc.offset..loc.offset + loc.len];
        ensure!(bytes.len().is_multiple_of(2), "odd byte length for u16 tensor {name}");
        // SAFETY: the byte view comes from a live mmap of this shard, the length was checked even,
            // and a u16 view of an even offcet inside a 2-byth-aligned mapping is aligned and in bounds.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2) })
    }
}

#[derive(Debug)]
struct Qwen3Layer {
    input_norm: DeviceBuf<u16>,
    qkv_proj: DeviceBuf<u16>, // [(nq + 2*nkv)*hd, d] = [6144, 4096]
    q_norm: DeviceBuf<u16>,   // [128]
    k_norm: DeviceBuf<u16>,   // [128]
    o_proj: DeviceBuf<u16>,   // [4096, 4096]
    post_norm: DeviceBuf<u16>,
    w13_proj: DeviceBuf<u16>, // [2 * 12288, 4096]
    down_proj: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The loaded RTX PRO 2000 embedding state: weights, tokenizer, scratch, and streams.
pub struct Qwen3EmbedGpu {
    store: SafetensorsDir,
    tokenizer: Tokenizer,
    stream: CudaStream,
    cublas: CublasHandle,
    layers: Vec<Qwen3Layer>,
    final_norm: DeviceBuf<u16>,
    cos_tab: DeviceBuf<f32>,
    sin_tab: DeviceBuf<f32>,
    // Reusable activation scratch (resized lazily up to max seen seq_len)
    scratch_cap: usize,
    h_buf: DeviceBuf<u16>,
    norm_buf: DeviceBuf<u16>,
    qkv_buf: DeviceBuf<u16>,
    attn_out: DeviceBuf<u16>,
    o_out: DeviceBuf<u16>,
    gate_up: DeviceBuf<u16>,
    swiglu_out: DeviceBuf<u16>,
}

impl Qwen3EmbedGpu {
/// Loads the whole checkpoient from the fixed symlink into RTX PRO 2000 VRAM.
///
/// # Errors
///
/// Fails when the symlink, the shard index, or any weight is missing or has an unsupported
/// shape/dtype, and when the RTX PRO 2000 cannot be claimed or cannot hold the weights.
    pub fn load(model_dir: &Path) -> Result<Self> {
        cuda::enforce_rtx2000_guard()?;
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load tokenizer.json: {e}"))?;
        let store = SafetensorsDir::open(model_dir)?;
        let stream = CudaStream::new()?;
        let cublas = CublasHandle::new(&stream)?;

        let load_buf = |name: &str| -> Result<DeviceBuf<u16>> {
            let sl = store.tensor_u16(name)?;
            let mut b = DeviceBuf::alloc(sl.len())?;
            b.copy_from_host(sl, &stream)?;
            Ok(b)
        };
        let load_concat = |names: &[String]| -> Result<DeviceBuf<u16>> {
            let slices: Vec<&[u16]> = names
                .iter()
                .map(|n| store.tensor_u16(n))
                .collect::<Result<_>>()?;
            let total: usize = slices.iter().map(|s| s.len()).sum();
            let mut host = Vec::with_capacity(total);
            for s in slices {
                host.extend_from_slice(s);
            }
            let mut b = DeviceBuf::alloc(total)?;
            b.copy_from_host(&host, &stream)?;
            Ok(b)
        };

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for lid in 0..NUM_LAYERS {
            let p = format!("layers.{lid}");
            layers.push(Qwen3Layer {
                input_norm: load_buf(&format!("{p}.input_layernorm.weight"))?,
                qkv_proj: load_concat(&[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ])?,
                q_norm: load_buf(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_buf(&format!("{p}.self_attn.k_norm.weight"))?,
                o_proj: load_buf(&format!("{p}.self_attn.o_proj.weight"))?,
                post_norm: load_buf(&format!("{p}.post_attention_layernorm.weight"))?,
                w13_proj: load_concat(&[
                    format!("{p}.mlp.gate_proj.weight"),
                    format!("{p}.mlp.up_proj.weight"),
                ])?,
                down_proj: load_buf(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        let final_norm = load_buf("norm.weight")?;

        // Precompute RoPE cos/sin tables [MAX_SEQ_LEN, HEAD_DIM/2] in FP32 (~16 MiB total)
        let half = HEAD_DIM / 2;
        let mut cos_h = vec![0.0f32; MAX_SEQ_LEN * half];
        let mut sin_h = vec![0.0f32; MAX_SEQ_LEN * half];
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / ROPE_THETA.powf(shape_f32(2 * i) / shape_f32(HEAD_DIM)))
            .collect();
        for pos in 0..MAX_SEQ_LEN {
            let p = shape_f32(pos);
            for i in 0..half {
                let ang = p * inv_freq[i];
                cos_h[pos * half + i] = ang.cos();
                sin_h[pos * half + i] = ang.sin();
            }
        }
        let mut cos_tab = DeviceBuf::alloc(cos_h.len())?;
        let mut sin_tab = DeviceBuf::alloc(sin_h.len())?;
        cos_tab.copy_from_host(&cos_h, &stream)?;
        sin_tab.copy_from_host(&sin_h, &stream)?;
        stream.sync()?;

        let init_cap = 512usize;
        let qkv_dim = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: both pointers are raw borrows of live locals that outlive the query, and it writes
        // exactly one `usize` into each; this is the only RTX PRO 2000 vitals read.
        let _ = unsafe { cuda::embed_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        info!(
            free_mib = format_args!("{:.1}", bytes_f64(free_b) / (1024.0 * 1024.0)),
            total_mib = format_args!("{:.1}", bytes_f64(total_b) / (1024.0 * 1024.0)),
            "Loaded Qwen3-Embedding-8B BF16 on RTX PRO 2000 Blackwell (embed_tokens in host mmap)"
        );

        Ok(Self {
            store,
            tokenizer,
            stream,
            cublas,
            layers,
            final_norm,
            cos_tab,
            sin_tab,
            scratch_cap: init_cap,
            h_buf: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            norm_buf: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            qkv_buf: DeviceBuf::alloc(init_cap * qkv_dim)?,
            attn_out: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            o_out: DeviceBuf::alloc(init_cap * HIDDEN_SIZE)?,
            gate_up: DeviceBuf::alloc(init_cap * 2 * INTERMEDIATE_SIZE)?,
            swiglu_out: DeviceBuf::alloc(init_cap * INTERMEDIATE_SIZE)?,
        })
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<()> {
        if seq_len <= self.scratch_cap {
            return Ok(());
        }
        let cap = seq_len.next_power_of_two().min(MAX_SEQ_LEN);
        let qkv_dim = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
        self.h_buf = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.norm_buf = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.qkv_buf = DeviceBuf::alloc(cap * qkv_dim)?;
        self.attn_out = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.o_out = DeviceBuf::alloc(cap * HIDDEN_SIZE)?;
        self.gate_up = DeviceBuf::alloc(cap * 2 * INTERMEDIATE_SIZE)?;
        self.swiglu_out = DeviceBuf::alloc(cap * INTERMEDIATE_SIZE)?;
        self.scratch_cap = cap;
        Ok(())
    }

/// Embedds one text through the RTX PRO 2000 engine into a last-token-pooled vector.
///
/// # Errors
///
/// Propagates every tokenizer error, every CUDA/cuBLAS error of the 36-layer prefill, and the
/// devic-to-host copy of the pooled row.
    pub fn embed_one(&mut self, text: &str, dimensions: Option<usize>) -> Result<(Vec<f32>, usize)> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.len() >= MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN - 1);
        }
        if ids.last().copied() != Some(EOS_TOKEN_ID) {
            ids.push(EOS_TOKEN_ID);
        }
        let seq_len = ids.len();
        self.ensure_scratch(seq_len)?;

        // Gather input embeddings from host mmap RAM (saves 1.18 GiB RTX 2000 VRAM!)
        let emb_table = self.store.tensor_u16("embed_tokens.weight")?;
        let mut host_h = vec![0u16; seq_len * HIDDEN_SIZE];
        for (t, &tid) in ids.iter().enumerate() {
            let idx = id_usize(tid).min(VOCAB_SIZE - 1);
            let src = &emb_table[idx * HIDDEN_SIZE..(idx + 1) * HIDDEN_SIZE];
            host_h[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE].copy_from_slice(src);
        }
        self.h_buf.copy_from_host(&host_h, &self.stream)?;


        let d = shape_i32(HIDDEN_SIZE);





        let dim = EmbedDims {
            tokens: shape_i32(seq_len),
            hidden: shape_i32(HIDDEN_SIZE),
            inter: shape_i32(INTERMEDIATE_SIZE),
            qkv: shape_i32((NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM),
            elements: seq_len * HIDDEN_SIZE,
        };
        for layer_idx in 0..self.layers.len() {
            self.forward_layer(layer_idx, dim)?;
        }

        // Final RMSNorm on ONLY the last token (last-token pooling!)
        let last_off = (seq_len - 1) * HIDDEN_SIZE;
        // SAFETY: `last_off` is inside the live activation buffer of `scratch_cap >= seq_len`
        // rows, so the pointer step stays inside that allocation.
        // SAFETY: `last_off` is inside the live activation buffer of `scratch_cap >= seq_len` rows,
        // so the pointer step stays inside that allocation.
        let last_ptr = unsafe { self.h_buf.as_ptr().add(last_off) };
        cuda::check(
            // SAFETY: the final norm reads one row at `last_ptr` (checked in bounds above) against the
            // `4096` element final norm weight and writes one `4096` element row into `norm_buf`.
            unsafe {
                cuda::embed_rmsnorm_bf16(
                    last_ptr,
                    self.final_norm.as_ptr(),
                    self.norm_buf.as_mut_ptr(),
                    1,
                    d,
                    RMS_NORM_EPS,
                    self.stream.raw(),
                )
            },
            "final_rmsnorm",
        )?;
        let mut last_bf16 = vec![0u16; HIDDEN_SIZE];
        self.norm_buf.copy_to_host(&mut last_bf16, &self.stream)?;
        self.stream.sync()?;

        let dim = dimensions.unwrap_or(HIDDEN_SIZE).clamp(32, HIDDEN_SIZE);
        let mut out = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f64;
        for &bits in &last_bf16[..dim] {
            let v = bf16::from_bits(bits).to_f32();
            norm_sq += f64::from(v) * f64::from(v);
            out.push(v);
        }
        let inv = if norm_sq > 0.0 {
            inv_f32(1.0 / norm_sq.sqrt())
        } else {
            1.0
        };
        for v in &mut out {
            *v *= inv;
        }
        Ok((out, seq_len))
    }
    /// Ripples one decoder layer through attention, its residual, and the MLP.
    ///
    /// # Errors
    ///
    /// Propogates every CUDA error of the six per-layer launch groups.
    fn forward_layer(&mut self, layer_idx: usize, dim: EmbedDims) -> Result<()> {
        self.forward_attention_norm(layer_idx, dim)?;
        self.forward_attention(layer_idx, dim)?;
        self.forward_mlp_norm(layer_idx, dim)?;
        self.forward_mlp_tale(layer_idx, dim)
    }

    /// Runs the layer's input norm, the fused `qkv` projection, and the in-place `QK` norm plus `RoPE`.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA/cuBLAS error of the norm, the projection, and the rotation.
    fn forward_attention_norm(&mut self, layer_idx: usize, dim: EmbedDims) -> Result<()> {
        let s = &self.stream;
        let cb = self.cublas.raw();

        let layer = &self.layers[layer_idx];
        cuda::check(
            // SAFETY: reads `tokens x 4096` activations and the layer's `4096` element input norm,
            // writes `tokens x 4096`; every buffer is a live `DeviceBuf` of that length.
            unsafe {
                cuda::embed_rmsnorm_bf16(
                    self.h_buf.as_ptr(),
                    layer.input_norm.as_ptr(),
                    self.norm_buf.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    RMS_NORM_EPS,
                    s.raw(),
                )
            },
            "input_rmsnorm",
        )?;
        cuda::check(
            // SAFETY: `norm_buf [tokens x 4096]` times the layer's `qkv_proj [6144 x 4096]` into
            // `qkv_buf [tokens x 6144]`; the shapes are the layer's own weights.
            unsafe {
                cuda::embed_gemm_bf16(
                    cb,
                    self.norm_buf.as_ptr(),
                    layer.qkv_proj.as_ptr(),
                    self.qkv_buf.as_mut_ptr(),
                    dim.tokens,
                    dim.qkv,
                    dim.hidden,
                )
            },
            "qkv_gemm",
        )?;
        cuda::check(
            // SAFETY: the fused `QK` norm plus `RoPE` rewrites `qkv_buf` in place at the sequence
            // positions, reading the layer's `128` element `q`/`k` norms and the cos/sin tables.
            unsafe {
                cuda::embed_qkv_qk_norm_rope_bf16(
                    self.qkv_buf.as_mut_ptr(),
                    layer.q_norm.as_ptr(),
                    layer.k_norm.as_ptr(),
                    self.cos_tab.as_ptr(),
                    self.sin_tab.as_ptr(),
                    dim.tokens,
                    shape_i32(NUM_Q_HEADS),
                    shape_i32(NUM_KV_HEADS),
                    shape_i32(HEAD_DIM),
                    RMS_NORM_EPS,
                    s.raw(),
                )
            },
            "qk_norm_rope",
        )?;
        Ok(())
    }

    /// Runs the layer's causal `GQA` attention, its output projection, and the fused residual add.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA/cuBLAS error of the attention kernel, the projection, and the add.
    fn forward_attention(&mut self, layer_idx: usize, dim: EmbedDims) -> Result<()> {
        let s = &self.stream;
        let cb = self.cublas.raw();

        let layer = &self.layers[layer_idx];
        cuda::check(
            // SAFETY: causal `GQA` reads the normed `qkv_buf [tokens x 6144]` and writes
            // `attn_out [tokens x 4096]`; both are live `DeviceBuf`s of exactly those lengths.
            unsafe {
                cuda::embed_gqa_causal_attn_bf16(
                    self.qkv_buf.as_ptr(),
                    self.attn_out.as_mut_ptr(),
                    dim.tokens,
                    shape_i32(NUM_Q_HEADS),
                    shape_i32(NUM_KV_HEADS),
                    shape_i32(HEAD_DIM),
                    s.raw(),
                )
            },
            "gqa_attn",
        )?;
        cuda::check(
            // SAFETY: `attn_out [tokens x 4096]` times the layer's `o_proj [4096 x 4096]` into
            // `o_out [tokens x 4096]`; the shapes are the layer's own weights.
            unsafe {
                cuda::embed_gemm_bf16(
                    cb,
                    self.attn_out.as_ptr(),
                    layer.o_proj.as_ptr(),
                    self.o_out.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    dim.hidden,
                )
            },
            "o_proj",
        )?;
        cuda::check(
            // SAFETY: the residual add reads `o_out` and rewrites `h_buf`, both `tokens x 4096`
            // element live allocations of the same length.
            unsafe {
                cuda::embed_residual_add_bf16(
                    self.h_buf.as_mut_ptr(),
                    self.o_out.as_ptr(),
                    dim.elements,
                    s.raw(),
                )
            },
            "attn_res",
        )?;
        Ok(())
    }

    /// Runs the layer's post-attention norm, the fused `w13` projection, and the `SwiGLU` split.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA/cuBLAS error of the norm, the projection, and the split.
    fn forward_mlp_norm(&mut self, layer_idx: usize, dim: EmbedDims) -> Result<()> {
        let s = &self.stream;
        let cb = self.cublas.raw();

        let layer = &self.layers[layer_idx];

        cuda::check(
            // SAFETY: the post-attention norm reads `h_buf [tokens x 4096]` and the layer's `4096`
            // element post norm, writing `norm_buf [tokens x 4096]`.
            unsafe {
                cuda::embed_rmsnorm_bf16(
                    self.h_buf.as_ptr(),
                    layer.post_norm.as_ptr(),
                    self.norm_buf.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    RMS_NORM_EPS,
                    s.raw(),
                )
            },
            "post_rmsnorm",
        )?;
        cuda::check(
            // SAFETY: `norm_buf [tokens x 4096]` times the layer's `w13_proj [24576 x 4096]` into
            // `gate_up [tokens x 24576]`; the shapes are the layer's own weights.
            unsafe {
                cuda::embed_gemm_bf16(
                    cb,
                    self.norm_buf.as_ptr(),
                    layer.w13_proj.as_ptr(),
                    self.gate_up.as_mut_ptr(),
                    dim.tokens,
                    2 * dim.inter,
                    dim.hidden,
                )
            },
            "w13_gemm",
        )?;
        cuda::check(
            // SAFETY: the packed `SwiGLU` reads `gate_up [tokens x 24576]` and writes
            // `swiglu_out [tokens x 12288]`; both are live `DeviceBuf`s of those lengths.
            unsafe {
                cuda::embed_swiglu_packed_bf16(
                    self.gate_up.as_ptr(),
                    self.swiglu_out.as_mut_ptr(),
                    dim.tokens,
                    dim.inter,
                    s.raw(),
                )
            },
            "swiglu",
        )?;
        Ok(())
    }

    /// Runs the layer's `down` projection and its fused residual add.
    ///
    /// # Errors
    ///
    /// Propagates every CUDA/cuBLAS error of the down projection and the add.
    fn forward_mlp_tale(&mut self, layer_idx: usize, dim: EmbedDims) -> Result<()> {
        let s = &self.stream;
        let cb = self.cublas.raw();

        let layer = &self.layers[layer_idx];
        cuda::check(
            // SAFETY: `swiglu_out [tokens x 12288]` times the layer's `down_proj [4096 x 12288]` into
            // `o_out [tokens x 4096]`; the shapes are the layer's own weights.
            unsafe {
                cuda::embed_gemm_bf16(
                    cb,
                    self.swiglu_out.as_ptr(),
                    layer.down_proj.as_ptr(),
                    self.o_out.as_mut_ptr(),
                    dim.tokens,
                    dim.hidden,
                    dim.inter,
                )
            },
            "down_proj",
        )?;
        cuda::check(
            // SAFETY: the residual add reads `o_out` and rewrites `h_buf`, both `tokens x 4096`
            // element live allocations of the same length.
            unsafe {
                cuda::embed_residual_add_bf16(
                    self.h_buf.as_mut_ptr(),
                    self.o_out.as_ptr(),
                    dim.elements,
                    s.raw(),
                )
            },
            "mlp_res",
        )?;
        Ok(())
    }


}

#[expect(
    clippy::exhaustive_enums,
    reason = "the embedding server must name every backend it can be started with, so an unhandled future variant has to be a compile error"
)]
#[derive(Debug)]
/// The embedding backends the server can be started with.
pub enum EmbedBackend {
/// The real RTX PRO 2000 SM 12.0 BF16 engine.
    Gpu(Box<Qwen3EmbedGpu>),
/// The deterministic CPU mock used by the HTTP and TLA+ conform tests.
    Mock,
}

impl EmbedBackend {
/// Identifier the `/health` and reciept surfaces report for this backend.
    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Gpu(_) => "rtx2000_sm120a_bf16",
            Self::Mock => "mock_cpu",
        }
    }

/// Embedds one text through whichever backend this server was started with.
///
/// # Errors
///
/// Propagates every error of the selected backend's own embedding pass.
    pub fn embed_one(&mut self, text: &str, dimensions: Option<usize>) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::Gpu(g) => g.embed_one(text, dimensions),
            Self::Mock => {
                let dim = dimensions.unwrap_or(HIDDEN_SIZE).clamp(32, HIDDEN_SIZE);
                let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
                for b in text.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                }
                let mut v = Vec::with_capacity(dim);
                let mut norm_sq = 0.0f64;
                for _ in 0..dim {
                    h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = h;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let f = (hash_f32(z >> 40) / hash_denom_f32(1u32 << 24)) * 2.0 - 1.0;
                    norm_sq += f64::from(f) * f64::from(f);
                    v.push(f);
                }
                let inv = inv_f32(1.0 / norm_sq.sqrt().max(1e-12));
                for x in &mut v {
                    *x *= inv;
                }
                Ok((v, text.split_whitespace().count().max(1)))
            }
        }
    }
}

/// Kernel shape dims of one embedding prefill, derived once per request.
#[derive(Debug, Clone, Copy)]
struct EmbedDims {
    /// Tokens in the sequence (EOS included).
    tokens: i32,
    /// Hidden width of the Qwen3 backbone.
    hidden: i32,
    /// MLP intermediate width.
    inter: i32,
    /// Concatenated `qkv` projection width.
    qkv: i32,
    /// Elements in one residual add (`tokens x hidden`).
    elements: usize,
}