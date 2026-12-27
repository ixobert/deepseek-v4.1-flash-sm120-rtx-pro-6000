use crate::nums::{count_i32, dim_i16, size_f32};

use super::{
    CudaStream, EXP_STRIDE, EXP_W1_OFF, EXP_W1_SC_OFF, EXP_W2_OFF, EXP_W2_SC_OFF, EXP_W3_OFF,
    EXP_W3_SC_OFF, Gb300ModelRunner, KvDtype, Result, WINDOW_RING_CAP, check_cuda, ds41, ffi,
};

/// Opt-in A/B knob (`DS_DECODE_FFN_AR_F32=1`, default `false`) that routes decode routed-MoE
/// `AllReduce` through exact FP32 (`ds_p2p_allreduce_f32_moe_partials` / `ds_p2p_allreduce_f32`)
/// instead of rounding per-rank FFN sums to BF16 before P2P reduction (M2).
#[inline]
fn decode_ffn_ar_f32() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DS_DECODE_FFN_AR_F32")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
    })
}

impl Gb300ModelRunner {
    /// Record the pre-MoE portion of layer `lid` (static pointers -> 100% CUDA Graph capturable!).
    /// When `real_kv == true`, executes exact DeepSeek-V4.1 Engram (L1/L14), dual `RoPE` (10k SW / 160k `YaRN`),
    /// per-sequence sliding-window KV scatter, 4-source Compressor, 8-source Lightning Indexer, and dual-KV MLA!
    /// When `self.tp.world_size > 1`, FFN partials (`sub_out`, `moe_w2_partial_f32`, `sub_out_f32`) remain
    /// unreduced upon return until `record_layer_post_moe*` reduces them across ranks.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn record_layer_pre_moe(&self, lid: usize, b: usize, real_kv: bool, stream: &CudaStream) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let local_heads = ds41::NUM_ATTENTION_HEADS / self.tp.world_size;
        let local_o_groups = ds41::O_GROUPS / self.tp.world_size;
        let s = stream.raw();
        let layer = &self.layers[lid];

        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();

        if lid == 0 {
            if real_kv {
                self.scratch.stage_real_step_meta_to_dev(b, stream)?;
            } else {
                self.scratch.stage_step_meta_to_dev(b, stream)?;
            }
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        self.scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            self.scratch.d_token_ids_dev.as_ptr(),
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            }
        }

        // 0. DeepSeek-V4.1 Engram n-gram gating at layers 1 & 14 (0 HBM for 189 GiB Grace mmap tables!)
        if real_kv
            && let Some(ref eng) = layer.engram {
                if self.engram_table_ptrs.is_some() {
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_wait_uva_flag_u32(
                                self.scratch.d_engram_ready.as_ptr().add(eng.layer_hash_idx),
                                self.scratch.d_engram_expected.as_ptr(),
                                s,
                            )
                        },
                        "engram_wait_uva_flag",
                    )?;
                }
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        let eng_ptr = self.scratch.engram_emb_ptr(eng.layer_hash_idx, self.engram_gpu_active);
                        if b == 1 {
                            ffi::ds_fp8_block32_gemm_bf16(
                                eng_ptr,
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale.as_ptr(),
                                self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        } else {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                eng_ptr,
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        }
                    },
                    "engram_wkv",
                )?;
                if self.engram_wkv_sharded {
                    check_cuda(
                        // SAFETY: `h_a`, `engram_kv_proj`, `q_weight`, `k_weight`, and `d_token_ids`
                        // are live device buffers sized for `b` on stream `s`, with `engram.wkv`
                        // block-row-sharded across all 4 TP ranks.
                        unsafe {
                            ffi::ds_p2p_engram_gate_sharded_bf16(
                                count_i32(self.tp.rank),
                                h_a,
                                self.scratch.engram_kv_proj.as_ptr(),
                                eng.q_weight.as_ptr(),
                                eng.k_weight.as_ptr(),
                                self.scratch.d_token_ids_dev.as_ptr(),
                                ds41::IMAGE_TOKEN_ID,
                                count_i32(b),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "engram_gate_sharded",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_engram_gate_masked_bf16(
                                h_a,
                                self.scratch.engram_kv_proj.as_ptr(),
                                eng.q_weight.as_ptr(),
                                eng.k_weight.as_ptr(),
                                self.scratch.d_token_ids_dev.as_ptr(),
                                ds41::IMAGE_TOKEN_ID,
                                count_i32(b),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "engram_gate",
                    )?;
                }
            }

        // 0b. Extract DSpark target hidden h.mean(dim=2) right before layers 37, 38, 39!
        if real_kv
            && let Some(ref dsp) = self.dspark
                && (37..=39).contains(&lid) {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_extract_hc_mean_bf16(
                                h_a,
                                dsp.main_hidden.as_ptr().cast_mut(),
                                count_i32(lid - 37),
                                3,
                                count_i32(b),
                                d,
                                hc,
                                s,
                            )
                        },
                        "dspark_extract_hc_mean",
                    )?;
                }

        // 1. Fused hc_pre + attn_norm (skipped when already cross-layer fused into previous layer's hc_post_ffn!).
        let attn_norm_prefused = lid > 0 && !(real_kv && layer.engram.is_some());
        if !attn_norm_prefused {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if b >= 2 {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "hc_pre_attn_norm",
            )?;
        }

        // 2. ONE contention-free stacked wq_a_kv [1792, 5120] GEMM (B=1: 160t FP8 ~4.8us; B>=2: pre-quantized cuBLASLt!),
        //    then FORK aux_stream for fused 1.4us kv_norm+rope+write (ev_join_kv) + hc_attn_mixes behind MLA+wo_a+wo_b!
        let win_layer_off = lid * self.scratch.max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if real_kv && layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_wqa_160t_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                }
            },
            "wq_a_kv",
        )?;
        self.ev_fork_attn.record(stream)?;
        self.ev_fork_attn.wait_on(&self.aux_stream)?;
        if real_kv {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_bf16(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids_dev.as_ptr(),
                        self.scratch.d_seq_slots_dev.as_ptr(),
                        self.scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "kv_norm_rope_scatter_aux",
            )?;
            // Run Compressor + Indexer K-append + weights_proj on aux_stream (workspace[1]) CONCURRENTLY
            // with q_norm + wq_b + indexer_wq_b + indexer_rope_q on main_stream (workspace[0])!
            if let Some(ref idx) = layer.indexer {
                if let Some(ref comp) = layer.compressor {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                comp.wkv.as_ptr(),
                                self.scratch.comp_kv_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                d,
                                self.aux_stream.raw(),
                            )
                        },
                        "comp_wkv_aux",
                    )?;
                    let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    self.scratch.h_norm.as_ptr(),
                                    wg.as_ptr(),
                                    self.scratch.comp_sc_f32.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    self.aux_stream.raw(),
                                )
                            },
                            "comp_wgate_aux",
                        )?;
                        (
                            self.scratch.comp_sc_f32.as_ptr(),
                            self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                            self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                        )
                    } else {
                        (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_compressor_pool_norm_bf16(
                                self.scratch.comp_kv_f32.as_ptr(),
                                sc_ptr,
                                comp.norm.as_ptr(),
                                kv_st_ptr,
                                sc_st_ptr,
                                self.scratch.d_pos_ids_dev.as_ptr(),
                                self.scratch.d_seq_slots_dev.as_ptr(),
                                self.scratch.comp_latent.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(comp.ratio),
                                ds41::RMS_NORM_EPS,
                                self.aux_stream.raw(),
                            )
                        },
                        "compressor_pool_norm_aux",
                    )?;
                    let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                    let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.comp_latent.as_ptr(),
                                wk.as_ptr(),
                                self.scratch.idx_k_raw_f32.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::HEAD_DIM),
                                self.aux_stream.raw(),
                            )
                        },
                        "indexer_wk_aux",
                    )?;
                    check_cuda(
                        match self.scratch.kv_dtype {
                            KvDtype::Bf16 => {
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                        self.scratch.idx_k_raw_f32.as_ptr(),
                                        kn.as_ptr(),
                                        self.scratch.comp_latent.as_ptr(),
                                        rope_ptr,
                                        self.scratch.d_pos_ids_dev.as_ptr(),
                                        self.scratch.d_seq_slots_dev.as_ptr(),
                                        self.scratch.index_k[comp.kv_src_idx].as_ptr().cast_mut(),
                                        self.scratch.compress_kv[comp.kv_src_idx].as_ptr().cast_mut(),
                                        count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                        count_i32(b),
                                        count_i32(comp.ratio),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        ds41::RMS_NORM_EPS,
                                        self.aux_stream.raw(),
                                    )
                                }
                            }
                            KvDtype::Fp4 => {
                                // SAFETY: all FP4/SF UVM slabs were allocated for `kv_dtype == Fp4` with
                                // `[max_kv_slots, max_comp_len]` positions and outlive `self.aux_stream`.
                                unsafe {
                                    ffi::ds_indexer_append_k_and_rope_latent_fp4(
                                        self.scratch.idx_k_raw_f32.as_ptr(),
                                        kn.as_ptr(),
                                        self.scratch.comp_latent.as_ptr(),
                                        rope_ptr,
                                        self.scratch.d_pos_ids_dev.as_ptr(),
                                        self.scratch.d_seq_slots_dev.as_ptr(),
                                        self.scratch.index_k_fp4[comp.kv_src_idx].as_ptr().cast_mut(),
                                        self.scratch.index_k_sf[comp.kv_src_idx].as_ptr().cast_mut(),
                                        self.scratch.compress_kv_fp4[comp.kv_src_idx]
                                            .as_ptr()
                                            .cast_mut(),
                                        self.scratch.compress_kv_sf[comp.kv_src_idx]
                                            .as_ptr()
                                            .cast_mut(),
                                        count_i32(b),
                                        count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                        count_i32(comp.ratio),
                                        count_i32(ds41::HEAD_DIM),
                                        count_i32(ds41::INDEX_HEAD_DIM),
                                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                                        ds41::RMS_NORM_EPS,
                                        self.aux_stream.raw(),
                                    )
                                }
                            }
                        },
                        "indexer_append_k_and_rope_latent_aux",
                    )?;
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            idx.weights_proj.as_ptr(),
                            self.scratch.idx_w_f32.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::INDEX_N_HEADS),
                            d,
                            self.aux_stream.raw(),
                        )
                    },
                    "indexer_weights_proj_aux",
                )?;
            }
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids_dev.as_ptr(),
                        self.scratch.kv_cur.as_ptr().cast_mut(),
                        self.scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "kv_norm_rope_write_aux",
            )?;
        }
        self.ev_join_kv.record(&self.aux_stream)?;

        // 3. Q projection + (when real_kv) Lightning Indexer (100% bit-exact BF16 qr_norm, reusing MXFP8 quant!).
        if real_kv && let Some(idx) = layer.indexer.as_ref() {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_rmsnorm_strided_bf16(
                        self.scratch.qr.as_ptr(),
                        qr_kv_stride,
                        layer.q_norm.as_ptr(),
                        self.scratch.qr_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::Q_LORA_RANK),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "q_norm_strided",
            )?;
            if b == 1 {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            s,
                        )
                    },
                    "wq_b_post_qnorm",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_fp8_block32_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            s,
                        )
                    },
                    "indexer_wq_b",
                )?;
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            self.scratch.qr_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            s,
                        )
                    },
                    "wq_b_post_qnorm",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            idx.wq_b.weight.as_ptr(),
                            idx.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(idx.wq_b.n),
                            count_i32(idx.wq_b.k),
                            s,
                        )
                    },
                    "indexer_wq_b_prequant",
                )?;
            }
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_rope_bf16(
                        self.scratch.idx_q_bf16.as_ptr().cast_mut(),
                        rope_ptr,
                        self.scratch.d_pos_ids_dev.as_ptr(),
                        count_i32(b),
                        count_i32(ds41::INDEX_N_HEADS),
                        count_i32(ds41::INDEX_HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        0,
                        s,
                    )
                },
                "indexer_rope_q",
            )?;
            // Join aux_stream (kv_norm_rope_scatter + compressor + indexer_append_k + weights_proj) before scoring!
            self.ev_join_kv.wait_on(stream)?;
            let cand_mode = match lid {
                ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                l if l > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                _ => 0,
            };            let max_cand_blocks = self
                .scratch
                .max_seq_len
                .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
            check_cuda(
                match self.scratch.kv_dtype {
                    KvDtype::Bf16 => {
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_indexer_score_topk_candidates_ring_bf16(
                                self.scratch.idx_q_bf16.as_ptr(),
                                self.scratch.idx_w_f32.as_ptr(),
                                self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                                self.scratch.d_pos_ids_dev.as_ptr(),
                                self.scratch.d_seq_slots_dev.as_ptr(),
                                self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                self.scratch.cand_blocks.as_ptr().cast_mut(),
                                self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(ds41::INDEX_TOPK),
                                count_i32(idx.ratio),
                                count_i32(self.scratch.compress_max_lens[idx.kv_src_idx]),
                                count_i32(max_cand_blocks),
                                count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                cand_mode,
                                count_i32(ds41::INDEX_N_HEADS),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                s,
                            )
                        }
                    }
                    KvDtype::Fp4 => {
                        // SAFETY: `index_k_fp4`/`index_k_sf` and scratch slabs are live and sized for
                        // `max_kv_slots` / `max_comp_len`, queued on `s`.
                        unsafe {
                            ffi::ds_indexer_score_topk_candidates_ring_mxfp4(
                                self.scratch.idx_q_bf16.as_ptr(),
                                self.scratch.idx_w_f32.as_ptr(),
                                self.scratch.index_k_fp4[idx.kv_src_idx].as_ptr(),
                                self.scratch.index_k_sf[idx.kv_src_idx].as_ptr(),
                                self.scratch.d_pos_ids_dev.as_ptr(),
                                self.scratch.d_seq_slots_dev.as_ptr(),
                                self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                self.scratch.cand_blocks.as_ptr().cast_mut(),
                                self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(ds41::INDEX_TOPK),
                                count_i32(idx.ratio),
                                count_i32(self.scratch.compress_max_lens[idx.kv_src_idx]),
                                count_i32(max_cand_blocks),
                                count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                cand_mode,
                                count_i32(ds41::INDEX_N_HEADS),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                s,
                            )
                        }
                    }
                },
                "indexer_score_topk_candidates",
            )?;
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if b == 1 {
                        ffi::ds_rmsnorm_fp8_block32_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                            self.scratch.qr.as_ptr(),
                            qr_kv_stride,
                            layer.q_norm.as_ptr(),
                            layer.wq_b.weight.as_ptr(),
                            layer.wq_b.scale_swizzled.as_ptr(),
                            self.scratch.q.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(layer.wq_b.n),
                            count_i32(layer.wq_b.k),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "q_norm_wq_b",
            )?;
            if real_kv && layer.compress_ratio == 0 {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_build_window_topk_idxs_ring(
                            self.scratch.d_pos_ids_dev.as_ptr(),
                            self.scratch.d_active_topk_idxs.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "build_window_topk_idxs",
                )?;
            }
            // Wait ONLY for kv_ring_write (already finished!) before fused RoPE+MLA+invRoPE+direct MXFP8!
            self.ev_join_kv.wait_on(stream)?;
        }

        // Record fork BEFORE launching MLA, then launch critical-path MLA FIRST on HIGH-priority stream
        // before queuing low-priority hc_attn_mixes_aux so aux_stream NEVER preempts MLA!
        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(&self.aux_stream)?;
        if real_kv {
            match self.scratch.kv_dtype {
                KvDtype::Bf16 => {
                    let (comp_ptr, max_comp, topk) = if let Some(src) = layer.kv_src_idx {
                        (
                            self.scratch.compress_kv[src].as_ptr(),
                            count_i32(self.scratch.compress_max_lens[src]),
                            count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                        )
                    } else {
                        (std::ptr::null(), 0, count_i32(ds41::SLIDING_WINDOW))
                    };
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            if b == 1 {
                                ffi::ds_sparse_mla_attn_rope_dual_bf16(
                                    self.scratch.q.as_ptr(),
                                    self.scratch.window_kv.as_ptr().add(win_layer_off),
                                    comp_ptr,
                                    self.scratch.d_seq_slots_dev.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    self.scratch.d_active_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    self.scratch.d_pos_ids_dev.as_ptr(),
                                    self.scratch.attn_out.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(WINDOW_RING_CAP),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            } else {
                                ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                                    self.scratch.q.as_ptr(),
                                    self.scratch.window_kv.as_ptr().add(win_layer_off),
                                    comp_ptr,
                                    self.scratch.d_seq_slots_dev.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    self.scratch.d_active_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    self.scratch.d_pos_ids_dev.as_ptr(),
                                    count_i32(b),
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(local_o_groups),
                                    count_i32(WINDOW_RING_CAP),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        },
                        "sparse_mla_attn_rope_dual",
                    )?;
                }
                KvDtype::Fp4 => {
                    let (comp_fp4_ptr, comp_sf_ptr, max_comp, topk) =
                        if let Some(src) = layer.kv_src_idx {
                            (
                                self.scratch.compress_kv_fp4[src].as_ptr(),
                                self.scratch.compress_kv_sf[src].as_ptr(),
                                count_i32(self.scratch.compress_max_lens[src]),
                                count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                            )
                        } else {
                            (
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                                count_i32(ds41::SLIDING_WINDOW),
                            )
                        };
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the window slab offset and launches dual NVFP4 MLA on the same stream"
                        )]
                        // SAFETY: window_kv, compress_kv_{fp4,sf} (or null when `kv_src_idx.is_none()`),
                        // and scratch buffers are live and sized for this step on `s`.
                        unsafe {
                            if b == 1 {
                                ffi::ds_sparse_mla_attn_rope_dual_nvfp4_bf16(
                                    self.scratch.q.as_ptr(),
                                    self.scratch.window_kv.as_ptr().add(win_layer_off),
                                    comp_fp4_ptr,
                                    comp_sf_ptr,
                                    self.scratch.d_seq_slots_dev.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    self.scratch.d_active_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    self.scratch.d_pos_ids_dev.as_ptr(),
                                    self.scratch.attn_out.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(WINDOW_RING_CAP),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            } else {
                                ffi::ds_sparse_mla_attn_rope_dual_nvfp4_mxfp8(
                                    self.scratch.q.as_ptr(),
                                    self.scratch.window_kv.as_ptr().add(win_layer_off),
                                    comp_fp4_ptr,
                                    comp_sf_ptr,
                                    self.scratch.d_seq_slots_dev.as_ptr(),
                                    layer.attn_sink.as_ptr(),
                                    self.scratch.d_active_topk_idxs.as_ptr(),
                                    rope_ptr,
                                    self.scratch.d_pos_ids_dev.as_ptr(),
                                    count_i32(b),
                                    count_i32(local_heads),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    count_i32(local_o_groups),
                                    count_i32(WINDOW_RING_CAP),
                                    max_comp,
                                    topk,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    s,
                                )
                            }
                        },
                        "sparse_mla_attn_rope_dual_nvfp4",
                    )?;
                }
            }
        } else {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_mxfp8(
                        self.scratch.q.as_ptr(),
                        self.scratch.window_kv.as_ptr().add(win_layer_off),
                        layer.attn_sink.as_ptr(),
                        self.scratch.d_win_idxs.as_ptr(),
                        rope_ptr,
                        self.scratch.d_pos_ids_dev.as_ptr(),
                        count_i32(b),
                        count_i32(local_heads),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(local_o_groups),
                        8,
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "sparse_mla_attn_rope_mxfp8",
            )?;
        }
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b <= 64 {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_hc_mixes_sinkhorn_bf16(
                        h_a,
                        layer.hc_attn_fn.as_ptr(),
                        layer.hc_attn_scale.as_ptr(),
                        layer.hc_attn_base.as_ptr(),
                        pm_b,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(b),
                        d,
                        hc,
                        count_i32(ds41::HC_SINKHORN_ITERS),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                }
            },
            "hc_attn_mixes_aux",
        )?;
        self.ev_join_attn.record(&self.aux_stream)?;
        // ONE-CALL grouped_wo_a: zero-barrier SM103 FP8 GEMV at B=1 (zero act_quant!), cuBLASLt MXFP8 at B>=2!
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 && real_kv {
                    ffi::ds_grouped_wo_a_fp8_bf16(
                        self.scratch.attn_out.as_ptr(),
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(local_o_groups),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(local_heads * ds41::HEAD_DIM / local_o_groups),
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        layer.wo_a.weight.as_ptr(),
                        layer.wo_a.scale_swizzled.as_ptr(),
                        self.scratch.o_lora.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(local_o_groups),
                        count_i32(ds41::O_LORA_RANK),
                        count_i32(local_heads * ds41::HEAD_DIM / local_o_groups),
                        s,
                    )
                }
            },
            "grouped_wo_a",
        )?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        self.scratch.o_lora.as_ptr(),
                        layer.wo_b.weight.as_ptr(),
                        layer.wo_b.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wo_b.n),
                        count_i32(layer.wo_b.k),
                        s,
                    )
                }
            },
            "wo_b",
        )?;
        let n_loaded = count_i32(layer.n_routed_experts);
        let use_router_hc_mega = b <= 64 && n_loaded == count_i32(ds41::N_ROUTED_EXPERTS);

        // 4+5. Fused P2P AllReduce + hc_post_attn + hc_pre_ffn_norm on TP=4 when use_router_hc_mega
        // (eliminates 40 launches + 40x sub_out GDDR7 write+read round-trips per step!).
        if self.tp.world_size == 4 && use_router_hc_mega && (1..=64).contains(&b) {
            // Wait for hc_attn_mixes (finished ~28us ago!) before fused P2P AllReduce + hc_post_attn.
            self.ev_join_attn.wait_on(stream)?;
            check_cuda(
                // SAFETY: `sub_out` holds `[b, HIDDEN_SIZE]` BF16 local partials on each TP=4 rank;
                // fuses P2P AllReduce + `hc_post_attn` + `hc_pre_ffn_norm` directly in registers.
                unsafe {
                    ffi::ds_p2p_allreduce_bf16_hc_post_pre_rmsnorm_5120(
                        count_i32(self.tp.rank),
                        self.scratch.sub_out.as_ptr(),
                        h_a,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_b,
                        pm_b,
                        layer.ffn_norm.as_ptr(),
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        if b >= 2 { 3 } else { 0 },
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "tp_allreduce_hc_post_attn_pre_ffn_norm",
            )?;
        } else {
            if self.tp.world_size > 1 {
                check_cuda(
                    // SAFETY: `sub_out` holds `b * HIDDEN_SIZE` BF16 partial outputs on each TP rank.
                    unsafe {
                        ffi::ds_p2p_allreduce_bf16(
                            count_i32(self.tp.rank),
                            self.scratch.sub_out.as_ptr(),
                            std::ptr::null(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            count_i32(b * ds41::HIDDEN_SIZE),
                            s,
                        )
                    },
                    "tp_allreduce_attn",
                )?;
            }

            // Wait for hc_attn_mixes (finished ~28us ago!) before hc_post_attn
            self.ev_join_attn.wait_on(stream)?;

            // 4+5. Fused hc_post_attn + hc_pre_ffn_norm when use_router_hc_mega (saves 40 launches + 40x 40KB*B round-trips!)
            if use_router_hc_mega {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            self.scratch.sub_out.as_ptr(),
                            std::ptr::null_mut(),
                            h_a,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_b,
                            pm_b,
                            layer.ffn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            0,
                            0,
                            if b >= 2 { 3 } else { 0 },
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "hc_post_attn_pre_ffn_norm",
                )?;
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_bf16(
                            self.scratch.sub_out.as_ptr(),
                            h_a,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_b,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "hc_post_attn",
                )?;
                self.ev_fork_ffn.record(stream)?;
                self.ev_fork_ffn.wait_on(&self.aux_stream)?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        if (2..=16).contains(&b) {
                            ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                                h_b,
                                pm_b,
                                layer.ffn_norm.as_ptr(),
                                self.scratch.h_norm.as_ptr().cast_mut(),
                                count_i32(b),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        } else {
                            ffi::ds_hc_pre_rmsnorm_bf16(
                                h_b,
                                pm_b,
                                layer.ffn_norm.as_ptr(),
                                self.scratch.h_norm.as_ptr().cast_mut(),
                                count_i32(b),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        }
                    },
                    "hc_pre_ffn_norm",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_b,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a,
                            self.scratch.post_mix.as_ptr().cast_mut(),
                            self.scratch.comb_mix.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            self.aux_stream.raw(),
                        )
                    },
                    "hc_ffn_mixes_aux",
                )?;
            }
        }

        self.ev_fork_shared.record(stream)?;
        self.ev_fork_shared.wait_on(&self.aux_stream)?;

        if use_router_hc_mega {
            // Launch router-only (384 CTAs, h_b_hc=null) on high-priority main stream so MoE starts ~5-11us earlier,
            // while hc_ffn_mixes_sinkhorn (200 CTAs) runs completely hidden on aux_stream behind MoE w13+w2!
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    let track_uva = !self.tp_sharded_moe && self.loaded_uva_experts > 0;
                    let miss_ptr = if track_uva {
                        self.scratch.d_layer_uva_miss.as_ptr().cast_mut().add(lid * 8)
                    } else {
                        std::ptr::null_mut()
                    };
                    let used_ptr = if track_uva {
                        self.scratch.d_layer_used_mask.as_ptr().cast_mut().add(lid * 6)
                    } else {
                        std::ptr::null_mut()
                    };
                    ffi::ds_ffn_router_hc_megakernel(
                        self.scratch.h_norm.as_ptr(),
                        layer.gate_weight.as_ptr(),
                        layer.gate_bias.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        miss_ptr,
                        used_ptr,
                        self.scratch.gate_logits.as_ptr().cast_mut(),
                        self.scratch.moe_weights.as_ptr().cast_mut(),
                        self.scratch.moe_indices.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        count_i32(lid),
                        count_i32(b),
                        ds41::ROUTED_SCALING_FACTOR,
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        s,
                    )
                },
                "ffn_router_only_megakernel",
            )?;
        }

        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the two GEMM launchers of this pair share one argument stagere and stay in one block so their stream order is visible"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                } else if use_router_hc_mega {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        self.scratch.h_norm.as_ptr(),
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_w13_aux",
        )?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 {
                    ffi::ds_swiglu_stacked_bf16(
                        self.scratch.ffn_gate.as_ptr(),
                        self.scratch.ffn_act.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_swiglu_aux",
        )?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_block32_gemm_bf16(
                        self.scratch.ffn_act.as_ptr(),
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                }
            },
            "shared_w2_aux",
        )?;
        if use_router_hc_mega {
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                        h_b,
                        layer.hc_ffn_fn.as_ptr(),
                        layer.hc_ffn_scale.as_ptr(),
                        layer.hc_ffn_base.as_ptr(),
                        pm_a,
                        self.scratch.post_mix.as_ptr().cast_mut(),
                        self.scratch.comb_mix.as_ptr().cast_mut(),
                        count_i32(lid),
                        count_i32(b),
                        ds41::RMS_NORM_EPS,
                        ds41::HC_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "hc_ffn_mixes_aux",
            )?;
        }
        self.ev_join_ffn.record(&self.aux_stream)?;

        if !use_router_hc_mega {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if b <= 8 {
                        ffi::ds_bf16_gate_coop_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    }
                },
                "moe_gate_proj",
            )?;
            if (2..=16).contains(&b) {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        let miss_ptr = if !self.tp_sharded_moe && self.loaded_uva_experts > 0 {
                            self.scratch.d_layer_uva_miss.as_ptr().cast_mut().add(lid * 8)
                        } else {
                            std::ptr::null_mut()
                        };
                        ffi::ds_moe_gate_topk_and_group(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr().cast(),
                            layer.expert_hbm_mask.as_ptr(),
                            miss_ptr,
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            n_loaded,
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk_and_group",
                )?;
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "moe_gate_topk",
                )?;
            }
        }
        // On TP>1 (both TP=4 sharded MoE `<= 384` groups and EP=4 fit cleanly inside
        // `DS_MOE_GROUP_WS_STRIDE = 384`), zero-atomic direct partials (`bf_stream` + fused
        // `ds_p2p_allreduce_bf16_moe_partials*`) are lossless and faster across all `b <= 64`; on TP=1
        // keep `b <= 16` so `m * 6 <= 96 <= 128`.
        let use_direct_partials = b <= 16 || (self.tp.world_size > 1 && b <= 64);
        if self.tp.world_size > 1 && !use_direct_partials {
            check_cuda(
                // SAFETY: zeroing live `sub_out_f32` range on `stream` before EP-rank accumulation.
                unsafe {
                    ffi::ds_cuda_memset_async(
                        self.scratch.sub_out_f32.as_ptr().cast_mut().cast(),
                        0,
                        b * ds41::HIDDEN_SIZE * std::mem::size_of::<f32>(),
                        s,
                    )
                },
                "tp_zero_sub_out_f32",
            )?;
        }
        check_cuda(
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                let (moe_sub_f32, moe_part_f32) = (
                    if use_direct_partials {
                        std::ptr::null_mut()
                    } else {
                        self.scratch.sub_out_f32.as_ptr().cast_mut()
                    },
                    self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                );
                let pre_grouped = use_router_hc_mega && b >= 2;
                let moe_max_exp = if pre_grouped && self.tp.world_size > 1 && !self.tp_sharded_moe {
                    n_loaded / count_i32(self.tp.world_size)
                } else {
                    n_loaded
                };
                ffi::ds_moe_grouped_mxfp4_forward(
                    if pre_grouped { std::ptr::null() } else { self.scratch.h_norm.as_ptr() },
                    layer.expert_ptr_table.as_ptr(),
                    if pre_grouped { std::ptr::null() } else { self.scratch.moe_indices.as_ptr() },
                    self.scratch.moe_weights.as_ptr(),
                    self.scratch.moe_act.as_ptr().cast_mut(),
                    moe_sub_f32,
                    moe_part_f32,
                    self.scratch.moe_group_ws.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    count_i32(b),
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                    moe_max_exp,
                    d,
                    count_i32(self.moe_inter_local),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "moe_grouped_mxfp4_forward",
        )?;
        self.ev_join_ffn.wait_on(stream)?;
        Ok(())
    }

    /// Reports whether a `real_kv` decode/verify step of `b` tokens overlaps `DSpark` MTP KV
    /// seeding on `aux_stream` behind Layer 39's LM head (both eager and captured CUDA graphs).
    #[inline]
    pub(super) fn real_step_overlaps_dspark_seed(&self, b: usize) -> bool {
        self.dspark.is_some() && (1..=self.scratch.max_batch).contains(&b)
    }

    /// Record the post-MoE portion of layer `lid` (cross-layer fused P2P `AllReduce` + `hc_post` + `next_attn_norm` / `final_norm`!).
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    pub(super) fn record_layer_post_moe(&self, lid: usize, b: usize, real_kv: bool, stream: &CudaStream) -> Result<()> {
        self.record_layer_post_moe_opts(lid, b, real_kv, 0, stream)
    }

    /// Record the post-MoE portion of layer `lid`.
    /// `head_mode`: `0` = argmax, `1` = allgather + fused B=6 DSpark reject, `2` = allgather logits only.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn record_layer_post_moe_opts(
        &self,
        lid: usize,
        b: usize,
        real_kv: bool,
        head_mode: u8,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        let is_last = lid + 1 == self.layers.len();
        let fuse_next_attn = !(is_last || (real_kv && self.layers[lid + 1].engram.is_some()));
        let tp_ffn_ar_f32 = self.tp.world_size > 1 && decode_ffn_ar_f32();
        let use_direct_partials = b <= 16 || (self.tp.world_size > 1 && b <= 64);

        if self.tp.world_size == 4
            && !tp_ffn_ar_f32
            && use_direct_partials
            && (1..=64).contains(&b)
            && (is_last || fuse_next_attn)
        {
            let norm_w = if is_last {
                self.final_norm.as_ptr()
            } else {
                self.layers[lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if fuse_next_attn && b >= 2 { 2 } else { 0 };
            check_cuda(
                // SAFETY: fuses zero-atomic TP-sharded / EP-owned `moe_w2_partial_f32` + local TP=4 `shared_w2`
                // (`sub_out`) + P2P AllReduce + `hc_post_ffn` + next-layer/final `RMSNorm` in 1 launch.
                unsafe {
                    ffi::ds_p2p_allreduce_bf16_moe_partials_hc_post_pre_rmsnorm_5120(
                        count_i32(self.tp.rank),
                        self.scratch.sub_out.as_ptr(),
                        self.scratch.moe_w2_partial_f32.as_ptr(),
                        self.scratch.moe_indices.as_ptr(),
                        h_b,
                        self.scratch.post_mix.as_ptr(),
                        self.scratch.comb_mix.as_ptr(),
                        h_a,
                        pm_a,
                        norm_w,
                        self.scratch.h_norm.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        i32::from(self.tp_sharded_moe),
                        out_extra,
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "tp_allreduce_ffn_moe_partials_hc_post_pre_next_norm",
            )?;
        } else {
            if self.tp.world_size > 1 {
                if tp_ffn_ar_f32 {
                    if use_direct_partials {
                        check_cuda(
                            // SAFETY: reduces TP-sharded / EP-owned `moe_w2_partial_f32` across ranks in exact FP32
                            // into `scratch.sub_out_f32` (zero memsets, zero atomicAdd).
                            unsafe {
                                ffi::ds_p2p_allreduce_f32_moe_partials(
                                    count_i32(self.tp.rank),
                                    self.scratch.moe_w2_partial_f32.as_ptr(),
                                    self.scratch.moe_indices.as_ptr(),
                                    self.scratch.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(b),
                                    d,
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    i32::from(self.tp_sharded_moe),
                                    s,
                                )
                            },
                            "tp_allreduce_ffn_moe_partials_f32",
                        )?;
                    } else {
                        check_cuda(
                            // SAFETY: reduces local EP routed MoE `sub_out_f32` across ranks in exact FP32.
                            unsafe {
                                ffi::ds_p2p_allreduce_f32(
                                    count_i32(self.tp.rank),
                                    self.scratch.sub_out_f32.as_ptr(),
                                    self.scratch.sub_out_f32.as_ptr().cast_mut(),
                                    count_i32(b * ds41::HIDDEN_SIZE),
                                    s,
                                )
                            },
                            "tp_allreduce_ffn_moe_f32",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: reduces TP-sharded `shared_w2` (`sub_out`) across ranks;
                        // `ds_hc_post_*` below adds `sub_out + sub_out_f32` in FP32.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                count_i32(self.tp.rank),
                                self.scratch.sub_out.as_ptr(),
                                std::ptr::null(),
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                count_i32(b * ds41::HIDDEN_SIZE),
                                s,
                            )
                        },
                        "tp_allreduce_shared_ffn_bf16",
                    )?;
                } else if use_direct_partials {
                    check_cuda(
                        // SAFETY: fuses zero-atomic TP-sharded / EP-owned `moe_w2_partial_f32` + local `shared_w2`
                        // directly into the Ring-Bijection P2P AllReduce (0 memsets, 0 atomicAdd!).
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16_moe_partials(
                                count_i32(self.tp.rank),
                                self.scratch.sub_out.as_ptr(),
                                self.scratch.moe_w2_partial_f32.as_ptr(),
                                self.scratch.moe_indices.as_ptr(),
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                count_i32(b),
                                d,
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                i32::from(self.tp_sharded_moe),
                                s,
                            )
                        },
                        "tp_allreduce_ffn_moe_partials",
                    )?;
                } else {
                    check_cuda(
                        // SAFETY: combines local `shared_w2` (`sub_out`) + local EP routed MoE (`sub_out_f32`).
                        unsafe {
                            ffi::ds_add_f32_to_bf16_inplace(
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                self.scratch.sub_out_f32.as_ptr(),
                                count_i32(b * ds41::HIDDEN_SIZE),
                                s,
                            )
                        },
                        "tp_combine_shared_and_moe",
                    )?;
                    check_cuda(
                        // SAFETY: `sub_out` holds `b * HIDDEN_SIZE` BF16 partial FFN outputs on every rank.
                        unsafe {
                            ffi::ds_p2p_allreduce_bf16(
                                count_i32(self.tp.rank),
                                self.scratch.sub_out.as_ptr(),
                                std::ptr::null(),
                                self.scratch.sub_out.as_ptr().cast_mut(),
                                count_i32(b * ds41::HIDDEN_SIZE),
                                s,
                            )
                        },
                        "tp_allreduce_ffn",
                    )?;
                }
            }

            let (f32_ptr, add_mode, topk_p) = if tp_ffn_ar_f32 {
                (self.scratch.sub_out_f32.as_ptr().cast_mut(), 1, 0)
            } else if self.tp.world_size > 1 {
                (std::ptr::null_mut(), 0, 0)
            } else if b <= 16 {
                (
                    self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                    2,
                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                )
            } else {
                (self.scratch.sub_out_f32.as_ptr().cast_mut(), 1, 0)
            };

            if is_last || fuse_next_attn {
                let norm_w = if is_last {
                    self.final_norm.as_ptr()
                } else {
                    self.layers[lid + 1].attn_norm.as_ptr()
                };
                let out_extra = if fuse_next_attn && b >= 2 { 2 } else { 0 };
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            self.scratch.sub_out.as_ptr(),
                            f32_ptr,
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            pm_a,
                            norm_w,
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            add_mode,
                            topk_p,
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "hc_post_ffn_pre_next_norm",
                )?;
            } else {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        if self.tp.world_size > 1 && !tp_ffn_ar_f32 {
                            ffi::ds_hc_post_bf16(
                                self.scratch.sub_out.as_ptr(),
                                h_b,
                                self.scratch.post_mix.as_ptr(),
                                self.scratch.comb_mix.as_ptr(),
                                h_a,
                                count_i32(b),
                                d,
                                hc,
                                s,
                            )
                        } else if self.tp.world_size == 1 && b <= 16 {
                            ffi::ds_hc_post_add_moe_partials_batch_bf16(
                                self.scratch.sub_out.as_ptr(),
                                self.scratch.moe_w2_partial_f32.as_ptr(),
                                h_b,
                                self.scratch.post_mix.as_ptr(),
                                self.scratch.comb_mix.as_ptr(),
                                h_a,
                                count_i32(b),
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                d,
                                hc,
                                s,
                            )
                        } else {
                            ffi::ds_hc_post_add_f32_bf16(
                                self.scratch.sub_out.as_ptr(),
                                self.scratch.sub_out_f32.as_ptr().cast_mut(),
                                h_b,
                                self.scratch.post_mix.as_ptr(),
                                self.scratch.comb_mix.as_ptr(),
                                h_a,
                                count_i32(b),
                                d,
                                hc,
                                s,
                            )
                        }
                    },
                    "hc_post_ffn_add_f32",
                )?;
            }
        }

        if is_last {
            // Overlap DSpark-5 KV seeding on aux_stream completely behind Layer 39 lm_head!
            // Enabled for all b in 1..=max_batch so B=2..16 batched DSpark verify (`total_toks <= 64`)
            // and transient high-concurrency bursts keep DSpark KV 100% synced at all times!
            let overlap_dspark_seed = real_kv && self.real_step_overlaps_dspark_seed(b);
            if overlap_dspark_seed {
                let dsp = self.dspark.as_ref().expect("dspark checked loaded above");                let aux = self.aux_stream.raw();
                self.ev_fork_shared.record(stream)?;
                self.ev_fork_shared.wait_on(&self.aux_stream)?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                            dsp.main_hidden.as_ptr(),
                            dsp.main_proj.weight.as_ptr(),
                            dsp.main_proj.scale_swizzled.as_ptr(),
                            dsp.main_x_raw.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(dsp.main_proj.n),
                            count_i32(dsp.main_proj.k),
                            aux,
                        )
                    },
                    "dspark_main_proj_aux",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_rmsnorm_bf16(
                            dsp.main_x_raw.as_ptr(),
                            dsp.main_norm.as_ptr(),
                            dsp.main_x.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            ds41::RMS_NORM_EPS,
                            aux,
                        )
                    },
                    "dspark_main_norm_aux",
                )?;
                for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                    let win_off = m_lid * self.scratch.max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the two GEMM launchers of this pair share one argument stagere and stay in one block so their stream order is visible"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            if m_lid == 0 {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                                    dsp.main_x.as_ptr(),
                                    dlayer.wkv.weight.as_ptr(),
                                    dlayer.wkv.scale_swizzled.as_ptr(),
                                    dsp.main_kv_raw.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(dlayer.wkv.n),
                                    count_i32(dlayer.wkv.k),
                                    aux,
                                )
                            } else {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                                    dlayer.wkv.weight.as_ptr(),
                                    dlayer.wkv.scale_swizzled.as_ptr(),
                                    dsp.main_kv_raw.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(dlayer.wkv.n),
                                    count_i32(dlayer.wkv.k),
                                    aux,
                                )
                            }
                        },
                        "dspark_seed_wkv_aux",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                dsp.main_kv_raw.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                self.scratch.d_pos_ids_dev.as_ptr(),
                                self.scratch.d_seq_slots_dev.as_ptr(),
                                dsp.window_kv.as_ptr().cast_mut().add(win_off),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(b),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                aux,
                            )
                        },
                        "dspark_seed_kv_scatter_aux",
                    )?;
                }
                self.ev_join_ffn.record(&self.aux_stream)?;
            }
            if let Some(ref head) = self.head_weight {
                if self.tp.world_size > 1 {
                    let local_vocab = ds41::VOCAB_SIZE / self.tp.world_size;
                    let vocab_offset = u32::try_from(self.tp.rank * local_vocab)
                        .expect("vocab offset fits u32");
                    check_cuda(
                        // SAFETY: sharded `[local_vocab, d]` head GEMM writes `[b, local_vocab]` into `local_logits`.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                head.as_ptr(),
                                self.scratch.local_logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(local_vocab),
                                d,
                                s,
                            )
                        },
                        "lm_head_sharded",
                    )?;
                    if head_mode == 1 || head_mode == 2 {
                        check_cuda(
                            // SAFETY: gathers `[b, local_vocab]` from peers into Rank 0's `[b, VOCAB_SIZE]` inside the graph!
                            unsafe {
                                ffi::ds_p2p_gather_logits_rank0_f32(
                                    count_i32(self.tp.rank),
                                    self.scratch.local_logits.as_ptr(),
                                    self.scratch.logits.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(local_vocab),
                                    s,
                                )
                            },
                            "lm_head_p2p_gather_rank0",
                        )?;
                        if head_mode == 1 && self.tp.rank == 0 && let Some(ref dsp) = self.dspark {
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                )]
                                // SAFETY: `scratch.logits` now holds full `[6, VOCAB_SIZE]` logits on rank 0.
                                unsafe {
                                    ffi::ds_dspark_reject_sample_b6_reuse_f32(
                                        self.scratch.logits.as_ptr(),
                                        dsp.draft_logits.as_ptr(),
                                        dsp.d_out_ids.as_ptr().add(1),
                                        dsp.d_reject_params.as_ptr(),
                                        dsp.d_reject_tokens.as_ptr().cast_mut(),
                                        dsp.d_reject_count.as_ptr().cast_mut(),
                                        count_i32(ds41::VOCAB_SIZE),
                                        s,
                                    )
                                },
                                "ds_dspark_reject_sample_b6_reuse_fused",
                            )?;
                        }
                    } else {
                        check_cuda(
                            // SAFETY: local argmax writes `(val, global_id)` for `[b]` rows.
                            unsafe {
                                ffi::ds_argmax_val_idx_f32(
                                    self.scratch.local_logits.as_ptr(),
                                    self.scratch.d_local_argmax_val.as_ptr().cast_mut(),
                                    self.scratch.d_local_argmax_idx.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(local_vocab),
                                    vocab_offset,
                                    s,
                                )
                            },
                            "argmax_local",
                        )?;
                        check_cuda(
                            // SAFETY: 1-CTA P2P global argmax reduces 8 B/row across all TP ranks into `out_ids`.
                            unsafe {
                                ffi::ds_p2p_argmax_reduce(
                                    count_i32(self.tp.rank),
                                    self.scratch.d_local_argmax_val.as_ptr(),
                                    self.scratch.d_local_argmax_idx.as_ptr(),
                                    self.scratch.out_ids.as_ptr().cast_mut(),
                                    count_i32(b),
                                    s,
                                )
                            },
                            "p2p_argmax_reduce",
                        )?;
                    }
                } else {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                self.scratch.h_norm.as_ptr(),
                                head.as_ptr(),
                                self.scratch.logits.as_ptr().cast_mut(),
                                count_i32(b),
                                count_i32(ds41::VOCAB_SIZE),
                                d,
                                s,
                            )
                        },
                        "lm_head",
                    )?;
                    if head_mode == 1 {
                        if let Some(ref dsp) = self.dspark {
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                                )]
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_dspark_reject_sample_b6_reuse_f32(
                                        self.scratch.logits.as_ptr(),
                                        dsp.draft_logits.as_ptr(),
                                        dsp.d_out_ids.as_ptr().add(1),
                                        dsp.d_reject_params.as_ptr(),
                                        dsp.d_reject_tokens.as_ptr().cast_mut(),
                                        dsp.d_reject_count.as_ptr().cast_mut(),
                                        count_i32(ds41::VOCAB_SIZE),
                                        s,
                                    )
                                },
                                "ds_dspark_reject_sample_b6_reuse_fused",
                            )?;
                        }
                    } else if head_mode == 0 {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_argmax_f32(
                                    self.scratch.logits.as_ptr(),
                                    self.scratch.out_ids.as_ptr().cast_mut(),
                                    count_i32(b),
                                    count_i32(ds41::VOCAB_SIZE),
                                    s,
                                )
                            },
                            "argmax",
                        )?;
                    }
                }
            }
            if overlap_dspark_seed {
                self.ev_join_ffn.wait_on(stream)?;
            }
        }
        Ok(())
    }

    /// Record the last layer (Layer 39) for intermediate prefill chunks (`!is_final`):
    /// writes ONLY the persistent state needed by later tokens / `DSpark` (`dsp.main_hidden[2]`
    /// and `window_kv[lid]`), skipping dead Layer-39 attention, shared expert, `MoE` (including
    /// Grace-C2C cold experts), `hc_post_ffn`, `final_norm`, `lm_head`, and `argmax`.
    /// 100% bit-identical for all subsequent tokens and final logits!
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn record_last_layer_kv_only(
        &self,
        lid: usize,
        b: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let layer = &self.layers[lid];
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();

        if lid == 0 {
            self.scratch.stage_real_step_meta_to_dev(b, stream)?;
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2d(
                        pm_a.cast(),
                        self.scratch.d_init_pre.as_ptr().cast(),
                        b * ds41::HC_MULT * 4,
                        s,
                    )
                },
                "init_pre_mix_d2d",
            )?;
            if let Some(ref embed) = self.embed_weight {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_embed_expand_hc_bf16(
                            self.scratch.d_token_ids_dev.as_ptr(),
                            embed.as_ptr(),
                            h_a,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "embed_expand_hc",
                )?;
            }
        }

        if let Some(ref eng) = layer.engram {
            if self.engram_table_ptrs.is_some() {
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_wait_uva_flag_u32(
                            self.scratch.d_engram_ready.as_ptr().add(eng.layer_hash_idx),
                            self.scratch.d_engram_expected.as_ptr(),
                            s,
                        )
                    },
                    "engram_wait_uva_flag",
                )?;
            }
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    let eng_ptr = self.scratch.engram_emb_ptr(eng.layer_hash_idx, self.engram_gpu_active);
                    if b == 1 {
                        ffi::ds_fp8_block32_gemm_bf16(
                            eng_ptr,
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            eng_ptr,
                            eng.wkv.weight.as_ptr(),
                            eng.wkv.scale_swizzled.as_ptr(),
                            self.scratch.engram_kv_proj.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(eng.wkv.n),
                            count_i32(eng.wkv.k),
                            s,
                        )
                    }
                },
                "engram_wkv",
            )?;
            if self.engram_wkv_sharded {
                check_cuda(
                    // SAFETY: `h_a`, `engram_kv_proj`, `q_weight`, `k_weight`, and `d_token_ids`
                    // are live device buffers sized for `b` on stream `s`, with `engram.wkv`
                    // block-row-sharded across all 4 TP ranks.
                    unsafe {
                        ffi::ds_p2p_engram_gate_sharded_bf16(
                            count_i32(self.tp.rank),
                            h_a,
                            self.scratch.engram_kv_proj.as_ptr(),
                            eng.q_weight.as_ptr(),
                            eng.k_weight.as_ptr(),
                            self.scratch.d_token_ids_dev.as_ptr(),
                            ds41::IMAGE_TOKEN_ID,
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "engram_gate_sharded",
                )?;
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_engram_gate_masked_bf16(
                            h_a,
                            self.scratch.engram_kv_proj.as_ptr(),
                            eng.q_weight.as_ptr(),
                            eng.k_weight.as_ptr(),
                            self.scratch.d_token_ids_dev.as_ptr(),
                            ds41::IMAGE_TOKEN_ID,
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "engram_gate",
                )?;
            }
        }

        if let Some(ref dsp) = self.dspark
            && (37..=39).contains(&lid) {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a,
                            dsp.main_hidden.as_ptr().cast_mut(),
                            count_i32(lid - 37),
                            3,
                            count_i32(b),
                            d,
                            hc,
                            s,
                        )
                    },
                    "dspark_extract_hc_mean",
                )?;
            }

        let attn_norm_prefused = lid > 0 && layer.engram.is_none();
        if !attn_norm_prefused {
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if b >= 2 {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    } else {
                        ffi::ds_hc_pre_rmsnorm_bf16(
                            h_a,
                            pm_a,
                            layer.attn_norm.as_ptr(),
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    }
                },
                "hc_pre_attn_norm",
            )?;
        }

        let win_layer_off = lid * self.scratch.max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM;
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = if layer.compress_ratio == 0 {
            self.rope_cos_sin_sw.as_ptr()
        } else {
            self.rope_cos_sin.as_ptr()
        };
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                if b == 1 {
                    ffi::ds_fp8_wqa_160t_bf16(
                        self.scratch.h_norm.as_ptr(),
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                } else {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                }
            },
            "wq_a_kv_last_prefill",
        )?;
        check_cuda(
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                    self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK),
                    qr_kv_stride,
                    layer.kv_norm.as_ptr(),
                    rope_ptr,
                    self.scratch.d_pos_ids_dev.as_ptr(),
                    self.scratch.d_seq_slots_dev.as_ptr(),
                    self.scratch.window_kv.as_ptr().cast_mut().add(win_layer_off),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(b),
                    count_i32(ds41::HEAD_DIM),
                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "kv_norm_rope_scatter_last_prefill",
        )?;
        Ok(())
    }

    /// Record a complete intermediate-prefill step (layers 0..N-2 full, layer N-1 KV-only;
    /// skips `final_norm` + LM head + argmax).
    pub(super) fn record_real_prefill_step(&self, b: usize, stream: &CudaStream) -> Result<()> {
        let n_layers = self.layers.len();
        for lid in 0..n_layers {
            if lid + 1 == n_layers {
                if self.layers[lid].compressor.is_none() {
                    self.record_last_layer_kv_only(lid, b, stream)?;
                } else {
                    self.record_layer_pre_moe(lid, b, true, stream)?;
                }
            } else {
                self.record_layer_pre_moe(lid, b, true, stream)?;
                self.record_layer_post_moe(lid, b, true, stream)?;
            }
        }
        Ok(())
    }

    /// Build an HBM-resident [`ffi::DsMxfp4ExpertPtrs`] descriptor for `hbm_slot` in `hbm_slab`.
    #[inline]
    fn hbm_expert_ptrs(hbm_slab: &ds_cuda::DeviceBuf<u8>, hbm_slot: usize) -> ffi::DsMxfp4ExpertPtrs {
        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
        let base = unsafe { hbm_slab.as_ptr().add(hbm_slot * EXP_STRIDE) };
        ffi::DsMxfp4ExpertPtrs {
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            w1: unsafe { base.add(EXP_W1_OFF) },
            // SAFETY: the slab base plus this fixed expert byte offset stays inside the slab allocated for `EXP_STRIDE` bytes per expert.
            w1_scale: unsafe { base.add(EXP_W1_SC_OFF) },
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            w2: unsafe { base.add(EXP_W2_OFF) },
            // SAFETY: the slab base plus this fixed expert byte offset stays inside the slab allocated for `EXP_STRIDE` bytes per expert.
            w2_scale: unsafe { base.add(EXP_W2_SC_OFF) },
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            w3: unsafe { base.add(EXP_W3_OFF) },
            // SAFETY: the slab base plus this fixed expert byte offset stays inside the slab allocated for `EXP_STRIDE` bytes per expert.
            w3_scale: unsafe { base.add(EXP_W3_SC_OFF) },
            is_hbm: 1,
        }
    }

    /// Stage pointer and HBM-mask patches for the front `ready_count` entries of `pending_swaps`
    /// into `commit_{ptr,mask}_stage[bank]` without mutating `layers` or popping `pending_swaps`.
    fn stage_commit_patches(&mut self, bank: usize, ready_count: usize) -> (usize, usize) {
        let n_layers = self.layers.len();
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];
        let mut staged_masks = [[0u64; 6]; ds41::NUM_HIDDEN_LAYERS];
        let mut staged_ptrs = 0usize;
        let ptr_stage_base = self.commit_ptr_stage[bank].as_mut_ptr();

        for &(lid, e_cold, hbm_slot, _) in self.pending_swaps.iter().take(ready_count) {
            let layer = &self.layers[lid];
            let Some(hbm_slab) = layer.hbm_expert_slab.as_ref() else {
                continue;
            };
            let ptr_hbm = Self::hbm_expert_ptrs(hbm_slab, hbm_slot);
            // SAFETY: `e_cold < NUM_ROUTED_EXPERTS` stays within `expert_ptr_table`.
            let dst_ptr = unsafe { layer.expert_ptr_table.as_ptr().cast_mut().add(e_cold) };
            // SAFETY: `staged_ptrs < ready_count <= 32`, within `commit_ptr_stage[bank]` capacity.
            let stage_slot = unsafe { ptr_stage_base.add(staged_ptrs) };
            // SAFETY: `stage_slot` is a unique unaliased slot inside `commit_ptr_stage[bank]`.
            unsafe {
                stage_slot.write(ffi::DsExpertPtrPatch {
                    dst: dst_ptr,
                    val: ptr_hbm,
                });
            }
            if lid < mask_dirty.len() {
                if !mask_dirty[lid] {
                    staged_masks[lid] = layer.hbm_mask_host;
                    mask_dirty[lid] = true;
                }
                staged_masks[lid][e_cold >> 6] |= 1u64 << (e_cold & 63);
            }
            staged_ptrs += 1;
        }

        let mut n_mask = 0usize;
        if staged_ptrs > 0 {
            let mask_stage_ptr = self.commit_mask_stage[bank].as_mut_ptr();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    // SAFETY: `n_mask < NUM_HIDDEN_LAYERS`, within `commit_mask_stage[bank]` capacity.
                    let mask_slot = unsafe { mask_stage_ptr.add(n_mask) };
                    // SAFETY: `mask_slot` is a unique unaliased slot inside `commit_mask_stage[bank]`.
                    unsafe {
                        mask_slot.write(ffi::DsMaskPatch {
                            dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                            bits: staged_masks[lid],
                        });
                    }
                    n_mask += 1;
                }
            }
        }
        (staged_ptrs, n_mask)
    }

    /// Commit any Phase-1 background H2D expert copies whose per-swap `CudaEvent` has completed.
    /// Uses 1-launch Compute-Engine `ds_patch_expert_tables` over ATS UVA: ZERO H2D Copy-Engine blocking,
    /// ZERO pageable-memory stalls, 100% atomic and event-fenced 2-bank ping-pong (`HIGH-4c/d`)!
    pub(super) fn commit_completed_hot_swaps(&mut self) -> Result<()> {
        if self.is_probe_mode || self.tp_sharded_moe || self.pending_swaps.is_empty() {
            return Ok(());
        }
        // Poll ready front entries first WITHOUT popping `pending_swaps` or mutating `layers` so
        // any error leaves host residency tables 100% consistent with the GPU (`HIGH-4c`).
        let mut ready_count = 0usize;
        for &(_, _, _, ev_idx) in self.pending_swaps.iter().take(32) {
            if !self.swap_events[ev_idx].is_complete()? {
                break;
            }
            ready_count += 1;
        }
        if ready_count == 0 {
            return Ok(());
        }

        let bank = self.commit_stage_bank;
        // Fence bank reuse behind the prior commit patch launch on `self.stream` (`HIGH-4d`).
        if self.commit_stage_used[bank] {
            self.commit_stage_done_ev[bank].sync()?;
        }

        let (staged_ptrs, n_mask) = self.stage_commit_patches(bank, ready_count);
        if staged_ptrs > 0 {
            check_cuda(
                // SAFETY: the kernel only touches the live device/`UVa` ranges built above, which outlive the call and were sized for this shape, and every launch stays on `self.stream`.
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.commit_ptr_stage[bank].as_ptr(),
                        count_i32(staged_ptrs),
                        self.commit_mask_stage[bank].as_ptr(),
                        count_i32(n_mask),
                        self.stream.raw(),
                    )
                },
                "async_swap_commit_patch",
            )?;
        }

        // Only after `ds_patch_expert_tables` succeeds, pop ready entries and update host tables.
        for _ in 0..ready_count {
            if let Some((lid, e_cold, hbm_slot, _)) = self.pending_swaps.pop_front() {
                let layer = &mut self.layers[lid];
                if layer.hbm_expert_slab.is_some() {
                    layer.hbm_ids[hbm_slot] = e_cold;
                    layer.hbm_slot_of[e_cold] = dim_i16(hbm_slot);
                    layer.hbm_mask_host[e_cold >> 6] |= 1u64 << (e_cold & 63);
                }
            }
        }

        if staged_ptrs > 0 {
            if let Err(err) = self.commit_stage_done_ev[bank].record(&self.stream) {
                let _ = self.stream.sync();
                self.commit_stage_used[bank] = false;
                return Err(err);
            }
            self.commit_stage_used[bank] = true;
            self.commit_stage_bank ^= 1;
        }
        Ok(())
    }

}
