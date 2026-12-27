use crate::nums::{count_i32, id_usize, idx_usize, size_f32};

use super::{Context, CudaGraphExec, CudaStream, DsparkState, Gb300ModelRunner, Result, WINDOW_RING_CAP, bail, check_cuda, ds41, ensure, ffi, next_uniform_f32, tp4};


/// Which Markov sampling kernel the recorded DSpark-5 draft graph launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsparkDraftMath {
    /// Greody argmax over the Markov-augmented draft logits.
    Greedy,
    /// Exact probabilistic sampling from the Markov-augmented draft logits.
    Probabilistic,
}

impl DsparkDraftMath {
    /// Reports whether the draft graph samples instead of taking the argmax.
    #[inline]
    fn samples(self) -> bool {
        matches!(self, Self::Probabilistic)
    }
}

impl DsparkState {
    /// Stages `[d_seed_pos, d_seed_slots]` for `n_tokens` from pinned host staging into GDDR7 mirrors.
    ///
    /// # Errors
    /// Propagates any CUDA async H2D memcpy error or bounds mismatch.
    pub(super) fn stage_seed_meta_to_dev(&self, n_tokens: usize, stream: &CudaStream) -> Result<()> {
        ensure!(
            n_tokens <= self.d_seed_pos.len() && n_tokens <= self.d_seed_slots.len(),
            "stage_seed_meta_to_dev n_tokens={n_tokens} exceeds seed capacity {}",
            self.d_seed_pos.len()
        );
        let bytes = n_tokens * 4;
        if bytes == 0 {
            return Ok(());
        }
        let s = stream.raw();
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 mirror are both live and sized `>= n_tokens`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_seed_pos_dev.as_ptr().cast_mut().cast(),
                    self.d_seed_pos.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "dspark_stage_seed_pos_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned host staging and GDDR7 mirror are both live and sized `>= n_tokens`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    self.d_seed_slots_dev.as_ptr().cast_mut().cast(),
                    self.d_seed_slots.as_ptr().cast(),
                    bytes,
                    s,
                )
            },
            "dspark_stage_seed_slots_h2d",
        )?;
        Ok(())
    }

    /// Borrows the recorded greedy draft graph.
    ///
    /// The caller only reaches this after checking `draft_graph.is_some()`.
    #[expect(
        clippy::unwrap_used,
        reason = "callers only reach this after checking `draft_graph.is_some()`"
    )]
    #[inline]
    fn draft_graph_for(&self) -> &CudaGraphExec {
        self.draft_graph.as_ref().unwrap()
    }

    /// Borrows the recorded draft graph for `ks` Markov steps (1, 2, 3, or the 5-step full graph).
    ///
    /// Every caller first checked `draft_prob_graph_*` presence for the same `ks`, so this is the
    /// one place the option is unwrapped instead of four separate match arms.
    #[expect(
        clippy::unwrap_used,
        reason = "callers only reach this after `draft_prob_graph_*_is_some()` for the same `ks`"
    )]
    #[inline]
    fn draft_prob_graph_for(&self, ks: usize) -> &CudaGraphExec {
        match ks {
            1 => self.draft_prob_graph_k1.as_ref().unwrap(),
            2 => self.draft_prob_graph_k2.as_ref().unwrap(),
            3 => self.draft_prob_graph_k3.as_ref().unwrap(),
            4 => self.draft_prob_graph_k4.as_ref().unwrap(),
            _ => self.draft_prob_graph.as_ref().unwrap(),
        }
    }
}

impl Gb300ModelRunner {
    /// Borrows the loaded DSpark-5 state.
    ///
    /// Every caller returns early (or reports a load failure) when `self.dspark` is `None`, so this
    /// is the one place the option is unwrapped instead of 17 separate call sites.
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark(&self) -> &DsparkState {
        self.dspark.as_ref().unwrap()
    }

    /// Borrows the loaded DSpark-5 state mutably (same contract as `dspark`).
    #[expect(
        clippy::unwrap_used,
        reason = "all callers return early when `self.dspark` is `None`; the accessor is the single documented unwrap"
    )]
    #[inline]
    fn dspark_mut(&mut self) -> &mut DsparkState {
        self.dspark.as_mut().unwrap()
    }

    /// Seed `DSpark` MTP sliding-window KV caches for `n_tokens` accepted backbone positions.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error of the seeding graph (or of the capture on first use).
    pub fn dspark_seed_kv(&mut self, seq_slot: i32, start_pos: i32, n_tokens: usize) -> Result<()> {
        if self.dspark.is_none() || n_tokens == 0 {
            return Ok(());
        }
        ensure!(
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_kv_slots,
            "dspark_seed_kv seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_kv_slots
        );
        ensure!(
            n_tokens <= self.scratch.max_batch,
            "dspark_seed_kv n_tokens ({n_tokens}) exceeds max_batch ({})",
            self.scratch.max_batch
        );
        if let Some(ref followers) = self.tp_followers {
            followers.send_all(|| tp4::TpCmd::DsparkSeedKv {
                seq_slot,
                start_pos,
                n_tokens,
            })?;
        }
        let local_res = (|| -> Result<()> {
            {
                let dsp = self.dspark_mut();
                let pos_sl = dsp.d_seed_pos.as_mut_slice();
                let slot_sl = dsp.d_seed_slots.as_mut_slice();
                for i in 0..n_tokens {
                    pos_sl[i] = start_pos + count_i32(i);
                    slot_sl[i] = seq_slot;
                }
            }
            let has_graph = self.dspark().seed_graphs.contains_key(&n_tokens);
            if has_graph {
                self.dspark().seed_graphs[&n_tokens].launch(&self.stream)?;
            } else {
                self.record_dspark_seed(n_tokens, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_seed(n_tokens, st)
                })?;
                self.dspark_mut().seed_graphs.insert(n_tokens, graph);
            }
            Ok(())
        })();
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;
        if self.tp.rank == 0 && seq_slot >= 0 && start_pos >= 0 {
            let s0 = idx_usize(start_pos);
            self.mark_slot_mtp_seeded(idx_usize(seq_slot), s0, s0.saturating_add(n_tokens));
        }
        Ok(())
    }

    /// Record the complete `B = nb * block` `DSpark` draft graph (3 MTP layers + LM head + `k_steps` Markov steps).
    #[expect(
        clippy::too_many_lines,
        reason = "one CUDA graph capture of the whole draft: 3 MTP layers, LM head and the Markov steps in launch order"
    )]
    fn record_dspark_draft(
        &self,
        math: DsparkDraftMath,
        nb: usize,
        k_steps: usize,
        block: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let b = nb * block;
        ensure!(
            nb >= 1
                && nb <= dsp.max_draft_streams
                && (1..=ds41::DSPARK_BLOCK_SIZE).contains(&block)
                && b <= dsp.max_draft_b
                && b <= self.scratch.max_batch,
            "record_dspark_draft bounds exceeded: nb={nb} block={block} b={b} (max_draft_streams={}, max_draft_b={}, max_batch={})",
            dsp.max_draft_streams,
            dsp.max_draft_b,
            self.scratch.max_batch,
        );
        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = stream.raw();
        let h_a = self.scratch.h_hc.as_ptr().cast_mut();
        let h_b = self.scratch.h_hc_alt.as_ptr().cast_mut();
        let pm_a = self.scratch.pre_mix.as_ptr().cast_mut();
        let pm_b = self.scratch.next_pre_mix.as_ptr().cast_mut();
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let rope_ptr = self.rope_cos_sin_sw.as_ptr();

        // Stage draft metadata once from pinned host staging into GDDR7 mirrors (CUDA Graph safe).
        let b_bytes = b * 4;
        let nb_bytes = nb * 4;
        check_cuda(
            // SAFETY: pinned staging and GDDR7 mirrors are both live and sized `>= b`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dsp.d_draft_tids_dev.as_ptr().cast_mut().cast(),
                    dsp.d_draft_tids.as_ptr().cast(),
                    b_bytes,
                    s,
                )
            },
            "dspark_stage_draft_tids_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned staging and GDDR7 mirrors are both live and sized `>= b`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dsp.d_draft_pos_dev.as_ptr().cast_mut().cast(),
                    dsp.d_draft_pos.as_ptr().cast(),
                    b_bytes,
                    s,
                )
            },
            "dspark_stage_draft_pos_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned staging and GDDR7 mirrors are both live and sized `>= b`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dsp.d_draft_slots_dev.as_ptr().cast_mut().cast(),
                    dsp.d_draft_slots.as_ptr().cast(),
                    b_bytes,
                    s,
                )
            },
            "dspark_stage_draft_slots_h2d",
        )?;
        check_cuda(
            // SAFETY: pinned staging and GDDR7 mirror are both live and sized `>= nb`.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dsp.d_start_pos_dev.as_ptr().cast_mut().cast(),
                    dsp.d_start_pos.as_ptr().cast(),
                    nb_bytes,
                    s,
                )
            },
            "dspark_stage_start_pos_h2d",
        )?;

        check_cuda(
            // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_cuda_memcpy_d2d(
                    pm_a.cast(),
                    self.scratch.d_init_pre.as_ptr().cast(),
                    b * ds41::HC_MULT * 4,
                    s,
                )
            },
            "dspark_init_pre_mix",
        )?;
        if let Some(ref embed) = self.embed_weight {
            check_cuda(
                // SAFETY: `ds_embed_expand_hc_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_embed_expand_hc_bf16(
                        dsp.d_draft_tids_dev.as_ptr(),
                        embed.as_ptr(),
                        h_a,
                        count_i32(b),
                        d,
                        hc,
                        s,
                    )
                },
                "dspark_embed_expand",
            )?;
        }
        let topk_rc = if nb == 1 {
            // SAFETY: builds `[block, 128 + block]` top-k indices (`window_kv[slot]` + own `block` `self_kv` rows).
            unsafe {
                ffi::ds_build_dspark_topk_idxs(
                    dsp.d_start_pos_dev.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(block),
                    s,
                )
            }
        } else {
            // SAFETY: builds per-stream `[nb * block, 128 + block]` top-k indices (`window_kv[slot]` + own `block` `self_kv` rows).
            unsafe {
                ffi::ds_build_dspark_topk_idxs_batch(
                    dsp.d_start_pos_dev.as_ptr(),
                    dsp.d_topk_idxs.as_ptr().cast_mut(),
                    count_i32(ds41::SLIDING_WINDOW),
                    count_i32(WINDOW_RING_CAP),
                    count_i32(block),
                    count_i32(nb),
                    s,
                )
            }
        };
        check_cuda(topk_rc, "dspark_topk_idxs")?;

        // Initial hc_pre + attn_norm + MXFP8 quant for mtp.0 (layers 1 & 2 are cross-layer fused!)
        check_cuda(
            // SAFETY: `ds_hc_pre_rmsnorm_mxfp8_bf16` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_a,
                    pm_a,
                    dsp.layers[0].attn_norm.as_ptr(),
                    self.scratch.h_norm.as_ptr().cast_mut(),
                    count_i32(b),
                    d,
                    hc,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_l0_pre_attn_norm",
        )?;

        let local_heads = ds41::NUM_ATTENTION_HEADS / self.tp.world_size;
        let local_o_groups = ds41::O_GROUPS / self.tp.world_size;
        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_kv_slots * WINDOW_RING_CAP * ds41::HEAD_DIM;
            let mega_lid = count_i32(ds41::NUM_HIDDEN_LAYERS + m_lid);

            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        layer.wq_a_kv.weight.as_ptr(),
                        layer.wq_a_kv.scale_swizzled.as_ptr(),
                        self.scratch.qr.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.wq_a_kv.n),
                        count_i32(layer.wq_a_kv.k),
                        s,
                    )
                },
                "dspark_wq_a_kv",
            )?;
            self.ev_fork_attn.record(stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            // SAFETY: `qr` holds `[b, Q_LORA_RANK + HEAD_DIM]` rows, so the `Q_LORA_RANK` offset
            // stays inside the buffer for every draft row.
            let qr_kv_ptr = unsafe { self.scratch.qr.as_ptr().add(ds41::Q_LORA_RANK) };
            // SAFETY: `self_kv` is this layer's live `[max_draft_b, 512]` BF16 scratch, written only by the
            // kernel below on the step stream.
            let self_kv_ptr = dsp.self_kv.as_ptr().cast_mut();
            check_cuda(
                // SAFETY: `ds_kv_norm_rope_write_strided_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_kv_norm_rope_write_strided_bf16(
                        qr_kv_ptr,
                        qr_kv_stride,
                        layer.kv_norm.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos_dev.as_ptr(),
                        self_kv_ptr,
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_self_kv_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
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
                },
                "dspark_q_norm_wq_b",
            )?;

            self.ev_join_kv.wait_on(stream)?;
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;
            // SAFETY: `win_off` walks the `[3, max_kv_slots, 256, 512]` window KVs of the drafted rows,
            // so the offset stays inside this layer's allocation.
            let window_kv_ptr = unsafe { dsp.window_kv.as_ptr().add(win_off) };
            check_cuda(
                // SAFETY: `ds_sparse_mla_attn_rope_dual_mxfp8` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                        self.scratch.q.as_ptr(),
                        window_kv_ptr,
                        dsp.self_kv.as_ptr(),
                        dsp.d_draft_slots_dev.as_ptr(),
                        layer.attn_sink.as_ptr(),
                        dsp.d_topk_idxs.as_ptr(),
                        rope_ptr,
                        dsp.d_draft_pos_dev.as_ptr(),
                        count_i32(b),
                        count_i32(local_heads),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        count_i32(local_o_groups),
                        count_i32(WINDOW_RING_CAP),
                        0, // comp_kv_seq = dsp.self_kv directly!
                        count_i32(ds41::SLIDING_WINDOW + block),
                        size_f32(ds41::HEAD_DIM).sqrt().recip(),
                        s,
                    )
                },
                "dspark_mla",
            )?;
            check_cuda(
                if b <= 64 {
                    // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on `aux_stream` over live runner buffers (`b <= 64`).
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            h_a,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b,
                            self.scratch.post_mix.as_ptr().cast_mut(),
                            self.scratch.comb_mix.as_ptr().cast_mut(),
                            mega_lid,
                            count_i32(b),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            self.aux_stream.raw(),
                        )
                    }
                } else {
                    // SAFETY: `ds_hc_mixes_sinkhorn_bf16` runs on `aux_stream` over live runner buffers (`b > 64`).
                    unsafe {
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
                "dspark_hc_attn_aux",
            )?;
            self.ev_join_attn.record(&self.aux_stream)?;

            check_cuda(
                // SAFETY: `ds_cublaslt_grouped_wo_a_mxfp8_prequant` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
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
                },
                "dspark_wo_a",
            )?;
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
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
                },
                "dspark_wo_b",
            )?;
            if self.tp.world_size == 4 && (1..=64).contains(&b) {
                self.ev_join_attn.wait_on(stream)?;
                // Fused TP=4 P2P AllReduce + hc_post_attn + hc_pre_ffn_norm (+ moe_f16 + act_fp8_aux!).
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
                            3, // write moe_f16 + act_fp8_aux!
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dspark_tp_allreduce_hc_post_attn_pre_ffn",
                )?;
            } else {
                if self.tp.world_size > 1 {
                    check_cuda(
                        // SAFETY: TP=4 sharded DSpark attention AllReduce (`[b, HIDDEN_SIZE]` BF16).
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
                        "dspark_tp_allreduce_attn",
                    )?;
                }
                self.ev_join_attn.wait_on(stream)?;

                // Fused hc_post_attn + hc_pre_ffn_norm (+ write moe_f16 + act_fp8_aux for shared_w13_aux!)
                check_cuda(
                    // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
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
                            3, // write moe_f16 + act_fp8_aux!
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dspark_hc_post_attn_pre_ffn",
                )?;
            }
            self.ev_fork_shared.record(stream)?;
            self.ev_fork_shared.wait_on(&self.aux_stream)?;

            // Shared expert (zero act_quant!) + hc_ffn_mixes on aux_stream || 128-expert top-3 MoE on main stream
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w13.weight.as_ptr(),
                        layer.shared_w13.scale_swizzled.as_ptr(),
                        self.scratch.ffn_gate.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w13.n),
                        count_i32(layer.shared_w13.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w13_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_swiglu_stacked_mxfp8_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        self.scratch.ffn_gate.as_ptr(),
                        count_i32(b),
                        count_i32(layer.shared_w2.k),
                        ds41::SWIGLU_LIMIT,
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_swiglu_aux",
            )?;
            check_cuda(
                // SAFETY: `ds_cublaslt_mxfp8_gemm_bf16_prequant_aux` runs on the step stream over buffers whose
                // residency this runner holds for the whole step, so every pointer and shape is
                // live and no other writer races it.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        layer.shared_w2.weight.as_ptr(),
                        layer.shared_w2.scale_swizzled.as_ptr(),
                        self.scratch.sub_out.as_ptr().cast_mut(),
                        count_i32(b),
                        count_i32(layer.shared_w2.n),
                        count_i32(layer.shared_w2.k),
                        self.aux_stream.raw(),
                    )
                },
                "dspark_shared_w2_aux",
            )?;
            check_cuda(
                if b <= 64 {
                    // SAFETY: `ds_hc_mixes_sinkhorn_fused_bf16` runs on `aux_stream` over live runner buffers (`b <= 64`).
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                            h_b,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a,
                            self.scratch.post_mix.as_ptr().cast_mut(),
                            self.scratch.comb_mix.as_ptr().cast_mut(),
                            mega_lid,
                            count_i32(b),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            self.aux_stream.raw(),
                        )
                    }
                } else {
                    // SAFETY: `ds_hc_mixes_sinkhorn_bf16` runs on `aux_stream` over live runner buffers (`b > 64`).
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
                    }
                },
                "dspark_hc_ffn_aux",
            )?;
            self.ev_join_ffn.record(&self.aux_stream)?;

            let use_dspark_router_mega = (2..=64).contains(&b);
            if use_dspark_router_mega {
                check_cuda(
                    // SAFETY: `ds_dspark_router_megakernel` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_dspark_router_megakernel(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            layer.expert_ptr_table.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            self.scratch.moe_group_ws.as_ptr().cast_mut(),
                            mega_lid,
                            count_i32(b),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dspark_router_megakernel",
                )?;
            } else {
                check_cuda(
                    // SAFETY: batched DSpark router gate GEMM `[b, 128]` F32.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            self.scratch.h_norm.as_ptr(),
                            layer.gate_weight.as_ptr(),
                            self.scratch.gate_logits.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "dspark_batch_gate_proj",
                )?;
                check_cuda(
                    // SAFETY: batched DSpark top-3 router selection over 128 experts.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            self.scratch.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            self.scratch.moe_weights.as_ptr().cast_mut(),
                            self.scratch.moe_indices.as_ptr().cast_mut(),
                            count_i32(b),
                            count_i32(ds41::DSPARK_N_ROUTED_EXPERTS),
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "dspark_batch_gate_topk",
                )?;
            }
            check_cuda(
                // SAFETY: for `b <= 64` (`nb <= 16`, `b = nb * block <= 64`), `dspark_hc_post_attn_pre_ffn`
                // already wrote `a_f16` (`out_extra=3`) and `ds_dspark_router_megakernel` already
                // grouped routes into `moe_group_ws`; pass local EP expert count for tight CTA grid!
                unsafe {
                    let dspark_max_exp = if use_dspark_router_mega && self.tp.world_size > 1 && !self.tp_sharded_moe {
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS / self.tp.world_size)
                    } else {
                        count_i32(ds41::DSPARK_N_ROUTED_EXPERTS)
                    };
                    ffi::ds_moe_grouped_mxfp4_forward(
                        if use_dspark_router_mega {
                            std::ptr::null()
                        } else {
                            self.scratch.h_norm.as_ptr()
                        },
                        layer.expert_ptr_table.as_ptr(),
                        if use_dspark_router_mega {
                            std::ptr::null()
                        } else {
                            self.scratch.moe_indices.as_ptr()
                        },
                        self.scratch.moe_weights.as_ptr(),
                        self.scratch.moe_act.as_ptr().cast_mut(),
                        if b <= 64 {
                            std::ptr::null_mut()
                        } else {
                            self.scratch.sub_out_f32.as_ptr().cast_mut()
                        },
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        self.scratch.moe_group_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        count_i32(b),
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                        dspark_max_exp,
                        d,
                        count_i32(self.moe_inter_local),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "dspark_moe_forward",
            )?;
            self.ev_join_ffn.wait_on(stream)?;
            let is_last = m_lid + 1 == dsp.layers.len();
            let norm_w = if is_last {
                dsp.final_norm.as_ptr()
            } else {
                dsp.layers[m_lid + 1].attn_norm.as_ptr()
            };
            let out_extra = if is_last { 0 } else { 2 };
            if self.tp.world_size == 4 && (1..=64).contains(&b) {
                check_cuda(
                    // SAFETY: fuses TP=4 partial `shared_w2` (`sub_out`) + TP-sharded / EP-owned DSpark partials +
                    // P2P AllReduce + `hc_post_ffn` + next-layer/final `RMSNorm` in 1 launch!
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
                            count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                            i32::from(self.tp_sharded_moe),
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dspark_tp_allreduce_ffn_moe_partials_hc_post_pre_next",
                )?;
            } else {
                if self.tp.world_size > 1 {
                    if b <= 64 {
                        check_cuda(
                            // SAFETY: fuses TP=4 partial `shared_w2` (`sub_out`) + TP-sharded / EP-owned DSpark partials
                            // into ONE BF16 P2P AllReduce (2x less PCIe traffic & 3x fewer barriers at B=5!).
                            unsafe {
                                ffi::ds_p2p_allreduce_bf16_moe_partials(
                                    count_i32(self.tp.rank),
                                    self.scratch.sub_out.as_ptr(),
                                    self.scratch.moe_w2_partial_f32.as_ptr(),
                                    self.scratch.moe_indices.as_ptr(),
                                    self.scratch.sub_out.as_ptr().cast_mut(),
                                    count_i32(b),
                                    d,
                                    count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                                    i32::from(self.tp_sharded_moe),
                                    s,
                                )
                            },
                            "dspark_tp_allreduce_ffn_moe_partials",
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
                            "dspark_tp_combine_shared_and_moe",
                        )?;
                        check_cuda(
                            // SAFETY: reduces `[b, HIDDEN_SIZE]` BF16 FFN outputs across all TP ranks in place.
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
                            "dspark_tp_allreduce_ffn",
                        )?;
                    }
                }

                let (hc_f32_ptr, hc_add_mode, hc_topk_p) = if self.tp.world_size > 1 {
                    (std::ptr::null_mut(), 0, 0)
                } else if b <= 64 {
                    (
                        self.scratch.moe_w2_partial_f32.as_ptr().cast_mut(),
                        2,
                        count_i32(ds41::DSPARK_NUM_EXPERTS_PER_TOK),
                    )
                } else {
                    (self.scratch.sub_out_f32.as_ptr().cast_mut(), 1, 0)
                };
                check_cuda(
                    // SAFETY: `ds_hc_post_pre_rmsnorm_5120_bf16` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            self.scratch.sub_out.as_ptr(),
                            hc_f32_ptr,
                            h_b,
                            self.scratch.post_mix.as_ptr(),
                            self.scratch.comb_mix.as_ptr(),
                            h_a,
                            pm_a,
                            norm_w,
                            self.scratch.h_norm.as_ptr().cast_mut(),
                            count_i32(b),
                            hc_add_mode,
                            hc_topk_p,
                            out_extra,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "dspark_hc_post_ffn_pre_next",
                )?;
            }
        }

        if let Some(ref head) = self.head_weight {
            let ks_clamped = k_steps.min(block);
            let head_rows = nb * ks_clamped;
            let head_in = if nb >= 2 {
                check_cuda(
                    // SAFETY: `h_norm` holds `[nb * block, d]` BF16 and `sub_out` (`[max_batch, d]` BF16)
                    // is dead after `dspark_hc_post_ffn_pre_next`; compacts `nb * ks_clamped` rows into
                    // step-major `[ks_clamped, nb, d]` so LM head + AllGather + batched Markov skip unused rows!
                    unsafe {
                        ffi::ds_compact_rows_bf16(
                            self.scratch.h_norm.as_ptr(),
                            self.scratch.sub_out.as_ptr().cast_mut(),
                            count_i32(nb),
                            count_i32(block),
                            count_i32(ks_clamped),
                            d,
                            s,
                        )
                    },
                    "dspark_compact_h_norm_rows",
                )?;
                self.scratch.sub_out.as_ptr()
            } else {
                self.scratch.h_norm.as_ptr()
            };
            if self.tp.world_size > 1 {
                let local_vocab = ds41::VOCAB_SIZE / self.tp.world_size;
                let local_dst = self.scratch.local_logits.as_ptr().cast_mut();
                check_cuda(
                    // SAFETY: sharded `[local_vocab, d]` head GEMM writes `[head_rows, local_vocab]` into `local_logits`.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            head_in,
                            head.as_ptr(),
                            local_dst,
                            count_i32(head_rows),
                            count_i32(local_vocab),
                            d,
                            s,
                        )
                    },
                    "dspark_lm_head_sharded",
                )?;
                if math.samples() {
                    let full_dst = if nb == 1 {
                        dsp.draft_logits.as_ptr().cast_mut()
                    } else {
                        self.scratch.logits.as_ptr().cast_mut()
                    };
                    for step_j in 0..ks_clamped {
                        // SAFETY: step-major `[ks_clamped, nb, local_vocab]` holds `nb` contiguous rows for `step_j`.
                        let local_step = unsafe { local_dst.add(step_j * nb * local_vocab) };
                        // SAFETY: step-major `[ks_clamped, nb, VOCAB_SIZE]` holds `nb` contiguous rows on Rank 0.
                        let full_step = unsafe { full_dst.add(step_j * nb * ds41::VOCAB_SIZE) };
                        // SAFETY: `step_j < ks_clamped <= 5` keeps `prev_toks` inside `[6, nb]`.
                        let prev_toks = unsafe { dsp.d_out_ids.as_ptr().add(step_j * nb) };
                        // SAFETY: `step_j + 1 <= ks_clamped <= 5` keeps `out_toks` inside `[6, nb]`.
                        let out_toks = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add((step_j + 1) * nb) };
                        // SAFETY: `step_j * nb < ks_clamped * nb <= max_draft_b`.
                        let rng_u = unsafe { dsp.d_prob_rng_u.as_ptr().add(step_j * nb) };
                        let save_meta_base = if nb == 1 { 6 + step_j } else { 128 + step_j * nb };
                        check_cuda(
                            // SAFETY: TP-sharded Markov bigram add over `[nb, local_vocab]` reads only this rank's
                            // 16.5 MB `markov_head` shard (4x less GDDR7 traffic, 100% bit-exact FP32 math).
                            unsafe {
                                ffi::ds_dspark_markov_add_local_f32(
                                    local_step,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.markov_head.as_ptr(),
                                    prev_toks,
                                    count_i32(nb),
                                    count_i32(local_vocab),
                                    count_i32(ds41::VOCAB_SIZE),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    s,
                                )
                            },
                            "dspark_markov_add_local_step",
                        )?;
                        check_cuda(
                            // SAFETY: gathers `[nb, local_vocab]` from peers into Rank 0's `full_step` only
                            // (75% less PCIe traffic and zero GDDR7 full-logits writes on follower ranks).
                            unsafe {
                                ffi::ds_p2p_gather_logits_rank0_f32(
                                    count_i32(self.tp.rank),
                                    local_step,
                                    full_step,
                                    count_i32(nb),
                                    count_i32(local_vocab),
                                    s,
                                )
                            },
                            "dspark_draft_p2p_gather_rank0",
                        )?;
                        if self.tp.rank == 0 {
                            check_cuda(
                                // SAFETY: Rank 0 holds full `[nb, VOCAB_SIZE]` Markov-augmented logits in `full_step`;
                                // samples `nb` tokens and saves exact `DsDistMeta` to `ws->meta[save_meta_base..+nb]`.
                                unsafe {
                                    ffi::ds_sample_top_p_save_meta_f32(
                                        full_step,
                                        prev_toks,
                                        dsp.d_prob_temp.as_ptr(),
                                        dsp.d_prob_top_p.as_ptr(),
                                        rng_u,
                                        out_toks,
                                        count_i32(nb),
                                        count_i32(ds41::VOCAB_SIZE),
                                        count_i32(save_meta_base),
                                        s,
                                    )
                                },
                                "dspark_sample_top_p_save_meta_step",
                            )?;
                        }
                        if step_j + 1 < ks_clamped {
                            check_cuda(
                                // SAFETY: broadcasts `nb` (`<= 16`) sampled token IDs from Rank 0 to peers'
                                // `d_out_ids[(step_j + 1) * nb..]` for the next step's `markov_embed` lookup.
                                unsafe {
                                    ffi::ds_p2p_broadcast_u32_from_rank0(
                                        count_i32(self.tp.rank),
                                        out_toks,
                                        count_i32(nb),
                                        s,
                                    )
                                },
                                "dspark_draft_p2p_broadcast_toks",
                            )?;
                        }
                    }
                } else {
                    let vocab_offset = u32::try_from(self.tp.rank * local_vocab)
                        .expect("vocab offset fits u32");
                    check_cuda(
                        // SAFETY: computes local base argmax `v0[0..head_rows]` in `[0, local_vocab)` for Cauchy-Schwarz pruning.
                        unsafe {
                            ffi::ds_argmax_f32(
                                local_dst,
                                dsp.d_base_v0.as_ptr().cast_mut(),
                                count_i32(head_rows),
                                count_i32(local_vocab),
                                s,
                            )
                        },
                        "dspark_base_argmax_v0_sharded",
                    )?;
                    let m_head_shard = dsp.markov_head.as_ptr();
                    let m_head_norm_shard = dsp.markov_head_norm.as_ptr();
                    for step_j in 0..ks_clamped {
                        for s_idx in 0..nb {
                            let row_idx = step_j * nb + s_idx;
                            // SAFETY: `row_idx < head_rows` and `step_j < 5` stay within `[head_rows, local_vocab]` and `[6, nb]`.
                            let logits_row = unsafe { local_dst.add(row_idx * local_vocab) };
                            let out_id = unsafe { dsp.d_out_ids.as_ptr().add(step_j * nb + s_idx) };
                            let base_v0 = unsafe { dsp.d_base_v0.as_ptr().add(row_idx) };
                            let local_val_p = unsafe { self.scratch.d_local_argmax_val.as_ptr().cast_mut().add(s_idx) };
                            let local_idx_p = unsafe { self.scratch.d_local_argmax_idx.as_ptr().cast_mut().add(s_idx) };
                            check_cuda(
                                // SAFETY: sharded bit-exact Cauchy-Schwarz pruned Markov argmax over `[vocab_off .. +local_vocab)`.
                                unsafe {
                                    ffi::ds_dspark_markov_pruned_argmax_val_idx_f32(
                                        logits_row,
                                        dsp.markov_embed.as_ptr(),
                                        m_head_shard,
                                        m_head_norm_shard,
                                        out_id,
                                        base_v0,
                                        local_val_p,
                                        local_idx_p,
                                        count_i32(local_vocab),
                                        count_i32(ds41::VOCAB_SIZE),
                                        vocab_offset,
                                        count_i32(ds41::DSPARK_MARKOV_RANK),
                                        s,
                                    )
                                },
                                "dspark_markov_pruned_sharded_step",
                            )?;
                        }
                        // SAFETY: reduces all `nb` streams' step `step_j` argmax in ONE single 1-CTA P2P barrier!
                        let out_id_next_row = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add((step_j + 1) * nb) };
                        check_cuda(
                            unsafe {
                                ffi::ds_p2p_argmax_reduce(
                                    count_i32(self.tp.rank),
                                    self.scratch.d_local_argmax_val.as_ptr(),
                                    self.scratch.d_local_argmax_idx.as_ptr(),
                                    out_id_next_row,
                                    count_i32(nb),
                                    s,
                                )
                            },
                            "dspark_markov_p2p_argmax",
                        )?;
                    }
                }
            } else {
                let logits_dst = if math.samples() && nb == 1 {
                    dsp.draft_logits.as_ptr().cast_mut()
                } else {
                    self.scratch.logits.as_ptr().cast_mut()
                };
                check_cuda(
                    // SAFETY: `ds_cublaslt_bf16_gemm_f32` runs on the step stream over buffers whose
                    // residency this runner holds for the whole step, so every pointer and shape is
                    // live and no other writer races it.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            head_in,
                            head.as_ptr(),
                            logits_dst,
                            count_i32(head_rows),
                            count_i32(ds41::VOCAB_SIZE),
                            d,
                            s,
                        )
                    },
                    "dspark_lm_head",
                )?;
                if !math.samples() {
                    check_cuda(
                        // SAFETY: computes base argmax `v0[0..head_rows]` in ~15us for bit-exact Cauchy-Schwarz Markov pruning.
                        unsafe {
                            ffi::ds_argmax_f32(
                                logits_dst,
                                dsp.d_base_v0.as_ptr().cast_mut(),
                                count_i32(head_rows),
                                count_i32(ds41::VOCAB_SIZE),
                                s,
                            )
                        },
                        "dspark_base_argmax_v0",
                    )?;
                }
                if math.samples() && nb >= 2 {
                    for step_j in 0..ks_clamped {
                        // SAFETY: step-major `[ks_clamped, nb, VOCAB_SIZE]` holds all `nb` rows for `step_j` contiguously!
                        let logits_step = unsafe { logits_dst.add(step_j * nb * ds41::VOCAB_SIZE) };
                        let prev_toks = unsafe { dsp.d_out_ids.as_ptr().add(step_j * nb) };
                        let out_toks = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add((step_j + 1) * nb) };
                        let rng_u = unsafe { dsp.d_prob_rng_u.as_ptr().add(step_j * nb) };
                        check_cuda(
                            // SAFETY: batched Markov add + zero-FP64 top-p sample across all `nb` streams.
                            unsafe {
                                ffi::ds_dspark_markov_add_sample_batch_save_meta_f32(
                                    logits_step,
                                    dsp.markov_embed.as_ptr(),
                                    dsp.markov_head.as_ptr(),
                                    prev_toks,
                                    dsp.d_prob_temp.as_ptr(),
                                    dsp.d_prob_top_p.as_ptr(),
                                    rng_u,
                                    out_toks,
                                    count_i32(nb),
                                    count_i32(ds41::VOCAB_SIZE),
                                    count_i32(ds41::DSPARK_MARKOV_RANK),
                                    count_i32(128 + step_j * nb),
                                    s,
                                )
                            },
                            "dspark_markov_prob_batch_step",
                        )?;
                    }
                } else {
                    for step_j in 0..ks_clamped {
                        for s_idx in 0..nb {
                            let row_idx = step_j * nb + s_idx;
                            // SAFETY: `row_idx < head_rows`, so offsets stay inside `[head_rows, VOCAB_SIZE]` and `[6, nb]`.
                            let logits_row = unsafe { logits_dst.add(row_idx * ds41::VOCAB_SIZE) };
                            let out_id = unsafe { dsp.d_out_ids.as_ptr().add(step_j * nb + s_idx) };
                            let out_id_next = unsafe { dsp.d_out_ids.as_ptr().cast_mut().add((step_j + 1) * nb + s_idx) };
                            if math.samples() {
                                let save_slot = 6 + step_j;
                                let temp_ptr = dsp.d_prob_temp.as_ptr();
                                let top_p_ptr = dsp.d_prob_top_p.as_ptr();
                                let rng_u = unsafe { dsp.d_prob_rng_u.as_ptr().add(step_j) };
                                check_cuda(
                                    // SAFETY: `ds_dspark_markov_add_sample_save_meta_f32` runs on the step stream over live buffers.
                                    unsafe {
                                        ffi::ds_dspark_markov_add_sample_save_meta_f32(
                                            logits_row,
                                            dsp.markov_embed.as_ptr(),
                                            dsp.markov_head.as_ptr(),
                                            out_id,
                                            temp_ptr,
                                            top_p_ptr,
                                            rng_u,
                                            out_id_next,
                                            count_i32(ds41::VOCAB_SIZE),
                                            count_i32(ds41::DSPARK_MARKOV_RANK),
                                            count_i32(save_slot),
                                            s,
                                        )
                                    },
                                    "dspark_markov_prob_step",
                                )?;
                            } else {
                                let base_v0 = unsafe { dsp.d_base_v0.as_ptr().add(row_idx) };
                                check_cuda(
                                    // SAFETY: bit-exact Cauchy-Schwarz pruned Markov argmax (skips >99% of 66MB markov_head).
                                    unsafe {
                                        ffi::ds_dspark_markov_pruned_argmax_f32(
                                            logits_row,
                                            dsp.markov_embed.as_ptr(),
                                            dsp.markov_head.as_ptr(),
                                            dsp.markov_head_norm.as_ptr(),
                                            out_id,
                                            base_v0,
                                            out_id_next,
                                            count_i32(ds41::VOCAB_SIZE),
                                            count_i32(ds41::DSPARK_MARKOV_RANK),
                                            s,
                                        )
                                    },
                                    "dspark_markov_pruned_step",
                                )?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// On-GPU exact FP32 temperature + nucleus top-p categorical sampling into `out_tokens`.
    /// Replaces `B * 129,280 * 4 B` D2H logits transfer + CPU `sort_by` (~30 ms/step at B=8 -> ~40 us).
    pub(super) fn sample_logits_on_gpu(
        &mut self,
        b: usize,
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        out_tokens: &mut [u32],
    ) -> Result<()> {
        let temps_uva = self.scratch.d_sample_temps.as_mut_slice();
        let top_ps_uva = self.scratch.d_sample_top_ps.as_mut_slice();
        let rng_u_uva = self.scratch.d_sample_rng_u.as_mut_slice();
        for i in 0..b {
            temps_uva[i] = temperatures[i];
            top_ps_uva[i] = top_ps[i];
            rng_u_uva[i] = next_uniform_f32(&mut rng_states[i]);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        check_cuda(
            // SAFETY: `ds_sample_top_p_f32` runs on the step stream over buffers whose
            // residency this runner holds for the whole step, so every pointer and shape is
            // live and no other writer races it.
            unsafe {
                ffi::ds_sample_top_p_f32(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_temps.as_ptr(),
                    self.scratch.d_sample_top_ps.as_ptr(),
                    self.scratch.d_sample_rng_u.as_ptr(),
                    self.scratch.out_ids.as_mut_ptr(),
                    count_i32(b),
                    count_i32(ds41::VOCAB_SIZE),
                    self.stream.raw(),
                )
            },
            "ds_sample_top_p_f32",
        )?;
        self.stream.sync()?;
        out_tokens[..b].copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
        Ok(())
    }

    /// Fail explicitly with non-finite logit diagnostics if any GPU-emitted token ID is invalid.
    /// Zero overhead on healthy steps (only copies `self.scratch.logits` on error).
    pub(super) fn validate_output_tokens(&self, stage: &str, out_ids: &[u32]) -> Result<()> {
        let vocab = ds41::VOCAB_SIZE;
        if out_ids.iter().all(|&t| id_usize(t) < vocab) {
            return Ok(());
        }
        let mut host_logits = vec![0.0f32; out_ids.len() * vocab];
        let logits_ok = self
            .scratch
            .logits
            .copy_prefix_to_host(&mut host_logits, &self.stream)
            .is_ok();
        let mut details = Vec::new();
        for (i, &tok) in out_ids.iter().enumerate() {
            if id_usize(tok) >= vocab {
                if logits_ok {
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let nan = row.iter().filter(|v| v.is_nan()).count();
                    let inf = row.iter().filter(|v| v.is_infinite()).count();
                    details.push(format!(
                        "row={i} tok={tok:#x} (non_finite={}/{vocab}, nan={nan}, inf={inf})",
                        nan + inf
                    ));
                } else {
                    details.push(format!("row={i} tok={tok:#x} (logits unavailable)"));
                }
            }
        }
        bail!(
            "invalid output token in {stage} (vocab={vocab}): {}",
            details.join("; ")
        );
    }

    /// Validate that `seq_slot` lies inside `[0, max_kv_slots)` and `first_tok` inside `[0, VOCAB_SIZE)`.
    fn validate_draft_item(&self, stage: &str, seq_slot: i32, first_tok: u32) -> Result<()> {
        ensure!(
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_kv_slots,
            "{stage} seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_kv_slots
        );
        ensure!(
            id_usize(first_tok) < ds41::VOCAB_SIZE,
            "{stage} first_tok ({first_tok:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
        Ok(())
    }

    /// Generate 5 draft tokens in ONE parallel B=5 DSpark-5 CUDA graph launch!
    ///
    /// # Errors
    ///
    /// Returns the draft-graph launch/sync error and the emitted-token validation error.
    pub fn dspark_draft_5(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
    ) -> Result<[u32; 5]> {
        self.validate_draft_item("dspark_draft_5", seq_slot, first_tok)?;
        ensure!(self.dspark.is_some(), "dspark not loaded");
        ensure!(
            ds41::DSPARK_BLOCK_SIZE <= self.scratch.max_batch,
            "dspark_draft_5 block={} exceeds max_batch={}",
            ds41::DSPARK_BLOCK_SIZE,
            self.scratch.max_batch
        );
        if let Some(ref followers) = self.tp_followers {
            followers.ensure_ready()?;
            followers.send_all(|| tp4::TpCmd::DsparkDraft5 {
                seq_slot,
                start_pos,
                first_tok,
            })?;
        }
        let mut p2p_guard =
            tp4::P2pCollectiveGuard::for_followers("DsparkDraft5", self.tp_followers.as_ref());
        let local_res = (|| -> Result<()> {
            {
                let dsp = self.dspark_mut();
                let tids = dsp.d_draft_tids.as_mut_slice();
                tids[0] = first_tok;
                for tid in tids.iter_mut().take(5).skip(1) {
                    *tid = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                let pos = dsp.d_draft_pos.as_mut_slice();
                let slots = dsp.d_draft_slots.as_mut_slice();
                for i in 0..5 {
                    pos[i] = start_pos + 1 + count_i32(i);
                    slots[i] = seq_slot;
                }
                dsp.d_start_pos.as_mut_slice()[0] = start_pos;
                dsp.d_out_ids.as_mut_slice()[0] = first_tok;
            }
            let has_graph = self.dspark().draft_graph.is_some();
            if has_graph {
                self.dspark().draft_graph_for().launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(
                    DsparkDraftMath::Greedy,
                    1,
                    5,
                    ds41::DSPARK_BLOCK_SIZE,
                    &self.stream,
                )?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(
                        DsparkDraftMath::Greedy,
                        1,
                        5,
                        ds41::DSPARK_BLOCK_SIZE,
                        st,
                    )
                })?;
                self.dspark_mut().draft_graph = Some(graph);
            }
            Ok(())
        })();
        match &local_res {
            Ok(()) => p2p_guard.disarm(),
            Err(err) => p2p_guard.fault(err),
        }
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;
        if self.tp.rank != 0 {
            return Ok([0u32; 5]);
        }
        let draft = {
            let out = self.dspark().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5", &draft)?;
        Ok(draft)
    }

    /// Generate `k_steps` (1..=5) greedy draft tokens for `nb` concurrent streams in ONE batched
    /// `DSpark` CUDA graph launch (`b = nb * block`, where `block = (k_steps + 1).min(5)`), reading
    /// MTP weights and `lm_head` once and batching all `nb` streams into 1 P2P argmax reduce per
    /// draft step!
    pub(super) fn dspark_draft_batch_greedy(
        &mut self,
        items: &[(i32, i32, u32)],
        k_steps: usize,
    ) -> Result<Vec<[u32; 5]>> {
        let nb = items.len();
        ensure!(nb >= 1, "dspark_draft_batch_greedy requires nb >= 1");
        let ks = k_steps.clamp(1, ds41::DSPARK_BLOCK_SIZE);
        let block = super::dspark_batch_block_size(ks);
        for &(seq_slot, _, tok) in items {
            self.validate_draft_item("dspark_draft_batch_greedy", seq_slot, tok)?;
        }
        {
            let dsp = self.dspark.as_ref().context("dspark not loaded")?;
            let max_ds = dsp.max_draft_streams_for(ks);
            ensure!(
                nb <= max_ds && nb <= dsp.max_draft_streams && nb * block <= dsp.max_draft_b && nb * block <= self.scratch.max_batch,
                "dspark_draft_batch_greedy nb={nb} ks={ks} block={block} exceeds limits (max_ds={max_ds}, max_draft_b={}, max_batch={})",
                dsp.max_draft_b,
                self.scratch.max_batch,
            );
        }
        if let Some(ref followers) = self.tp_followers {
            followers.ensure_ready()?;
            followers.send_dspark_draft_batch_greedy(items, ks)?;
        }
        let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
            "DsparkDraftBatchGreedy",
            self.tp_followers.as_ref(),
        );
        let local_res = (|| -> Result<()> {
            {
                let dsp = self.dspark_mut();
                let tids = dsp.d_draft_tids.as_mut_slice();
                let pos = dsp.d_draft_pos.as_mut_slice();
                let slots = dsp.d_draft_slots.as_mut_slice();
                let starts = dsp.d_start_pos.as_mut_slice();
                let out_ids = dsp.d_out_ids.as_mut_slice();
                for (s_idx, &(seq_slot, start_pos, first_tok)) in items.iter().enumerate() {
                    let row0 = s_idx * block;
                    tids[row0] = first_tok;
                    for j in 1..block {
                        tids[row0 + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                    }
                    for j in 0..block {
                        pos[row0 + j] = start_pos + 1 + count_i32(j);
                        slots[row0 + j] = seq_slot;
                    }
                    starts[s_idx] = start_pos;
                    out_ids[s_idx] = first_tok;
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let key = (nb, ks);
            let has_graph = self.dspark().draft_batch_graphs.contains_key(&key);
            if has_graph {
                self.dspark().draft_batch_graphs[&key].launch(&self.stream)?;
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(DsparkDraftMath::Greedy, nb, ks, block, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(DsparkDraftMath::Greedy, nb, ks, block, st)
                })?;
                self.dspark_mut().draft_batch_graphs.insert(key, graph);
            }
            Ok(())
        })();
        match &local_res {
            Ok(()) => p2p_guard.disarm(),
            Err(err) => p2p_guard.fault(err),
        }
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;
        if self.tp.rank != 0 {
            return Ok(Vec::new());
        }
        let mut drafts = vec![[0u32; 5]; nb];
        {
            let out = self.dspark().d_out_ids.as_slice();
            for s_idx in 0..nb {
                for j in 0..ks {
                    drafts[s_idx][j] = out[(j + 1) * nb + s_idx];
                }
            }
        }
        for (s_idx, d_arr) in drafts.iter().enumerate() {
            self.validate_output_tokens(&format!("dspark_draft_batch_greedy[{s_idx}]"), &d_arr[..ks])?;
        }
        Ok(drafts)
    }

    /// Generate `k_steps` (1..=5) probabilistic draft tokens for `nb >= 2` concurrent streams in ONE
    /// batched `DSpark` CUDA graph launch (`b = nb * block`, where `block = (k_steps + 1).min(5)`),
    /// stashing each stream's `k_steps` Markov-augmented draft logits and exact `DsDistMeta` into
    /// `dsp.draft_logits_batch` and `ws->meta[64..128)`.
    #[expect(
        clippy::too_many_lines,
        reason = "one batched probabilistic draft launch plus its per-stream draft-logits and meta stash"
    )]
    pub(super) fn dspark_draft_batch_prob(
        &mut self,
        items: &[(i32, i32, u32, f32, f32, [f32; 5])],
        k_steps: usize,
        stash_base_stream: usize,
    ) -> Result<Vec<[u32; 5]>> {
        let nb = items.len();
        let ks = k_steps.clamp(1, ds41::DSPARK_BLOCK_SIZE);
        let block = super::dspark_batch_block_size(ks);
        ensure!(nb >= 2, "dspark_draft_batch_prob requires nb >= 2 (got {nb})");
        ensure!(
            stash_base_stream + nb <= super::DSPARK_BATCH_MAX_STREAMS
                && (stash_base_stream + nb) * ks <= super::DSPARK_BATCH_MAX_DRAFT_LOGITS
                && nb * ks <= super::DSPARK_BATCH_MAX_DRAFT_LOGITS
                && 128 + nb * ks <= 192,
            "dspark_draft_batch_prob stash bounds exceeded: base={stash_base_stream} nb={nb} ks={ks}"
        );
        for &(seq_slot, _, tok, _, _, _) in items {
            self.validate_draft_item("dspark_draft_batch_prob", seq_slot, tok)?;
        }
        {
            let dsp = self.dspark.as_ref().context("dspark not loaded")?;
            let max_ds = dsp.max_draft_streams_for(ks);
            ensure!(
                nb <= max_ds
                    && nb <= dsp.max_draft_streams
                    && nb * block <= dsp.max_draft_b
                    && nb * block <= self.scratch.max_batch,
                "dspark_draft_batch_prob nb={nb} ks={ks} block={block} exceeds limits (max_ds={max_ds}, max_draft_b={}, max_batch={})",
                dsp.max_draft_b,
                self.scratch.max_batch,
            );
        }
        if let Some(ref followers) = self.tp_followers {
            followers.ensure_ready()?;
            followers.send_dspark_draft_batch_prob(items, ks, stash_base_stream)?;
        }
        let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
            "DsparkDraftBatchProb",
            self.tp_followers.as_ref(),
        );
        let local_res = (|| -> Result<()> {
            {
                let rank0_sampling = self.tp.rank == 0 || self.tp.world_size <= 1;
                let dsp = self.dspark_mut();
                let tids = dsp.d_draft_tids.as_mut_slice();
                let pos = dsp.d_draft_pos.as_mut_slice();
                let slots = dsp.d_draft_slots.as_mut_slice();
                let starts = dsp.d_start_pos.as_mut_slice();
                let out_ids = dsp.d_out_ids.as_mut_slice();
                let temps = dsp.d_prob_temp.as_mut_slice();
                let top_ps = dsp.d_prob_top_p.as_mut_slice();
                let rng_u = dsp.d_prob_rng_u.as_mut_slice();
                for (s_idx, &(seq_slot, start_pos, first_tok, temp, top_p, u5)) in items.iter().enumerate() {
                    let row0 = s_idx * block;
                    tids[row0] = first_tok;
                    for j in 1..block {
                        tids[row0 + j] = ds41::DSPARK_NOISE_TOKEN_ID;
                    }
                    for j in 0..block {
                        pos[row0 + j] = start_pos + 1 + count_i32(j);
                        slots[row0 + j] = seq_slot;
                    }
                    starts[s_idx] = start_pos;
                    out_ids[s_idx] = first_tok;
                    if rank0_sampling {
                        temps[s_idx] = temp;
                        top_ps[s_idx] = top_p;
                        for (j, &u) in u5.iter().enumerate().take(ks) {
                            rng_u[j * nb + s_idx] = u;
                        }
                    }
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let key = (nb, ks);
            let has_graph = self.dspark().draft_batch_prob_graphs.contains_key(&key);
            if has_graph {
                self.dspark().draft_batch_prob_graphs[&key].launch(&self.stream)?;
            } else {
                self.record_dspark_draft(DsparkDraftMath::Probabilistic, nb, ks, block, &self.stream)?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(DsparkDraftMath::Probabilistic, nb, ks, block, st)
                })?;
                self.dspark_mut().draft_batch_prob_graphs.insert(key, graph);
            }
            // Stash each stream's `ks` Markov-augmented draft logit rows (transposing step-major
            // `[ks, nb, vocab]` -> stream-major `[nb, ks, vocab]`) + transpose meta [128..+nb*ks] -> [64+base*ks..].
            // Only Rank 0 gathers full logits, computes `DsDistMeta`, and executes rejection sampling.
            if self.tp.rank == 0 {
                let dsp = self.dspark();
                let vocab = ds41::VOCAB_SIZE;
                let one_row_bytes = vocab * std::mem::size_of::<f32>();
                for step_j in 0..ks {
                    for s_idx in 0..nb {
                        // SAFETY: `step_j * nb + s_idx < nb * ks <= max_batch` stays inside `self.scratch.logits`.
                        let src = unsafe {
                            self.scratch.logits.as_ptr().add((step_j * nb + s_idx) * vocab)
                        };
                        // SAFETY: `(stash_base_stream + s_idx) * ks + step_j < DSPARK_BATCH_MAX_DRAFT_LOGITS`.
                        let dst = unsafe {
                            dsp.draft_logits_batch
                                .as_ptr()
                                .cast_mut()
                                .add(((stash_base_stream + s_idx) * ks + step_j) * vocab)
                        };
                        check_cuda(
                            // SAFETY: disjoint device buffers live on `self.stream`.
                            unsafe {
                                ffi::ds_cuda_memcpy_d2d(dst.cast(), src.cast(), one_row_bytes, self.stream.raw())
                            },
                            "dspark_batch_prob_save_draft_logits",
                        )?;
                    }
                }
                check_cuda(
                    // SAFETY: `[128..128+nb*ks)` and `[64+stash_base_stream*ks..+nb*ks)` are disjoint within `MB_MAX_ROWS=192`.
                    unsafe {
                        ffi::ds_dspark_stash_draft_meta_transpose(
                            count_i32(64 + stash_base_stream * ks),
                            128,
                            count_i32(nb),
                            count_i32(ks),
                            self.stream.raw(),
                        )
                    },
                    "dspark_batch_prob_stash_meta_transpose",
                )?;
            }
            self.stream.sync()?;
            Ok(())
        })();
        match &local_res {
            Ok(()) => p2p_guard.disarm(),
            Err(err) => p2p_guard.fault(err),
        }
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;
        if self.tp.rank != 0 {
            return Ok(Vec::new());
        }
        let mut drafts = vec![[0u32; 5]; nb];
        {
            let out = self.dspark().d_out_ids.as_slice();
            for s_idx in 0..nb {
                for j in 0..ks {
                    drafts[s_idx][j] = out[(j + 1) * nb + s_idx];
                }
            }
        }
        for (s_idx, d_arr) in drafts.iter().enumerate() {
            self.validate_output_tokens(&format!("dspark_draft_batch_prob[{s_idx}]"), &d_arr[..ks])?;
        }
        Ok(drafts)
    }

    /// Generate 5 probabilistic draft tokens (`J-M-Recipes` Card BR4) in ONE CUDA graph launch,
    /// leaving Markov-augmented `[5, vocab]` F32 draft logits in `dsp.draft_logits` for exact
    /// on-GPU speculative rejection sampling against the backbone target logits!
    ///
    /// # Errors
    ///
    /// Returns the drafter's `# Errors` (launch, sync, or emitted-token validation).
    pub fn dspark_draft_5_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<[u32; 5]> {
        self.dspark_draft_k_prob(seq_slot, start_pos, first_tok, temperature, top_p, rng_state, 5, None)
    }

    /// Generate `k_steps` (1..5) drafts, optionally stashing the draft logits for a batched verify.
    ///
    /// # Errors
    ///
    /// Returns the CUDA launch/sync error, a missing recorded graph, and the emitted-token
    /// validation error.
    #[expect(
        clippy::too_many_arguments,
        reason = "the drafter's ABI is the request's sampling state (slot, position, token, temp, top-p, RNG, k, stash)"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one launch of the recorded k-step graph plus its optional draft-logits stash"
    )]
    pub fn dspark_draft_k_prob(
        &mut self,
        seq_slot: i32,
        start_pos: i32,
        first_tok: u32,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
        k_steps: usize,
        stash_batch_idx: Option<usize>,
    ) -> Result<[u32; 5]> {
        self.validate_draft_item("dspark_draft_k_prob", seq_slot, first_tok)?;
        ensure!(self.dspark.is_some(), "dspark not loaded");
        ensure!(
            ds41::DSPARK_BLOCK_SIZE <= self.scratch.max_batch,
            "dspark_draft_k_prob block={} exceeds max_batch={}",
            ds41::DSPARK_BLOCK_SIZE,
            self.scratch.max_batch
        );
        let rng_snapshot = *rng_state;
        if let Some(ref followers) = self.tp_followers {
            followers.ensure_ready()?;
            followers.send_all(|| tp4::TpCmd::DsparkDraftKProb {
                seq_slot,
                start_pos,
                first_tok,
                temperature,
                top_p,
                rng_state: rng_snapshot,
                k_steps,
                stash_batch_idx,
            })?;
        }
        let mut p2p_guard = tp4::P2pCollectiveGuard::for_followers(
            "DsparkDraftKProb",
            self.tp_followers.as_ref(),
        );
        let local_res = (|| -> Result<()> {
            {
                let rank0_sampling = self.tp.rank == 0 || self.tp.world_size <= 1;
                let dsp = self.dspark_mut();
                let tids = dsp.d_draft_tids.as_mut_slice();
                tids[0] = first_tok;
                for tid in tids.iter_mut().take(5).skip(1) {
                    *tid = ds41::DSPARK_NOISE_TOKEN_ID;
                }
                let pos = dsp.d_draft_pos.as_mut_slice();
                let slots = dsp.d_draft_slots.as_mut_slice();
                for i in 0..5 {
                    pos[i] = start_pos + 1 + count_i32(i);
                    slots[i] = seq_slot;
                }
                dsp.d_start_pos.as_mut_slice()[0] = start_pos;
                dsp.d_out_ids.as_mut_slice()[0] = first_tok;
                if rank0_sampling {
                    dsp.d_prob_temp.as_mut_slice()[0] = temperature;
                    dsp.d_prob_top_p.as_mut_slice()[0] = top_p;
                    for slot in dsp.d_prob_rng_u.as_mut_slice().iter_mut().take(5) {
                        *slot = next_uniform_f32(rng_state);
                    }
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let ks = match k_steps {
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                _ => 5,
            };
            if let Some(s_idx) = stash_batch_idx {
                ensure!(
                    (s_idx + 1).saturating_mul(ks) <= super::DSPARK_BATCH_MAX_DRAFT_LOGITS,
                    "dspark_draft_k_prob stash_batch_idx={s_idx} ks={ks} exceeds DSPARK_BATCH_MAX_DRAFT_LOGITS ({})",
                    super::DSPARK_BATCH_MAX_DRAFT_LOGITS
                );
            }
            let has_graph = {
                let dsp = self.dspark();
                match ks {
                    1 => dsp.draft_prob_graph_k1.is_some(),
                    2 => dsp.draft_prob_graph_k2.is_some(),
                    3 => dsp.draft_prob_graph_k3.is_some(),
                    4 => dsp.draft_prob_graph_k4.is_some(),
                    _ => dsp.draft_prob_graph.is_some(),
                }
            };
            if has_graph {
                let dsp = self.dspark();
                dsp.draft_prob_graph_for(ks).launch(&self.stream)?;
                if self.tp.rank == 0 && let Some(s_idx) = stash_batch_idx {
                    let vocab = ds41::VOCAB_SIZE;
                    // SAFETY: `(s_idx + 1) * ks <= DSPARK_BATCH_MAX_DRAFT_LOGITS` was validated above.
                    let dst = unsafe {
                        dsp.draft_logits_batch.as_ptr().cast_mut().add(s_idx * ks * vocab)
                    };
                    check_cuda(
                        // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over live buffers sized for `ks <= 5`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                dst.cast(),
                                dsp.draft_logits.as_ptr().cast(),
                                ks * vocab * std::mem::size_of::<f32>(),
                                self.stream.raw(),
                            )
                        },
                        "dspark_batch_save_draft_logits",
                    )?;
                    check_cuda(
                        // SAFETY: `64 + (s_idx + 1) * ks <= 128 < MB_MAX_ROWS (192)`.
                        unsafe {
                            ffi::ds_dspark_stash_draft_meta(
                                count_i32(64 + s_idx * ks),
                                count_i32(ks),
                                self.stream.raw(),
                            )
                        },
                        "dspark_stash_draft_meta",
                    )?;
                }
                self.stream.sync()?;
            } else {
                self.record_dspark_draft(
                    DsparkDraftMath::Probabilistic,
                    1,
                    ks,
                    ds41::DSPARK_BLOCK_SIZE,
                    &self.stream,
                )?;
                self.stream.sync()?;
                let graph = CudaGraphExec::capture(&self.stream, |st| {
                    self.record_dspark_draft(
                        DsparkDraftMath::Probabilistic,
                        1,
                        ks,
                        ds41::DSPARK_BLOCK_SIZE,
                        st,
                    )
                })?;
                let dsp = self.dspark_mut();
                match ks {
                    1 => dsp.draft_prob_graph_k1 = Some(graph),
                    2 => dsp.draft_prob_graph_k2 = Some(graph),
                    3 => dsp.draft_prob_graph_k3 = Some(graph),
                    4 => dsp.draft_prob_graph_k4 = Some(graph),
                    _ => dsp.draft_prob_graph = Some(graph),
                }
                if self.tp.rank == 0 && let Some(s_idx) = stash_batch_idx {
                    let dsp = self.dspark();
                    let vocab = ds41::VOCAB_SIZE;
                    // SAFETY: `(s_idx + 1) * ks <= DSPARK_BATCH_MAX_DRAFT_LOGITS` was validated above.
                    let dst = unsafe {
                        dsp.draft_logits_batch.as_ptr().cast_mut().add(s_idx * ks * vocab)
                    };
                    check_cuda(
                        // SAFETY: `ds_cuda_memcpy_d2d` runs on the step stream over live buffers sized for `ks <= 5`.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                dst.cast(),
                                dsp.draft_logits.as_ptr().cast(),
                                ks * vocab * std::mem::size_of::<f32>(),
                                self.stream.raw(),
                            )
                        },
                        "dspark_batch_save_draft_logits",
                    )?;
                    check_cuda(
                        // SAFETY: `64 + (s_idx + 1) * ks <= 128 < MB_MAX_ROWS (192)`.
                        unsafe {
                            ffi::ds_dspark_stash_draft_meta(
                                count_i32(64 + s_idx * ks),
                                count_i32(ks),
                                self.stream.raw(),
                            )
                        },
                        "dspark_stash_draft_meta",
                    )?;
                    self.stream.sync()?;
                }
            }
            Ok(())
        })();
        match &local_res {
            Ok(()) => p2p_guard.disarm(),
            Err(err) => p2p_guard.fault(err),
        }
        let follow_res = if let Some(ref followers) = self.tp_followers {
            followers.wait_all()
        } else {
            Ok(())
        };
        local_res.and(follow_res)?;
        if self.tp.rank != 0 {
            return Ok([0u32; 5]);
        }
        let draft = {
            let out = self.dspark().d_out_ids.as_slice();
            [out[1], out[2], out[3], out[4], out[5]]
        };
        self.validate_output_tokens("dspark_draft_5_prob", &draft[..k_steps.min(5)])?;
        Ok(draft)
    }

}
