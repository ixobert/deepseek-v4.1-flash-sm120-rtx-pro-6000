
    use super::*;

    use crate::nums::{count_i32, token_u32};

    #[test]
    fn sample_batch_logits_keeps_per_request_temperature_and_top_p() {
        // 3 sequences in one batch sharing identical logits where token 2 is highest (1.0)
        // and tokens 0, 1, 3 are close behind (0.95).
        // Seq 0: greedy (temp=0.0) -> must ALWAYS pick token 2 even with stochastic batchmates.
        // Seq 1: narrow nucleus (temp=1.0, top_p=0.01) -> must ALWAYS pick token 2.
        // Seq 2: full stochastic (temp=1.0, top_p=1.0) -> must sample non-argmax tokens across draws.
        let vocab = 4usize;
        let row = [0.95f32, 0.95, 1.0, 0.95];
        let mut logits = Vec::with_capacity(3 * vocab);
        for _ in 0..3 {
            logits.extend_from_slice(&row);
        }
        let temps = [0.0f32, 1.0, 1.0];
        let top_ps = [1.0f32, 0.01, 1.0];

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut seq2_saw_non_argmax = false;
        for _ in 0..64 {
            let toks = sample_batch_logits(&logits, vocab, &temps, &top_ps, &mut rng).unwrap();
            assert_eq!(toks[0], 2, "greedy sequence must not inherit batchmate temperature");
            assert_eq!(toks[1], 2, "top_p=0.01 must stay on highest-probability token");
            if toks[2] != 2 {
                seq2_saw_non_argmax = true;
            }
        }
        assert!(
            seq2_saw_non_argmax,
            "stochastic sequence with temp=1.0, top_p=1.0 should sample beyond argmax"
        );
    }

    #[test]
    fn sample_top_p_honors_small_and_full_nucleus_boundaries() {
        // 1. With 256 equal logits (p = 1/256 ≈ 0.0039), top_p = 0.001 must keep only 1 token.
        let equal_256 = vec![0.0f32; 256];
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..64 {
            let tok = sample_top_p(&equal_256, 1.0, 0.001, &mut rng).unwrap();
            assert_eq!(tok, 0, "top_p=0.001 over 256 equal logits must keep only token 0");
        }

        // 2. With 512 equal logits, top_p = 1.0 must sample across the full distribution (>= 256 included).
        let equal_512 = vec![0.0f32; 512];
        let mut saw_upper_half = false;
        let mut saw_lower_half = false;
        for _ in 0..128 {
            let tok = sample_top_p(&equal_512, 1.0, 1.0, &mut rng).unwrap();
            if tok >= 256 {
                saw_upper_half = true;
            } else {
                saw_lower_half = true;
            }
        }
        assert!(
            saw_lower_half && saw_upper_half,
            "top_p=1.0 over 512 equal logits must not truncate at 256 candidates"
        );
    }

    #[test]
    fn sample_batch_logits_rejects_all_non_finite_rows() {
        let mut rng = 0x1234u64;
        let all_nan = [f32::NAN; 4];
        assert!(sample_batch_logits(&all_nan, 4, &[0.0], &[1.0], &mut rng).is_err());
        assert!(sample_batch_logits(&all_nan, 4, &[1.0], &[0.9], &mut rng).is_err());
        let all_neg_inf = [f32::NEG_INFINITY; 4];
        assert!(sample_batch_logits(&all_neg_inf, 4, &[0.0], &[1.0], &mut rng).is_err());
        assert!(sample_batch_logits(&all_neg_inf, 4, &[1.0], &[1.0], &mut rng).is_err());
    }

    #[test]
    fn seq_slot_reuse_write_before_read_invariants_hold_from_pos_zero() {
        // Mirrors the exact index formulas in ds_norm_rope.cu across two back-to-back sequences
        // reusing the same seq_slot (no buffer zeroing between sequences):
        // - window_kv: writes pos % 128, reads (pos - t) % 128 for t <= pos
        // - comp_kv_state (ratio=2): writes pos & 1; at odd pos reads slot 0
        // - compress_kv/index_k: writes pos / ratio when (pos + 1) % ratio == 0,
        //   reads 0..min((pos + 1) / ratio, max_comp_len)
        const WIN: usize = ds41::SLIDING_WINDOW;
        const MAX_COMP: usize = 4096;

        // Generation tags written by sequence 1 (tag=1) then reused by sequence 2 (tag=2).
        let mut win_tag = [0u8; WIN];
        let mut comp_state_tag = [0u8; 2];
        let mut comp_kv_r2_tag = vec![0u8; MAX_COMP];
        let mut comp_kv_r1_tag = vec![0u8; MAX_COMP];

        for (seq_tag, seq_len) in [(1u8, 300usize), (2u8, 260usize)] {
            for pos in 0..seq_len {
                // 1. Sliding window write-then-read
                win_tag[pos % WIN] = seq_tag;
                for t in 0..WIN {
                    if t <= pos {
                        let ring_slot = (pos - t) % WIN;
                        assert_eq!(
                            win_tag[ring_slot], seq_tag,
                            "stale window_kv read at seq={seq_tag} pos={pos} t={t}"
                        );
                    }
                }

                // 2. Compressor ratio=2 pair state + compressed KV write-then-read
                let pair_slot = pos & 1;
                comp_state_tag[pair_slot] = seq_tag;
                if pair_slot == 1 {
                    assert_eq!(
                        comp_state_tag[0], seq_tag,
                        "stale comp_kv_state[0] read at seq={seq_tag} pos={pos}"
                    );
                }
                if (pos + 1) % 2 == 0 {
                    let comp_slot = pos / 2;
                    if comp_slot < MAX_COMP {
                        comp_kv_r2_tag[comp_slot] = seq_tag;
                    }
                }
                let comp_len_r2 = pos.div_ceil(2).min(MAX_COMP);
                for (c, tag) in comp_kv_r2_tag.iter().enumerate().take(comp_len_r2) {
                    assert_eq!(
                        *tag, seq_tag,
                        "stale compress_kv(ratio=2) read at seq={seq_tag} pos={pos} c={c}"
                    );
                }

                // 3. Compressor ratio=1 compressed KV write-then-read
                if pos < MAX_COMP {
                    comp_kv_r1_tag[pos] = seq_tag;
                }
                let comp_len_r1 = (pos + 1).min(MAX_COMP);
                for (c, tag) in comp_kv_r1_tag.iter().enumerate().take(comp_len_r1) {
                    assert_eq!(
                        *tag, seq_tag,
                        "stale compress_kv(ratio=1) read at seq={seq_tag} pos={pos} c={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn runner_bounds_reject_invalid_n_tokens_seq_slot_and_pos_before_cuda() {
        // Boundary: n_tokens == 64 allowed when max_batch == 64; 0 and 65 rejected.
        let tids64 = vec![1u32; MAX_RUNNER_TOKENS];
        let pos64 = vec![0i32; MAX_RUNNER_TOKENS];
        let slots64: Vec<i32> = (0..count_i32(MAX_RUNNER_TOKENS)).collect();
        let hist64 = vec![[2i64; 3]; MAX_RUNNER_TOKENS];
        let temps64 = vec![0.0f32; MAX_RUNNER_TOKENS];
        let top_ps64 = vec![1.0f32; MAX_RUNNER_TOKENS];
        validate_forward_real_step_inputs(
            &tids64,
            &pos64,
            &slots64,
            &hist64,
            &temps64,
            &top_ps64,
            MAX_RUNNER_TOKENS,
            MAX_RUNNER_TOKENS,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("n_tokens=64 with max_batch=64 must pass");
        validate_forward_step_inputs(
            &tids64,
            &pos64,
            MAX_RUNNER_TOKENS,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("forward_step n_tokens=64 must pass");

        // n_tokens == 0 rejected
        assert!(
            validate_forward_real_step_inputs(&[], &[], &[], &[], &[], &[], 8, 8, GB300_ACTUAL_MAX_CONTEXT_TOKENS).is_err(),
            "empty forward_real_step must be rejected"
        );
        assert!(
            validate_forward_step_inputs(&[], &[], 8, GB300_ACTUAL_MAX_CONTEXT_TOKENS).is_err(),
            "empty forward_step must be rejected"
        );

        // n_tokens == 65 rejected even if max_batch >= 65
        let tids65 = vec![1u32; MAX_RUNNER_TOKENS + 1];
        let pos65 = vec![0i32; MAX_RUNNER_TOKENS + 1];
        let slots65: Vec<i32> = (0..=count_i32(MAX_RUNNER_TOKENS)).collect();
        let hist65 = vec![[2i64; 3]; MAX_RUNNER_TOKENS + 1];
        let temps65 = vec![0.0f32; MAX_RUNNER_TOKENS + 1];
        let top_ps65 = vec![1.0f32; MAX_RUNNER_TOKENS + 1];
        let err65 = validate_forward_real_step_inputs(
            &tids65, &pos65, &slots65, &hist65, &temps65, &top_ps65, 128, 128, GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .unwrap_err();
        assert!(
            err65.to_string().contains("64"),
            "error for n_tokens=65 must mention MAX_RUNNER_TOKENS=64"
        );
        assert!(
            validate_forward_step_inputs(&tids65, &pos65, 128, GB300_ACTUAL_MAX_CONTEXT_TOKENS).is_err(),
            "forward_step n_tokens=65 must be rejected"
        );

        // n_tokens > max_batch rejected
        assert!(
            validate_forward_real_step_inputs(
                &[1, 2, 3], &[0, 0, 0], &[0, 1, 0], &[[2; 3]; 3], &[0.0; 3], &[1.0; 3], 2, 2, GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err(),
            "n_tokens > max_batch must be rejected"
        );

        // seq_slot < 0 or seq_slot >= max_kv_slots rejected
        for bad_slot in [-1i32, 4] {
            assert!(
                validate_forward_real_step_inputs(
                    &[1], &[0], &[bad_slot], &[[2; 3]], &[0.0], &[1.0], 4, 4, GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                )
                .is_err(),
                "out-of-bounds seq_slot={bad_slot} must be rejected"
            );
        }
    }

    #[test]
    fn max_kv_slots_decoupled_from_max_batch_enforces_independent_bounds() {
        // Specialist mode: max_kv_slots = 16 paired with verify_max_batch = 48 or 64.
        // Batched DSpark C=16 verify sends 48 (k=2) or 64 (k=3) tokens across slots 0..16.
        for verify_max_batch in [48usize, 64] {
            let tids = vec![1u32; verify_max_batch];
            let pos: Vec<i32> = (0..count_i32(verify_max_batch)).collect();
            let slots: Vec<i32> = (0..verify_max_batch)
                .map(|i| count_i32(i % 16))
                .collect();
            let hists = vec![[2i64; 3]; verify_max_batch];
            let temps = vec![0.0f32; verify_max_batch];
            let top_ps = vec![1.0f32; verify_max_batch];
            validate_forward_real_step_inputs(
                &tids,
                &pos,
                &slots,
                &hists,
                &temps,
                &top_ps,
                verify_max_batch,
                16,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .expect("verify_max_batch tokens over slots 0..16 must pass when max_kv_slots=16");

            // Idle warmup DecodeGraph(wb) uses seq_slot=0 for all wb tokens (wb > max_kv_slots).
            let zero_slots = vec![0i32; verify_max_batch];
            validate_forward_real_step_inputs(
                &tids,
                &pos,
                &zero_slots,
                &hists,
                &temps,
                &top_ps,
                verify_max_batch,
                16,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .expect("warmup DecodeGraph(wb) with all seq_slots=0 must pass when wb > max_kv_slots");

            // Any seq_slot >= max_kv_slots (even when < max_batch!) MUST be rejected before CUDA.
            let mut oob_slots = slots;
            oob_slots[verify_max_batch - 1] = 16;
            let err = validate_forward_real_step_inputs(
                &tids,
                &pos,
                &oob_slots,
                &hists,
                &temps,
                &top_ps,
                verify_max_batch,
                16,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("[0, 16)"),
                "OOB seq_slot=16 with max_kv_slots=16 and max_batch={verify_max_batch} must report [0, 16), got: {err}"
            );
        }

        // n_tokens=49 > max_batch=48 must still reject even with valid slot 0.
        assert!(
            validate_forward_real_step_inputs(
                &[1u32; 49],
                &[0i32; 49],
                &[0i32; 49],
                &[[2i64; 3]; 49],
                &[0.0f32; 49],
                &[1.0f32; 49],
                48,
                16,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err(),
            "n_tokens=49 must be rejected when max_batch=48"
        );
    }

    #[test]
    fn runner_bounds_reject_invalid_pos_before_cuda() {
        // Forward rows must carry a position inside the native context, checked before any CUDA call.
        // pos boundaries: 1_048_575 ok, 1_048_576 and -1 rejected
        validate_forward_real_step_inputs(
            &[1],
            &[count_i32(GB300_ACTUAL_MAX_CONTEXT_TOKENS - 1)],
            &[0],
            &[[2; 3]],
            &[0.0],
            &[1.0],
            4,
            4,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
        )
        .expect("pos=1_048_575 must pass");
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[count_i32(GB300_ACTUAL_MAX_CONTEXT_TOKENS)],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err(),
            "pos == max_seq_len must be rejected"
        );
        assert!(
            validate_forward_real_step_inputs(
                &[1],
                &[-1],
                &[0],
                &[[2; 3]],
                &[0.0],
                &[1.0],
                4,
                4,
                GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            )
            .is_err(),
            "negative pos must be rejected"
        );

        // token_id >= VOCAB_SIZE (including u32::MAX sentinel) rejected before CUDA
        for bad_tok in [token_u32(ds41::VOCAB_SIZE), u32::MAX] {
            assert!(
                validate_forward_step_inputs(
                    &[bad_tok],
                    &[0],
                    4,
                    GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                )
                .is_err(),
                "forward_step out-of-vocab token must be rejected"
            );
            assert!(
                validate_forward_real_step_inputs(
                    &[bad_tok],
                    &[0],
                    &[0],
                    &[[2; 3]],
                    &[0.0],
                    &[1.0],
                    4,
                    4,
                    GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                )
                .is_err(),
                "forward_real_step out-of-vocab token must be rejected"
            );
        }
    }


    #[test]
    fn prefill_dspark_seed_window_skips_early_chunks_and_covers_tail_ring() {
        // Short prompt (<= 257 tokens): every chunk must seed DSpark.
        assert!(prefill_chunk_needs_dspark_seed(0, 16, 64, None));
        assert!(prefill_chunk_needs_dspark_seed(0, 16, 256, Some(255)));

        // Long 16,000-token prompt with default snapshot target = plen - 1 = 15,999:
        // tail ring covers [15,743 .. 16,000).
        let plen = 16_000;
        let target = Some(plen - 1);
        assert!(!prefill_chunk_needs_dspark_seed(0, 16, plen, target));
        assert!(!prefill_chunk_needs_dspark_seed(8_000, 16, plen, target));
        assert!(!prefill_chunk_needs_dspark_seed(15_712, 16, plen, target)); // ends 15_728 <= 15_743
        assert!(prefill_chunk_needs_dspark_seed(15_728, 16, plen, target)); // ends 15_744 > 15_743 (includes 15_743!)
        assert!(prefill_chunk_needs_dspark_seed(15_984, 16, plen, target)); // final chunk

        // Explicit earlier shared-prefix snapshot target at 4,096:
        // seeds [3,840 .. 4,096) in addition to final tail [15,743 .. 16,000).
        assert!(!prefill_chunk_needs_dspark_seed(3_824, 16, plen, Some(4_096)));
        assert!(prefill_chunk_needs_dspark_seed(3_840, 16, plen, Some(4_096)));
        assert!(prefill_chunk_needs_dspark_seed(4_080, 16, plen, Some(4_096)));
        assert!(!prefill_chunk_needs_dspark_seed(4_096, 16, plen, Some(4_096)));

        // WindowBlock capture predicate: skips unseeded early blocks, enables seeded tail blocks.
        assert!(!prefill_block_has_dspark_seed(128, plen, target, 0, false));
        assert!(!prefill_block_has_dspark_seed(15_744, plen, target, 0, false)); // starts 15_616 < 15_743
        assert!(prefill_block_has_dspark_seed(15_872, plen, target, 0, false)); // starts 15_744 >= 15_743
        // Unsynced partial cache hit spanning a block boundary must not capture stale mtp_window_kv.
        assert!(!prefill_block_has_dspark_seed(256, 300, Some(299), 150, false));
        assert!(prefill_block_has_dspark_seed(256, 300, Some(299), 150, true));
    }

    #[test]
    fn prefill_window_block_and_dspark_seed_planning() {
        // Full 512-token chunk starting at 0 captures blocks 0, 1, 2, 3 when prompt_len > 512.
        assert_eq!(
            prefill_completed_window_blocks(0, 0, 512, 1000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![0, 1, 2, 3]
        );
        // When end_pos == prompt_len (512), block 3 ends AT prompt_len so only 0, 1, 2 are captured
        // (matching `new_pos < plen` in capture_prefill_window_block).
        assert_eq!(
            prefill_completed_window_blocks(0, 0, 512, 512, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![0, 1, 2]
        );
        // Partial-prefix restore at even pos 15642 (existing_blocks = 122), chunk k = 256 -> [15642..15898).
        // Block 122 covers [15616..15744) (starts only 26 tokens before start_pos <= 128!) and 123 covers [15744..15872).
        assert_eq!(
            prefill_completed_window_blocks(122, 15642, 256, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP),
            vec![122, 123]
        );
        // Past MAX_PREFIX_WIN_BLOCKS_PER_SNAP (1024 blocks = 131,072 tokens), no more WindowBlocks captured.
        assert_eq!(
            prefill_completed_window_blocks(
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK,
                512,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP * PREFIX_WIN_BLOCK + 8192,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP
            ),
            Vec::<usize>::new()
        );

        // DSpark seed is skipped in the middle of a 64k prompt past 32k without pending blocks,
        // enabled when capturing blocks, approaching target, or within last WINDOW_RING_CAP=256 tokens.
        assert!(!prefill_needs_dspark_seed(40000, 512, 63189, Some(63188), false, false));
        assert!(prefill_needs_dspark_seed(0, 512, 63189, Some(63188), false, true));
        assert!(prefill_needs_dspark_seed(62464, 512, 63189, Some(63188), false, false));
        assert!(prefill_needs_dspark_seed(15000, 512, 63189, Some(15600), false, false));
        assert!(prefill_needs_dspark_seed(62677, 512, 63189, None, true, false));
    }

    #[test]
    fn prefill_m8192_ring_aliases_and_strip_decomposition_invariants() {
        assert_eq!(PREFILL_MAX_M, 8192);
        assert_eq!(PREFILL_ATTN_STRIP_M, 8192);
        assert_eq!(PREFILL_DSPARK_TAIL_M, 512);
        assert_eq!(EXP_STRIDE, 18_800_640);
        // Rolling ring must hold prior SLIDING_WINDOW (128) + PREFILL_ATTN_STRIP_M (512) with zero
        // wraparound within any strip, and be an exact multiple of 128 (WindowBlock) and 256 (WINDOW_RING_CAP).
        const { assert!(PREFILL_WIN_RING >= ds41::SLIDING_WINDOW + PREFILL_ATTN_STRIP_M) };
        assert_eq!(PREFILL_WIN_RING % PREFIX_WIN_BLOCK, 0);
        assert_eq!(PREFILL_WIN_RING % WINDOW_RING_CAP, 0);
        assert_eq!(MAX_WIN_BOUNCE_SLOTS, 64);
        assert_eq!(MAX_MTP_BOUNCE_SLOTS, 4);

        // Non-overlapping alias checks:
        // 1) h_hc holds moe_a_f16 + moe_act_f16 during routed MoE
        let hc_elems = PREFILL_MAX_M * ds41::HC_MULT * ds41::HIDDEN_SIZE;
        let moe_alias_elems =
            PREFILL_MAX_M * ds41::HIDDEN_SIZE + PREFILL_MAX_M * ds41::NUM_EXPERTS_PER_TOK * ds41::MOE_INTERMEDIATE_SIZE;
        assert!(moe_alias_elems <= hc_elems);
        // 2) cand_blocks (L20..L36) holds dspark_main_hidden (L37..L39)
        let cand_bytes = PREFILL_MAX_M * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_bytes = PREFILL_DSPARK_TAIL_M * 3 * ds41::HIDDEN_SIZE * std::mem::size_of::<u16>();
        assert!(dspark_bytes <= cand_bytes);
        // 3) cuBLASLt M=8192 activation & swizzled scale factor buffer bounds
        let max_act_fp8 = PREFILL_ATTN_STRIP_M * (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM);
        assert!(max_act_fp8 <= 8192 * 32768);
        let max_act_fp8_aux = PREFILL_ATTN_STRIP_M * ds41::HIDDEN_SIZE;
        assert!(max_act_fp8_aux <= 8192 * 8192);
        let pad_m = PREFILL_ATTN_STRIP_M.div_ceil(128) * 128;
        let wo_a_group_k_blks = (ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS) / 32;
        let wo_a_pad_k = wo_a_group_k_blks.div_ceil(4) * 4;
        assert!(ds41::O_GROUPS * pad_m * wo_a_pad_k <= 16 * 1024 * 1024);
        let engram_k_blks = (ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM) / 32;
        let engram_pad_k = engram_k_blks.div_ceil(4) * 4;
        assert!(pad_m * engram_pad_k <= 16 * 1024 * 1024);
        let engram_out_elems = PREFILL_ATTN_STRIP_M * (ds41::HC_MULT + 1) * ds41::HIDDEN_SIZE;
        let q_out_elems = PREFILL_ATTN_STRIP_M * ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        assert!(engram_out_elems <= q_out_elems);

        // 8192-token chunk captures 64 consecutive 128-token WindowBlocks cleanly, and per-strip
        // rolling capture partitions all 64 blocks with every block captured exactly once!
        let blocks = prefill_completed_window_blocks(0, 0, 8192, 16000, MAX_PREFIX_WIN_BLOCKS_PER_SNAP);
        assert_eq!(blocks, (0..64).collect::<Vec<_>>());
        let mut captured = Vec::new();
        let mut so = 0usize;
        while so < 8192 {
            let sub = prefill_strip_pow2(8192 - so, PREFILL_ATTN_STRIP_M);
            let strip_start = so;
            let strip_end = so + sub;
            for &b_idx in &blocks {
                let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                if b_end > strip_start && b_end <= strip_end {
                    captured.push(b_idx);
                }
            }
            so += sub;
        }
        assert_eq!(captured, blocks);

        // Strip decomposition of arbitrary multiple-of-64 chunks only yields power-of-2 strips <= PREFILL_ATTN_STRIP_M (8192)!
        for &k in &[64usize, 128, 192, 512, 1024, 1408, 1728, 2048, 3456, 3776, 4096, 8192] {
            let mut so = 0usize;
            while so < k {
                let sub = prefill_strip_pow2(k - so, PREFILL_ATTN_STRIP_M);
                assert!(
                    matches!(sub, 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192),
                    "unexpected strip {sub} for k={k}"
                );
                so += sub;
            }
            assert_eq!(so, k);
        }
    }

    #[test]
    fn prefill_indexer_compact_stride_and_batch_planning() {
        let score_cap = 16 * 1_048_576; // 64 MiB existing idx_score_scratch
        let cand_cap = 16 * (1_048_576 / 8); // 8 MiB existing cand_block_scores
        // 8k prompt (~16k tokens): full 512-token strip fits in 1 launch across all modes!
        for &(mode, ratio, max_clen) in &[(0, 2, 524_288), (1, 1, 1_048_576), (2, 1, 1_048_576)] {
            let (ss, cs, b) =
                prefill_indexer_compact_plan(16_000, 512, ratio, max_clen, mode, score_cap, cand_cap);
            assert_eq!(b, 512);
            assert!(b * ss <= score_cap);
            if mode == 1 {
                assert!(b * cs <= cand_cap);
            }
        }
        // 32k prompt (~63.2k tokens): L2/8/14 (512), L20 (256 = exact 2 launches), L24..36 (512)!
        let (ss0, _, b0) = prefill_indexer_compact_plan(63_200, 512, 2, 524_288, 0, score_cap, cand_cap);
        assert_eq!(b0, 512);
        assert!(b0 * ss0 <= score_cap);
        let (ss1, cs1, b1) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 1, score_cap, cand_cap);
        assert_eq!(b1, 256);
        assert!(b1 * ss1 <= score_cap && b1 * cs1 <= cand_cap);
        let (ss2, _, b2) = prefill_indexer_compact_plan(63_200, 512, 1, 1_048_576, 2, score_cap, cand_cap);
        assert_eq!(b2, 512);
        assert_eq!(ss2, 16_384);
        assert!(b2 * ss2 <= score_cap);
        // Full 1M context (1,048,575): scales cleanly down to 16 on L20, 32 on L2/8/14, 512 on L24..36!
        let (ss_1m, cs_1m, b_1m) =
            prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 1, score_cap, cand_cap);
        assert_eq!(b_1m, 16);
        assert!(b_1m * ss_1m <= score_cap && b_1m * cs_1m <= cand_cap);
        let (_, _, b_1m_c2) =
            prefill_indexer_compact_plan(1_048_575, 512, 1, 1_048_576, 2, score_cap, cand_cap);
        assert_eq!(b_1m_c2, 512);
    }

    /// Static TLA+ spec conformance smoke check against `specs/Gb300Engine.tla`.
    ///
    /// NOTE: This test feeds a hardcoded 2-state JSONL trace to `everystate conform` to verify
    /// that the TLA+ specification and `everystate` CLI remain healthy; it does NOT record a live
    /// execution trace from `Gb300ModelRunner`.
    #[test]
    fn everystate_conform_engine_protocol_trace() {
        use std::io::Write as _;
        let trace = [
            r#"{"state":{"slotPhase":{"1":"idle","2":"idle","3":"idle"},"chunksLeft":{"1":0,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
            r#"{"state":{"slotPhase":{"1":"prefill_short","2":"idle","3":"idle"},"chunksLeft":{"1":1,"2":0,"3":0},"hbmFree":3,"wedged":false,"prefillAsyncInFlight":false,"prefillSlot":0,"prefillLayer":0,"stageBankSeq":0,"bankState":{"0":"free","1":"free"},"bankCompSynced":{"0":true,"1":true},"bankOverwrites":[],"hotSwapRace":false,"engramExpected":0,"engramReady":0}}"#,
        ];
        let tmp = std::env::temp_dir().join("ds_gb300_engine_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace");
        for line in &trace {
            writeln!(f, "{line}").expect("write trace");
        }
        drop(f);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/Gb300Engine.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/Gb300Engine.tla").to_str().unwrap(),
            ])
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "Gb300Engine conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn partial_prefix_restore_len_respects_tail_ring_and_adjacent_odd_images() {
        use crate::vision::ImageSpanKey;
        use super::prefix_cache::compute_partial_prefix_restore_len;

        // Case 1: Image clamp pushes `pos` from inside tail-ring (398, tail_valid_from=244) down to 200
        // (outside tail-ring!) when window_blocks is empty -> must clamp to 0 instead of panicking on empty blocks.
        let img = ImageSpanKey { start: 200, end: 400, hash: [1, 2] };
        assert_eq!(
            compute_partial_prefix_restore_len(398, 244, &[], &[img], &[img]),
            0
        );
        // With blocks [0, 1] (covering 0..256 >= 200), 200 is even, outside image, and covered -> 200.
        assert_eq!(
            compute_partial_prefix_restore_len(398, 244, &[0, 1], &[img], &[img]),
            200
        );

        // Case 2: Adjacent images with odd boundary [100..151) and [151..200).
        // Clamping lcp=170 hits 151 (odd) -> & !1 = 150 (inside img1!) -> fixed-point clamps to 100!
        let img1 = ImageSpanKey { start: 100, end: 151, hash: [3, 4] };
        let img2 = ImageSpanKey { start: 151, end: 200, hash: [5, 6] };
        assert_eq!(
            compute_partial_prefix_restore_len(170, 244, &[0, 1, 2, 3], &[img1, img2], &[img1, img2]),
            100
        );

        // Case 3 (C1 Scenario A/B): Snapshot saved at slen=576 after block-restore at 512 has
        // tail_valid_from = 384 (NOT 576-256=320). A Turn 3 match at lcp=480 needs [352..480),
        // which is < 384 -> must NOT use tail ring and must clamp to block boundary 384!
        assert_eq!(
            compute_partial_prefix_restore_len(480, 384, &[0, 1, 2], &[], &[]),
            384
        );
        // Match at lcp=520 needs [392..520), and 392 >= 384 -> safe to use tail ring -> 520!
        assert_eq!(
            compute_partial_prefix_restore_len(520, 384, &[0, 1, 2], &[], &[]),
            520
        );
    }

    #[test]
    fn dspark_batch_k_drafts_respects_all_buffer_and_meta_invariants() {
        use super::{
            DSPARK_BATCH_MAX_DRAFT_LOGITS, DSPARK_BATCH_MAX_STREAMS, KvDtype,
            dspark_batch_k_drafts, slot_kv_vram_max_toks,
        };

        // Exact C=16/C=32 schedule (keeps C=2..4 on B<=16 megakernel path, C=5..16 on B<=32 bf_stream
        // with k=1 for C=11..16 so 100% of C=1..16 runs inside batched DSpark).
        assert_eq!(dspark_batch_k_drafts(0, 32), None, "nb=0 must disable batch DSpark");
        assert_eq!(dspark_batch_k_drafts(1, 32), None, "nb=1 uses single-stream DSpark");
        assert_eq!(dspark_batch_k_drafts(2, 32), Some(5), "nb=2 at verify=32 must use k=5 (verify=12)");
        assert_eq!(dspark_batch_k_drafts(3, 32), Some(5), "nb=3 at verify=32 must use k=5 (verify=18)");
        assert_eq!(dspark_batch_k_drafts(4, 32), Some(5), "nb=4 at verify=32 must use k=5 (verify=24)");
        assert_eq!(dspark_batch_k_drafts(5, 32), Some(5), "nb=5 at verify=32 must use k=5 (verify=30)");
        assert_eq!(dspark_batch_k_drafts(6, 32), Some(4), "nb=6 at verify=32 must use k=4 (verify=30)");
        assert_eq!(dspark_batch_k_drafts(7, 32), Some(3), "nb=7 at verify=32 must use k=3 (verify=28)");
        assert_eq!(dspark_batch_k_drafts(8, 32), Some(3), "nb=8 at verify=32 must use k=3 (verify=32)");
        assert_eq!(dspark_batch_k_drafts(9, 32), Some(2), "nb=9 at verify=32 must use k=2 (verify=27)");
        assert_eq!(dspark_batch_k_drafts(10, 32), Some(2), "nb=10 at verify=32 must use k=2 (verify=30)");
        for nb in 11..=16 {
            assert_eq!(
                dspark_batch_k_drafts(nb, 32),
                Some(1),
                "nb={nb} at verify=32 must use k=1 (verify={})",
                nb * 2
            );
        }
        for nb in 17..=32 {
            assert_eq!(
                dspark_batch_k_drafts(nb, 32),
                None,
                "nb={nb} at verify=32 must use plain decode"
            );
        }

        // Exhaustive invariant verification across all realistic max_batch values and k-caps.
        for max_batch in [1usize, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64] {
            let (max_draft_b, max_draft_streams) = dspark_draft_limits(max_batch);
            for nb in 0..=64 {
                if let Some(base_k) = dspark_batch_k_drafts(nb, max_batch) {
                    for k_cap in 1..=5 {
                        let k = base_k.min(k_cap);
                        assert!((2..=DSPARK_BATCH_MAX_STREAMS).contains(&nb), "nb={nb} out of supported stream range");
                        assert!((1..=5).contains(&k), "k={k} out of DSpark block size range");
                        assert!(nb * (k + 1) <= max_batch, "verify batch overflow: nb={nb} k={k} max_batch={max_batch}");
                        assert!(nb * k <= DSPARK_BATCH_MAX_DRAFT_LOGITS, "draft_logits_batch overflow: nb={nb} k={k}");
                        // Stashed stream-major draft meta sits in ws->meta[64..128).
                        assert!(64 + nb * k <= 128, "stashed meta overlaps step-major staging: nb={nb} k={k}");
                        // Active step-major batched-prob chunk meta sits in ws->meta[128..192).
                        let max_s = dspark_max_draft_streams_for(max_draft_b, max_draft_streams, k);
                        assert_eq!(nb.div_ceil(max_s), 1, "single-chunk launch violated: max_batch={max_batch} nb={nb} k={k} max_s={max_s}");
                        let chunk_nb = nb.min(max_s);
                        assert!(128 + chunk_nb * k <= 192, "active chunk meta exceeds MB_MAX_ROWS=192: chunk_nb={chunk_nb} k={k}");
                        let block = dspark_batch_block_size(k);
                        assert!(chunk_nb * block <= max_draft_b && chunk_nb * block <= max_batch, "draft chunk overflow: chunk_nb={chunk_nb} block={block} max_draft_b={max_draft_b} max_batch={max_batch}");
                    }
                }
            }
        }

        // Tiered KV VRAM caps in BF16 mode (`1×512K + 3×256K` fits Rank 0 headroom).
        assert_eq!(slot_kv_vram_max_toks(0, 262_144, 524_288, KvDtype::Bf16), 524_288, "slot 0 must get full 512K GDDR7 KV cap by default in BF16");
        assert_eq!(slot_kv_vram_max_toks(0, 1_048_576, 524_288, KvDtype::Bf16), 1_048_576, "slot 0 must floor at base_max_toks when DS_KV_VRAM_MAX_TOKS=1M");
        assert_eq!(slot_kv_vram_max_toks(3, 262_144, 524_288, KvDtype::Bf16), 262_144, "slot 3 must get full 262K GDDR7 KV cap for c4_256k");
        assert_eq!(slot_kv_vram_max_toks(4, 262_144, 524_288, KvDtype::Bf16), 131_072, "slot 4 must cap at 128K GDDR7 KV for c8_128k");
        assert_eq!(slot_kv_vram_max_toks(7, 262_144, 524_288, KvDtype::Bf16), 131_072, "slot 7 must cap at 128K GDDR7 KV for c8_128k");
        assert_eq!(slot_kv_vram_max_toks(8, 262_144, 524_288, KvDtype::Bf16), 32_768, "slot 8 must cap at 32K GDDR7 KV");
        assert_eq!(slot_kv_vram_max_toks(31, 262_144, 524_288, KvDtype::Bf16), 32_768, "slot 31 must cap at 32K GDDR7 KV");
        assert_eq!(slot_kv_vram_max_toks(32, 262_144, 524_288, KvDtype::Bf16), 16_384, "overflow slot 32 must cap at 16K GDDR7 KV");
        let max_c32_live_bytes: usize = (0..32)
            .map(|s| slot_kv_vram_max_toks(s, 262_144, 524_288, KvDtype::Bf16) * KvDtype::Bf16.bytes_per_raw_tok())
            .sum();
        assert_eq!(
            max_c32_live_bytes,
            8_388_608_000,
            "worst-case 32-slot live GDDR7 KV in BF16 (1x512K + 3x256K + 4x128K + 24x32K) must be exactly 7.81 GiB/GPU"
        );
    }

    #[test]
    fn dspark_batch_k_drafts_verify48_and_64_schedules() {
        use super::dspark_batch_k_drafts;

        // Exact verify=48 schedule (C=2..5 k=5, C=6 k=4, C=7..11 k=3, C=12..16 k=2).
        for nb in 2..=5 {
            assert_eq!(dspark_batch_k_drafts(nb, 48), Some(5), "nb={nb} at verify=48 must use k=5");
        }
        assert_eq!(dspark_batch_k_drafts(6, 48), Some(4), "nb=6 at verify=48 must use k=4");
        for nb in 7..=11 {
            assert_eq!(dspark_batch_k_drafts(nb, 48), Some(3), "nb={nb} at verify=48 must use k=3");
        }
        for nb in 12..=16 {
            assert_eq!(dspark_batch_k_drafts(nb, 48), Some(2), "nb={nb} at verify=48 must use k=2");
        }
        for nb in 17..=48 {
            assert_eq!(dspark_batch_k_drafts(nb, 48), None, "nb={nb} at verify=48 must use plain decode");
        }

        // Exact verify=64 schedule (C=2..5 k=5, C=6 k=4, C=7..16 k=3).
        for nb in 2..=5 {
            assert_eq!(dspark_batch_k_drafts(nb, 64), Some(5), "nb={nb} at verify=64 must use k=5");
        }
        assert_eq!(dspark_batch_k_drafts(6, 64), Some(4), "nb=6 at verify=64 must use k=4");
        for nb in 7..=16 {
            assert_eq!(dspark_batch_k_drafts(nb, 64), Some(3), "nb={nb} at verify=64 must use k=3");
        }
        for nb in 17..=64 {
            assert_eq!(dspark_batch_k_drafts(nb, 64), None, "nb={nb} at verify=64 must use plain decode");
        }
    }

    #[test]
    fn fp4_slot_kv_vram_max_toks_and_live_budget() {
        use super::{KvDtype, slot_kv_vram_max_toks};

        // Tiered KV VRAM caps in native FP4 mode (`890 B/tok` -> 4x1M + 4x512K + 24x128K = 7.82 GiB/GPU).
        assert_eq!(
            slot_kv_vram_max_toks(0, 1_048_576, 1_048_576, KvDtype::Fp4),
            1_048_576,
            "FP4 slot 0 must get full 1M GDDR7 KV cap"
        );
        assert_eq!(
            slot_kv_vram_max_toks(3, 1_048_576, 1_048_576, KvDtype::Fp4),
            1_048_576,
            "FP4 slot 3 must get full 1M GDDR7 KV cap"
        );
        assert_eq!(
            slot_kv_vram_max_toks(4, 1_048_576, 1_048_576, KvDtype::Fp4),
            524_288,
            "FP4 slot 4 must cap at 512K GDDR7 KV"
        );
        assert_eq!(
            slot_kv_vram_max_toks(8, 1_048_576, 1_048_576, KvDtype::Fp4),
            131_072,
            "FP4 slot 8 must cap at 128K GDDR7 KV"
        );
        assert_eq!(
            slot_kv_vram_max_toks(32, 1_048_576, 1_048_576, KvDtype::Fp4),
            65_536,
            "FP4 overflow slot 32 must cap at 64K GDDR7 KV"
        );
        let max_c32_live_bytes_fp4: usize = (0..32)
            .map(|s| {
                slot_kv_vram_max_toks(s, 1_048_576, 1_048_576, KvDtype::Fp4)
                    * KvDtype::Fp4.bytes_per_raw_tok()
            })
            .sum();
        assert_eq!(
            max_c32_live_bytes_fp4,
            8_399_093_760,
            "worst-case 32-slot live GDDR7 KV in FP4 (4x1M + 4x512K + 24x128K) must be 7.82 GiB/GPU"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies TP=4 expert shard layout constants, mode gating, and full 4-rank round-trip slice reassembly in one test"
    )]
    #[expect(
        clippy::similar_names,
        reason = "paired weight/scale buffers (`w1/s1/w2/s2/w3/s3`) intentionally mirror safetensors tensor names"
    )]
    fn tp4_sharded_moe_layout_and_pack_slices_invariants() {
        assert_eq!(EXP_SHARD_INTER_TP4, 576);
        assert_eq!(EXP_SHARD_STRIDE, 4_700_160);
        assert_eq!(EXP_SHARD_STRIDE * 4, EXP_STRIDE);
        assert_eq!(
            ds41::N_ROUTED_EXPERTS * EXP_SHARD_STRIDE,
            (ds41::N_ROUTED_EXPERTS / 4) * EXP_STRIDE
        );
        assert_eq!(
            ds41::DSPARK_N_ROUTED_EXPERTS * EXP_SHARD_STRIDE,
            (ds41::DSPARK_N_ROUTED_EXPERTS / 4) * EXP_STRIDE
        );

        let full_layout = ExpertSlotLayout::for_inter(ds41::MOE_INTERMEDIATE_SIZE);
        assert_eq!(full_layout.stride, EXP_STRIDE);
        assert_eq!(full_layout.w1_off, EXP_W1_OFF);
        assert_eq!(full_layout.w1_sc_off, EXP_W1_SC_OFF);
        assert_eq!(full_layout.w2_off, EXP_W2_OFF);
        assert_eq!(full_layout.w2_sc_off, EXP_W2_SC_OFF);
        assert_eq!(full_layout.w3_off, EXP_W3_OFF);
        assert_eq!(full_layout.w3_sc_off, EXP_W3_SC_OFF);

        let shard_layout = ExpertSlotLayout::for_inter(EXP_SHARD_INTER_TP4);
        assert_eq!(shard_layout.stride, EXP_SHARD_STRIDE);
        assert_eq!(shard_layout.w1_off, EXP_SHARD_W1_OFF);
        assert_eq!(shard_layout.w1_sc_off, EXP_SHARD_W1_SC_OFF);
        assert_eq!(shard_layout.w2_off, EXP_SHARD_W2_OFF);
        assert_eq!(shard_layout.w2_sc_off, EXP_SHARD_W2_SC_OFF);
        assert_eq!(shard_layout.w3_off, EXP_SHARD_W3_OFF);
        assert_eq!(shard_layout.w3_sc_off, EXP_SHARD_W3_SC_OFF);

        // Pure TP-sharded MoE policy checks (deterministic, zero env mutation).
        assert!(should_use_tp_sharded_moe(4, None, None));
        assert!(should_use_tp_sharded_moe(4, Some("0"), Some("0")));
        assert!(!should_use_tp_sharded_moe(4, Some("1"), None));
        assert!(!should_use_tp_sharded_moe(4, None, Some("1")));
        assert!(!should_use_tp_sharded_moe(4, None, Some("1_legacy")));
        assert!(!should_use_tp_sharded_moe(1, None, None));
        assert!(!should_use_tp_sharded_moe(5, None, None));
        assert!(!should_use_tp_sharded_moe(8, None, None)); // 2304 / 8 = 288, not multiple of 64

        // Build deterministic synthetic full-expert tensors and verify row/column sharding across all 4 ranks.
        let mut w1 = vec![0u8; EXP_W1_BYTES];
        let mut s1 = vec![0u8; EXP_W1_SC_BYTES];
        let mut w2 = vec![0u8; EXP_W2_BYTES];
        let mut s2 = vec![0u8; EXP_W2_SC_BYTES];
        let mut w3 = vec![0u8; EXP_W3_BYTES];
        let mut s3 = vec![0u8; EXP_W3_SC_BYTES];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = u8::try_from((i * 13 + 1) & 0xFF).expect("masked u8");
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = u8::try_from((i * 7 + 3) & 0xFF).expect("masked u8");
        }
        for (i, b) in w2.iter_mut().enumerate() {
            *b = u8::try_from((i * 17 + 5) & 0xFF).expect("masked u8");
        }
        for (i, b) in s2.iter_mut().enumerate() {
            *b = u8::try_from((i * 19 + 9) & 0xFF).expect("masked u8");
        }
        for (i, b) in w3.iter_mut().enumerate() {
            *b = u8::try_from((i * 23 + 11) & 0xFF).expect("masked u8");
        }
        for (i, b) in s3.iter_mut().enumerate() {
            *b = u8::try_from((i * 29 + 13) & 0xFF).expect("masked u8");
        }

        let mut re_w1 = vec![0u8; EXP_W1_BYTES];
        let mut re_s1 = vec![0u8; EXP_W1_SC_BYTES];
        let mut re_w2 = vec![0u8; EXP_W2_BYTES];
        let mut re_s2 = vec![0u8; EXP_W2_SC_BYTES];
        let mut re_w3 = vec![0u8; EXP_W3_BYTES];
        let mut re_s3 = vec![0u8; EXP_W3_SC_BYTES];
        let mut slot = vec![0u8; EXP_SHARD_STRIDE];
        for rank in 0..4usize {
            pack_expert_shard_slices("test.exp0", &w1, &s1, &w2, &s2, &w3, &s3, rank, 4, &mut slot)
                .expect("pack shard");
            // Reassemble row-sharded w1/s1/w3/s3
            let w1_off = rank * shard_layout.w1_bytes;
            let s1_off = rank * shard_layout.w1_sc_bytes;
            re_w1[w1_off..w1_off + shard_layout.w1_bytes]
                .copy_from_slice(&slot[shard_layout.w1_off..shard_layout.w1_off + shard_layout.w1_bytes]);
            re_s1[s1_off..s1_off + shard_layout.w1_sc_bytes]
                .copy_from_slice(&slot[shard_layout.w1_sc_off..shard_layout.w1_sc_off + shard_layout.w1_sc_bytes]);
            re_w3[w1_off..w1_off + shard_layout.w3_bytes]
                .copy_from_slice(&slot[shard_layout.w3_off..shard_layout.w3_off + shard_layout.w3_bytes]);
            re_s3[s1_off..s1_off + shard_layout.w3_sc_bytes]
                .copy_from_slice(&slot[shard_layout.w3_sc_off..shard_layout.w3_sc_off + shard_layout.w3_sc_bytes]);
            // Reassemble col-sharded w2/s2
            let w2_src = &slot[shard_layout.w2_off..shard_layout.w2_off + shard_layout.w2_bytes];
            let s2_src = &slot[shard_layout.w2_sc_off..shard_layout.w2_sc_off + shard_layout.w2_sc_bytes];
            for r in 0..ds41::HIDDEN_SIZE {
                re_w2[r * 1152 + rank * 288..r * 1152 + (rank + 1) * 288]
                    .copy_from_slice(&w2_src[r * 288..(r + 1) * 288]);
                re_s2[r * 72 + rank * 18..r * 72 + (rank + 1) * 18]
                    .copy_from_slice(&s2_src[r * 18..(r + 1) * 18]);
            }
        }
        assert_eq!(re_w1, w1);
        assert_eq!(re_s1, s1);
        assert_eq!(re_w2, w2);
        assert_eq!(re_s2, s2);
        assert_eq!(re_w3, w3);
        assert_eq!(re_s3, s3);

        // Short slice must be rejected cleanly by `ensure!`.
        let err = pack_expert_shard_slices(
            "test.bad",
            &w1[..EXP_W1_BYTES - 1],
            &s1,
            &w2,
            &s2,
            &w3,
            &s3,
            0,
            4,
            &mut slot,
        );
        assert!(err.is_err());
    }

    #[test]
    fn tp4_sharded_engram_wkv_policy_and_block_row_shard_roundtrip() {
        // Pure TP-sharded engram.wkv policy checks (deterministic, zero env mutation).
        assert!(should_use_tp_sharded_engram_wkv(4, None));
        assert!(should_use_tp_sharded_engram_wkv(4, Some("0")));
        assert!(should_use_tp_sharded_engram_wkv(4, Some("false")));
        assert!(!should_use_tp_sharded_engram_wkv(4, Some("1")));
        assert!(!should_use_tp_sharded_engram_wkv(4, Some("1_replicated")));
        assert!(!should_use_tp_sharded_engram_wkv(1, None));
        assert!(!should_use_tp_sharded_engram_wkv(2, None));
        assert!(!should_use_tp_sharded_engram_wkv(8, None));

        // Exact 5-block (K0..K3, V) TP=4 block-row-shard round-trip byte reassembly.
        let hc_mult = ds41::HC_MULT; // 4
        let n_blocks = hc_mult + 1;  // 5
        let dim = 256usize;          // representative block-32 & TP=4 divisible dim (dim_local=64)
        let k = 128usize;            // representative k divisible by 32
        let ws = 4usize;
        let dim_local = dim / ws;
        let s_dim = dim / 32;
        let s_dim_local = dim_local / 32;
        let s_cols = k / 32;

        let mut w_full = vec![0u8; n_blocks * dim * k];
        let mut s_full = vec![0u8; n_blocks * s_dim * s_cols];
        for (i, b) in w_full.iter_mut().enumerate() {
            *b = u8::try_from((i * 31 + 7) & 0xFF).expect("masked u8");
        }
        for (i, b) in s_full.iter_mut().enumerate() {
            *b = u8::try_from((i * 19 + 11) & 0xFF).expect("masked u8");
        }

        let mut w_reassembled = vec![0u8; w_full.len()];
        let mut s_reassembled = vec![0u8; s_full.len()];
        for rank in 0..ws {
            let (w_sh, s_sh) = shard_engram_wkv_fp8_slices(
                "layers.1.engram.wkv.weight",
                &w_full,
                &s_full,
                rank,
                ws,
                hc_mult,
                dim,
                k,
            )
            .expect("shard engram wkv");
            assert_eq!(w_sh.len(), n_blocks * dim_local * k);
            assert_eq!(s_sh.len(), n_blocks * s_dim_local * s_cols);

            for blk in 0..n_blocks {
                let dst_weight_off = (blk * dim + rank * dim_local) * k;
                let src_weight_off = blk * dim_local * k;
                w_reassembled[dst_weight_off..dst_weight_off + dim_local * k]
                    .copy_from_slice(&w_sh[src_weight_off..src_weight_off + dim_local * k]);

                let dst_scale_off = (blk * s_dim + rank * s_dim_local) * s_cols;
                let src_scale_off = blk * s_dim_local * s_cols;
                s_reassembled[dst_scale_off..dst_scale_off + s_dim_local * s_cols]
                    .copy_from_slice(&s_sh[src_scale_off..src_scale_off + s_dim_local * s_cols]);
            }
        }
        assert_eq!(w_reassembled, w_full);
        assert_eq!(s_reassembled, s_full);

        // Full model shape check: [25600, 6144] -> 4 ranks of [6400, 6144], scale [800, 192] -> [200, 192].
        assert_eq!(
            (ds41::HC_MULT + 1) * (ds41::HIDDEN_SIZE / 4),
            6_400,
            "TP=4 sharded engram.wkv must have exactly 6400 output rows per rank"
        );
        assert_eq!(
            ((ds41::HC_MULT + 1) * (ds41::HIDDEN_SIZE / 4)) % 128,
            0,
            "6400 rows must preserve exact SM120 128-row scale swizzle alignment"
        );

        // Short weight/scale slices, invalid rank, and misaligned dims must be rejected by `ensure!`.
        assert!(
            shard_engram_wkv_fp8_slices("bad_w", &w_full[..w_full.len() - 1], &s_full, 0, ws, hc_mult, dim, k)
                .is_err()
        );
        assert!(
            shard_engram_wkv_fp8_slices("bad_s", &w_full, &s_full[..s_full.len() - 1], 0, ws, hc_mult, dim, k)
                .is_err()
        );
        assert!(
            shard_engram_wkv_fp8_slices("bad_rank", &w_full, &s_full, ws, ws, hc_mult, dim, k)
                .is_err()
        );
        assert!(
            shard_engram_wkv_fp8_slices("bad_dim", &w_full, &s_full, 0, ws, hc_mult, 64, k)
                .is_err()
        );
    }

    #[test]
    fn engram_flag_guard_signals_all_ranks_on_drop_and_unwind() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::atomic::{AtomicU32, Ordering};

        let make_flags = || Box::new([AtomicU32::new(0), AtomicU32::new(0)]);
        let r0 = make_flags();
        let followers_flags = [make_flags(), make_flags(), make_flags()];
        let r0_ptr = r0.as_ptr().cast::<u32>().cast_mut();
        let f_ptrs = [
            followers_flags[0].as_ptr().cast::<u32>().cast_mut().expose_provenance(),
            followers_flags[1].as_ptr().cast::<u32>().cast_mut().expose_provenance(),
            followers_flags[2].as_ptr().cast::<u32>().cast_mut().expose_provenance(),
        ];

        // 1. Normal drop with layer 0 already marked done must signal ONLY layer 1 on all 4 ranks.
        {
            let mut guard = EngramFlagGuard::from_raw(r0_ptr, &f_ptrs, 42);
            guard.mark_done(0);
        }
        assert_eq!(r0[0].load(Ordering::Acquire), 0, "rank 0 word 0 must stay untouched");
        assert_eq!(r0[1].load(Ordering::Acquire), 42, "rank 0 word 1 must be signaled on drop");
        for (idx, fl) in followers_flags.iter().enumerate() {
            assert_eq!(fl[0].load(Ordering::Acquire), 0, "follower {} word 0 untouched", idx + 1);
            assert_eq!(fl[1].load(Ordering::Acquire), 42, "follower {} word 1 signaled on drop", idx + 1);
        }

        // 2. Explicit `signal_and_disarm` through real `TpFollowers::engram_sinks()` signals both words.
        let empty_targets = engram_gpu::RankEngramDevTargets {
            decode_dev: [0, 0],
            prefill_dev: [[0, 0], [0, 0]],
            prefill_done_ev: [0, 0],
        };
        let sinks: Vec<tp4::FollowerEngramSink> = f_ptrs
            .iter()
            .map(|&ready_ptr| tp4::FollowerEngramSink {
                emb_uva: [0, 0],
                ready_ptr,
                gpu_shard: None,
                dev_targets: empty_targets,
            })
            .collect();
        let tp_followers = tp4::TpFollowers::from_test_workers(3, 50, sinks, |_| {
            Box::new(|_cmd, _inline| Ok(()))
        });
        for fl in std::iter::once(&r0).chain(followers_flags.iter()) {
            fl[0].store(0, Ordering::Release);
            fl[1].store(0, Ordering::Release);
        }
        EngramFlagGuard::new(r0_ptr, Some(&tp_followers), 77).signal_and_disarm();
        for (rank, fl) in std::iter::once(&r0).chain(followers_flags.iter()).enumerate() {
            assert_eq!(fl[0].load(Ordering::Acquire), 77, "rank {rank} word 0 signaled by signal_and_disarm");
            assert_eq!(fl[1].load(Ordering::Acquire), 77, "rank {rank} word 1 signaled by signal_and_disarm");
        }

        // 3. Unwind panic must still signal every unsignaled word across all 4 ranks.
        for fl in std::iter::once(&r0).chain(followers_flags.iter()) {
            fl[0].store(0, Ordering::Release);
            fl[1].store(0, Ordering::Release);
        }
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            let mut guard = EngramFlagGuard::new(r0_ptr, Some(&tp_followers), 99);
            guard.mark_done(0);
            panic!("simulated engram lookup panic");
        }));
        assert!(unwind.is_err(), "simulated engram panic must unwind");
        for (rank, fl) in std::iter::once(&r0).chain(followers_flags.iter()).enumerate() {
            assert_eq!(fl[0].load(Ordering::Acquire), 0, "rank {rank} word 0 stays 0 on unwind");
            assert_eq!(fl[1].load(Ordering::Acquire), 99, "rank {rank} word 1 signaled on unwind");
        }
    }

    #[test]
    fn tp_followers_ensure_ready_rejects_busy_dead_and_shutdown_hub() {
        use std::sync::{Arc, Barrier};

        let gate = Arc::new(Barrier::new(4));
        let g_ref = Arc::clone(&gate);
        let followers = tp4::TpFollowers::from_test_workers(3, 50, Vec::new(), move |rank| {
            let g = Arc::clone(&g_ref);
            Box::new(move |cmd, _inline| match cmd {
                tp4::TpCmd::ZeroKvCaches => {
                    g.wait();
                    Ok(())
                }
                tp4::TpCmd::SetEngramGpuActive(true) => {
                    assert_ne!(rank, 2, "simulated follower rank 2 panic");
                    Ok(())
                }
                _ => Ok(()),
            })
        });

        // 1. Idle healthy hub passes `ensure_ready()`.
        assert!(followers.ensure_ready().is_ok(), "idle healthy hub must pass ensure_ready()");

        // 2. In-flight command makes hub busy (`HUB_IN_FLIGHT`) -> `ensure_ready()` must reject.
        followers
            .send_all(|| tp4::TpCmd::ZeroKvCaches)
            .expect("dispatch blocking ZeroKvCaches");
        let busy_err = followers
            .ensure_ready()
            .expect_err("ensure_ready() must reject busy hub while command is in flight");
        assert!(
            format!("{busy_err:#}").contains("not idle"),
            "busy hub error should mention non-idle state, got: {busy_err:#}"
        );
        gate.wait();
        followers.wait_all().expect("blocking ZeroKvCaches finishes cleanly");
        assert!(followers.ensure_ready().is_ok(), "hub must return to ready after wait_all()");

        // 3. Dead (panicked) follower -> `ensure_ready()` must reject and identify the dead rank.
        followers
            .send_all(|| tp4::TpCmd::SetEngramGpuActive(true))
            .expect("dispatch panic-triggering command");
        let _ = followers
            .wait_all()
            .expect_err("wait_all() must report rank 2 panic");
        let dead_err = followers
            .ensure_ready()
            .expect_err("ensure_ready() must reject hub with a dead follower");
        assert!(
            format!("{dead_err:#}").contains("rank 2"),
            "dead follower error must identify rank 2, got: {dead_err:#}"
        );

        // 4. Shut-down hub -> `ensure_ready()` must reject.
        let shutdown_pool = tp4::TpFollowers::from_test_workers(2, 50, Vec::new(), |_| {
            Box::new(|_cmd, _inline| Ok(()))
        });
        assert!(shutdown_pool.ensure_ready().is_ok(), "fresh pool must be ready before shutdown");
        shutdown_pool.shutdown_for_test();
        let shut_err = shutdown_pool
            .ensure_ready()
            .expect_err("ensure_ready() must reject shut-down hub");
        assert!(
            format!("{shut_err:#}").contains("shut down"),
            "shutdown error must mention shut down, got: {shut_err:#}"
        );
    }
