//! Behavioural tests for the `ds-bench` harness: argument validation, SSE metric honesty, the
//! concurrency aggregation rules, and the exact two-step Game-of-Life verification.

use clap::Parser as _;
use serde_json::json;

use crate::coherence::{extract_ruby_block, gol_step_100x100, verify_ruby_gol_json};

use crate::responses::{SseStreamTracker, aggregate_concurrency_result, compute_request_metrics};

use crate::{
    Args, parse_concurrencies, sanitize_url_for_receipt, validate_max_seconds,
};


    #[test]
    fn default_concurrencies_are_1_4_6_8_and_custom_parsing_works() {
        let args = Args::parse_from(["ds-bench"]);
        let parsed = parse_concurrencies(&args.concurrencies).unwrap();
        assert_eq!(parsed, vec![1, 4, 6, 8]);

        assert_eq!(
            parse_concurrencies("1, 4, 6, 8, 16").unwrap(),
            vec![1, 4, 6, 8, 16]
        );
        assert_eq!(parse_concurrencies("1,4,4,6,8").unwrap(), vec![1, 4, 6, 8]);
        assert!(parse_concurrencies("0,4").is_err());
        assert!(parse_concurrencies("1,abc").is_err());
        assert!(parse_concurrencies("1,,4").is_err());
    }

    #[test]
    fn max_seconds_enforces_hard_300s_cap() {
        assert_eq!(validate_max_seconds(1).unwrap(), 1);
        assert_eq!(validate_max_seconds(300).unwrap(), 300);
        assert!(validate_max_seconds(0).is_err());
        assert!(validate_max_seconds(301).is_err());
    }

    #[test]
    fn sse_coalesced_deltas_in_one_chunk_leave_itl_and_decode_tps_null() {
        let mut tracker = SseStreamTracker::default();
        let coalesced = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"output_tokens\":10,\"input_tokens_details\":{\"cached_tokens\":40}}}}\n\n",
        );
        tracker.feed_chunk(coalesced, 0.05, 0.05);
        let m = tracker.finish(0.06).unwrap();
        assert!((m.ttft_ms.unwrap() - 50.0).abs() < 1e-6);
        assert_eq!(m.itl_ms, None);
        assert_eq!(m.decode_tps, None);
        assert_eq!(m.output_tokens, Some(10));
        assert_eq!(m.cached_tokens, Some(40));
        assert!(m.e2e_tps.is_some());
    }

    #[test]
    fn sse_failed_truncated_or_invalid_terminal_frame_is_rejected() {
        let mut failed = SseStreamTracker::default();
        failed.feed_chunk(
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"boom\"}}}\n\n",
            0.01,
            0.01,
        );
        assert!(failed.finish(0.02).is_err());

        // EOF immediately after terminal data: line without terminating blank line MUST fail
        let mut no_blank = SseStreamTracker::default();
        no_blank.feed_chunk(
            "data: {\"type\":\"response.completed\",\"response\":{}}\n",
            0.01,
            0.01,
        );
        assert!(no_blank.finish(0.02).is_err());

        // Bare response.completed without response object envelope MUST fail
        let mut bare = SseStreamTracker::default();
        bare.feed_chunk("data: {\"type\":\"response.completed\"}\n\n", 0.01, 0.01);
        assert!(bare.finish(0.02).is_err());
    }

    #[test]
    fn sanitize_url_strips_userinfo_and_query_credentials() {
        assert_eq!(
            sanitize_url_for_receipt("https://user:secret@api.example.com:8443/v1/responses?key=abc#frag"),
            "https://api.example.com:8443/v1/responses"
        );
        assert_eq!(
            sanitize_url_for_receipt("http://127.0.0.1:8080/v1/responses"),
            "http://127.0.0.1:8080/v1/responses"
        );
    }

    #[test]
    fn compute_request_metrics_separates_ttft_itl_decode_and_e2e_without_fabrication() {
        // 11 tokens: first token at 0.200s, last token at 1.200s (10 intervals over 1.0s), total 1.250s
        let m = compute_request_metrics(
            Some(0.2),
            Some(1.2),
            Some(0.2),
            Some(1.2),
            1.25,
            Some(11),
            Some(100),
            1,
            1,
        );
        assert!((m.ttft_ms.unwrap() - 200.0).abs() < 1e-6);
        assert!((m.itl_ms.unwrap() - 100.0).abs() < 1e-6);
        assert!((m.decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((m.e2e_tps.unwrap() - 8.8).abs() < 1e-6);

        // No first-token delta observed -> ttft_ms, itl_ms, decode_tps MUST remain None
        let no_delta =
            compute_request_metrics(None, None, None, None, 1.0, Some(5), None, 0, 0);
        assert_eq!(no_delta.ttft_ms, None);
        assert_eq!(no_delta.itl_ms, None);
        assert_eq!(no_delta.decode_tps, None);
        assert!((no_delta.e2e_tps.unwrap() - 5.0).abs() < 1e-6);

        // Single token -> ttft_ms present, but itl_ms and decode_tps MUST remain None
        let one_tok = compute_request_metrics(
            Some(0.15),
            Some(0.15),
            Some(0.15),
            Some(0.15),
            0.16,
            Some(1),
            Some(0),
            0,
            0,
        );
        assert!((one_tok.ttft_ms.unwrap() - 150.0).abs() < 1e-6);
        assert_eq!(one_tok.itl_ms, None);
        assert_eq!(one_tok.decode_tps, None);
        assert!(one_tok.e2e_tps.is_some());

        // Missing usage -> e2e_tps, itl_ms, decode_tps all None
        let missing_usage = compute_request_metrics(
            Some(0.1),
            Some(0.5),
            Some(0.1),
            Some(0.5),
            0.55,
            None,
            None,
            0,
            0,
        );
        assert_eq!(missing_usage.itl_ms, None);
        assert_eq!(missing_usage.decode_tps, None);
        assert_eq!(missing_usage.e2e_tps, None);
    }

    #[test]
    fn aggregate_decode_tps_uses_shared_clock_for_staggered_vs_overlapping_streams() {
        // Overlapping: both decode 10 intervals in [0.1, 1.1] -> 20 intervals / 1.0s = 20.0 TPS
        let o1 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(0.1),
            Some(1.1),
            1.15,
            Some(11),
            Some(50),
            0,
            1,
        );
        let o2 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(0.1),
            Some(1.1),
            1.15,
            Some(11),
            Some(50),
            1,
            1,
        );
        let overlap = aggregate_concurrency_result(2, &[o1, o2], 1.2);
        assert!((overlap.mean_decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((overlap.aggregate_decode_tps.unwrap() - 20.0).abs() < 1e-6);

        // Staggered: stream 1 decodes [0.1, 1.1], stream 2 decodes [1.1, 2.1] -> 20 intervals / 2.0s = 10.0 TPS
        let st1 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(0.1),
            Some(1.1),
            1.15,
            Some(11),
            Some(50),
            0,
            1,
        );
        let st2 = compute_request_metrics(
            Some(0.1),
            Some(1.1),
            Some(1.1),
            Some(2.1),
            1.15,
            Some(11),
            Some(50),
            1,
            1,
        );
        let staggered = aggregate_concurrency_result(2, &[st1, st2], 2.2);
        assert!((staggered.mean_decode_tps.unwrap() - 10.0).abs() < 1e-6);
        assert!((staggered.aggregate_decode_tps.unwrap() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn aggregate_concurrency_keeps_mixed_missing_usage_and_empty_as_null() {
        let empty = aggregate_concurrency_result(4, &[], 1.0);
        assert_eq!(empty.requests_ok, 0);
        assert_eq!(empty.requests_failed, 4);
        assert_eq!(empty.total_output_tokens, None);
        assert_eq!(empty.total_cached_prompt_tokens, None);
        assert_eq!(empty.mean_ttft_ms, None);
        assert_eq!(empty.mean_itl_ms, None);
        assert_eq!(empty.mean_decode_tps, None);
        assert_eq!(empty.aggregate_decode_tps, None);
        assert_eq!(empty.per_stream_e2e_tps, None);
        assert_eq!(empty.aggregate_e2e_tps, None);

        // Mixed known + missing usage -> total_output_tokens, total_cached_prompt_tokens, aggregate_e2e_tps MUST be None
        let known = compute_request_metrics(
            Some(0.1),
            Some(0.6),
            Some(0.1),
            Some(0.6),
            0.65,
            Some(11),
            Some(50),
            0,
            1,
        );
        let unknown = compute_request_metrics(
            Some(0.1),
            Some(0.6),
            Some(0.1),
            Some(0.6),
            0.65,
            None,
            None,
            0,
            1,
        );
        let mixed = aggregate_concurrency_result(2, &[known, unknown], 0.7);
        assert_eq!(mixed.total_output_tokens, None);
        assert_eq!(mixed.total_cached_prompt_tokens, None);
        assert_eq!(mixed.aggregate_e2e_tps, None);
        assert_eq!(mixed.aggregate_decode_tps, None);

        let val = serde_json::to_value(&mixed).unwrap();
        assert!(val["total_output_tokens"].is_null());
        assert!(val["total_cached_prompt_tokens"].is_null());
        assert!(val["aggregate_e2e_tps"].is_null());
        assert!(val["aggregate_decode_tps"].is_null());
    }

    #[test]
    fn verify_ruby_gol_json_validates_two_steps_exact() {
        let mut g0 = vec![vec![0u8; 100]; 100];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for row in &mut g0 {
            for cell in row.iter_mut() {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                *cell = u8::try_from((s >> 63) & 1).unwrap();
            }
        }
        let g1 = gol_step_100x100(&g0);
        let g2 = gol_step_100x100(&g1);
        let ok_json = json!({ "step0": g0, "step1": g1, "step2": g2 }).to_string();
        let counts = verify_ruby_gol_json(&ok_json).expect("exact 2-step GOL must pass");
        assert!((100..=9900).contains(&counts[0]));

        // Flip 1 cell in step2 -> must fail verification!
        let mut bad_g2 = g2;
        bad_g2[50][50] ^= 1;
        let bad_json = json!({ "step0": g0, "step1": g1, "step2": bad_g2 }).to_string();
        assert!(verify_ruby_gol_json(&bad_json).is_err());

        // Code block extraction works for ```ruby and ```rb
        assert_eq!(
            extract_ruby_block("Here:\n```ruby\nputs 1\n```\n").as_deref(),
            Some("puts 1\n")
        );
    }
