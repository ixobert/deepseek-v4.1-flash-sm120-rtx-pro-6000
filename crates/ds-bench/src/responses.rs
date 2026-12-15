//! `OpenAI` Responses API streaming measurement: SSE event tracking, per-request metrics, and the
//! concurrent agentic coding sweep.
//!
//! The tracker timestamps decode deltas per HTTP chunk, so a coalesced chunk can never fabricate a
//! synthetic decode interval; every unavailable measurement stays `None` and renders as
//! `not measured` in the reciept instead of being filled with a plausible number.

use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use serde_json::json;

use crate::nums::{count_f64, tokens_usize};
use crate::receipt::ConcurrencyResult;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RequestMetrics {
    pub(crate) ttft_ms: Option<f64>,
    pub(crate) itl_ms: Option<f64>,
    pub(crate) decode_tps: Option<f64>,
    pub(crate) e2e_tps: Option<f64>,
    /// Shared-clock timestamps (seconds from sweep wall start) for decode window.
    first_decode_wall_s: Option<f64>,
    last_decode_wall_s: Option<f64>,
    pub(crate) output_tokens: Option<usize>,
    pub(crate) cached_tokens: Option<usize>,
    tool_calls: usize,
    reasoning_items: usize,
}

#[derive(Debug, Default)]
pub(crate) struct SseStreamTracker {
    buf: String,
    event_data_lines: Vec<String>,
    first_delta_req_s: Option<f64>,
    last_delta_req_s: Option<f64>,
    first_delta_wall_s: Option<f64>,
    last_delta_wall_s: Option<f64>,
    distinct_delta_chunks: usize,
    pub(crate) output_tokens: Option<usize>,
    pub(crate) cached_tokens: Option<usize>,
    tool_calls: usize,
    reasoning_items: usize,
    saw_terminal_ok: bool,
    terminal_error: Option<String>,
}

impl SseStreamTracker {
    fn dispatch_event(&mut self, chunk_req_s: f64, chunk_wall_s: f64) -> bool {
        if self.event_data_lines.is_empty() {
            return false;
        }
        let payload = self.event_data_lines.join("\n");
        self.event_data_lines.clear();
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            return false;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(data) else {
            return false;
        };
        let ty = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let mut saw_delta = false;
        if matches!(
            ty,
            "response.reasoning_text.delta"
                | "response.reasoning_summary_text.delta"
                | "response.output_text.delta"
                | "response.function_call_arguments.delta"
        ) {
            saw_delta = true;
            if self.first_delta_req_s.is_none() {
                self.first_delta_req_s = Some(chunk_req_s);
                self.first_delta_wall_s = Some(chunk_wall_s);
            }
            self.last_delta_req_s = Some(chunk_req_s);
            self.last_delta_wall_s = Some(chunk_wall_s);
        }
        if ty == "response.function_call_arguments.done" {
            self.tool_calls += 1;
        }
        if matches!(
            ty,
            "response.reasoning_text.done" | "response.reasoning_summary_text.done"
        ) {
            self.reasoning_items += 1;
        }
        if ty == "response.failed" || ty == "error" {
            let msg = val
                .pointer("/response/error/message")
                .or_else(|| val.pointer("/error/message"))
                .and_then(|v| v.as_str())
                .unwrap_or("SSE stream reported failure");
            self.terminal_error = Some(msg.to_string());
        }
        if ty == "response.completed" || ty == "response.incomplete" {
            // Require a valid response object envelope; usage fields remain optional.
            if let Some(resp_obj) = val.get("response").and_then(|v| v.as_object()) {
                self.saw_terminal_ok = true;
                if let Some(u) = resp_obj.get("usage") {
                    if let Some(ot) = u.get("output_tokens").and_then(serde_json::Value::as_u64) {
                        self.output_tokens = Some(tokens_usize(ot));
                    }
                    if let Some(ct) = u
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(serde_json::Value::as_u64)
                    {
                        self.cached_tokens = Some(tokens_usize(ct));
                    }
                }
            }
        }
        saw_delta
    }

    /// Process one HTTP chunk with a single chunk-level timestamp so coalesced SSE deltas
    /// in the same HTTP chunk never fabricate a synthetic client-parse decode interval.
    /// Events are dispatched only on complete SSE blank-line boundaries.
    pub(crate) fn feed_chunk(&mut self, chunk_str: &str, chunk_req_s: f64, chunk_wall_s: f64) {
        self.buf.push_str(chunk_str);
        let mut saw_delta_in_chunk = false;
        while let Some(pos) = self.buf.find('\n') {
            let line = self.buf[..pos].trim_end_matches('\r').to_string();
            self.buf.drain(..=pos);
            if line.is_empty() {
                if self.dispatch_event(chunk_req_s, chunk_wall_s) {
                    saw_delta_in_chunk = true;
                }
            } else if let Some(data) = line.strip_prefix("data:") {
                self.event_data_lines.push(data.trim_start().to_string());
            }
        }
        if saw_delta_in_chunk {
            self.distinct_delta_chunks += 1;
        }
    }

    pub(crate) fn finish(self, total_s: f64) -> Result<RequestMetrics> {
        if let Some(err) = self.terminal_error {
            bail!("SSE error: {err}");
        }
        ensure!(
            self.saw_terminal_ok,
            "SSE stream ended without response.completed or response.incomplete"
        );
        // Require at least 2 distinct HTTP delta chunks for streaming decode interval measurement;
        // coalesced deltas in 1 chunk cannot distinguish network/model decode time from client parsing.
        let (first_s, last_s, first_wall_s, last_wall_s) = if self.distinct_delta_chunks >= 2 {
            (
                self.first_delta_req_s,
                self.last_delta_req_s,
                self.first_delta_wall_s,
                self.last_delta_wall_s,
            )
        } else {
            (self.first_delta_req_s, None, None, None)
        };
        Ok(compute_request_metrics(
            first_s,
            last_s,
            first_wall_s,
            last_wall_s,
            total_s,
            self.output_tokens,
            self.cached_tokens,
            self.tool_calls,
            self.reasoning_items,
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the nine measurements are the SSE tracker's own fields unpacked once, and a struct wrapper would only rename them at both ends"
)]
pub(crate) fn compute_request_metrics(
    first_token_s: Option<f64>,
    last_token_s: Option<f64>,
    first_decode_wall_s: Option<f64>,
    last_decode_wall_s: Option<f64>,
    total_s: f64,
    output_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    tool_calls: usize,
    reasoning_items: usize,
) -> RequestMetrics {
    let ttft_ms = first_token_s
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v * 1e3);

    let (itl_ms, decode_tps, valid_wall_window) = match (first_token_s, last_token_s, output_tokens)
    {
        (Some(t_first), Some(t_last), Some(ot)) if ot > 1 => {
            let decode_s = t_last - t_first;
            if decode_s.is_finite() && decode_s > 0.0 {
                let intervals = count_f64(ot - 1);
                let wall_win = match (first_decode_wall_s, last_decode_wall_s) {
                    (Some(w0), Some(w1)) if w0.is_finite() && w1.is_finite() && w1 > w0 => {
                        (Some(w0), Some(w1))
                    }
                    _ => (None, None),
                };
                (
                    Some((decode_s * 1e3) / intervals),
                    Some(intervals / decode_s),
                    wall_win,
                )
            } else {
                (None, None, (None, None))
            }
        }
        _ => (None, None, (None, None)),
    };

    let e2e_tps = match output_tokens {
        Some(ot) if ot > 0 && total_s.is_finite() && total_s > 0.0 => Some(count_f64(ot) / total_s),
        _ => None,
    };

    RequestMetrics {
        ttft_ms,
        itl_ms,
        decode_tps,
        e2e_tps,
        first_decode_wall_s: valid_wall_window.0,
        last_decode_wall_s: valid_wall_window.1,
        output_tokens,
        cached_tokens,
        tool_calls,
        reasoning_items,
    }
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / count_f64(vals.len()))
    }
}

fn p95_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = (sorted.len() * 95).div_ceil(100);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    Some(sorted[idx])
}

fn sum_all_known(vals: impl Iterator<Item = Option<usize>>, count: usize) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let mut sum = 0usize;
    let mut seen = 0usize;
    for v in vals {
        sum += v?;
        seen += 1;
    }
    if seen == count { Some(sum) } else { None }
}

pub(crate) fn aggregate_concurrency_result(
    concurrency: usize,
    samples: &[RequestMetrics],
    wall_s: f64,
) -> ConcurrencyResult {
    let requests_ok = samples.len();
    let requests_failed = concurrency.saturating_sub(requests_ok);
    let total_output_tokens = sum_all_known(samples.iter().map(|s| s.output_tokens), requests_ok);
    let total_cached_prompt_tokens =
        sum_all_known(samples.iter().map(|s| s.cached_tokens), requests_ok);
    let tool_calls_parsed: usize = samples.iter().map(|s| s.tool_calls).sum();
    let reasoning_items_parsed: usize = samples.iter().map(|s| s.reasoning_items).sum();

    let ttfts: Vec<f64> = samples.iter().filter_map(|s| s.ttft_ms).collect();
    let itls: Vec<f64> = samples.iter().filter_map(|s| s.itl_ms).collect();
    let decode_tps_vals: Vec<f64> = samples.iter().filter_map(|s| s.decode_tps).collect();
    let e2e_tps_vals: Vec<f64> = samples.iter().filter_map(|s| s.e2e_tps).collect();

    // Shared-clock aggregate decode TPS: total decode intervals across all completed streams
    // divided by the union wall-clock decode span [min(first_decode_wall_s), max(last_decode_wall_s)].
    // Never sums independent per-stream rates (which would overcount staggered streams).
    let aggregate_decode_tps = if requests_ok > 0 && decode_tps_vals.len() == requests_ok {
        let mut min_start = f64::INFINITY;
        let mut max_end = f64::NEG_INFINITY;
        let mut total_intervals = 0usize;
        let mut all_have_wall = true;
        for s in samples {
            match (s.first_decode_wall_s, s.last_decode_wall_s, s.output_tokens) {
                (Some(w0), Some(w1), Some(ot)) if ot > 1 && w1 > w0 => {
                    min_start = min_start.min(w0);
                    max_end = max_end.max(w1);
                    total_intervals += ot - 1;
                }
                _ => {
                    all_have_wall = false;
                    break;
                }
            }
        }
        let common_span_s = max_end - min_start;
        if all_have_wall && total_intervals > 0 && common_span_s.is_finite() && common_span_s > 0.0
        {
            Some(count_f64(total_intervals) / common_span_s)
        } else {
            None
        }
    } else {
        None
    };

    let aggregate_e2e_tps = match total_output_tokens {
        Some(tot) if requests_ok > 0 && tot > 0 && wall_s.is_finite() && wall_s > 0.0 => {
            Some(count_f64(tot) / wall_s)
        }
        _ => None,
    };

    ConcurrencyResult {
        concurrency,
        requests_attempted: concurrency,
        requests_ok,
        requests_failed,
        total_output_tokens,
        total_cached_prompt_tokens,
        wall_s,
        mean_ttft_ms: mean_opt(&ttfts),
        p95_ttft_ms: p95_opt(&ttfts),
        mean_itl_ms: mean_opt(&itls),
        p95_itl_ms: p95_opt(&itls),
        mean_decode_tps: mean_opt(&decode_tps_vals),
        aggregate_decode_tps,
        per_stream_e2e_tps: mean_opt(&e2e_tps_vals),
        aggregate_e2e_tps,
        tool_calls_parsed,
        reasoning_items_parsed,
    }
}

pub(crate) fn run_responses_concurrency(
    url: &str,
    concurrency: usize,
    max_output_tokens: usize,
    deadline: Instant,
) -> (ConcurrencyResult, Vec<String>) {
    use std::io::{BufRead, BufReader};
    let shared_repo_ctx = "You are an expert Rust + CUDA systems coding agent working on `deepseek-scratch` on DGX Station GB300.\n\
Repository summary:\n\
- crates/ds-arena: BumpArena implementing Rust 1.100 std::alloc::Allocator\n\
- crates/ds-cuda: SM103 CUDA kernels for MXFP4, FP8 UE8M0, Sparse MLA, HC Sinkhorn-20\n\
- crates/ds-engram: Grace Neoverse-V2 parallel Engram lookup tables\n\
- crates/ds-engine: Continuous-batching scheduler + prefix-cached paged MLA KV\n\
- crates/ds-server: OpenAI Responses API SSE server\n"
        .repeat(12);

    let t_wall = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);

    for idx in 0..concurrency {
        let url = url.to_string();
        let instructions = shared_repo_ctx.clone();
        handles.push(std::thread::spawn(move || {
            let req_start = Instant::now();
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("deadline exceeded");
            }

            let use_tools = idx % 2 == 1;
            let mut body = json!({
                "model": "current",
                "instructions": instructions,
                "input": format!("Agent task #{idx}: Optimize the MXFP4 SM103 kernel for higher HBM3e and Grace C2C UVA throughput and verify arena lifetimes."),
                "stream": true,
                "max_output_tokens": max_output_tokens,
                "temperature": 0.0,
                "reasoning": { "effort": "medium" }
            });
            if use_tools {
                body["tools"] = json!([{
                    "type": "function",
                    "name": "read_file",
                    "description": "Read source file from workspace",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }]);
            }

            let agent = ureq::AgentBuilder::new()
                .timeout(remaining.min(Duration::from_secs(120)))
                .build();
            let resp = agent
                .post(&url)
                .send_json(&body)
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            let mut tracker = SseStreamTracker::default();
            let mut reader = BufReader::new(resp.into_reader());
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                let now = Instant::now();
                let chunk_req_s = now.duration_since(req_start).as_secs_f64();
                let chunk_wall_s = now.duration_since(t_wall).as_secs_f64();
                tracker.feed_chunk(&line, chunk_req_s, chunk_wall_s);
            }
            let total_s = req_start.elapsed().as_secs_f64();
            tracker.finish(total_s)
        }));
    }

    let mut samples = Vec::with_capacity(concurrency);
    let mut errors = Vec::new();
    for h in handles {
        match h.join() {
            Ok(Ok(sample)) => samples.push(sample),
            Ok(Err(e)) => errors.push(e.to_string()),
            Err(_) => errors.push("worker thread panicked".into()),
        }
    }

    let wall_s = t_wall.elapsed().as_secs_f64();
    (aggregate_concurrency_result(concurrency, &samples, wall_s), errors)
}
