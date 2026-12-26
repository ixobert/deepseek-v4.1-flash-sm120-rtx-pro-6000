//! `OpenAI` Chat Completions API (`POST /v1/chat/completions`) and shared streaming
//! stop-sequence matcher for both `/v1/responses` and `/v1/chat/completions`, running
//! natively on Monoio `io_uring` without Tokio or Axum.

use std::fmt::{self, Debug};

use ds_engine::StreamEvent;
use ds_frontend::{
    ChatAssistantMessage, ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice,
    ChatCompletionDelta, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionTokensDetails, ChatCompletionUsage, ChatPromptTokensDetails, ChatToolCall,
    ChatToolCallDelta, ChatToolCallFunction, ChatToolCallFunctionDelta, DeepSeekTokenizer,
    DeepSeekV41OutputParser, IncrementalDecoder, ParseTools, ParsedEvent, Thinking,
};
use serde_json::json;
use uuid::Uuid;

use crate::http::{DispatchResult, HttpResponse, SseNext, SseWriter};
use crate::{
    AppState, PreparedGeneration, error_response, maybe_tap_request_trace, prepare_generation,
    unix_ts,
};

/// Streaming-safe stop sequence filter over visible assistant text.
///
/// Buffers at most `max_stop_bytes - 1` trailing bytes (always snapped to a UTF-8 char boundary)
/// so a stop sequence split across arbitrary token boundaries is never leaked to the client.
/// Zero buffering when `stops` is empty.
pub(crate) struct StopSequenceMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(std::string::String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push a visible text delta. Returns `(safe_to_emit, hit_stop)`.
    pub(crate) fn push(&mut self, delta: &str) -> (String, bool) {
        if self.stopped || delta.is_empty() {
            return (String::new(), self.stopped);
        }
        if self.stops.is_empty() {
            return (delta.to_string(), false);
        }

        self.pending.push_str(delta);

        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (emit, true);
        }

        let keep = self.max_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return (String::new(), false);
        }
        let mut split = self.pending.len() - keep;
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        let emit = self.pending[..split].to_string();
        self.pending.drain(..split);
        (emit, false)
    }

    /// Flush any remaining buffered text when the stream finishes without hitting a stop sequence.
    pub(crate) fn flush(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Everything one streaming `/v1/chat/completions` request needs after admission.
pub struct ChatSseJob {
    /// `OpenAI` `completion.id` of this stream.
    pub completion_id: String,
    /// Unix timestamp recorded in the chunk `created` field.
    pub created: u64,
    /// Served model id reported in every chunk.
    pub model: String,
    /// Prompt token count to report when the engine never sends early prompt stats.
    pub fallback_prompt_tokens: usize,
    /// Whether `</think>` reasoning parsing is enabled for this request.
    pub thinking_enabled: bool,
    /// Whether `<｜DSML｜ calls>` tool-call parsing is enabled for this request.
    pub has_tools: bool,
    /// Whether a final usage chunk is appended before `[DONE]`.
    pub include_usage: bool,
    /// Stop sequences to match across token boundaries.
    pub stop_sequences: Vec<String>,
    /// Tokenizer owning the incremental decorder for this stream.
    pub tokenizer: DeepSeekTokenizer,
    /// Engine stream events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl Debug for ChatSseJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatSseJob")
            .field("completion_id", &self.completion_id)
            .field("model", &self.model)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("has_tools", &self.has_tools)
            .field("include_usage", &self.include_usage)
            .field("stop_sequences", &self.stop_sequences)
            .finish_non_exhaustive()
    }
}
pub(crate) async fn create_chat_completion_route(state: &AppState, body: &[u8]) -> DispatchResult {
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(body).into_owned()));
    let chat_req: ChatCompletionRequest = match sonic_rs::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to deserialize the JSON body into the target type: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };

    let resp_req = match chat_req.to_responses_request() {
        Ok(r) => r,
        Err((msg, param)) => {
            return DispatchResult::Response(error_response(
                400,
                msg,
                "invalid_request_error",
                Some(param),
                "invalid_request",
            ));
        }
    };

    let model = resp_req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = chat_req.stream.unwrap_or(false);
    let include_usage = chat_req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let stop_sequences = resp_req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_ts();

    let PreparedGeneration {
        rx,
        prompt_tokens: prompt_tokens_len,
        thinking_enabled,
        has_tools,
    } = match prepare_generation(state, &resp_req, completion_id.clone()).await {
        Ok(v) => v,
        Err(resp) => return DispatchResult::Response(resp),
    };
    let rx = maybe_tap_request_trace("/v1/chat/completions", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        DispatchResult::StreamChat(ChatSseJob {
            completion_id,
            created,
            model,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            has_tools,
            include_usage,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        })
    } else {
        DispatchResult::CollectChat(ChatSseJob {
            completion_id,
            created,
            model,
            fallback_prompt_tokens: prompt_tokens_len,
            include_usage,
            thinking_enabled,
            has_tools,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        })
    }
}

/// Accumulators of one non-streaming (`stream = false`) chat collection pass.
struct ChatAccum {
    reason_ing_text: String,
    content_text: String,
    tool_calls: Vec<ChatToolCall>,
    finish_reason: &'static str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
}

impl ChatAccum {
    /// Fresh accumulator with `fallback_prompt_tokens` as the prompt-token estimate.
    fn new(fallback_prompt_tokens: usize) -> Self {
        Self {
            reason_ing_text: String::new(),
            content_text: String::new(),
            tool_calls: Vec::new(),
            finish_reason: "stop",
            prompt_tokens: fallback_prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    /// Apply one parsed output event; `true` when a stop sequence matched.
    fn apply_parsed(&mut self, ev: ParsedEvent, stopper: &mut StopSequenceMatcher) -> bool {
        match ev {
            ParsedEvent::ReasoningDelta(d) => {
                self.reason_ing_text.push_str(&d);
            }
            ParsedEvent::ReasoningDone => {}
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty() {
                    self.content_text.push_str(&safe);
                }
                if hit {
                    return true;
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.content_text.push_str(&rem);
                }
                self.tool_calls.push(ChatToolCall {
                    id: call_id,
                    kind: "function".to_string(),
                    namespace: None,
                    function: ChatToolCallFunction {
                        name,
                        arguments,
                        namespace: None,
                    },
                });
            }
        }
        false
    }

    /// Drian the parsed-event buffer; `true` when a stop sequence matched.
    fn apply_parsed_events(
        &mut self,
        events: &mut Vec<ParsedEvent>,
        stopper: &mut StopSequenceMatcher,
    ) -> bool {
        for pe in events.drain(..) {
            if self.apply_parsed(pe, stopper) {
                return true;
            }
        }
        false
    }

    /// Push the remaining buffered stop-sequence text, if any.
    fn flush_remaining(&mut self, stopper: &mut StopSequenceMatcher) {
        let rem = stopper.flush();
        if !rem.is_empty() {
            self.content_text.push_str(&rem);
        }
    }
}

/// Incremental decode + parse pipeline of one non-streaming chat completion.
struct ChatPipe {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: StopSequenceMatcher,
}

impl ChatPipe {
    /// Feed one decoded text piece through the parser and the stop-sequence matcher.
    fn push_piece(&mut self, piece: &str, acc: &mut ChatAccum) -> bool {
        let was_in_thinking = self.parser.is_in_thinking();
        self.parsed_events.clear();
        self.parser.push(piece, &mut self.parsed_events);
        if was_in_thinking {
            acc.reasoning_tokens += 1;
        }
        acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper)
    }

    /// Feed one engine event; `Ok(false)` termin ates the loop, `Err(msg)` is an engine error.
    fn apply(&mut self, ev: StreamEvent, acc: &mut ChatAccum) -> Result<bool, String> {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                acc.prompt_tokens = pt;
                acc.cached_tokens = ct;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.completion_tokens += 1;
                let piece = text_override.unwrap_or_else(|| self.dec.push_token(token_id));
                if self.push_piece(&piece, acc) {
                    acc.finish_reason = "stop";
                    return Ok(false);
                }
            }
            StreamEvent::Finished {
                finish_reason: engine_finish,
                prompt_tokens: pt,
                cached_tokens: ct,
                output_tokens: ot,
            } => {
                acc.prompt_tokens = pt;
                acc.cached_tokens = ct;
                acc.completion_tokens = ot;
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    self.parser.push(&tail, &mut self.parsed_events);
                }
                self.parser.finish(&mut self.parsed_events);
                let hit = acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper);
                if !hit {
                    acc.flush_remaining(&mut self.stopper);
                }
                acc.finish_reason = if hit {
                    "stop"
                } else if engine_finish == "length" {
                    "length"
                } else if !acc.tool_calls.is_empty() {
                    "tool_calls"
                } else {
                    "stop"
                };
                return Ok(false);
            }
            StreamEvent::Error(msg) => return Err(msg),
        }
        Ok(true)
    }
}

/// Collect a whole non-streaming chat completion (`stream = false`) into one JSON body.
pub(crate) async fn collect_non_streaming_chat_completion(job: ChatSseJob) -> HttpResponse {
    let ChatSseJob {
        completion_id,
        created,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        has_tools,
        stop_sequences,
        tokenizer,
        rx,
        ..
    } = job;
    let mut pipe = ChatPipe {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new_with_tools(
            Thinking::from(thinking_enabled),
            ParseTools::from(has_tools),
        ),
        parsed_events: Vec::new(),
        stopper: StopSequenceMatcher::new(stop_sequences),
    };
    let mut acc = ChatAccum::new(fallback_prompt_tokens);

    let mut saw_terminal = false;
    while let Ok(ev) = rx.recv_async().await {
        match pipe.apply(ev, &mut acc) {
            Ok(true) => {}
            Ok(false) => {
                saw_terminal = true;
                break;
            }
            Err(msg) => return error_response(500, msg, "server_error", None, "server_error"),
        }
    }
    // Disconnect the engine receiver as soon as the stream is done, so generation stops early.
    drop(rx);
    if !saw_terminal {
        return error_response(
            500,
            "engine stream closed unexpectedly",
            "server_error",
            None,
            "engine_closed",
        );
    }
    if !pipe.stopper.is_stopped() {
        acc.flush_remaining(&mut pipe.stopper);
    }

    let content = if acc.content_text.is_empty() && !acc.tool_calls.is_empty() {
        None
    } else {
        Some(acc.content_text)
    };
    let reasoning_content = if acc.reason_ing_text.is_empty() {
        None
    } else {
        Some(acc.reason_ing_text)
    };
    let tool_calls_opt = if acc.tool_calls.is_empty() {
        None
    } else {
        Some(acc.tool_calls)
    };

    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatAssistantMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls: tool_calls_opt,
            },
            logprobs: None,
            finish_reason: acc.finish_reason,
        }],
        usage: ChatCompletionUsage {
            prompt_tokens: acc.prompt_tokens,
            completion_tokens: acc.completion_tokens,
            total_tokens: acc.prompt_tokens + acc.completion_tokens,
            prompt_tokens_details: ChatPromptTokensDetails {
                cached_tokens: acc.cached_tokens,
            },
            completion_tokens_details: ChatCompletionTokensDetails {
                reasoning_tokens: acc.reasoning_tokens,
            },
        },
    };
    HttpResponse::json(200, &resp)
}


async fn write_chat_chunk(
    writer: &mut SseWriter,
    completion_id: &str,
    created: u64,
    model: &str,
    choices: Vec<ChatCompletionChunkChoice>,
    usage: Option<ChatCompletionUsage>,
) -> bool {
    let chunk = ChatCompletionChunk {
        id: completion_id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices,
        usage,
    };
    writer.send_json_event(None, &chunk).await
}

/// Stream-side accumulators of one `/v1/chat/completions` SSE run.
struct ChatDrain {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: StopSequenceMatcher,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    tool_call_index: u32,
    finish_reason: &'static str,
    saw_terminal: bool,
}

/// Identifies the chunk stream one drain writes into (`id`, `created`, `model` fields).
struct ChatChunkTarget {
    completion_id: String,
    created: u64,
    model: String,
}

impl ChatDrain {
    /// `usage` block for the collected counters (emitted when `include_usage` is set).
    fn usage_snapshot(&self) -> ChatCompletionUsage {
        ChatCompletionUsage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.prompt_tokens + self.completion_tokens,
            prompt_tokens_details: ChatPromptTokensDetails {
                cached_tokens: self.cached_tokens,
            },
            completion_tokens_details: ChatCompletionTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
        }
    }
}

/// Apply parsed output events, writing one chat chunk per event to the client.
///
/// Returns `(still_open, stoppped)`: `still_open == false` means the client disconnected and the
/// caller must stop immmediately; `stoppped == true` means a stop sequence matched.
/// Write one chat chunk carrying `delta` for the single choice this server emits.
async fn write_chat_delta_chunk(
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    delta: ChatCompletionDelta,
) -> bool {
    write_chat_chunk(
        writer,
        &target.completion_id,
        target.created,
        &target.model,
        vec![ChatCompletionChunkChoice {
            index: 0,
            delta,
            logprobs: None,
            finish_reason: None,
        }],
        None,
    )
    .await
}

/// Write the chunk that carries one complete tool call at `index`.
async fn write_chat_tool_chunk(
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    index: u32,
    call_id: String,
    name: String,
    arguments: String,
) -> bool {
    write_chat_delta_chunk(
        writer,
        target,
        ChatCompletionDelta {
            tool_calls: Some(vec![ChatToolCallDelta {
                index,
                id: Some(call_id),
                kind: Some("function"),
                function: ChatToolCallFunctionDelta {
                    name: Some(name),
                    arguments,
                },
            }]),
            ..Default::default()
        },
    )
    .await
}

/// Apply parsed output events, writing one chat chunk per event to the client.
///
/// Returns `(still_open, stoppped)`: `still_open == false` means the client disconnected and the
/// caller must stop immmediately; `stoppped == true` means a stop sequence matched.
async fn dispatch_chat_parsed(
    events: &mut Vec<ParsedEvent>,
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    stopper: &mut StopSequenceMatcher,
    tool_call_index: &mut u32,
) -> (bool, bool) {
    for pe in events.drain(..) {
        match pe {
            ParsedEvent::ReasoningDelta(delta) => {
                let chunk = ChatCompletionDelta {
                    reasoning_content: Some(delta),
                    ..Default::default()
                };
                if !write_chat_delta_chunk(writer, target, chunk).await {
                    return (false, false);
                }
            }
            ParsedEvent::ReasoningDone => {}
            ParsedEvent::TextDelta(delta) => {
                let (safe, hit) = stopper.push(&delta);
                if !safe.is_empty() {
                    let chunk = ChatCompletionDelta {
                        content: Some(safe),
                        ..Default::default()
                    };
                    if !write_chat_delta_chunk(writer, target, chunk).await {
                        return (false, false);
                    }
                }
                if hit {
                    return (true, true);
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    let chunk = ChatCompletionDelta {
                        content: Some(rem),
                        ..Default::default()
                    };
                    if !write_chat_delta_chunk(writer, target, chunk).await {
                        return (false, false);
                    }
                }
                let idx = *tool_call_index;
                *tool_call_index += 1;
                if !write_chat_tool_chunk(writer, target, idx, call_id, name, arguments).await {
                    return (false, false);
                }
            }
        }
    }
    (true, false)
}

/// Outcome of draining one chat-completion SSE stream.
enum ChatDrainOutcome {
    /// Write the terminal chunk (plus the usage chunk when requested) and `[DONE]`, then finish.
    Finished,
    /// The `error` frame and `[DONE]` were already written; only `finish` remains.
    Failed,
    /// The client disconnected; nothing more may be written.
    ClientDisconnected,
}

async fn emit_chat_sse_error(writer: &mut SseWriter, message: &str, code: &'static str) {
    let err_payload = json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": null,
            "code": code,
        }
    })
    .to_string();
    let _ = writer.send_event(Some("error"), &err_payload).await;
    let _ = writer.send_event(None, "[DONE]").await;
}

/// Drian engine events into chat-completion chunks until the stream closests.
///
/// Returns [`ChatDrainOutcome::Finished`] when the caller still has to write the terminal chunk,
/// the optional usage chunk and `[DONE]`.
async fn drian_chat_events(
    d: &mut ChatDrain,
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    rx: &flume::Receiver<StreamEvent>,
) -> ChatDrainOutcome {
    loop {
        let ev = match writer.next_event(rx).await {
            SseNext::Event(ev) => ev,
            SseNext::StreamClosed => {
                if d.saw_terminal {
                    return ChatDrainOutcome::Finished;
                }
                emit_chat_sse_error(writer, "engine stream closed unexpectedly", "engine_closed")
                    .await;
                return ChatDrainOutcome::Failed;
            }
            SseNext::ClientDisconnected => return ChatDrainOutcome::ClientDisconnected,
        };
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                d.prompt_tokens = pt;
                d.cached_tokens = ct;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                d.completion_tokens += 1;
                let piece = text_override.unwrap_or_else(|| d.dec.push_token(token_id));
                let was_in_thinking = d.parser.is_in_thinking();
                d.parsed_events.clear();
                d.parser.push(&piece, &mut d.parsed_events);
                if was_in_thinking {
                    d.reasoning_tokens += 1;
                }
                let (open, hit) = dispatch_chat_parsed(
                    &mut d.parsed_events,
                    writer,
                    target,
                    &mut d.stopper,
                    &mut d.tool_call_index,
                )
                .await;
                if !open {
                    return ChatDrainOutcome::ClientDisconnected;
                }
                if hit {
                    d.saw_terminal = true;
                    d.finish_reason = "stop";
                    return ChatDrainOutcome::Finished;
                }
            }
            StreamEvent::Finished {
                finish_reason: engine_finish,
                prompt_tokens: pt,
                cached_tokens: ct,
                output_tokens: ot,
            } => {
                return finish_chat_drain(d, writer, target, engine_finish, pt, ct, ot).await;
            }
            StreamEvent::Error(msg) => {
                d.saw_terminal = true;
                emit_chat_sse_error(writer, &msg, "server_error").await;
                return ChatDrainOutcome::Failed;
            }
        }
    }
}

/// Write the initial assistant role chunk that opens a chat-completion stream.
async fn write_chat_role_chunk(writer: &mut SseWriter, target: &ChatChunkTarget) -> bool {
    write_chat_chunk(
        writer,
        &target.completion_id,
        target.created,
        &target.model,
        vec![ChatCompletionChunkChoice {
            index: 0,
            delta: ChatCompletionDelta {
                role: Some("assistant"),
                ..Default::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        None,
    )
    .await
}

/// Finishes one drained chat stream: flush the parser, apply the final events, and pick the
/// `finish_reason` reported in the terminal chunk.
async fn finish_chat_drain(
    d: &mut ChatDrain,
    writer: &mut SseWriter,
    target: &ChatChunkTarget,
    engine_finish: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> ChatDrainOutcome {
    d.prompt_tokens = prompt_tokens;
    d.cached_tokens = cached_tokens;
    d.completion_tokens = output_tokens;
    let tail = d.dec.flush();
    if !tail.is_empty() {
        d.parser.push(&tail, &mut d.parsed_events);
    }
    d.parser.finish(&mut d.parsed_events);
    let (open, hit) = dispatch_chat_parsed(
        &mut d.parsed_events,
        writer,
        target,
        &mut d.stopper,
        &mut d.tool_call_index,
    )
    .await;
    if !open {
        return ChatDrainOutcome::ClientDisconnected;
    }
    if !hit {
        let rem = d.stopper.flush();
        if !rem.is_empty() {
            let chunk = ChatCompletionDelta {
                content: Some(rem),
                ..Default::default()
            };
            if !write_chat_delta_chunk(writer, target, chunk).await {
                return ChatDrainOutcome::ClientDisconnected;
            }
        }
    }
    d.finish_reason = if hit {
        "stop"
    } else if engine_finish == "length" {
        "length"
    } else if d.tool_call_index > 0 {
        "tool_calls"
    } else {
        "stop"
    };
    d.saw_terminal = true;
    ChatDrainOutcome::Finished
}
/// Drian one `/v1/chat/completions` engine stream into `OpenAI` chat-completion chunks.
pub(crate) async fn run_chat_sse_stream(mut writer: SseWriter, job: ChatSseJob) {
    let ChatSseJob {
        completion_id,
        created,
        model,
        fallback_prompt_tokens,
        thinking_enabled,
        has_tools,
        include_usage,
        stop_sequences,
        tokenizer,
        rx,
    } = job;
    let target = ChatChunkTarget {
        completion_id,
        created,
        model,
    };

    // Initial assistant role delta chunk (standard OpenAI Chat Completions SSE contract)
    if !write_chat_role_chunk(&mut writer, &target).await {
        return;
    }
    let mut d = ChatDrain {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new_with_tools(
            Thinking::from(thinking_enabled),
            ParseTools::from(has_tools),
        ),
        parsed_events: Vec::new(),
        stopper: StopSequenceMatcher::new(stop_sequences),
        prompt_tokens: fallback_prompt_tokens,
        cached_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        tool_call_index: 0,
        finish_reason: "stop",
        saw_terminal: false,
    };
    let outcome = drian_chat_events(&mut d, &mut writer, &target, &rx).await;
    drop(rx);
    match outcome {
        ChatDrainOutcome::Finished => {}
        ChatDrainOutcome::Failed => {
            // The `error` frame and `[DONE]` are already written; only the socket closes here.
            writer.finish().await;
            return;
        }
        ChatDrainOutcome::ClientDisconnected => return,
    }

    if !write_chat_chunk(
        &mut writer,
        &target.completion_id,
        target.created,
        &target.model,
        vec![ChatCompletionChunkChoice {
            index: 0,
            delta: ChatCompletionDelta::default(),
            logprobs: None,
            finish_reason: Some(d.finish_reason),
        }],
        None,
    )
    .await
    {
        return;
    }
    if include_usage {
        let _ = write_chat_chunk(
            &mut writer,
            &target.completion_id,
            target.created,
            &target.model,
            Vec::new(),
            Some(d.usage_snapshot()),
        )
        .await;
    }
    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read as _;
    use std::net::SocketAddr;
    use std::time::Duration;

    fn make_chat_job(rx: flume::Receiver<StreamEvent>) -> ChatSseJob {
        ChatSseJob {
            completion_id: "chatcmpl_drop_test".into(),
            created: 0,
            model: "current".into(),
            fallback_prompt_tokens: 4,
            thinking_enabled: false,
            has_tools: false,
            include_usage: true,
            stop_sequences: Vec::new(),
            tokenizer: crate::test_tiny_tokenizer(),
            rx,
        }
    }

    #[test]
    fn chat_non_streaming_fails_closed_on_abrupt_engine_drop() {
        let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .enable_timer()
            .build()
            .expect("build monoio runtime");

        for send_partial in [false, true] {
            let (tx, rx) = flume::unbounded::<StreamEvent>();
            if send_partial {
                tx.send(StreamEvent::Token {
                    token_id: 1,
                    text_override: Some("partial ".into()),
                })
                .expect("send partial token");
            }
            drop(tx);

            let resp = rt.block_on(collect_non_streaming_chat_completion(make_chat_job(rx)));
            assert_eq!(
                resp.status, 500,
                "abrupt engine drop must return 500 (send_partial={send_partial})"
            );
            let body: serde_json::Value =
                serde_json::from_slice(&resp.body).expect("parse error JSON body");
            assert_eq!(
                body["error"]["code"], "engine_closed",
                "error code must be engine_closed (send_partial={send_partial})"
            );
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum DropAfter {
        ZeroTokens,
        OneToken,
    }

    fn run_chat_sse_abrupt_drop(drop_after: DropAfter) -> String {
        let (tx, rx) = flume::unbounded::<StreamEvent>();
        if matches!(drop_after, DropAfter::OneToken) {
            tx.send(StreamEvent::Token {
                token_id: 1,
                text_override: Some("partial ".into()),
            })
            .expect("send partial token");
        }
        drop(tx);

        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .expect("build monoio runtime");
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").expect("monoio bind");
                addr_tx
                    .send(listener.local_addr().expect("local addr"))
                    .expect("send addr");
                let (stream, _) = listener.accept().await.expect("accept client");
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .expect("start SSE writer");
                run_chat_sse_stream(writer, make_chat_job(rx)).await;
            });
        });

        let addr = addr_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("receive bound addr");
        let mut tcp = std::net::TcpStream::connect(addr).expect("connect SSE test");
        tcp.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        let mut raw = String::new();
        tcp.read_to_string(&mut raw).expect("read SSE stream");
        worker.join().expect("join SSE worker");
        raw
    }

    #[test]
    fn chat_streaming_emits_error_on_abrupt_engine_drop() {
        for drop_after in [DropAfter::ZeroTokens, DropAfter::OneToken] {
            let wire = run_chat_sse_abrupt_drop(drop_after);
            assert!(
                wire.contains("event: error\n"),
                "SSE must emit error event on abrupt drop ({drop_after:?}): {wire}"
            );
            assert!(
                wire.contains("engine stream closed unexpectedly"),
                "SSE error frame must explain abrupt close ({drop_after:?}): {wire}"
            );
            assert!(
                wire.contains("data: [DONE]"),
                "SSE must emit [DONE] after error frame ({drop_after:?}): {wire}"
            );
            assert!(
                !wire.contains("\"finish_reason\":\"stop\""),
                "abrupt drop must not emit finish_reason stop ({drop_after:?}): {wire}"
            );
        }
    }
}
