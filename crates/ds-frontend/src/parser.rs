//! Zero-bloat streaming DeepSeek-V4.1 output parser for `<think>...</think>` reasoning
//! and `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tool calls.

use serde_json::{Map, Value};
use uuid::Uuid;

const THINK_END: &str = "</think>";
const DSML_CALLS_START: &str = "<｜DSML｜ calls>";
const DSML_CALLS_END: &str = "</｜DSML｜ calls>";
const DSML_INVOKE_START: &str = "<｜DSML｜ invoke";
const DSML_INVOKE_END: &str = "</｜DSML｜ invoke>";
const DSML_PARAM_START: &str = "<｜DSML｜ parameter";
const DSML_PARAM_END: &str = "</｜DSML｜ parameter>";

#[derive(Debug, Clone, PartialEq, Eq)]
/// `ParsedEvent` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed parsers event set matched exhaustively by the SSE/chat handlers; a new event kind must break every match"
)]
pub enum ParsedEvent {
    /// Reasoning Delta.
    ReasoningDelta(String),
    /// Reasoning Done.
    ReasoningDone,
    /// Text Delta.
    TextDelta(String),
    /// Tool Call.
    ToolCall {
        /// Call id.
        call_id: String,
        /// Name.
        name: String,
        /// Arguments.
        arguments: String,
    },
}

/// Whether the parsers is draining a partial stream or the final buffer at end-of-stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BufEnd {
    /// More tokens may arrive; incomplete matches are held back.
    More,
    /// No more tokens will arrive; every remaining byte is emitted verbatim.
    Eof,
}

impl BufEnd {
    /// Whether this is the end-of-stream drain.
    fn is_eof(self) -> bool {
        matches!(self, Self::Eof)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Thinking,
    Text,
    ToolBlock,
    Done,
}

/// Whether ` response` reasoning parsing starts enab led for this generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "the parsers' private mode set mirrors the `</think>`/DSML grammer exactly; a new mode needs every transition updated"
)]
pub enum Thinking {
    /// Parse reasoning deltas inside ` response`.
    On,
    /// Treat every decoded byte as message text.
    Off,
}

impl From<bool> for Thinking {
    fn from(enabled: bool) -> Self {
        if enabled { Self::On } else { Self::Off }
    }
}

/// Incremental streaming parser for DeepSeek-V4.1 assistant generation.
pub struct DeepSeekV41OutputParser {
    mode: Mode,
    buf: String,
    tool_seq: usize,
}

impl std::fmt::Debug for DeepSeekV41OutputParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekV41OutputParser")
            .field("mode", &self.mode)
            .field("buf_len", &self.buf.len())
            .field("tool_seq", &self.tool_seq)
            .finish_non_exhaustive()
    }
}

impl DeepSeekV41OutputParser {
    /// New.
    pub fn new(thinking: Thinking) -> Self {
        Self {
            mode: if matches!(thinking, Thinking::On) {
                Mode::Thinking
            } else {
                Mode::Text
            },
            buf: String::with_capacity(512),
            tool_seq: 0,
        }
    }

    /// Push.
    pub fn push(&mut self, chunk: &str, out: &mut Vec<ParsedEvent>) {
        if chunk.is_empty() || self.mode == Mode::Done {
            return;
        }
        self.buf.push_str(chunk);
        self.drain(BufEnd::More, out);
    }

    /// Finish.
    pub fn finish(&mut self, out: &mut Vec<ParsedEvent>) {
        self.drain(BufEnd::Eof, out);
    }

    fn drain(&mut self, end: BufEnd, out: &mut Vec<ParsedEvent>) {
        loop {
            match self.mode {
                Mode::Thinking => {
                    if let Some(pos) = self.buf.find(THINK_END) {
                        if pos > 0 {
                            out.push(ParsedEvent::ReasoningDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + THINK_END.len());
                        self.mode = Mode::Text;
                        out.push(ParsedEvent::ReasoningDone);
                        continue;
                    }
                    if end.is_eof() {
                        if !self.buf.is_empty() {
                            out.push(ParsedEvent::ReasoningDelta(std::mem::take(&mut self.buf)));
                        }
                        out.push(ParsedEvent::ReasoningDone);
                        self.mode = Mode::Done;
                        return;
                    }
                    // Keep longest possible suffix that could be a prefix of `</think>`
                    let keep = longest_suffix_prefix(&self.buf, THINK_END);
                    let emit = self.buf.len().saturating_sub(keep);
                    if emit > 0 {
                        out.push(ParsedEvent::ReasoningDelta(self.buf[..emit].to_string()));
                        self.buf.drain(..emit);
                    }
                    return;
                }
                Mode::Text => {
                    if let Some(pos) = self.buf.find(DSML_CALLS_START) {
                        let text = self.buf[..pos].trim_end_matches('\n');
                        if !text.is_empty() {
                            out.push(ParsedEvent::TextDelta(text.to_string()));
                        }
                        self.buf.drain(..pos + DSML_CALLS_START.len());
                        self.mode = Mode::ToolBlock;
                        continue;
                    }
                    if end.is_eof() {
                        if !self.buf.is_empty() {
                            out.push(ParsedEvent::TextDelta(std::mem::take(&mut self.buf)));
                        }
                        self.mode = Mode::Done;
                        return;
                    }
                    let keep = longest_suffix_prefix(&self.buf, DSML_CALLS_START)
                        .max(longest_suffix_prefix(&self.buf, "\n\n<｜DSML｜ calls>"));
                    let emit = self.buf.len().saturating_sub(keep);
                    if emit > 0 {
                        out.push(ParsedEvent::TextDelta(self.buf[..emit].to_string()));
                        self.buf.drain(..emit);
                    }
                    return;
                }
                Mode::ToolBlock => {
                    let trimmed_start = self.buf.len() - self.buf.trim_start().len();
                    if trimmed_start > 0 {
                        self.buf.drain(..trimmed_start);
                    }
                    if self.buf.starts_with(DSML_CALLS_END) {
                        self.buf.drain(..DSML_CALLS_END.len());
                        self.mode = Mode::Done;
                        return;
                    }
                    if let Some(inv_end) = find_structural_invoke_end(&self.buf, end) {
                        let block = self.buf[..inv_end].to_string();
                        self.buf.drain(..inv_end + DSML_INVOKE_END.len());
                        if let Some((name, arguments)) = parse_dsml_invoke(&block) {
                            self.tool_seq += 1;
                            let call_id = format!(
                                "call_{}_{}",
                                self.tool_seq,
                                &Uuid::new_v4().simple().to_string()[..8]
                            );
                            out.push(ParsedEvent::ToolCall {
                                call_id,
                                name,
                                arguments,
                            });
                        }
                        continue;
                    }
                    if end.is_eof() {
                        self.mode = Mode::Done;
                    }
                    return;
                }
                Mode::Done => return,
            }
        }
    }
}

fn longest_suffix_prefix(haystack: &str, needle: &str) -> usize {
    let max_k = haystack.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if haystack.is_char_boundary(haystack.len() - k)
            && needle.is_char_boundary(k)
            && haystack.ends_with(&needle[..k])
        {
            return k;
        }
    }
    0
}

/// Structural `</｜DSML｜ invoke>` matcher (per J-M-Recipes 08650ec / `TensorFold` 0052):
/// accepts an invoke closer only when followed by whitespace + `<｜DSML｜ invoke`,
/// `</｜DSML｜ calls>`, or EOF. Literal closers inside tool arguments are preserved verbatim!
fn find_structural_invoke_end(buf: &str, end: BufEnd) -> Option<usize> {
    let mut search_from = 0usize;
    while let Some(rel) = buf[search_from..].find(DSML_INVOKE_END) {
        let pos = search_from + rel;
        let after = buf[pos + DSML_INVOKE_END.len()..].trim_start();
        if after.starts_with(DSML_INVOKE_START) || after.starts_with(DSML_CALLS_END) {
            return Some(pos);
        }
        if end.is_eof() && after.is_empty() {
            return Some(pos);
        }
        if !end.is_eof()
            && (after.is_empty()
                || DSML_INVOKE_START.starts_with(after)
                || DSML_CALLS_END.starts_with(after))
        {
            // Wait for more bytes to disambiguate a structural closer from a literal closer.
            return None;
        }
        search_from = pos + DSML_INVOKE_END.len();
    }
    // At EOF inside an open ToolBlock, never silently discard an unclosed invoke:
    // take the final `</｜DSML｜ invoke>` so any earlier literal closer inside args stays intact.
    if end.is_eof() {
        return buf.rfind(DSML_INVOKE_END);
    }
    None
}

/// Structural `</｜DSML｜ parameter>` matcher inside an already-delimited invoke block:
/// accepts a parameter closer only when followed by whitespace + `<｜DSML｜ parameter` or
/// end of invoke block. Falls back to end-of-block if the model omitted the final closer.
fn find_structural_param_end(p_body: &str) -> (usize, usize) {
    let mut search_from = 0usize;
    while let Some(rel) = p_body[search_from..].find(DSML_PARAM_END) {
        let pos = search_from + rel;
        let after = p_body[pos + DSML_PARAM_END.len()..].trim_start();
        if after.is_empty() || after.starts_with(DSML_PARAM_START) {
            return (pos, pos + DSML_PARAM_END.len());
        }
        search_from = pos + DSML_PARAM_END.len();
    }
    // Model omitted closing parameter tag before `</｜DSML｜ invoke>`: preserve value cleanly.
    (p_body.trim_end().len(), p_body.len())
}

fn find_param_header_end(p_rest: &str) -> Option<usize> {
    // Bound the search strictly before any newline or closing/next parameter tag so a parameter
    // omitting `string="..."` can never swallow a subsequent parameter's header.
    let limit = [
        p_rest.find('\n'),
        p_rest.find(DSML_PARAM_END),
        p_rest.find(DSML_PARAM_START),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or(p_rest.len());
    let head = &p_rest[..limit];
    let mut best: Option<usize> = None;
    for pat in ["string=\"true\"", "string=\"false\""] {
        if let Some(pos) = head.find(pat) {
            let after_pat = pos + pat.len();
            if let Some(rel_gt) = head[after_pat..].find('>') {
                let gt_pos = after_pat + rel_gt;
                best = Some(best.map_or(gt_pos, |b| b.min(gt_pos)));
            }
        }
    }
    best.or_else(|| head.find('>'))
}

fn parse_dsml_invoke(block: &str) -> Option<(String, String)> {
    let start = block.find(DSML_INVOKE_START)?;
    let rest = &block[start + DSML_INVOKE_START.len()..];
    let gt = rest.find('>')?;
    let header = &rest[..gt];
    let name = extract_attr(header, "name")?;
    let mut body = &rest[gt + 1..];

    let mut args = Map::new();
    while let Some(p_start) = body.find(DSML_PARAM_START) {
        let p_rest = &body[p_start + DSML_PARAM_START.len()..];
        let p_gt = find_param_header_end(p_rest)?;
        let p_header = &p_rest[..p_gt];
        let p_body = &p_rest[p_gt + 1..];
        let (val_end, next_off) = find_structural_param_end(p_body);
        let raw_val = &p_body[..val_end];
        if let Some(p_name) = extract_attr(p_header, "name") {
            let is_str = extract_attr(p_header, "string")
                .is_none_or(|s| s == "true");
            let value = if is_str {
                Value::String(raw_val.to_string())
            } else {
                serde_json::from_str::<Value>(raw_val)
                    .unwrap_or_else(|_| Value::String(raw_val.to_string()))
            };
            args.insert(p_name, value);
        }
        body = &p_body[next_off..];
    }

    let arguments = serde_json::to_string(&Value::Object(args)).ok()?;
    Some((name, arguments))
}

fn extract_attr(header: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=\"");
    let pos = header.find(&pat)?;
    let rest = &header[pos + pat.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_reasoning_text_and_dsml_tool_calls_across_arbitrary_splits() {
        let full = "Let me check Cargo.toml.\n</think>I'll inspect the workspace.\n\n\
<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"read_file\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">Cargo.toml</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"limit\" string=\"false\">100</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";

        let mut parser = DeepSeekV41OutputParser::new(Thinking::On);
        let mut events = Vec::new();
        // Feed 1 char at a time to torture-test partial tag boundary handling!
        for ch in full.chars() {
            let mut tmp = [0u8; 4];
            parser.push(ch.encode_utf8(&mut tmp), &mut events);
        }
        parser.finish(&mut events);

        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let calls: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall { name, arguments, .. } => Some((name.as_str(), arguments.as_str())),
                _ => None,
            })
            .collect();

        assert_eq!(reasoning, "Let me check Cargo.toml.\n");
        assert_eq!(text, "I'll inspect the workspace.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "read_file");
        let parsed_args: Value = serde_json::from_str(calls[0].1).unwrap();
        assert_eq!(parsed_args["path"], "Cargo.toml");
        assert_eq!(parsed_args["limit"], 100);
    }

    #[test]
    fn preserves_literal_dsml_closers_inside_tool_arguments() {
        let doc = "Each parameter ends with </｜DSML｜ parameter>, each invoke with </｜DSML｜ invoke>, and calls with </｜DSML｜ calls>.";
        let full = format!(
            "Thinking.\n</think>Writing docs.\n\n\
<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"write_file\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">dsml.md</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"content\" string=\"true\">{doc}</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>"
        );

        let mut parser = DeepSeekV41OutputParser::new(Thinking::On);
        let mut events = Vec::new();
        for ch in full.chars() {
            let mut tmp = [0u8; 4];
            parser.push(ch.encode_utf8(&mut tmp), &mut events);
        }
        parser.finish(&mut events);

        let calls: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall { name, arguments, .. } => Some((name.clone(), arguments.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "write_file");
        let parsed: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(parsed["path"], "dsml.md");
        assert_eq!(parsed["content"], doc);
    }

    /// One `DsmlParser.tla` state observed while streaming `DeepSeek` output chunks.
    struct DsmlTraceProgress {
        thinking_enabled: bool,
        mode: &'static str,
        reasoning_deltas: usize,
        reasoning_closed: bool,
        text_deltas: usize,
        tool_calls: usize,
        pending_invoke: bool,
    }

    impl DsmlTraceProgress {
        /// Fresh initial state for one streaming mode.
        fn new(thinking: Thinking) -> Self {
            let thinking_enabled = matches!(thinking, Thinking::On);
            Self {
                thinking_enabled,
                mode: if thinking_enabled { "thinking" } else { "text" },
                reasoning_deltas: 0,
                reasoning_closed: false,
                text_deltas: 0,
                tool_calls: 0,
                pending_invoke: false,
            }
        }

        /// `everystate conform` state snaphot of the current values.
        fn state(&self) -> Value {
            serde_json::json!({
                "thinkingEnabled": self.thinking_enabled,
                "mode": self.mode,
                "reasoningDeltas": self.reasoning_deltas,
                "reasoningClosed": self.reasoning_closed,
                "textDeltas": self.text_deltas,
                "toolCalls": self.tool_calls,
                "pendingInvoke": self.pending_invoke,
                "droppedInvoke": false,
                "violation": "none",
            })
        }

        /// One trace step: `action` applied to `self`, recorded with the resulting state.
        fn step(&self, action: &'static str) -> Value {
            serde_json::json!({ "action": action, "state": self.state() })
        }
    }

    /// Rebuild the `DsmlParser.tla` action trace from real parser events.
    fn dsml_trace_from_chunks(chunks: &[&str], thinking: Thinking) -> Vec<Value> {
        let thinking_enabled = matches!(thinking, Thinking::On);
        let mut parser = DeepSeekV41OutputParser::new(thinking);
        let mut p = DsmlTraceProgress::new(thinking);
        let mut trace = Vec::new();
        trace.push(serde_json::json!({ "state": p.state() }));

        let mut evs = Vec::new();
        for chunk in chunks {
            evs.clear();
            parser.push(chunk, &mut evs);
            for ev in &evs {
                match ev {
                    ParsedEvent::ReasoningDelta(_) => {
                        if p.reasoning_deltas < 2 {
                            p.reasoning_deltas += 1;
                            trace.push(p.step("PushReasoning"));
                        }
                    }
                    ParsedEvent::ReasoningDone => {
                        p.mode = "text";
                        p.reasoning_closed = true;
                        trace.push(p.step("CloseThink"));
                    }
                    ParsedEvent::TextDelta(_) => {
                        if p.text_deltas < 2 {
                            p.text_deltas += 1;
                            trace.push(p.step("PushText"));
                        }
                    }
                    ParsedEvent::ToolCall { .. } => {
                        if p.mode == "text" {
                            p.mode = "tool_block";
                            trace.push(p.step("OpenToolBlock"));
                        }
                        p.pending_invoke = true;
                        trace.push(p.step("BufferInvoke"));
                        p.tool_calls += 1;
                        p.pending_invoke = false;
                        trace.push(p.step("EmitInvoke"));
                    }
                }
            }
            if parser.mode == Mode::ToolBlock && p.mode == "text" {
                p.mode = "tool_block";
                trace.push(p.step("OpenToolBlock"));
                p.pending_invoke = true;
                trace.push(p.step("BufferInvoke"));
            }
        }
        // EOF drain: a buffered invoke survives verbatim in thinking mode; chat mode closests the
        // tool block structurally instead.
        evs.clear();
        parser.finish(&mut evs);
        let eof_tool_calls = evs
            .iter()
            .filter(|e| matches!(e, ParsedEvent::ToolCall { .. }))
            .count();
        if eof_tool_calls > 0 {
            assert!(p.pending_invoke, "EOF preserved buffered invoke");
            p.tool_calls += eof_tool_calls;
            p.pending_invoke = false;
            p.mode = "done";
            trace.push(p.step("FinishEof"));
        } else if p.mode == "tool_block" {
            p.mode = "done";
            trace.push(p.step("CloseToolBlock"));
        }
        assert_eq!(
            p.tool_calls,
            if thinking_enabled { 1 } else { 2 },
            "every emitted DSML invoke is traced exactly once"
        );
        trace
    }

    /// Run `everystate conform` against `specs/DsmlParser.tla` when the toolchain has it.
    fn dsml_conform_check(trace: &[Value], thinking: Thinking) {
        use std::io::Write as _;

        let thinking_enabled = matches!(thinking, Thinking::On);

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/DsmlParser.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/DsmlParser.cfg");
        if !spec_path.exists() || !cfg_path.exists() {
            return;
        }
        if std::process::Command::new("everystate")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "ds-dsml-parser-conform-{}-{}.jsonl",
            thinking_enabled,
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for line in trace {
                writeln!(f, "{line}").unwrap();
            }
        }
        let out = std::process::Command::new("everystate")
            .args(["conform", "-config"])
            .arg(&cfg_path)
            .arg("-trace")
            .arg(&tmp)
            .arg(&spec_path)
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "everystate conform failed (thinking={}):\nstdout: {}\nstderr: {}",
            thinking_enabled,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn everystate_conform_dsml_parser_trace() {
        // Exercise BOTH thinking mode (with EOF final-invoke preservation, no closing DSML calls
        // marker) AND chat mode (no thinking, 2 structural invokes + closing DSML calls marker).
        for (thinking_enabled, stream_chunks) in [
            (
                true,
                vec![
                    "Step 1 reasoning",
                    "</think>Visible text",
                    "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>",
                ],
            ),
            (
                false,
                vec![
                    "Checking files.",
                    "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">pwd</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                ],
            ),
        ] {

            let thinking = Thinking::from(thinking_enabled);
            let trace = dsml_trace_from_chunks(&stream_chunks, thinking);
            dsml_conform_check(&trace, thinking);
        }
    }

    #[test]
    fn parse_dsml_invoke_handles_gt_inside_param_name_and_namespaces() {
        let stream = "<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"db::query\">\n\
<｜DSML｜ parameter name=\"a>b\" string=\"true\">hello>world</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"no_str_attr\">plain</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"limit\" string=\"false\" >42</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
        let mut parser = DeepSeekV41OutputParser::new(Thinking::Off);
        let mut events = Vec::new();
        parser.push(stream, &mut events);
        parser.finish(&mut events);
        let calls: Vec<(String, String)> = events
            .into_iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall { name, arguments, call_id: _ } => Some((name, arguments)),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "expected exactly 1 parsed tool call");
        assert_eq!(calls[0].0, "db::query", "namespaced tool name preserved");
        let parsed: serde_json::Value =
            serde_json::from_str(&calls[0].1).expect("valid parsed args json");
        assert_eq!(parsed["a>b"], "hello>world", "gt inside param name preserved");
        assert_eq!(
            parsed["no_str_attr"], "plain",
            "param without string attr must not swallow next param"
        );
        assert_eq!(parsed["limit"], 42, "typed numeric param with space before gt parsed");
    }
}
