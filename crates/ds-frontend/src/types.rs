//! `OpenAI` Responses API wire types (`/v1/responses`), adapted cleanly for DeepSeek-V4.1-Flash.

use std::collections::HashMap;
use std::fmt;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
/// `ResponsesRequest` payload.
pub struct ResponsesRequest {
    #[serde(default)]
    /// Optional model.
    pub model: Option<String>,
    /// Input.
    pub input: ResponsesInput,
    #[serde(default)]
    /// Optional instructions.
    pub instructions: Option<String>,
    #[serde(default)]
    /// List of tools.
    pub tools: Vec<ResponseTool>,
    #[serde(default)]
    /// Optional tool choice.
    pub tool_choice: Option<Value>,
    #[serde(default = "default_true")]
    /// Whether parallel tool calls.
    pub parallel_tool_calls: bool,
    #[serde(default)]
    /// Optional max output tokens.
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    /// Optional reasoning.
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    /// Optional top-level thinking toggle (`bool` or `{"type": "enabled"|"disabled"}`).
    pub thinking: Option<Value>,
    #[serde(default)]
    /// Optional `chat_template_kwargs` (`reasoning_effort`, `thinking_mode`, `drop_thinking`, `thinking`, `enable_thinking`).
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    /// Optional stream.
    pub stream: Option<bool>,
    #[serde(default)]
    /// Optional temperature.
    pub temperature: Option<f32>,
    #[serde(default)]
    /// Optional top p.
    pub top_p: Option<f32>,
    #[serde(default)]
    /// Optional seed.
    pub seed: Option<u64>,
    #[serde(default)]
    /// Optional stop.
    pub stop: Option<StopSequences>,
    #[serde(default)]
    /// Optional metadata.
    pub metadata: Option<HashMap<String, String>>,
    #[serde(default)]
    /// Optional user.
    pub user: Option<String>,
    #[serde(default)]
    /// Optional store.
    pub store: Option<bool>,
    #[serde(default)]
    /// Optional ignore eos.
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    /// Optional structured text output format (`text.format`).
    pub text: Option<ResponseTextConfig>,
    #[serde(default)]
    /// Optional `OpenAI`-style `response_format` (`json_object` / `json_schema`).
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    /// Optional `vLLM`-style `guided_json` JSON Schema value.
    pub guided_json: Option<Value>,
}

/// Normalized structured-output constraint passed to the inference engine.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StructuredOutputSpec {
    /// Any valid JSON object (`{"type": "json_object"}`).
    JsonObject,
    /// JSON matching an explicit JSON Schema (`json_schema` / `guided_json`).
    JsonSchema(Value),
}

/// `OpenAI` Responses API `text` configuration block (`{"format": ...}`).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ResponseTextConfig {
    #[serde(default)]
    /// Optional output format constraint.
    pub format: Option<ResponseFormat>,
}

/// `OpenAI` `response_format` / `text.format` payload (`text`, `json_object`, or `json_schema`).
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormat {
    /// Format type: `"text"`, `"json_object"`, or `"json_schema"`.
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    /// Top-level schema (Responses API `text.format.schema`).
    pub schema: Option<Value>,
    #[serde(default)]
    /// Nested schema object (Chat Completions `response_format.json_schema`).
    pub json_schema: Option<ResponseJsonSchema>,
}

/// Nested `json_schema` object inside `response_format`.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseJsonSchema {
    #[serde(default)]
    /// Optional schema name.
    pub name: Option<String>,
    #[serde(default)]
    /// JSON Schema definition.
    pub schema: Option<Value>,
}

impl ResponseFormat {
    /// Resolves this format into a [`StructuredOutputSpec`], returning `None` for plain text.
    ///
    /// # Errors
    ///
    /// Returns an error message if `type` is unsupported or `json_schema` lacks a `schema` object.
    pub fn to_structured_spec(&self) -> Result<Option<StructuredOutputSpec>, String> {
        match self.kind.as_str() {
            "text" | "" => Ok(None),
            "json_object" => Ok(Some(StructuredOutputSpec::JsonObject)),
            "json_schema" => {
                let schema = self
                    .schema
                    .clone()
                    .or_else(|| self.json_schema.as_ref().and_then(|j| j.schema.clone()))
                    .ok_or_else(|| {
                        "json_schema format requires a `schema` JSON Schema object".to_string()
                    })?;
                Ok(Some(StructuredOutputSpec::JsonSchema(schema)))
            }
            other => Err(format!("unsupported response_format type: `{other}`")),
        }
    }
}

fn default_true() -> bool {
    true
}

/// Resolved DeepSeek-V4.1 thinking & reasoning-effort configuration for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedThinkingConfig {
    /// Whether `<think>...</think>` reasoning mode is active.
    pub thinking_enabled: bool,
    /// Numeric reasoning effort budget in `1..=100` when thinking is enabled, or `0` when off.
    pub effort_budget: u8,
    /// Optional explicit override for `drop_thinking` from `chat_template_kwargs.drop_thinking`.
    pub drop_thinking: Option<bool>,
}

/// Normalized `tool_choice` directive across `/v1/chat/completions` and `/v1/responses`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoiceMode {
    /// Model may decide whether to call tools (`"auto"` or omitted).
    Auto,
    /// Model must not invoke tools (`"none"`).
    None,
    /// Model must invoke at least one declared tool (`"required"`).
    Required,
    /// Model must invoke a specific declared tool (namespace-qualified if applicable).
    Named(String),
}

fn parse_thinking_value(
    val: Option<&Value>,
    param: &'static str,
) -> Result<Option<bool>, (String, &'static str)> {
    let Some(v) = val else {
        return Ok(None);
    };
    match v {
        Value::Null => Ok(None),
        Value::Bool(b) => Ok(Some(*b)),
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("enabled") => Ok(Some(true)),
            Some("disabled") => Ok(Some(false)),
            Some(other) => Err((
                format!(
                    "Invalid thinking.type `{other}`: expected \"enabled\" or \"disabled\""
                ),
                param,
            )),
            None => Err((
                "thinking object must include `type` set to \"enabled\" or \"disabled\""
                    .to_string(),
                param,
            )),
        },
        _ => Err((
            "thinking must be a boolean or an object {\"type\": \"enabled\"|\"disabled\"}"
                .to_string(),
            param,
        )),
    }
}

#[derive(Debug, Default)]
struct ParsedTemplateKwargs {
    thinking_mode: Option<bool>,
    thinking: Option<bool>,
    enable_thinking: Option<bool>,
    drop_thinking: Option<bool>,
    effort: Option<(bool, u8)>,
}

fn parse_opt_bool_kwarg(
    map: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<bool>, (String, &'static str)> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err((
            format!("chat_template_kwargs.{key} must be a boolean"),
            "chat_template_kwargs",
        )),
    }
}

fn parse_chat_template_kwargs(
    val: Option<&Value>,
) -> Result<ParsedTemplateKwargs, (String, &'static str)> {
    let Some(v) = val.filter(|v| !v.is_null()) else {
        return Ok(ParsedTemplateKwargs::default());
    };
    let Some(map) = v.as_object() else {
        return Err((
            "chat_template_kwargs must be a JSON object".to_string(),
            "chat_template_kwargs",
        ));
    };
    let thinking_mode = match map.get("thinking_mode") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.as_str() {
            "thinking" => Some(true),
            "chat" => Some(false),
            other => {
                return Err((
                    format!(
                        "Invalid thinking_mode `{other}`, should be \"chat\" or \"thinking\""
                    ),
                    "chat_template_kwargs",
                ));
            }
        },
        Some(_) => {
            return Err((
                "chat_template_kwargs.thinking_mode must be \"chat\" or \"thinking\"".to_string(),
                "chat_template_kwargs",
            ));
        }
    };
    let thinking = parse_thinking_value(map.get("thinking"), "chat_template_kwargs")?;
    let enable_thinking = parse_opt_bool_kwarg(map, "enable_thinking")?;
    let drop_thinking = parse_opt_bool_kwarg(map, "drop_thinking")?;
    let effort = match map.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(
            crate::template::validate_v41_reasoning_effort(Some(s.as_str()))
                .map_err(|msg| (msg, "chat_template_kwargs"))?,
        ),
        Some(Value::Number(n)) => {
            let Some(i) = n.as_i64() else {
                return Err((
                    "chat_template_kwargs.reasoning_effort must be an integer in [0, 100] or string"
                        .to_string(),
                    "chat_template_kwargs",
                ));
            };
            let s = i.to_string();
            Some(
                crate::template::validate_v41_reasoning_effort(Some(&s))
                    .map_err(|msg| (msg, "chat_template_kwargs"))?,
            )
        }
        Some(_) => {
            return Err((
                "chat_template_kwargs.reasoning_effort must be a string or integer".to_string(),
                "chat_template_kwargs",
            ));
        }
    };
    Ok(ParsedTemplateKwargs {
        thinking_mode,
        thinking,
        enable_thinking,
        drop_thinking,
        effort,
    })
}

impl ResponsesRequest {
    /// Resolves top-level `reasoning`, `thinking`, and `chat_template_kwargs` into validated
    /// DeepSeek-V4.1 thinking mode, numeric budget (`1..=100` or `0`), and optional
    /// `drop_thinking` override.
    ///
    /// Precedence (matching official `chat_template.jinja:10-18` with orthogonal effort vs toggle
    /// axes):
    /// - Effort axis: explicit top-level `reasoning.effort` / `reasoning_effort` overrides
    ///   `chat_template_kwargs.reasoning_effort`.
    /// - Thinking toggle axis: explicit top-level `thinking`, then
    ///   `chat_template_kwargs.thinking_mode`, then `chat_template_kwargs.thinking`, then
    ///   `chat_template_kwargs.enable_thinking`; only when no explicit toggle is present does the
    ///   effective effort (`"none"` / `0`) disable thinking.
    /// - When an explicit toggle enables thinking alongside `reasoning_effort: "none"` or `0`,
    ///   budget resolves to `75` (`effort_map["none"]`).
    ///
    /// # Errors
    /// Returns `(message, param)` for invalid `reasoning_effort`, `thinking`, or
    /// `chat_template_kwargs`.
    pub fn resolve_thinking_config(
        &self,
    ) -> Result<ResolvedThinkingConfig, (String, &'static str)> {
        let top_thinking = parse_thinking_value(self.thinking.as_ref(), "thinking")?;
        let top_effort = self
            .reasoning
            .as_ref()
            .and_then(|r| r.effort.as_deref())
            .map(|eff| {
                crate::template::validate_v41_reasoning_effort(Some(eff))
                    .map_err(|msg| (msg, "reasoning_effort"))
            })
            .transpose()?;
        let kw = parse_chat_template_kwargs(self.chat_template_kwargs.as_ref())?;

        let effective_effort = top_effort.or(kw.effort);
        let thinking_enabled = top_thinking
            .or(kw.thinking_mode)
            .or(kw.thinking)
            .or(kw.enable_thinking)
            .unwrap_or_else(|| effective_effort.is_none_or(|(on, _)| on));

        let effort_budget = if thinking_enabled {
            effective_effort
                .and_then(|(on, budget)| on.then_some(budget))
                .unwrap_or(75)
        } else {
            0
        };

        Ok(ResolvedThinkingConfig {
            thinking_enabled,
            effort_budget,
            drop_thinking: kw.drop_thinking,
        })
    }

    /// Validate that every declared tool and historical `function_call` has a well-formed,
    /// non-conflicting namespace (matching official `encoding.py:_split_tool_name` and
    /// `chat_template.jinja:51-61`).
    ///
    /// # Errors
    /// Returns `(message, param)` if a namespace contains `"::"`, a tool name contains multiple
    /// `"::"` separators, or an explicit `namespace` conflicts with the prefix in `"ns::name"`.
    pub fn validate_tool_namespaces(&self) -> Result<(), (String, &'static str)> {
        for tool in &self.tools {
            if let Some(name) = tool.resolved_name() {
                validate_tool_namespace(name, tool.resolved_namespace_meta())
                    .map_err(|msg| (msg, "tools"))?;
            }
        }
        if let ResponsesInput::Items(items) = &self.input {
            for item in items {
                if let ResponseInputItem::FunctionCall {
                    name, namespace, ..
                } = item
                {
                    validate_tool_namespace(name, namespace.as_ref())
                        .map_err(|msg| (msg, "input"))?;
                }
            }
        }
        Ok(())
    }

    fn resolve_named_tool_choice(
        &self,
        map: &serde_json::Map<String, Value>,
    ) -> Result<ToolChoiceMode, (String, &'static str)> {
        let requested = map
            .get("function")
            .and_then(Value::as_object)
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .or_else(|| map.get("name").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                (
                    "tool_choice function object requires a non-empty `name`".to_string(),
                    "tool_choice",
                )
            })?;
        self.tools
            .iter()
            .find_map(|tool| {
                let qname = tool.qualified_name();
                if qname.as_deref() == Some(requested) || tool.resolved_name() == Some(requested) {
                    qname.or_else(|| Some(requested.to_owned()))
                } else {
                    None
                }
            })
            .map(ToolChoiceMode::Named)
            .ok_or_else(|| {
                (
                    format!(
                        "tool_choice references unknown tool `{requested}` not present in `tools`"
                    ),
                    "tool_choice",
                )
            })
    }

    /// Validates and normalizes `tool_choice` against `self.tools`.
    ///
    /// Supports `"auto"`, `"none"`, `"required"`, Chat Completions
    /// `{"type": "function", "function": {"name": "..."}}`, and Responses API
    /// `{"type": "function", "name": "..."}`.
    ///
    /// # Errors
    /// Returns `(message, param)` when `tool_choice` has an unsupported shape, when `"required"`
    /// is sent without tools, or when a named function is not present in `self.tools`.
    pub fn resolve_tool_choice(&self) -> Result<ToolChoiceMode, (String, &'static str)> {
        let Some(ref raw) = self.tool_choice else {
            return Ok(ToolChoiceMode::Auto);
        };
        if raw.is_null() {
            return Ok(ToolChoiceMode::Auto);
        }
        let require_tools = || {
            if self.tools.is_empty() {
                Err((
                    "tool_choice \"required\" requires at least one tool in `tools`".to_string(),
                    "tool_choice",
                ))
            } else {
                Ok(ToolChoiceMode::Required)
            }
        };
        if let Some(s) = raw.as_str() {
            return match s {
                "auto" => Ok(ToolChoiceMode::Auto),
                "none" => Ok(ToolChoiceMode::None),
                "required" => require_tools(),
                other => Err((
                    format!(
                        "unsupported tool_choice `{other}`: expected \"auto\", \"none\", or \"required\""
                    ),
                    "tool_choice",
                )),
            };
        }
        let Some(map) = raw.as_object() else {
            return Err((
                "tool_choice must be a string or JSON object".to_string(),
                "tool_choice",
            ));
        };
        match map.get("type").and_then(Value::as_str) {
            Some("auto") => Ok(ToolChoiceMode::Auto),
            Some("none") => Ok(ToolChoiceMode::None),
            Some("required") => require_tools(),
            Some("function") => self.resolve_named_tool_choice(map),
            Some(other) => Err((
                format!("unsupported tool_choice type `{other}`"),
                "tool_choice",
            )),
            None => Err((
                "tool_choice object must include a string `type` field".to_string(),
                "tool_choice",
            )),
        }
    }

    /// Resolves `text.format`, `response_format`, or `guided_json` into a [`StructuredOutputSpec`].
    ///
    /// # Errors
    ///
    /// Returns an error message if the requested format is unsupported or malformed.
    pub fn structured_output_spec(&self) -> Result<Option<StructuredOutputSpec>, String> {
        if let Some(ref schema) = self.guided_json {
            return Ok(Some(StructuredOutputSpec::JsonSchema(schema.clone())));
        }
        if let Some(fmt) = self.text.as_ref().and_then(|t| t.format.as_ref()) {
            return fmt.to_structured_spec();
        }
        if let Some(ref fmt) = self.response_format {
            return fmt.to_structured_spec();
        }
        Ok(None)
    }

    /// Reject literal `<｜deepseek_image｜>` placeholders inside user/system/developer/tool/assistant text fields.
    ///
    /// Matches official `encoding.py:_validate_no_image_sp_tokens`: image placeholders may only be
    /// synthesized from structured image content blocks.
    ///
    /// # Errors
    /// Returns an error message when any text field contains a literal `<｜deepseek_image｜>`.
    pub fn validate_no_literal_image_tokens(&self) -> Result<(), String> {
        const IMG_PH: &str = "<｜deepseek_image｜>";
        if self.instructions.as_deref().is_some_and(|s| s.contains(IMG_PH)) {
            return Err("literal image placeholder '<｜deepseek_image｜>' is not allowed in instructions".to_string());
        }
        match &self.input {
            ResponsesInput::Text(s) => {
                if s.contains(IMG_PH) {
                    return Err("literal image placeholder '<｜deepseek_image｜>' is not allowed in input text".to_string());
                }
            }
            ResponsesInput::Items(items) => {
                for item in items {
                    match item {
                        ResponseInputItem::Message { content, .. } => {
                            let bad = match content {
                                ResponseMessageContent::Text(s) => s.contains(IMG_PH),
                                ResponseMessageContent::Parts(parts) => parts
                                    .iter()
                                    .any(|p| p.text().is_some_and(|t| t.contains(IMG_PH))),
                            };
                            if bad {
                                return Err("literal image placeholder '<｜deepseek_image｜>' is not allowed in message text".to_string());
                            }
                        }
                        ResponseInputItem::FunctionCallOutput { output, .. } => {
                            let bad = match output {
                                ResponseToolOutput::Text(s) => s.contains(IMG_PH),
                                ResponseToolOutput::Parts(parts) => parts
                                    .iter()
                                    .any(|p| p.text().is_some_and(|t| t.contains(IMG_PH))),
                            };
                            if bad {
                                return Err("literal image placeholder '<｜deepseek_image｜>' is not allowed in tool output text".to_string());
                            }
                        }
                        ResponseInputItem::Reasoning { content, summary, .. } => {
                            if content.iter().chain(summary.iter()).any(|p| p.text.contains(IMG_PH)) {
                                return Err("literal image placeholder '<｜deepseek_image｜>' is not allowed in reasoning text".to_string());
                            }
                        }
                        ResponseInputItem::FunctionCall {
                            name,
                            namespace,
                            arguments,
                            ..
                        } => {
                            if name.contains(IMG_PH)
                                || arguments.contains(IMG_PH)
                                || namespace
                                    .as_ref()
                                    .and_then(ToolNamespace::name)
                                    .is_some_and(|ns| ns.contains(IMG_PH))
                            {
                                return Err("literal image placeholder '<｜deepseek_image｜>' is not allowed in function call fields".to_string());
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate that every image content block (`image`, `image_url`, `input_image`) carries a
    /// non-empty payload (`image_url`, `source`, `url`, or `data`) rather than being silently
    /// dropped.
    ///
    /// # Errors
    /// Returns an error message when any image content part lacks a valid payload.
    pub fn validate_image_parts(&self) -> Result<(), String> {
        let ResponsesInput::Items(items) = &self.input else {
            return Ok(());
        };
        for item in items {
            if let ResponseInputItem::Message {
                content: ResponseMessageContent::Parts(parts),
                ..
            }
            | ResponseInputItem::FunctionCallOutput {
                output: ResponseToolOutput::Parts(parts),
                ..
            } = item
            {
                for p in parts {
                    if p.is_image_part() && p.resolved_image_payload().is_none() {
                        return Err(format!(
                            "image content block (type `{}`) does not contain a valid image source, url, or data payload",
                            p.kind
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Collect all `image` / `input_image` / `image_url` payloads in final prompt reading order
    /// across all message items and `function_call_output` tool results (respecting
    /// `normalized_input_order` so parallel tool outputs align 1:1 with rendered
    /// `<｜deepseek_image｜>` placeholders).
    pub fn collect_image_urls(&self) -> Vec<String> {
        let mut urls = Vec::new();
        if let ResponsesInput::Items(items) = &self.input {
            for idx in normalized_input_order(items) {
                if let ResponseInputItem::Message {
                    content: ResponseMessageContent::Parts(parts),
                    ..
                }
                | ResponseInputItem::FunctionCallOutput {
                    output: ResponseToolOutput::Parts(parts),
                    ..
                } = &items[idx]
                {
                    for p in parts {
                        if let Some(u) = p.resolved_image_payload() {
                            urls.push(u);
                        }
                    }
                }
            }
        }
        urls
    }
}

/// Return the normalized index order of `items`, stably sorting contiguous runs of
/// `FunctionCallOutput` items to match the preceding assistant turn's `FunctionCall` `call_id`
/// order (matching official `encoding.py:sort_tool_results_by_call_order`).
pub fn normalized_input_order(items: &[ResponseInputItem]) -> Vec<usize> {
    let is_assistant_item = |item: &ResponseInputItem| match item {
        ResponseInputItem::Reasoning { .. } | ResponseInputItem::FunctionCall { .. } => true,
        ResponseInputItem::Message { role, .. } => role == "assistant",
        ResponseInputItem::FunctionCallOutput { .. } => false,
    };

    let mut order: Vec<usize> = (0..items.len()).collect();
    let mut last_call_order: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < items.len() {
        if is_assistant_item(&items[i]) {
            last_call_order.clear();
            while i < items.len() && is_assistant_item(&items[i]) {
                if let ResponseInputItem::FunctionCall { call_id, .. } = &items[i] {
                    last_call_order.push(call_id.as_str());
                }
                i += 1;
            }
        } else if matches!(items[i], ResponseInputItem::FunctionCallOutput { .. }) {
            let run_start = i;
            while i < items.len()
                && matches!(items[i], ResponseInputItem::FunctionCallOutput { .. })
            {
                i += 1;
            }
            if !last_call_order.is_empty() && i - run_start > 1 {
                order[run_start..i].sort_by_key(|&idx| {
                    if let ResponseInputItem::FunctionCallOutput { call_id, .. } = &items[idx] {
                        last_call_order
                            .iter()
                            .position(|&cid| cid == call_id.as_str())
                            .unwrap_or(usize::MAX)
                    } else {
                        usize::MAX
                    }
                });
            }
        } else {
            last_call_order.clear();
            i += 1;
        }
    }
    order
}

#[derive(Debug, Clone)]
/// `ResponsesInput` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI `input` wire shapes; every deserializer/matcher must stay total so an unhandeled input form can never be silently accepted"
)]
pub enum ResponsesInput {
    /// Text.
    Text(String),
    /// Items.
    Items(Vec<ResponseInputItem>),
}

impl<'de> Deserialize<'de> for ResponsesInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InputVisitor;
        impl<'de> Visitor<'de> for InputVisitor {
            type Value = ResponsesInput;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or a list of Responses input items")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ResponsesInput::Text(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ResponsesInput::Text(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ResponsesInput::Items(items))
            }
        }
        deserializer.deserialize_any(InputVisitor)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
/// `ResponseInputItem` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI output-item input union; a new tag needs a deserializer arm and must therefore break every match"
)]
pub enum ResponseInputItem {
    /// Function Call.
    FunctionCall {
        #[serde(rename = "type")]
        /// Kind.
        kind: FunctionCallTag,
        #[serde(default)]
        /// Call id.
        call_id: String,
        /// Name.
        name: String,
        #[serde(default)]
        /// Optional namespace (DeepSeek-V4.1 namespaced tool call).
        namespace: Option<ToolNamespace>,
        /// Arguments (accepts JSON string or inline JSON object).
        #[serde(deserialize_with = "deserialize_string_or_json")]
        arguments: String,
    },
    /// Function Call Output.
    FunctionCallOutput {
        #[serde(rename = "type")]
        /// Kind.
        kind: FunctionCallOutputTag,
        /// Call id.
        call_id: String,
        /// Output.
        output: ResponseToolOutput,
    },
    /// Reasoning.
    Reasoning {
        #[serde(rename = "type")]
        /// Kind.
        kind: ReasoningTag,
        #[serde(default)]
        /// List of content.
        content: Vec<ReasoningTextPart>,
        #[serde(default)]
        /// List of summary.
        summary: Vec<ReasoningTextPart>,
    },
    /// Message.
    Message {
        /// Role.
        role: String,
        /// Content.
        content: ResponseMessageContent,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
/// `FunctionCallTag` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed `function_call` tag discriminator of the OpenAI wire format"
)]
pub enum FunctionCallTag {
    /// Function Call.
    FunctionCall,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
/// `FunctionCallOutputTag` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed `function_call_output` tag discriminator of the OpenAI wire format"
)]
pub enum FunctionCallOutputTag {
    /// Function Call Output.
    FunctionCallOutput,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
/// `ReasoningTag` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed `reasoning` tag discriminator of the OpenAI wire format"
)]
pub enum ReasoningTag {
    /// Reasoning.
    Reasoning,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
/// `ResponseMessageContent` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed OpenAI message-content part set (`input_text`/`output_text`); matches must stay total"
)]
pub enum ResponseMessageContent {
    /// Text.
    Text(String),
    /// Parts.
    Parts(Vec<ResponseContentPart>),
}

impl ResponseMessageContent {
    /// Write text.
    ///
    /// # Errors
    /// Returns a formatting error if the underlying writer rejects the text.
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Text(s) => out.write_str(s),
            Self::Parts(parts) => {
                let mut wrote = false;
                for p in parts {
                    if p.resolved_image_payload().is_some() {
                        if wrote {
                            out.write_str("\n\n")?;
                        }
                        out.write_str("<｜deepseek_image｜>")?;
                        wrote = true;
                    } else if let Some(t) = p.text() {
                        if wrote {
                            out.write_str("\n\n")?;
                        }
                        out.write_str(t)?;
                        wrote = true;
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
/// `ResponseContentPart` payload.
pub struct ResponseContentPart {
    #[serde(rename = "type")]
    /// Kind.
    pub kind: String,
    #[serde(default)]
    /// Optional text.
    pub text: Option<String>,
    #[serde(default)]
    /// Optional `OpenAI` `image_url` (`"..."` or `{"url": "..."}`).
    pub image_url: Option<serde_json::Value>,
    #[serde(default)]
    /// Optional `Anthropic` / official `image` `source` (`{"type": "base64"|"url", ...}`).
    pub source: Option<serde_json::Value>,
    #[serde(default)]
    /// Optional direct image `url` (used by `{"type": "image", "url": "..."}`).
    pub url: Option<String>,
    #[serde(default)]
    /// Optional raw base64 image `data` (used by `{"type": "image", "data": "..."}`).
    pub data: Option<String>,
}

impl ResponseContentPart {
    /// Text.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Whether this content block declares an image (`image`, `image_url`, or `input_image`).
    pub fn is_image_part(&self) -> bool {
        matches!(self.kind.as_str(), "image" | "image_url" | "input_image")
    }

    /// Direct `image_url` string slice, when present.
    pub fn image_url_str(&self) -> Option<&str> {
        let v = self.image_url.as_ref()?;
        if let Some(s) = v.as_str() {
            return (!s.trim().is_empty()).then_some(s);
        }
        v.get("url")
            .and_then(|u| u.as_str())
            .filter(|s| !s.trim().is_empty())
    }

    /// Resolve any supported image block (`image_url`, `input_image`, or official/`Anthropic`
    /// `{"type": "image", "source"|"url"|"data": ...}`) into a `data:` URI, `http(s):` URL, or
    /// base64 string accepted by [`crate::vision::decode_image_url`].
    pub fn resolved_image_payload(&self) -> Option<String> {
        if let Some(u) = self.image_url_str() {
            return Some(u.to_owned());
        }
        if !self.is_image_part() {
            return None;
        }
        if let Some(src) = self.source.as_ref().and_then(Value::as_object) {
            let src_type = src.get("type").and_then(Value::as_str);
            let extract_b64 = || {
                let b64 = src
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())?;
                Some(
                    match src
                        .get("media_type")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                    {
                        Some(mt) => format!("data:{mt};base64,{b64}"),
                        None => b64.to_owned(),
                    },
                )
            };
            let extract_url = || {
                src.get("url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_owned)
            };
            return match src_type {
                Some("base64") => extract_b64(),
                Some("url") => extract_url(),
                None => extract_b64().or_else(extract_url),
                Some(_) => None,
            };
        }
        if let Some(u) = self.url.as_deref().filter(|s| !s.trim().is_empty()) {
            return Some(u.to_owned());
        }
        if let Some(d) = self.data.as_deref().filter(|s| !s.trim().is_empty()) {
            return Some(d.to_owned());
        }
        None
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
/// `ResponseToolOutput` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed tool-output wire shapes; an unhandeled form must break the deserializer rather than be guessed"
)]
pub enum ResponseToolOutput {
    /// Text.
    Text(String),
    /// Parts.
    Parts(Vec<ResponseContentPart>),
}

impl ResponseToolOutput {
    /// Write text.
    ///
    /// # Errors
    /// Returns a formatting error if the underlying writer rejects the text.
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Text(s) => out.write_str(s),
            Self::Parts(parts) => {
                let mut wrote = false;
                for p in parts {
                    if p.resolved_image_payload().is_some() {
                        if wrote {
                            out.write_str("\n\n")?;
                        }
                        out.write_str("<｜deepseek_image｜>")?;
                        wrote = true;
                    } else if let Some(t) = p.text() {
                        if wrote {
                            out.write_str("\n\n")?;
                        }
                        out.write_str(t)?;
                        wrote = true;
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ReasoningTextPart` payload.
pub struct ReasoningTextPart {
    #[serde(rename = "type", default = "default_reasoning_text_type")]
    /// Kind.
    pub kind: String,
    /// Text.
    pub text: String,
}

fn default_reasoning_text_type() -> String {
    "reasoning_text".to_string()
}

fn deserialize_string_or_json<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    if let Value::String(s) = val {
        Ok(s)
    } else {
        serde_json::to_string(&val).map_err(de::Error::custom)
    }
}

fn deserialize_opt_string_or_int<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptStringOrIntVisitor;
    impl<'de> Visitor<'de> for OptStringOrIntVisitor {
        type Value = Option<String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a string, integer, or null")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_any(OptStringOrIntVisitor)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Some(v.to_owned()))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v.to_string()))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Some(v.to_string()))
        }
    }
    deserializer.deserialize_option(OptStringOrIntVisitor)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// `ResponsesReasoning` payload.
pub struct ResponsesReasoning {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_string_or_int"
    )]
    /// Optional effort.
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Optional summary.
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
/// DeepSeek-V4.1 tool namespace: either a bare string or `{ name, description }`.
#[expect(
    clippy::exhaustive_enums,
    reason = "matches official DeepSeek-V4.1 encoding.py namespace schema (string or {name, description} object)"
)]
pub enum ToolNamespace {
    /// Bare namespace name string.
    Name(String),
    /// Namespace object with name and optional description prepended to the tool description.
    Detailed {
        /// Namespace name.
        name: String,
        /// Optional namespace description.
        #[serde(default)]
        description: Option<String>,
    },
}

impl ToolNamespace {
    /// Namespace name if non-empty.
    pub fn name(&self) -> Option<&str> {
        let s = match self {
            Self::Name(s) => s.as_str(),
            Self::Detailed { name, .. } => name.as_str(),
        };
        (!s.is_empty()).then_some(s)
    }

    /// Optional namespace description if non-empty.
    pub fn description(&self) -> Option<&str> {
        match self {
            Self::Name(_) => None,
            Self::Detailed { description, .. } => {
                description.as_deref().filter(|s| !s.is_empty())
            }
        }
    }
}

fn validate_tool_namespace(name: &str, namespace: Option<&ToolNamespace>) -> Result<(), String> {
    let explicit_ns = namespace.and_then(ToolNamespace::name);
    if let Some(ns) = explicit_ns
        && ns.contains("::")
    {
        return Err(format!("Tool namespace must not contain '::': `{ns}`"));
    }
    if let Some((prefix, bare)) = name.split_once("::") {
        if let Some(ns) = explicit_ns
            && ns != prefix
        {
            return Err(format!(
                "Conflicting tool namespaces for `{name}`: `{ns}` != `{prefix}`"
            ));
        }
        if bare.contains("::") {
            return Err(format!("Tool name must not contain multiple '::': `{name}`"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ResponseTool` payload.
pub struct ResponseTool {
    #[serde(rename = "type")]
    /// Kind.
    pub kind: String,
    #[serde(default)]
    /// Optional name.
    pub name: Option<String>,
    #[serde(default)]
    /// Optional namespace (DeepSeek-V4.1 namespaced tool support).
    pub namespace: Option<ToolNamespace>,
    #[serde(default)]
    /// Optional description.
    pub description: Option<String>,
    #[serde(default)]
    /// Optional parameters.
    pub parameters: Option<Value>,
    #[serde(default)]
    /// Optional function.
    pub function: Option<LegacyFunctionDef>,
    #[serde(flatten, default)]
    /// Additional schema fields preserved verbatim (e.g. `strict` on flat Responses API tools).
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `LegacyFunctionDef` payload.
pub struct LegacyFunctionDef {
    /// Name.
    pub name: String,
    #[serde(default)]
    /// Optional namespace.
    pub namespace: Option<ToolNamespace>,
    #[serde(default)]
    /// Optional description.
    pub description: Option<String>,
    #[serde(default)]
    /// Optional parameters.
    pub parameters: Option<Value>,
    #[serde(flatten, default)]
    /// Additional schema fields preserved verbatim (e.g. `strict`).
    pub extra: serde_json::Map<String, Value>,
}

impl ResponseTool {
    /// Resolved name.
    pub fn resolved_name(&self) -> Option<&str> {
        self.name
            .as_deref()
            .or_else(|| self.function.as_ref().map(|f| f.name.as_str()))
    }

    /// Qualified tool name (`namespace::name` when namespaced and not already qualified).
    pub fn qualified_name(&self) -> Option<String> {
        let name = self.resolved_name()?;
        Some(
            if let Some(ns) = self.resolved_namespace()
                && !name.contains("::")
            {
                format!("{ns}::{name}")
            } else {
                name.to_string()
            },
        )
    }

    /// Resolved namespace metadata (top-level `namespace` takes precedence over `function.namespace`).
    pub fn resolved_namespace_meta(&self) -> Option<&ToolNamespace> {
        self.namespace
            .as_ref()
            .or_else(|| self.function.as_ref().and_then(|f| f.namespace.as_ref()))
    }

    /// Resolved namespace name.
    pub fn resolved_namespace(&self) -> Option<&str> {
        self.resolved_namespace_meta().and_then(ToolNamespace::name)
    }

    /// Resolved namespace description (if object-form namespace had a description).
    pub fn resolved_namespace_description(&self) -> Option<&str> {
        self.resolved_namespace_meta()
            .and_then(ToolNamespace::description)
    }

    /// Resolved description.
    pub fn resolved_description(&self) -> Option<&str> {
        self.description
            .as_deref()
            .or_else(|| self.function.as_ref().and_then(|f| f.description.as_deref()))
    }

    /// Resolved parameters.
    pub fn resolved_parameters(&self) -> Option<&Value> {
        self.parameters
            .as_ref()
            .or_else(|| self.function.as_ref().and_then(|f| f.parameters.as_ref()))
    }
}

// -----------------------------------------------------------------------------
// Responses API Output & Streaming Types
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
/// `ResponsesResponse` payload.
pub struct ResponsesResponse {
    /// Id.
    pub id: String,
    /// Object.
    pub object: &'static str,
    /// Created at.
    pub created_at: u64,
    /// Status.
    pub status: &'static str,
    /// Model.
    pub model: String,
    /// List of output.
    pub output: Vec<ResponseOutputItem>,
    /// Output text.
    pub output_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional usage.
    pub usage: Option<ResponseUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional reasoning.
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional incomplete details.
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional error.
    pub error: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
/// `IncompleteDetails` payload.
pub struct IncompleteDetails {
    /// Reason.
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
/// `ResponseUsage` payload.
pub struct ResponseUsage {
    /// Input tokens.
    pub input_tokens: usize,
    /// Input tokens details.
    pub input_tokens_details: InputTokensDetails,
    /// Output tokens.
    pub output_tokens: usize,
    /// Output tokens details.
    pub output_tokens_details: OutputTokensDetails,
    /// Total tokens.
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `InputTokensDetails` payload.
pub struct InputTokensDetails {
    /// Cached tokens.
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `OutputTokensDetails` payload.
pub struct OutputTokensDetails {
    /// Reasoning tokens.
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
/// `ResponseOutputItem` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed `output` item set of the Responses API; the SSE machine and parsers match it exhaustively"
)]
pub enum ResponseOutputItem {
    /// Reasoning.
    Reasoning {
        /// Id.
        id: String,
        /// Status.
        status: &'static str,
        /// List of content.
        content: Vec<ReasoningTextPart>,
        /// List of summary.
        summary: Vec<ReasoningTextPart>,
    },
    /// Message.
    Message {
        /// Id.
        id: String,
        /// Status.
        status: &'static str,
        /// Role.
        role: &'static str,
        /// List of content.
        content: Vec<OutputTextPart>,
    },
    /// Function Call.
    FunctionCall {
        /// Id.
        id: String,
        /// Status.
        status: &'static str,
        /// Call id.
        call_id: String,
        /// Name.
        name: String,
        /// Arguments.
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize)]
/// `OutputTextPart` payload.
pub struct OutputTextPart {
    #[serde(rename = "type")]
    /// Kind.
    pub kind: &'static str,
    /// Text.
    pub text: String,
    /// List of annotations.
    pub annotations: Vec<Value>,
}

impl OutputTextPart {
    /// New.
    pub fn new(text: String) -> Self {
        Self {
            kind: "output_text",
            text,
            annotations: Vec::new(),
        }
    }
}

/// Accepts either a single stop string (`"END"`) or an array of stop strings (`["END", "\n\n"]`),
/// matching both `OpenAI` `/v1/responses` and `/v1/chat/completions`.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`stop` accepts exactly a string or a string list on the OpenAI wire; a third shape must break deserialization"
)]
pub enum StopSequences {
    /// Single.
    Single(String),
    /// Many.
    Many(Vec<String>),
}

impl StopSequences {
    /// Into non empty.
    pub fn into_non_empty(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Many(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }

    /// As non empty vec.
    pub fn as_non_empty_vec(&self) -> Vec<String> {
        self.clone().into_non_empty()
    }
}

impl<'de> Deserialize<'de> for StopSequences {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StopVisitor;
        impl<'de> Visitor<'de> for StopVisitor {
            type Value = StopSequences;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a stop string or a list of stop strings")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StopSequences::Single(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StopSequences::Single(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(StopSequences::Many(items))
            }
        }
        deserializer.deserialize_any(StopVisitor)
    }
}

/// Sequenced SSE event payload for `POST /v1/responses` (`stream: true`).
#[derive(Debug, Clone, Serialize)]
pub struct SequencedSseEvent<T: Serialize> {
    #[serde(rename = "type")]
    /// Event type.
    pub event_type: &'static str,
    /// Sequence number.
    pub sequence_number: u64,
    #[serde(flatten)]
    /// Body.
    pub body: T,
}

// -----------------------------------------------------------------------------
// OpenAI Chat Completions API Types (`/v1/chat/completions`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
/// `ChatCompletionRequest` payload.
pub struct ChatCompletionRequest {
    #[serde(default)]
    /// Optional model.
    pub model: Option<String>,
    /// List of messages.
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    /// List of tools.
    pub tools: Vec<ResponseTool>,
    #[serde(default)]
    /// Optional tool choice.
    pub tool_choice: Option<Value>,
    #[serde(default = "default_true")]
    /// Whether parallel tool calls.
    pub parallel_tool_calls: bool,
    #[serde(default)]
    /// Optional max completion tokens.
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    /// Optional max tokens.
    pub max_tokens: Option<usize>,
    #[serde(default)]
    /// Optional temperature.
    pub temperature: Option<f32>,
    #[serde(default)]
    /// Optional top p.
    pub top_p: Option<f32>,
    #[serde(default)]
    /// Optional n.
    pub n: Option<usize>,
    #[serde(default)]
    /// Optional stream.
    pub stream: Option<bool>,
    #[serde(default)]
    /// Optional stream options.
    pub stream_options: Option<ChatStreamOptions>,
    #[serde(default)]
    /// Optional stop.
    pub stop: Option<StopSequences>,
    #[serde(default)]
    /// Optional seed.
    pub seed: Option<u64>,
    #[serde(default)]
    /// Optional user.
    pub user: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int")]
    /// Optional reasoning effort.
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    /// Optional reasoning.
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    /// Optional top-level thinking toggle (`bool` or `{"type": "enabled"|"disabled"}`).
    pub thinking: Option<Value>,
    #[serde(default)]
    /// Optional chat template kwargs.
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    /// Optional ignore eos.
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    /// Optional `OpenAI` `response_format` (`text` / `json_object` / `json_schema`).
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    /// Optional `vLLM`-style `guided_json` JSON Schema value.
    pub guided_json: Option<Value>,
    #[serde(default)]
    /// Optional presence penalty (only `0.0` or omitted is supported).
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    /// Optional frequency penalty (only `0.0` or omitted is supported).
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    /// Optional logit bias map (only empty or omitted is supported).
    pub logit_bias: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    /// Optional logprobs flag (only `false` or omitted is supported).
    pub logprobs: Option<bool>,
    #[serde(default)]
    /// Optional `top_logprobs` count (unsupported when present).
    pub top_logprobs: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Default)]
/// `ChatStreamOptions` payload.
pub struct ChatStreamOptions {
    #[serde(default)]
    /// Optional include usage.
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
/// `ChatMessage` payload.
pub struct ChatMessage {
    /// Role.
    pub role: String,
    #[serde(default)]
    /// Optional content.
    pub content: Option<ResponseMessageContent>,
    #[serde(default)]
    /// Optional reasoning content.
    pub reasoning_content: Option<String>,
    #[serde(default)]
    /// Optional `"thinking"` reasoning field (accepted alongside `reasoning_content` per `chat_template.jinja`).
    pub thinking: Option<String>,
    #[serde(default)]
    /// Optional tool calls.
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(default)]
    /// Optional tool call id.
    pub tool_call_id: Option<String>,
    #[serde(default)]
    /// Optional name.
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ChatToolCall` payload.
pub struct ChatToolCall {
    #[serde(default)]
    /// Id (optional on incoming histories per official `encoding/tests/test_input_1.json`).
    pub id: String,
    #[serde(rename = "type", default = "default_function_tool_type")]
    /// Kind.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Optional namespace (DeepSeek-V4.1 namespaced tool call).
    pub namespace: Option<ToolNamespace>,
    /// Function.
    pub function: ChatToolCallFunction,
}

fn default_function_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ChatToolCallFunction` payload.
pub struct ChatToolCallFunction {
    /// Name.
    pub name: String,
    #[serde(deserialize_with = "deserialize_string_or_json")]
    /// Arguments (accepts JSON string or inline JSON object).
    pub arguments: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Optional namespace (DeepSeek-V4.1 namespaced tool call).
    pub namespace: Option<ToolNamespace>,
}

impl ChatCompletionRequest {
    /// Convert a `/v1/chat/completions` request into a [`ResponsesRequest`] so both APIs
    /// share the exact same zero-churn arena DeepSeek-V4.1 prompt formatter.
    ///
    /// # Errors
    /// Returns `(message, param)` for an unsupported/invalid chat-completion request: empty or
    /// malformed `messages`, `n != 1`, unsupported sampling/logprob parameters, invalid
    /// `reasoning_effort` / `thinking` / `chat_template_kwargs` / `tool_choice`, or an unknown
    /// role.
    pub fn to_responses_request(&self) -> Result<ResponsesRequest, (String, &'static str)> {
        self.validate_unsupported_params()?;
        let items = self.convert_chat_messages()?;
        let reasoning = self.chat_reasoning()?;
        let req = ResponsesRequest {
            model: self.model.clone(),
            input: ResponsesInput::Items(items),
            instructions: None,
            tools: self.tools.clone(),
            tool_choice: self.tool_choice.clone(),
            parallel_tool_calls: self.parallel_tool_calls,
            max_output_tokens: self.max_completion_tokens.or(self.max_tokens),
            reasoning,
            thinking: self.thinking.clone(),
            chat_template_kwargs: self.chat_template_kwargs.clone(),
            stream: self.stream,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            stop: self.stop.clone(),
            metadata: None,
            user: self.user.clone(),
            store: None,
            ignore_eos: self.ignore_eos,
            text: None,
            response_format: self.response_format.clone(),
            guided_json: self.guided_json.clone(),
        };
        let _ = req.resolve_thinking_config()?;
        req.validate_tool_namespaces()?;
        let _ = req.resolve_tool_choice()?;
        Ok(req)
    }

    fn validate_unsupported_params(&self) -> Result<(), (String, &'static str)> {
        if let Some(v) = self.presence_penalty
            && (!v.is_finite() || v.abs() > 0.0)
        {
            return Err((
                format!("presence_penalty={v} is not supported (only 0.0 or omitted is supported)"),
                "presence_penalty",
            ));
        }
        if let Some(v) = self.frequency_penalty
            && (!v.is_finite() || v.abs() > 0.0)
        {
            return Err((
                format!(
                    "frequency_penalty={v} is not supported (only 0.0 or omitted is supported)"
                ),
                "frequency_penalty",
            ));
        }
        if self.logit_bias.as_ref().is_some_and(|m| !m.is_empty()) {
            return Err(("logit_bias is not supported".to_string(), "logit_bias"));
        }
        if self.logprobs == Some(true) {
            return Err(("logprobs=true is not supported".to_string(), "logprobs"));
        }
        if let Some(n) = self.top_logprobs
            && n > 0
        {
            return Err((
                format!("top_logprobs={n} is not supported"),
                "top_logprobs",
            ));
        }
        Ok(())
    }

    fn push_assistant_chat_message(msg: &ChatMessage, items: &mut Vec<ResponseInputItem>) {
        let mut pushed = false;
        if let Some(reasoning) = msg
            .reasoning_content
            .clone()
            .or_else(|| msg.thinking.clone())
        {
            items.push(ResponseInputItem::Reasoning {
                kind: ReasoningTag::Reasoning,
                content: vec![ReasoningTextPart {
                    kind: "reasoning_text".into(),
                    text: reasoning,
                }],
                summary: Vec::new(),
            });
            pushed = true;
        }
        if let Some(content) = msg.content.clone() {
            items.push(ResponseInputItem::Message {
                role: "assistant".into(),
                content,
            });
            pushed = true;
        }
        if let Some(calls) = &msg.tool_calls {
            for call in calls {
                items.push(ResponseInputItem::FunctionCall {
                    kind: FunctionCallTag::FunctionCall,
                    call_id: call.id.clone(),
                    name: call.function.name.clone(),
                    namespace: call
                        .namespace
                        .clone()
                        .or_else(|| call.function.namespace.clone()),
                    arguments: call.function.arguments.clone(),
                });
                pushed = true;
            }
        }
        if !pushed {
            // Preserve empty assistant turns (`content: null`, no reasoning/tool_calls)
            // so surrounding user turns never merge into one `<｜User｜>` turn.
            items.push(ResponseInputItem::Message {
                role: "assistant".into(),
                content: ResponseMessageContent::Text(String::new()),
            });
        }
    }

    /// Convert the chat `messages` array into Responses `input` items.
    ///
    /// # Errors
    /// Returns `(message, param)` for an empty `messages` array, a `n != 1` request, or a message
    /// role this server cannot express as a Responses item.
    fn convert_chat_messages(&self) -> Result<Vec<ResponseInputItem>, (String, &'static str)> {
        if self.messages.is_empty() {
            return Err((
                "messages must be a non-empty array".to_string(),
                "messages",
            ));
        }
        if let Some(n) = self.n
            && n != 1
        {
            return Err((
                format!("n must be 1 (got {n})"),
                "n",
            ));
        }
        let mut items = Vec::with_capacity(self.messages.len());
        for msg in &self.messages {
            match msg.role.as_str() {
                "system" | "developer" | "user" => {
                    items.push(ResponseInputItem::Message {
                        role: msg.role.clone(),
                        content: msg
                            .content
                            .clone()
                            .unwrap_or_else(|| ResponseMessageContent::Text(String::new())),
                    });
                }
                "assistant" => Self::push_assistant_chat_message(msg, &mut items),
                "tool" | "function" => {
                    let output = match msg.content.clone() {
                        Some(ResponseMessageContent::Text(s)) => ResponseToolOutput::Text(s),
                        Some(ResponseMessageContent::Parts(parts)) => {
                            ResponseToolOutput::Parts(parts)
                        }
                        None => ResponseToolOutput::Text(String::new()),
                    };
                    items.push(ResponseInputItem::FunctionCallOutput {
                        kind: FunctionCallOutputTag::FunctionCallOutput,
                        call_id: msg
                            .tool_call_id
                            .clone()
                            .or_else(|| msg.name.clone())
                            .unwrap_or_default(),
                        output,
                    });
                }
                other => {
                    return Err((
                        format!("unsupported message role '{other}'"),
                        "messages",
                    ));
                }
            }
        }
        Ok(items)
    }

    /// Merge top-level `reasoning` and `reasoning_effort` into [`ResponsesReasoning`],
    /// validating any provided effort value.
    fn chat_reasoning(&self) -> Result<Option<ResponsesReasoning>, (String, &'static str)> {
        let mut reasoning = self.reasoning.clone();
        if let Some(ref eff) = self.reasoning_effort {
            crate::template::validate_v41_reasoning_effort(Some(eff.as_str()))
                .map_err(|msg| (msg, "reasoning_effort"))?;
            match reasoning {
                Some(ref mut r) if r.effort.is_none() => {
                    r.effort = Some(eff.clone());
                }
                None => {
                    reasoning = Some(ResponsesReasoning {
                        effort: Some(eff.clone()),
                        summary: None,
                    });
                }
                _ => {}
            }
        }
        Ok(reasoning)
    }
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionResponse` payload.
pub struct ChatCompletionResponse {
    /// Id.
    pub id: String,
    /// Object.
    pub object: &'static str,
    /// Created.
    pub created: u64,
    /// Model.
    pub model: String,
    /// List of choices.
    pub choices: Vec<ChatCompletionChoice>,
    /// Usage.
    pub usage: ChatCompletionUsage,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionChoice` payload.
pub struct ChatCompletionChoice {
    /// Index.
    pub index: u32,
    /// Message.
    pub message: ChatAssistantMessage,
    /// Optional logprobs.
    pub logprobs: Option<Value>,
    /// Finish reason.
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatAssistantMessage` payload.
pub struct ChatAssistantMessage {
    /// Role.
    pub role: &'static str,
    /// Optional content.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional reasoning content.
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional tool calls.
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionUsage` payload.
pub struct ChatCompletionUsage {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Completion tokens.
    pub completion_tokens: usize,
    /// Total tokens.
    pub total_tokens: usize,
    /// Prompt tokens details.
    pub prompt_tokens_details: ChatPromptTokensDetails,
    /// Completion tokens details.
    pub completion_tokens_details: ChatCompletionTokensDetails,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatPromptTokensDetails` payload.
pub struct ChatPromptTokensDetails {
    /// Cached tokens.
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionTokensDetails` payload.
pub struct ChatCompletionTokensDetails {
    /// Reasoning tokens.
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionChunk` payload.
pub struct ChatCompletionChunk {
    /// Id.
    pub id: String,
    /// Object.
    pub object: &'static str,
    /// Created.
    pub created: u64,
    /// Model.
    pub model: String,
    /// List of choices.
    pub choices: Vec<ChatCompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional usage.
    pub usage: Option<ChatCompletionUsage>,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionChunkChoice` payload.
pub struct ChatCompletionChunkChoice {
    /// Index.
    pub index: u32,
    /// Delta.
    pub delta: ChatCompletionDelta,
    /// Optional logprobs.
    pub logprobs: Option<Value>,
    /// Optional finish reason.
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize, Default)]
/// `ChatCompletionDelta` payload.
pub struct ChatCompletionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional role.
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional content.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional reasoning content.
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional tool calls.
    pub tool_calls: Option<Vec<ChatToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatToolCallDelta` payload.
pub struct ChatToolCallDelta {
    /// Index.
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional id.
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    /// Optional kind.
    pub kind: Option<&'static str>,
    /// Function.
    pub function: ChatToolCallFunctionDelta,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatToolCallFunctionDelta` payload.
pub struct ChatToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional name.
    pub name: Option<String>,
    /// Arguments.
    pub arguments: String,
}
