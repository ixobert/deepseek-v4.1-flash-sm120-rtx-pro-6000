//! Native DeepSeek-V4.1-Flash decision endpoint (`POST /v1/decisions`, `/v1/systemone`,
//! `/v1/decisions/batch`) with three thinking modes:
//!
//! - `off` (alias `none`): zero-token System-1 decision via single prefill pass + calibrated
//!   max-pooled option logit softmax.
//! - `always` (alias `on`): explicit `<think>...</think>` reasoning up to `max_thinking_tokens`,
//!   followed by a zero-token post-`</think>` logit readout (calibrated probabilities, no fragile
//!   text parsing).
//! - `adaptive` (alias `auto`): runs the zero-token fast pass first, computes the 8 HDM
//!   distribution statistics (`max_prob`, `normalized_entropy`, `top2_margin`, `concentration`,
//!   `log_k`, question type), and escalates to `<think>...</think>` only for uncertain questions
//!   while sharing the prompt prefix KV cache up through `<｜Assistant｜>`.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail};
use ds_engine::{EngineHandle, GenerationRequest, ReadoutOutput, ReadoutSpec, StreamEvent};
use ds_frontend::template::{
    ASSISTANT_TOKEN, BOS_TOKEN, SYSTEM_TOKEN, THINK_END, THINK_START, USER_TOKEN,
};
use ds_frontend::{DeepSeekTokenizer, SpecialTok};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::http::{DispatchResult, HttpResponse};
use crate::{AppState, error_response};

/// Neutral system prompt shared identically across `off`, `always`, and `adaptive` modes so
/// fast-to-slow escalation and sibling questions share 100% of the prompt prefix KV up through
/// `<｜Assistant｜>`.
const DECISION_SYSTEM_PROMPT: &str = "Evaluate the provided state and answer the question strictly using only the requested label, digit, or yes/no token.";

const DEFAULT_MAX_THINKING_TOKENS: usize = 1_024;
const DEFAULT_CONFIDENCE_THRESHOLD: f64 = 0.75;
const DEFAULT_MARGIN_THRESHOLD: f64 = 0.25;
const DEFAULT_ENTROPY_THRESHOLD: f64 = 0.55;

const YES_FORMS: [&str; 6] = ["yes", "Yes", "YES", " yes", " Yes", " YES"];
const NO_FORMS: [&str; 6] = ["no", "No", "NO", " no", " No", " NO"];

/// Thinking-mode selection for native `DeepSeek` decision requests.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed three-mode decision policy (`off`, `always`, `adaptive`); adding a mode must update routing everywhere"
)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DecisionReasoningMode {
    /// Zero-token System-1 decision read directly from the single prefill pass.
    #[default]
    #[serde(alias = "none")]
    Off,
    /// Always run `<think>...</think>` reasoning before reading post-`</think>` option logits.
    #[serde(alias = "on")]
    Always,
    /// Run zero-token fast readout first and escalate only uncertain questions to `<think>`.
    #[serde(alias = "auto")]
    Adaptive,
}

impl DecisionReasoningMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Always => "always",
            Self::Adaptive => "adaptive",
        }
    }
}

/// Optional yes/no answer descriptions for a `noul` question.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NoulCriteria {
    /// Description of what a `true` (`yes`) answer means.
    #[serde(rename = "true", default)]
    pub true_desc: Option<String>,
    /// Description of what a `false` (`no`) answer means.
    #[serde(rename = "false", default)]
    pub false_desc: Option<String>,
}

/// One typed decision question matching the `/v1/decisions` / `d1-decision` schema.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed schema of the three typed decision question shapes (`noul`, `choice`, `score`)"
)]
#[derive(Debug, Clone)]
pub enum QuestionSpec {
    /// Binary yes/no question returning calibrated `P(yes)`.
    Noul {
        /// Prompt instructions for this question.
        instructions: String,
        /// Optional label definitions for `true` and `false`.
        criteria: Option<NoulCriteria>,
    },
    /// Ordered multi-class choice question returning winner, confidence, and full distribution.
    Choice {
        /// Prompt instructions for this question.
        instructions: String,
        /// Ordered `(option_name, optional_description)` pairs preserving request JSON order.
        criteria: Vec<(String, Option<String>)>,
    },
    /// Ordinal score question over `2..=10` named levels returning expected score and distribution.
    Score {
        /// Prompt instructions for this question.
        instructions: String,
        /// Ordered level names from lowest (`0`) to highest (`N - 1`).
        criteria: Vec<String>,
    },
}

impl QuestionSpec {
    const fn kind_str(&self) -> &'static str {
        match self {
            Self::Noul { .. } => "noul",
            Self::Choice { .. } => "choice",
            Self::Score { .. } => "score",
        }
    }

    fn parse(name: &str, raw: &Value) -> Result<Self> {
        let obj = raw
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("question '{name}' must be a JSON object"))?;
        let kind = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("question '{name}' is missing string field 'type'"))?;
        let instructions = obj
            .get("instructions")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("question '{name}' is missing string field 'instructions'")
            })?
            .to_string();
        if instructions.trim().is_empty() {
            bail!("question '{name}' has empty instructions");
        }
        match kind {
            "noul" => {
                let criteria = match obj.get("criteria") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        serde_json::from_value::<NoulCriteria>(v.clone())
                            .with_context(|| format!("invalid noul criteria for '{name}'"))?,
                    ),
                };
                Ok(Self::Noul {
                    instructions,
                    criteria,
                })
            }
            "choice" => {
                let map = obj
                    .get("criteria")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        anyhow::anyhow!("choice question '{name}' requires object field 'criteria'")
                    })?;
                if map.is_empty() {
                    bail!("choice question '{name}' must have at least 1 option in criteria");
                }
                let mut criteria = Vec::with_capacity(map.len());
                for (k, v) in map {
                    let desc = match v {
                        Value::Null => None,
                        Value::String(s) => Some(s.clone()),
                        other => {
                            bail!(
                                "choice option '{k}' in question '{name}' must be string or null, got {other}"
                            );
                        }
                    };
                    criteria.push((k.clone(), desc));
                }
                Ok(Self::Choice {
                    instructions,
                    criteria,
                })
            }
            "score" => {
                let arr = obj
                    .get("criteria")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        anyhow::anyhow!("score question '{name}' requires array field 'criteria'")
                    })?;
                if !(2..=10).contains(&arr.len()) {
                    bail!(
                        "score question '{name}' must have between 2 and 10 levels (got {})",
                        arr.len()
                    );
                }
                let mut levels = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        anyhow::anyhow!("score level in question '{name}' must be a string")
                    })?;
                    levels.push(s.to_string());
                }
                Ok(Self::Score {
                    instructions,
                    criteria: levels,
                })
            }
            other => bail!("question '{name}' has unsupported type '{other}' (expected noul, choice, or score)"),
        }
    }
}

/// Incoming JSON body for `POST /v1/decisions` and `POST /v1/systemone`.
#[derive(Debug, Deserialize)]
struct DecisionRequestWire {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    state: Option<Value>,
    questions: Map<String, Value>,
    #[serde(default)]
    images: Option<Vec<Value>>,
    #[serde(default)]
    reasoning: DecisionReasoningMode,
    #[serde(default, alias = "thinking_budget")]
    max_thinking_tokens: Option<usize>,
    #[serde(default)]
    confidence_threshold: Option<f64>,
    #[serde(default)]
    margin_threshold: Option<f64>,
    #[serde(default)]
    entropy_threshold: Option<f64>,
    #[serde(default)]
    include_reasoning: bool,
    #[serde(default)]
    include_features: bool,
    #[serde(default)]
    include_hidden_state: bool,
}

/// Incoming JSON body for `POST /v1/decisions/batch`.
#[derive(Debug, Deserialize)]
struct BatchDecisionRequestWire {
    #[serde(default)]
    model: Option<String>,
    requests: Vec<DecisionRequestWire>,
}

/// Adaptive routing thresholds and diagnostic flags for one decision request.
#[derive(Debug, Clone, Copy)]
struct DecisionPolicy {
    reasoning: DecisionReasoningMode,
    max_thinking_tokens: usize,
    confidence_threshold: f64,
    margin_threshold: f64,
    entropy_threshold: f64,
    include_reasoning: bool,
    include_features: bool,
    include_hidden_state: bool,
}

/// Distribution summary statistics matching `arXiv:2611.16961` Table 7 (8 features including the
/// 3-way question-type one-hot).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct DistributionStats {
    max_prob: f64,
    normalized_entropy: f64,
    top2_margin: f64,
    concentration: f64,
    log_k: f64,
    question_type: &'static str,
}

impl DistributionStats {
    fn from_probs(probs: &[f64], question_type: &'static str) -> Self {
        let k = probs.len();
        let mut top1 = f64::NEG_INFINITY;
        let mut top2 = f64::NEG_INFINITY;
        let mut entropy = 0.0_f64;
        let mut concentration = 0.0_f64;
        for &p in probs {
            if p > top1 {
                top2 = top1;
                top1 = p;
            } else if p > top2 {
                top2 = p;
            }
            if p > 0.0 {
                entropy -= p * p.ln();
            }
            concentration += p * p;
        }
        let max_prob = if top1.is_finite() { top1 } else { 0.0 };
        let top2_margin = if k <= 1 {
            1.0
        } else if top2.is_finite() {
            (top1 - top2).max(0.0)
        } else {
            max_prob
        };
        let k_f64 = usize_to_f64(k.max(1));
        let log_k = k_f64.ln();
        let normalized_entropy = if k <= 1 || log_k <= 0.0 {
            0.0
        } else {
            (entropy / log_k).clamp(0.0, 1.0)
        };
        Self {
            max_prob,
            normalized_entropy,
            top2_margin,
            concentration,
            log_k,
            question_type,
        }
    }

    fn escalation_reason(&self, policy: DecisionPolicy) -> Option<&'static str> {
        if self.max_prob < policy.confidence_threshold {
            Some("low_confidence")
        } else if self.top2_margin < policy.margin_threshold {
            Some("narrow_margin")
        } else if self.normalized_entropy > policy.entropy_threshold {
            Some("high_entropy")
        } else {
            None
        }
    }
}

/// Optional per-question overrides (forwarded verbatim through `LiteLLM`'s `**question.extra` on
/// `/v1/systemone`).
#[derive(Debug, Default, Deserialize)]
struct QuestionPolicyOverride {
    #[serde(default)]
    reasoning: Option<DecisionReasoningMode>,
    #[serde(default, alias = "thinking_budget")]
    max_thinking_tokens: Option<usize>,
    #[serde(default)]
    confidence_threshold: Option<f64>,
    #[serde(default)]
    margin_threshold: Option<f64>,
    #[serde(default)]
    entropy_threshold: Option<f64>,
    #[serde(default)]
    include_reasoning: Option<bool>,
    #[serde(default)]
    include_features: Option<bool>,
    #[serde(default)]
    include_hidden_state: Option<bool>,
}

/// Prepared, tokenized question ready for zero-token readout and/or `<think>` escalation.
#[derive(Debug, Clone)]
struct PreparedQuestion {
    name: String,
    spec: QuestionSpec,
    policy: DecisionPolicy,
    /// Shared prefix ending immediately after `<｜Assistant｜>` (identical for fast and slow).
    prefix_tokens: Vec<u32>,
    /// Deduplicated candidate token IDs requested from `ds-engine`.
    unique_token_ids: Vec<u32>,
    /// Per-option group indices into `unique_token_ids`.
    group_indices: Vec<Vec<usize>>,
}

/// Prepared single decision request (one shared state + `N` questions).
#[derive(Debug, Clone)]
struct PreparedDecisionRequest {
    model: String,
    questions: Vec<PreparedQuestion>,
}

/// Whether a [`DecisionJob`] renders a single object or `{ "results": [...] }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecisionBatchKind {
    Single,
    Batch,
}

/// Asynchronous decision job driven by the Monoio HTTP connection loop (supports client-EOF abort).
#[derive(Debug)]
pub struct DecisionJob {
    engine: EngineHandle,
    tokenizer: DeepSeekTokenizer,
    think_start_id: u32,
    think_end_id: u32,
    requests: Vec<PreparedDecisionRequest>,
    kind: DecisionBatchKind,
}

/// Returns `true` when the raw request JSON explicitly targets the legacy `LiquidAI/d1-3B` sidecar.
pub(crate) fn targets_legacy_d1_sidecar(body: &[u8]) -> bool {
    #[derive(Deserialize)]
    struct ModelPeek {
        #[serde(default)]
        model: Option<String>,
    }
    let Ok(peek) = serde_json::from_slice::<ModelPeek>(body) else {
        return false;
    };
    peek.model
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("LiquidAI/d1-3B") || m.eq_ignore_ascii_case("d1-3b"))
}

/// Validate and prepare a single decision request (`POST /v1/decisions` or `/v1/systemone`).
pub(crate) fn create_decision_route(state: &AppState, body: &[u8]) -> DispatchResult {
    let wire: DecisionRequestWire = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to parse decision request JSON: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };
    match build_decision_job(state, vec![wire], DecisionBatchKind::Single) {
        Ok(job) => DispatchResult::CollectDecision(job),
        Err(resp) => DispatchResult::Response(resp),
    }
}

/// Validate and prepare a batched decision request (`POST /v1/decisions/batch`).
pub(crate) fn create_batch_decision_route(state: &AppState, body: &[u8]) -> DispatchResult {
    let batch: BatchDecisionRequestWire = match serde_json::from_slice(body) {
        Ok(b) => b,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to parse batch decision JSON: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };
    if batch.requests.is_empty() {
        return DispatchResult::Response(error_response(
            400,
            "requests must be non-empty",
            "invalid_request_error",
            Some("requests"),
            "invalid_request",
        ));
    }
    let batch_model = batch.model;
    let requests: Vec<DecisionRequestWire> = batch
        .requests
        .into_iter()
        .map(|mut r| {
            if r.model.is_none() {
                r.model.clone_from(&batch_model);
            }
            r
        })
        .collect();
    match build_decision_job(state, requests, DecisionBatchKind::Batch) {
        Ok(job) => DispatchResult::CollectDecision(job),
        Err(resp) => DispatchResult::Response(resp),
    }
}

fn build_decision_job(
    state: &AppState,
    wires: Vec<DecisionRequestWire>,
    kind: DecisionBatchKind,
) -> std::result::Result<DecisionJob, HttpResponse> {
    let specials = resolve_special_tokens(&state.tokenizer).map_err(|e| {
        error_response(
            500,
            format!("DeepSeek tokenizer missing required control token: {e}"),
            "server_error",
            None,
            "tokenizer_error",
        )
    })?;
    let mut prepared = Vec::with_capacity(wires.len());
    for wire in wires {
        prepared.push(prepare_single_request(state, wire, specials)?);
    }
    Ok(DecisionJob {
        engine: state.engine.clone(),
        tokenizer: state.tokenizer.clone(),
        think_start_id: specials.think_start,
        think_end_id: specials.think_end,
        requests: prepared,
        kind,
    })
}

#[derive(Clone, Copy)]
struct SpecialIds {
    bos: u32,
    system: u32,
    user: u32,
    assistant: u32,
    think_start: u32,
    think_end: u32,
}

fn resolve_special_tokens(tok: &DeepSeekTokenizer) -> Result<SpecialIds> {
    let get = |s: &str| {
        tok.special_token_id(s)
            .ok_or_else(|| anyhow::anyhow!("missing control token {s:?}"))
    };
    Ok(SpecialIds {
        bos: get(BOS_TOKEN)?,
        system: get(SYSTEM_TOKEN)?,
        user: get(USER_TOKEN)?,
        assistant: get(ASSISTANT_TOKEN)?,
        think_start: get(THINK_START)?,
        think_end: get(THINK_END)?,
    })
}

fn validate_unit_threshold(name: &'static str, val: f64) -> std::result::Result<f64, HttpResponse> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(error_response(
            400,
            format!("{name} must be a finite number in [0.0, 1.0] (got {val})"),
            "invalid_request_error",
            Some(name),
            "invalid_request",
        ));
    }
    Ok(val)
}

fn build_policy(wire: &DecisionRequestWire) -> std::result::Result<DecisionPolicy, HttpResponse> {
    if let Some(imgs) = &wire.images
        && !imgs.is_empty()
    {
        return Err(error_response(
            400,
            "image inputs are not yet supported on /v1/decisions; send text or JSON state only",
            "invalid_request_error",
            Some("images"),
            "images_not_supported",
        ));
    }
    if wire.questions.is_empty() {
        return Err(error_response(
            400,
            "questions must be a non-empty object",
            "invalid_request_error",
            Some("questions"),
            "invalid_request",
        ));
    }
    let max_thinking_tokens = wire
        .max_thinking_tokens
        .unwrap_or(DEFAULT_MAX_THINKING_TOKENS);
    if max_thinking_tokens == 0 && !matches!(wire.reasoning, DecisionReasoningMode::Off) {
        return Err(error_response(
            400,
            "max_thinking_tokens must be >= 1 when reasoning is enabled",
            "invalid_request_error",
            Some("max_thinking_tokens"),
            "invalid_request",
        ));
    }
    let confidence_threshold = validate_unit_threshold(
        "confidence_threshold",
        wire.confidence_threshold
            .unwrap_or(DEFAULT_CONFIDENCE_THRESHOLD),
    )?;
    let margin_threshold = validate_unit_threshold(
        "margin_threshold",
        wire.margin_threshold.unwrap_or(DEFAULT_MARGIN_THRESHOLD),
    )?;
    let entropy_threshold = validate_unit_threshold(
        "entropy_threshold",
        wire.entropy_threshold.unwrap_or(DEFAULT_ENTROPY_THRESHOLD),
    )?;
    Ok(DecisionPolicy {
        reasoning: wire.reasoning,
        max_thinking_tokens,
        confidence_threshold,
        margin_threshold,
        entropy_threshold,
        include_reasoning: wire.include_reasoning,
        include_features: wire.include_features,
        include_hidden_state: wire.include_hidden_state,
    })
}

fn build_trunk_tokens(
    tokenizer: &DeepSeekTokenizer,
    state_val: Option<&Value>,
    specials: SpecialIds,
) -> std::result::Result<Vec<u32>, HttpResponse> {
    let sys_toks = tokenizer
        .encode_plain(DECISION_SYSTEM_PROMPT)
        .map_err(|e| {
            error_response(
                500,
                format!("failed to tokenize decision system prompt: {e}"),
                "server_error",
                None,
                "tokenizer_error",
            )
        })?;
    let state_prefix_text = match state_val {
        None | Some(Value::Null) => String::new(),
        Some(v) => {
            let block = format_state_block(v).map_err(|e| {
                error_response(
                    400,
                    format!("failed to serialize state: {e}"),
                    "invalid_request_error",
                    Some("state"),
                    "invalid_request",
                )
            })?;
            format!("{block}\nQUESTION:\n")
        }
    };
    let state_toks = if state_prefix_text.is_empty() {
        Vec::new()
    } else {
        tokenizer.encode_plain(&state_prefix_text).map_err(|e| {
            error_response(
                500,
                format!("failed to tokenize decision state: {e}"),
                "server_error",
                None,
                "tokenizer_error",
            )
        })?
    };

    let mut trunk_tokens = Vec::with_capacity(3 + sys_toks.len() + state_toks.len());
    trunk_tokens.push(specials.bos);
    trunk_tokens.push(specials.system);
    trunk_tokens.extend_from_slice(&sys_toks);
    trunk_tokens.push(specials.user);
    trunk_tokens.extend_from_slice(&state_toks);
    Ok(trunk_tokens)
}

fn merge_question_policy(
    base: DecisionPolicy,
    name: &str,
    raw_q: &Value,
) -> std::result::Result<DecisionPolicy, HttpResponse> {
    let ov: QuestionPolicyOverride = serde_json::from_value(raw_q.clone()).map_err(|e| {
        error_response(
            400,
            format!("question '{name}' has invalid policy override: {e}"),
            "invalid_request_error",
            Some("questions"),
            "invalid_request",
        )
    })?;
    let reasoning = ov.reasoning.unwrap_or(base.reasoning);
    let max_thinking_tokens = ov.max_thinking_tokens.unwrap_or(base.max_thinking_tokens);
    if max_thinking_tokens == 0 && !matches!(reasoning, DecisionReasoningMode::Off) {
        return Err(error_response(
            400,
            format!("question '{name}': max_thinking_tokens must be >= 1 when reasoning is enabled"),
            "invalid_request_error",
            Some("max_thinking_tokens"),
            "invalid_request",
        ));
    }
    let confidence_threshold = validate_unit_threshold(
        "confidence_threshold",
        ov.confidence_threshold.unwrap_or(base.confidence_threshold),
    )?;
    let margin_threshold = validate_unit_threshold(
        "margin_threshold",
        ov.margin_threshold.unwrap_or(base.margin_threshold),
    )?;
    let entropy_threshold = validate_unit_threshold(
        "entropy_threshold",
        ov.entropy_threshold.unwrap_or(base.entropy_threshold),
    )?;
    Ok(DecisionPolicy {
        reasoning,
        max_thinking_tokens,
        confidence_threshold,
        margin_threshold,
        entropy_threshold,
        include_reasoning: ov.include_reasoning.unwrap_or(base.include_reasoning),
        include_features: ov.include_features.unwrap_or(base.include_features),
        include_hidden_state: ov.include_hidden_state.unwrap_or(base.include_hidden_state),
    })
}

fn prepare_single_request(
    state: &AppState,
    wire: DecisionRequestWire,
    specials: SpecialIds,
) -> std::result::Result<PreparedDecisionRequest, HttpResponse> {
    let base_policy = build_policy(&wire)?;
    let trunk_tokens = build_trunk_tokens(&state.tokenizer, wire.state.as_ref(), specials)?;

    let mut questions = Vec::with_capacity(wire.questions.len());
    for (name, raw_q) in &wire.questions {
        let spec = QuestionSpec::parse(name, raw_q).map_err(|e| {
            error_response(
                400,
                e.to_string(),
                "invalid_request_error",
                Some("questions"),
                "invalid_request",
            )
        })?;
        let q_policy = merge_question_policy(base_policy, name, raw_q)?;
        let (q_text, raw_groups) = render_question_and_readouts(&state.tokenizer, &spec)
            .map_err(|e| {
                error_response(
                    400,
                    format!("question '{name}': {e}"),
                    "invalid_request_error",
                    Some("questions"),
                    "invalid_request",
                )
            })?;
        let q_toks = state.tokenizer.encode_plain(&q_text).map_err(|e| {
            error_response(
                500,
                format!("failed to tokenize question '{name}': {e}"),
                "server_error",
                None,
                "tokenizer_error",
            )
        })?;

        let mut prefix_tokens = Vec::with_capacity(trunk_tokens.len() + q_toks.len() + 1);
        prefix_tokens.extend_from_slice(&trunk_tokens);
        prefix_tokens.extend_from_slice(&q_toks);
        prefix_tokens.push(specials.assistant);

        // Validate prompt + potential thinking budget fits the engine's real context window.
        let worst_extra = match q_policy.reasoning {
            DecisionReasoningMode::Off => 1,
            DecisionReasoningMode::Always | DecisionReasoningMode::Adaptive => {
                q_policy.max_thinking_tokens.saturating_add(2)
            }
        };
        if let Err(msg) = state
            .engine
            .validate_admission_bounds(prefix_tokens.len(), worst_extra)
        {
            return Err(error_response(
                400,
                format!("question '{name}': {msg}"),
                "invalid_request_error",
                Some("questions"),
                "context_length_exceeded",
            ));
        }

        let (unique_token_ids, group_indices) = deduplicate_readout_groups(&raw_groups);
        questions.push(PreparedQuestion {
            name: name.clone(),
            spec,
            policy: q_policy,
            prefix_tokens,
            unique_token_ids,
            group_indices,
        });
    }

    let model = wire
        .model
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| state.engine.model_name.clone());

    Ok(PreparedDecisionRequest { model, questions })
}

/// Per-question execution outcome after fast and/or slow evaluation.
struct QuestionOutcome {
    probs: Vec<f64>,
    mode: &'static str,
    escalated: bool,
    escalation_reason: Option<&'static str>,
    fast_stats: Option<DistributionStats>,
    hidden_state: Option<Vec<f32>>,
    reasoning_text: Option<String>,
    input_tokens: usize,
    cached_tokens: usize,
    thinking_tokens: usize,
}

/// Drive a prepared [`DecisionJob`] to completion on the engine.
pub(crate) async fn execute_decision_job(job: DecisionJob) -> HttpResponse {
    match job.kind {
        DecisionBatchKind::Batch => {
            let mut results = Vec::with_capacity(job.requests.len());
            for req in &job.requests {
                match execute_single_decision(
                    &job.engine,
                    &job.tokenizer,
                    job.think_start_id,
                    job.think_end_id,
                    req,
                )
                .await
                {
                    Ok(val) => results.push(val),
                    Err(resp) => return resp,
                }
            }
            HttpResponse::json(200, &json!({ "results": results }))
        }
        DecisionBatchKind::Single => {
            if let Some(req) = job.requests.first() {
                match execute_single_decision(
                    &job.engine,
                    &job.tokenizer,
                    job.think_start_id,
                    job.think_end_id,
                    req,
                )
                .await
                {
                    Ok(val) => HttpResponse::json(200, &val),
                    Err(resp) => resp,
                }
            } else {
                error_response(
                    400,
                    "decision request list is empty",
                    "invalid_request_error",
                    None,
                    "invalid_request",
                )
            }
        }
    }
}

async fn run_fast_readouts(
    engine: &EngineHandle,
    think_end_id: u32,
    req: &PreparedDecisionRequest,
    fast_indices: &[usize],
    outcomes: &mut [Option<QuestionOutcome>],
    slow_indices: &mut Vec<(usize, Option<&'static str>)>,
) -> std::result::Result<(), HttpResponse> {
    let mut rxs = Vec::with_capacity(fast_indices.len());
    for &idx in fast_indices {
        let q = &req.questions[idx];
        let mut prompt_tokens = Vec::with_capacity(q.prefix_tokens.len() + 1);
        prompt_tokens.extend_from_slice(&q.prefix_tokens);
        prompt_tokens.push(think_end_id);
        let rx = engine
            .submit_readout(
                GenerationRequest {
                    request_id: format!("dec-fast-{}", Uuid::new_v4().simple()),
                    prompt_tokens,
                    max_output_tokens: 0,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                    images: Vec::new(),
                    structured_output: None,
                },
                ReadoutSpec {
                    token_ids: q.unique_token_ids.clone(),
                    capture_hidden: q.policy.include_hidden_state,
                },
            )
            .map_err(|e| {
                error_response(
                    500,
                    format!("failed to submit fast decision readout: {e}"),
                    "server_error",
                    None,
                    "engine_error",
                )
            })?;
        rxs.push((idx, rx));
    }

    for (idx, rx) in rxs {
        let q = &req.questions[idx];
        let ro = recv_readout(rx).await?;
        let probs = readout_probs(&ro.token_logits, &q.group_indices);
        let stats = DistributionStats::from_probs(&probs, q.spec.kind_str());
        let esc_reason = match q.policy.reasoning {
            DecisionReasoningMode::Off => None,
            DecisionReasoningMode::Always => Some("always"),
            DecisionReasoningMode::Adaptive => stats.escalation_reason(q.policy),
        };
        if let Some(reason) = esc_reason {
            slow_indices.push((idx, Some(reason)));
        }
        outcomes[idx] = Some(QuestionOutcome {
            probs,
            mode: "fast",
            escalated: false,
            escalation_reason: None,
            fast_stats: Some(stats),
            hidden_state: ro.hidden_state,
            reasoning_text: None,
            input_tokens: ro.prompt_tokens,
            cached_tokens: ro.cached_tokens,
            thinking_tokens: 0,
        });
    }
    Ok(())
}

fn submit_post_think_readout(
    engine: &EngineHandle,
    q: &PreparedQuestion,
    slow_prompt: &[u32],
    thought_tokens: &[u32],
    think_end_id: u32,
) -> std::result::Result<flume::Receiver<std::result::Result<ReadoutOutput, String>>, HttpResponse>
{
    let mut readout_prompt = Vec::with_capacity(slow_prompt.len() + thought_tokens.len() + 1);
    readout_prompt.extend_from_slice(slow_prompt);
    readout_prompt.extend_from_slice(thought_tokens);
    readout_prompt.push(think_end_id);
    engine
        .submit_readout(
            GenerationRequest {
                request_id: format!("dec-post-{}", Uuid::new_v4().simple()),
                prompt_tokens: readout_prompt,
                max_output_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
            },
            ReadoutSpec {
                token_ids: q.unique_token_ids.clone(),
                capture_hidden: false,
            },
        )
        .map_err(|e| {
            error_response(
                500,
                format!("failed to submit post-think readout: {e}"),
                "server_error",
                None,
                "engine_error",
            )
        })
}

async fn run_slow_escalations(
    engine: &EngineHandle,
    tokenizer: &DeepSeekTokenizer,
    think_start_id: u32,
    think_end_id: u32,
    req: &PreparedDecisionRequest,
    slow_indices: &[(usize, Option<&'static str>)],
    outcomes: &mut [Option<QuestionOutcome>],
) -> std::result::Result<(), HttpResponse> {
    let mut think_jobs = Vec::with_capacity(slow_indices.len());
    for &(idx, reason) in slow_indices {
        let q = &req.questions[idx];
        let mut slow_prompt = Vec::with_capacity(q.prefix_tokens.len() + 1);
        slow_prompt.extend_from_slice(&q.prefix_tokens);
        slow_prompt.push(think_start_id);
        let rx = engine
            .submit_with_stop_tokens(
                GenerationRequest {
                    request_id: format!("dec-think-{}", Uuid::new_v4().simple()),
                    prompt_tokens: slow_prompt.clone(),
                    max_output_tokens: q.policy.max_thinking_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: true,
                    images: Vec::new(),
                    structured_output: None,
                },
                vec![think_end_id],
            )
            .map_err(|e| {
                error_response(
                    500,
                    format!("failed to submit slow decision thinking: {e}"),
                    "server_error",
                    None,
                    "engine_error",
                )
            })?;
        think_jobs.push((idx, reason, slow_prompt, rx));
    }

    let mut stage2_inputs = Vec::with_capacity(think_jobs.len());
    for (idx, reason, slow_prompt, rx) in think_jobs {
        let thought = collect_thinking_tokens(rx, tokenizer, think_end_id).await?;
        stage2_inputs.push((idx, reason, slow_prompt, thought));
    }

    let mut post_rxs = Vec::with_capacity(stage2_inputs.len());
    for &(idx, _, ref slow_prompt, ref thought) in &stage2_inputs {
        let rx = submit_post_think_readout(
            engine,
            &req.questions[idx],
            slow_prompt,
            &thought.token_ids,
            think_end_id,
        )?;
        post_rxs.push(rx);
    }

    for ((idx, reason, _, thought), rx) in stage2_inputs.into_iter().zip(post_rxs) {
        let ro = recv_readout(rx).await?;
        let q = &req.questions[idx];
        let slow_probs = readout_probs(&ro.token_logits, &q.group_indices);
        let prev = outcomes[idx].take();
        let (fast_stats, hidden_state, prev_in, prev_cached) = match prev {
            Some(p) => (p.fast_stats, p.hidden_state, p.input_tokens, p.cached_tokens),
            None => (None, None, thought.prompt_tokens, thought.cached_tokens),
        };
        outcomes[idx] = Some(QuestionOutcome {
            probs: slow_probs,
            mode: "slow",
            escalated: matches!(q.policy.reasoning, DecisionReasoningMode::Adaptive),
            escalation_reason: reason,
            fast_stats,
            hidden_state,
            reasoning_text: if q.policy.include_reasoning {
                Some(thought.text)
            } else {
                None
            },
            input_tokens: prev_in.max(thought.prompt_tokens),
            cached_tokens: prev_cached.saturating_add(ro.cached_tokens),
            thinking_tokens: thought.token_count,
        });
    }
    Ok(())
}

fn build_single_decision_json(
    req: &PreparedDecisionRequest,
    outcomes: Vec<Option<QuestionOutcome>>,
) -> std::result::Result<Value, HttpResponse> {
    let n_q = req.questions.len();
    let mut answers = Map::with_capacity(n_q);
    let mut total_input_tokens = 0usize;
    let mut total_cached_tokens = 0usize;
    let mut total_thinking_tokens = 0usize;
    let mut escalated_count = 0usize;

    for (q, out_opt) in req.questions.iter().zip(outcomes) {
        let out = out_opt.ok_or_else(|| {
            error_response(
                500,
                format!("missing decision outcome for question '{}'", q.name),
                "server_error",
                None,
                "engine_error",
            )
        })?;
        total_input_tokens = total_input_tokens.saturating_add(out.input_tokens);
        total_cached_tokens = total_cached_tokens.saturating_add(out.cached_tokens);
        total_thinking_tokens = total_thinking_tokens.saturating_add(out.thinking_tokens);
        if out.escalated {
            escalated_count += 1;
        }
        let mut ans = format_answer(&q.spec, &out.probs);
        if let Some(obj) = ans.as_object_mut() {
            obj.insert("mode".to_string(), json!(out.mode));
            obj.insert("escalated".to_string(), json!(out.escalated));
            if let Some(reason) = out.escalation_reason {
                obj.insert("escalation_reason".to_string(), json!(reason));
            }
            if let Some(reasoning) = out.reasoning_text {
                obj.insert("reasoning".to_string(), json!(reasoning));
            }
            if q.policy.include_features
                && let Some(stats) = out.fast_stats
            {
                obj.insert("features".to_string(), json!(stats));
            }
            if q.policy.include_hidden_state
                && let Some(hidden) = out.hidden_state
            {
                obj.insert("hidden_state".to_string(), json!(hidden));
            }
        }
        answers.insert(q.name.clone(), ans);
    }

    let first_mode = req
        .questions
        .first()
        .map_or(DecisionReasoningMode::Off, |q| q.policy.reasoning);
    let reasoning_mode = if req.questions.iter().all(|q| q.policy.reasoning == first_mode) {
        first_mode.as_str()
    } else {
        "mixed"
    };

    Ok(json!({
        "answers": Value::Object(answers),
        "reasoning_mode": reasoning_mode,
        "model": req.model,
        "usage": {
            "input_tokens": total_input_tokens,
            "cached_tokens": total_cached_tokens,
            "output_tokens": total_thinking_tokens,
            "thinking_tokens": total_thinking_tokens,
            "escalated_questions": escalated_count,
            "total_questions": n_q,
        }
    }))
}

async fn execute_single_decision(
    engine: &EngineHandle,
    tokenizer: &DeepSeekTokenizer,
    think_start_id: u32,
    think_end_id: u32,
    req: &PreparedDecisionRequest,
) -> std::result::Result<Value, HttpResponse> {
    let n_q = req.questions.len();
    let mut outcomes: Vec<Option<QuestionOutcome>> = (0..n_q).map(|_| None).collect();
    let mut fast_indices: Vec<usize> = Vec::with_capacity(n_q);
    let mut slow_indices: Vec<(usize, Option<&'static str>)> = Vec::new();

    for (idx, q) in req.questions.iter().enumerate() {
        let needs_fast = !matches!(q.policy.reasoning, DecisionReasoningMode::Always)
            || q.policy.include_hidden_state
            || q.policy.include_features;
        if needs_fast {
            fast_indices.push(idx);
        } else {
            slow_indices.push((idx, Some("always")));
        }
    }

    if !fast_indices.is_empty() {
        run_fast_readouts(
            engine,
            think_end_id,
            req,
            &fast_indices,
            &mut outcomes,
            &mut slow_indices,
        )
        .await?;
    }

    if !slow_indices.is_empty() {
        run_slow_escalations(
            engine,
            tokenizer,
            think_start_id,
            think_end_id,
            req,
            &slow_indices,
            &mut outcomes,
        )
        .await?;
    }

    build_single_decision_json(req, outcomes)
}

async fn recv_readout(
    rx: flume::Receiver<std::result::Result<ReadoutOutput, String>>,
) -> std::result::Result<ReadoutOutput, HttpResponse> {
    match rx.recv_async().await {
        Ok(Ok(ro)) => Ok(ro),
        Ok(Err(msg)) => Err(error_response(
            500,
            msg,
            "server_error",
            None,
            "engine_error",
        )),
        Err(_) => Err(error_response(
            500,
            "engine readout channel closed unexpectedly",
            "server_error",
            None,
            "engine_closed",
        )),
    }
}

struct CollectedThinking {
    token_ids: Vec<u32>,
    text: String,
    token_count: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
}

async fn collect_thinking_tokens(
    rx: flume::Receiver<StreamEvent>,
    tokenizer: &DeepSeekTokenizer,
    think_end_id: u32,
) -> std::result::Result<CollectedThinking, HttpResponse> {
    let mut token_ids = Vec::new();
    let mut text = String::new();
    let mut token_count = 0usize;
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut saw_override = false;
    let mut saw_terminal = false;

    while let Ok(ev) = rx.recv_async().await {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                if token_id == think_end_id {
                    saw_terminal = true;
                    break;
                }
                if let Some(chunk) = text_override {
                    saw_override = true;
                    if let Some(pos) = chunk.find(THINK_END) {
                        text.push_str(&chunk[..pos]);
                        saw_terminal = true;
                        break;
                    }
                    text.push_str(&chunk);
                    token_count += 1;
                    if let Ok(ids) = tokenizer.encode_plain(&chunk) {
                        token_ids.extend_from_slice(&ids);
                    }
                } else {
                    token_ids.push(token_id);
                    token_count += 1;
                }
            }
            StreamEvent::Finished {
                prompt_tokens: pt,
                cached_tokens: ct,
                ..
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
                saw_terminal = true;
                break;
            }
            StreamEvent::Error(msg) => {
                return Err(error_response(
                    500,
                    msg,
                    "server_error",
                    None,
                    "engine_error",
                ));
            }
        }
    }

    if !saw_terminal {
        return Err(error_response(
            500,
            "engine stream closed unexpectedly",
            "server_error",
            None,
            "engine_closed",
        ));
    }

    if !saw_override && !token_ids.is_empty() {
        text = tokenizer
            .decode_all(&token_ids, SpecialTok::Skip)
            .unwrap_or_default();
    }

    Ok(CollectedThinking {
        token_ids,
        text: text.trim().to_string(),
        token_count,
        prompt_tokens,
        cached_tokens,
    })
}

fn format_state_block(state: &Value) -> Result<String> {
    if let Some(s) = state.as_str() {
        return Ok(format!("{s}\n\n"));
    }
    let pretty = serde_json::to_string_pretty(state).context("serialize state JSON")?;
    Ok(format!("{pretty}\n\n"))
}

fn single_token_ids(tok: &DeepSeekTokenizer, forms: &[&str]) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for &form in forms {
        let ids = tok.encode_plain(form)?;
        if ids.len() == 1 && seen.insert(ids[0]) {
            out.push(ids[0]);
        }
    }
    Ok(out)
}

fn option_codes(labels: &[String]) -> Vec<String> {
    let labs: Vec<String> = labels.iter().map(|s| s.trim().to_string()).collect();
    if !labs.is_empty()
        && labs
            .iter()
            .all(|k| k.chars().count() == 1 && k.chars().all(char::is_alphabetic))
    {
        return labs;
    }
    if labs.len() <= 26 {
        return (0..labs.len())
            .map(|i| {
                let off = u8::try_from(i).unwrap_or(0);
                char::from(b'A' + off).to_string()
            })
            .collect();
    }
    (0..labs.len()).map(|i| format!("{i:02}")).collect()
}

fn build_fallback_pool() -> Vec<String> {
    let mut pool = Vec::with_capacity(26 + 100 + 26 + 200 + 676);
    for c in b'A'..=b'Z' {
        pool.push(char::from(c).to_string());
    }
    for i in 0..100 {
        pool.push(format!("{i:02}"));
    }
    for c in b'a'..=b'z' {
        pool.push(char::from(c).to_string());
    }
    for i in 0..200 {
        pool.push(format!("#{i}"));
    }
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            pool.push(format!("{}{}", char::from(a), char::from(b)));
        }
    }
    pool
}

fn resolve_choice_aliases(tok: &DeepSeekTokenizer, labels: &[String]) -> Result<Vec<(String, u32)>> {
    let codes = option_codes(labels);
    let mut used = HashSet::new();
    let mut out = Vec::with_capacity(codes.len());
    let mut try_take = |raw: &str| -> Result<bool> {
        let ids = tok.encode_plain(raw)?;
        if ids.len() != 1 || !used.insert(ids[0]) {
            return Ok(false);
        }
        out.push((raw.to_string(), ids[0]));
        Ok(true)
    };
    let mut fallback_pool: Option<Vec<String>> = None;
    for code in &codes {
        if try_take(code)? {
            continue;
        }
        let pool = fallback_pool.get_or_insert_with(build_fallback_pool);
        let mut found = false;
        for cand in pool.iter() {
            if try_take(cand)? {
                found = true;
                break;
            }
        }
        if !found {
            bail!("no distinct single-token alias left for {} options", codes.len());
        }
    }
    Ok(out)
}

fn render_question_and_readouts(
    tok: &DeepSeekTokenizer,
    q: &QuestionSpec,
) -> Result<(String, Vec<Vec<u32>>)> {
    match q {
        QuestionSpec::Noul {
            instructions,
            criteria,
        } => {
            let yes = single_token_ids(tok, &YES_FORMS)?;
            let no = single_token_ids(tok, &NO_FORMS)?;
            if yes.is_empty() || no.is_empty() {
                bail!("tokenizer has no single-token yes/no forms");
            }
            let extra = match criteria {
                Some(c) => {
                    let t = c.true_desc.as_deref().unwrap_or("None");
                    let f = c.false_desc.as_deref().unwrap_or("None");
                    format!("\nYes: {t}\nNo: {f}")
                }
                None => String::new(),
            };
            let text = format!("{instructions}{extra}\n\nReply with yes or no only.");
            Ok((text, vec![yes, no]))
        }
        QuestionSpec::Choice {
            instructions,
            criteria,
        } => {
            let labels: Vec<String> = criteria.iter().map(|(k, _)| k.clone()).collect();
            let aliased = resolve_choice_aliases(tok, &labels)?;
            let mut lines = Vec::with_capacity(criteria.len());
            let mut groups = Vec::with_capacity(aliased.len());
            for ((lab, desc), (code, tid)) in criteria.iter().zip(aliased) {
                let text = match desc.as_deref() {
                    Some(d) if !d.is_empty() => d.to_string(),
                    _ => lab.replace('_', " "),
                };
                lines.push(format!("{code} {text}"));
                let spaced = format!(" {code}");
                let extra = single_token_ids(tok, &[spaced.as_str()])?;
                let mut group = vec![tid];
                for id in extra {
                    if id != tid {
                        group.push(id);
                    }
                }
                groups.push(group);
            }
            let text = format!(
                "{instructions}\n\nOptions:\n{}\n\nReply with the option code only.",
                lines.join("\n")
            );
            Ok((text, groups))
        }
        QuestionSpec::Score {
            instructions,
            criteria,
        } => {
            let mut legend = Vec::with_capacity(criteria.len());
            let mut groups = Vec::with_capacity(criteria.len());
            for (i, name) in criteria.iter().enumerate() {
                legend.push(format!("{i} {name}"));
                let bare = i.to_string();
                let spaced = format!(" {i}");
                let g = single_token_ids(tok, &[bare.as_str(), spaced.as_str()])?;
                if g.is_empty() {
                    bail!(
                        "score with {} levels requires single-token digits",
                        criteria.len()
                    );
                }
                groups.push(g);
            }
            let text = format!(
                "{instructions}\n\n{}\n\nReply with a single digit 0-{} only.",
                legend.join("\n"),
                criteria.len() - 1
            );
            Ok((text, groups))
        }
    }
}

fn deduplicate_readout_groups(groups: &[Vec<u32>]) -> (Vec<u32>, Vec<Vec<usize>>) {
    let mut tok_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut unique = Vec::new();
    let mut remapped = Vec::with_capacity(groups.len());
    for g in groups {
        let mut r = Vec::with_capacity(g.len());
        for &tid in g {
            let idx = *tok_to_idx.entry(tid).or_insert_with(|| {
                let next = unique.len();
                unique.push(tid);
                next
            });
            r.push(idx);
        }
        remapped.push(r);
    }
    (unique, remapped)
}

/// Compute calibrated option probabilities from FP32 candidate logits using max-pooling across
/// each option's token-alias group followed by numerically stable FP64 softmax.
pub(crate) fn readout_probs(logits: &[f32], group_indices: &[Vec<usize>]) -> Vec<f64> {
    let scores: Vec<f64> = group_indices
        .iter()
        .map(|g| {
            g.iter()
                .map(|&idx| f64::from(logits[idx]))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        exps.into_iter().map(|e| e / sum).collect()
    } else {
        let u = 1.0 / usize_to_f64(scores.len().max(1));
        vec![u; scores.len()]
    }
}

fn format_answer(q: &QuestionSpec, probs: &[f64]) -> Value {
    match q {
        QuestionSpec::Noul { .. } => json!({
            "type": "noul",
            "noul": probs.first().copied().unwrap_or(0.5),
        }),
        QuestionSpec::Choice { criteria, .. } => {
            let best = argmax_first(probs);
            let mut prob_map = Map::with_capacity(criteria.len());
            for ((name, _), &p) in criteria.iter().zip(probs.iter()) {
                prob_map.insert(name.clone(), json!(p));
            }
            let choice_name = criteria.get(best).map_or("", |(name, _)| name.as_str());
            json!({
                "type": "choice",
                "choice": choice_name,
                "confidence": probs.get(best).copied().unwrap_or(0.0),
                "probabilities": Value::Object(prob_map),
            })
        }
        QuestionSpec::Score { criteria, .. } => {
            let best = argmax_first(probs);
            let expected: f64 = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| usize_to_f64(i) * p)
                .sum();
            let mut prob_map = Map::with_capacity(criteria.len());
            let mut legend_map = Map::with_capacity(criteria.len());
            for (i, (&p, text)) in probs.iter().zip(criteria.iter()).enumerate() {
                prob_map.insert(i.to_string(), json!(p));
                legend_map.insert(i.to_string(), json!(text));
            }
            json!({
                "type": "score",
                "score": expected,
                "confidence": probs.get(best).copied().unwrap_or(0.0),
                "probabilities": Value::Object(prob_map),
                "legend": Value::Object(legend_map),
            })
        }
    }
}

fn argmax_first(xs: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "option counts and score indices (<= 1000) are exact in f64"
)]
fn usize_to_f64(v: usize) -> f64 {
    v as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

    use ds_arena::ArenaPool;
    use ds_engine::{EngineHandle, EngineMode};

    use crate::http::spawn_monoio_server;

    fn decision_test_tokenizer() -> DeepSeekTokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 100, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 101, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 102, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 103, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 104, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 105, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 106, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "yes": 1, "Yes": 2, "YES": 3,
                    "no": 4, "No": 5, "NO": 6,
                    "A": 7, "B": 8, "C": 9, "D": 10,
                    "0": 11, "1": 12, "2": 13, "3": 14, "4": 15,
                    "Evaluate": 16, "urgent": 17, "ticket": 18
                },
                "unk_token": "<unk>"
            }
        }"#;
        DeepSeekTokenizer::from_json_str(json).expect("build decision test tokenizer")
    }

    fn spawn_decision_test_server() -> (crate::MonoioServerHandle, ureq::Agent) {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 8, None)
            .expect("spawn mock engine");
        let state = Arc::new(AppState {
            engine,
            tokenizer: decision_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec![
                "current".into(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
            ],
        });
        let addr: SocketAddr = "127.0.0.1:0".parse().expect("parse loopback addr");
        let srv = spawn_monoio_server(addr, &state, 2).expect("spawn monoio server");
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .build();
        (srv, agent)
    }

    #[test]
    fn readout_probs_and_stats_math_are_exact() {
        let logits = vec![2.0_f32, 0.0_f32, 1.0_f32];
        let groups = vec![vec![0, 2], vec![1]];
        let probs = readout_probs(&logits, &groups);
        assert_eq!(probs.len(), 2, "two option groups");
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "probabilities must sum to 1");
        let expected_p0 = 2.0_f64.exp() / (2.0_f64.exp() + 0.0_f64.exp());
        assert!(
            (probs[0] - expected_p0).abs() < 1e-12,
            "max-pooled softmax must pick max logit per group"
        );
        let stats = DistributionStats::from_probs(&probs, "noul");
        assert!((stats.max_prob - probs[0]).abs() < 1e-12, "max_prob matches");
        assert!(
            (stats.top2_margin - (probs[0] - probs[1])).abs() < 1e-12,
            "top2_margin matches"
        );
        assert!(
            (0.0..=1.0).contains(&stats.normalized_entropy),
            "normalized entropy in [0, 1]"
        );
    }

    #[test]
    fn decision_endpoint_supports_off_and_always_modes() {
        let (srv, agent) = spawn_decision_test_server();
        let url = format!("http://{}/v1/decisions", srv.local_addr());

        // 1. reasoning: "off" -> zero output tokens, all three question types supported.
        let body_off = json!({
            "state": {"ticket": "Database connection timeout in prod"},
            "reasoning": "off",
            "include_features": true,
            "include_hidden_state": true,
            "questions": {
                "is_urgent": { "type": "noul", "instructions": "Is this urgent?" },
                "team": {
                    "type": "choice",
                    "instructions": "Route to team",
                    "criteria": { "infra": "Infrastructure", "billing": "Billing", "sales": "Sales" }
                },
                "severity": {
                    "type": "score",
                    "instructions": "Rate severity",
                    "criteria": ["low", "medium", "high"]
                }
            }
        });
        let resp: Value = agent
            .post(&url)
            .send_json(body_off)
            .expect("POST /v1/decisions off")
            .into_json()
            .expect("parse json");
        assert_eq!(resp["reasoning_mode"], "off", "off mode echoed");
        assert_eq!(resp["usage"]["output_tokens"], 0, "off mode emits 0 tokens");
        assert_eq!(resp["usage"]["escalated_questions"], 0, "no escalations in off mode");
        assert_eq!(resp["answers"]["is_urgent"]["mode"], "fast", "noul ran fast");
        assert!(resp["answers"]["is_urgent"]["noul"].is_f64(), "noul probability present");
        assert!(
            resp["answers"]["is_urgent"]["features"]["max_prob"].is_f64(),
            "features returned when requested"
        );
        assert_eq!(
            resp["answers"]["is_urgent"]["hidden_state"]
                .as_array()
                .map(Vec::len),
            Some(5_120),
            "5120-dim hidden state returned when requested"
        );
        assert!(resp["answers"]["team"]["choice"].is_string(), "choice returned");
        assert!(resp["answers"]["severity"]["score"].is_f64(), "score returned");

        // 2. reasoning: "always" -> runs slow thinking + post-</think> readout.
        let body_always = json!({
            "state": "User reports payment failure.",
            "reasoning": "always",
            "include_reasoning": true,
            "max_thinking_tokens": 64,
            "questions": {
                "is_urgent": { "type": "noul", "instructions": "Is this urgent?" }
            }
        });
        let resp_always: Value = agent
            .post(&url)
            .send_json(body_always)
            .expect("POST /v1/decisions always")
            .into_json()
            .expect("parse json");
        assert_eq!(resp_always["reasoning_mode"], "always", "always mode echoed");
        assert_eq!(resp_always["answers"]["is_urgent"]["mode"], "slow", "always mode runs slow");
        assert_eq!(
            resp_always["answers"]["is_urgent"]["escalated"], false,
            "always mode is forced slow, not adaptive escalation"
        );
        assert!(
            resp_always["answers"]["is_urgent"]["reasoning"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "reasoning trace included when requested"
        );
        assert!(
            resp_always["usage"]["thinking_tokens"].as_u64().unwrap_or(0) > 0,
            "thinking tokens accounted"
        );
    }

    #[test]
    fn decision_endpoint_supports_adaptive_batch_and_validation() {
        let (srv, agent) = spawn_decision_test_server();
        let url = format!("http://{}/v1/decisions", srv.local_addr());

        // 1. reasoning: "adaptive" with strict threshold (0.9999) forces escalation;
        //    with permissive thresholds (0.0 / 0.0 / 1.0) stays fast.
        let body_adapt_esc = json!({
            "state": "Ambiguous edge case",
            "reasoning": "adaptive",
            "confidence_threshold": 0.9999,
            "margin_threshold": 0.9999,
            "include_reasoning": true,
            "questions": {
                "is_urgent": { "type": "noul", "instructions": "Is this urgent?" }
            }
        });
        let resp_esc: Value = agent
            .post(&url)
            .send_json(body_adapt_esc)
            .expect("POST /v1/decisions adaptive escalate")
            .into_json()
            .expect("parse json");
        assert_eq!(resp_esc["answers"]["is_urgent"]["mode"], "slow", "adaptive escalated to slow");
        assert_eq!(resp_esc["answers"]["is_urgent"]["escalated"], true, "escalated flag set");
        assert_eq!(resp_esc["usage"]["escalated_questions"], 1, "escalated count = 1");

        let body_adapt_fast = json!({
            "state": "Clear case",
            "reasoning": "adaptive",
            "confidence_threshold": 0.0,
            "margin_threshold": 0.0,
            "entropy_threshold": 1.0,
            "questions": {
                "is_urgent": { "type": "noul", "instructions": "Is this urgent?" }
            }
        });
        let resp_fast: Value = agent
            .post(&url)
            .send_json(body_adapt_fast)
            .expect("POST /v1/decisions adaptive fast")
            .into_json()
            .expect("parse json");
        assert_eq!(resp_fast["answers"]["is_urgent"]["mode"], "fast", "adaptive stayed fast");
        assert_eq!(resp_fast["answers"]["is_urgent"]["escalated"], false, "not escalated");
        assert_eq!(resp_fast["usage"]["output_tokens"], 0, "0 output tokens when not escalated");

        // 2. Batch endpoint `/v1/decisions/batch` & `/v1/systemone` alias.
        let batch_url = format!("http://{}/v1/decisions/batch", srv.local_addr());
        let batch_resp: Value = agent
            .post(&batch_url)
            .send_json(json!({
                "requests": [
                    {
                        "state": "req 1",
                        "reasoning": "off",
                        "questions": { "ok": { "type": "noul", "instructions": "Valid?" } }
                    },
                    {
                        "state": "req 2",
                        "reasoning": "always",
                        "questions": { "ok": { "type": "noul", "instructions": "Valid?" } }
                    }
                ]
            }))
            .expect("POST /v1/decisions/batch")
            .into_json()
            .expect("parse batch json");
        let results = batch_resp["results"].as_array().expect("results array");
        assert_eq!(results.len(), 2, "two batch results");
        assert_eq!(results[0]["answers"]["ok"]["mode"], "fast", "batch[0] fast");
        assert_eq!(results[1]["answers"]["ok"]["mode"], "slow", "batch[1] slow");

        let sys1_url = format!("http://{}/v1/systemone", srv.local_addr());
        let sys1_resp: Value = agent
            .post(&sys1_url)
            .send_json(json!({
                "state": "quick check",
                "questions": { "ok": { "type": "noul", "instructions": "Valid?" } }
            }))
            .expect("POST /v1/systemone")
            .into_json()
            .expect("parse systemone json");
        assert_eq!(sys1_resp["reasoning_mode"], "off", "/v1/systemone defaults to off");
        assert_eq!(sys1_resp["answers"]["ok"]["mode"], "fast", "/v1/systemone runs fast");

        // 3. Validation errors return 400 cleanly.
        let bad_resp = agent
            .post(&url)
            .send_json(json!({
                "reasoning": "adaptive",
                "confidence_threshold": 1.5,
                "questions": { "ok": { "type": "noul", "instructions": "Valid?" } }
            }));
        match bad_resp {
            Err(ureq::Error::Status(400, _)) => {}
            other => panic!("expected HTTP 400 for invalid threshold, got {other:?}"),
        }
    }

    #[test]
    fn per_question_policy_overrides_work_for_litellm_passthrough() {
        let (srv, agent) = spawn_decision_test_server();
        let url = format!("http://{}/v1/systemone", srv.local_addr());
        let resp: Value = agent
            .post(&url)
            .send_json(json!({
                "state": "Mixed triage and logic check",
                "questions": {
                    "fast_q": {
                        "type": "noul",
                        "instructions": "Is this fast?",
                        "reasoning": "off"
                    },
                    "slow_q": {
                        "type": "noul",
                        "instructions": "Think carefully",
                        "reasoning": "always",
                        "include_reasoning": true,
                        "max_thinking_tokens": 32
                    },
                    "adapt_q": {
                        "type": "noul",
                        "instructions": "Escalate if uncertain",
                        "reasoning": "adaptive",
                        "confidence_threshold": 0.9999,
                        "include_features": true
                    }
                }
            }))
            .expect("POST /v1/systemone per-question overrides")
            .into_json()
            .expect("parse json");
        assert_eq!(resp["reasoning_mode"], "mixed", "mixed modes reported");
        assert_eq!(resp["answers"]["fast_q"]["mode"], "fast", "fast_q stayed fast");
        assert_eq!(resp["answers"]["slow_q"]["mode"], "slow", "slow_q ran slow");
        assert_eq!(resp["answers"]["adapt_q"]["mode"], "slow", "adapt_q escalated");
        assert_eq!(resp["answers"]["adapt_q"]["escalated"], true, "adapt_q marked escalated");
        assert!(resp["answers"]["adapt_q"]["features"]["max_prob"].is_f64(), "features attached");
    }

    #[test]
    fn collect_thinking_tokens_fails_closed_on_abrupt_engine_drop() {
        let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
            .enable_timer()
            .build()
            .expect("build monoio runtime");
        let tok = decision_test_tokenizer();

        for send_partial in [false, true] {
            let (tx, rx) = flume::unbounded::<StreamEvent>();
            if send_partial {
                tx.send(StreamEvent::Token {
                    token_id: 16,
                    text_override: Some("thinking".into()),
                })
                .expect("send partial thinking token");
            }
            drop(tx);

            let res = rt.block_on(collect_thinking_tokens(rx, &tok, 106));
            let Err(resp) = res else {
                panic!("abrupt engine drop must fail closed (send_partial={send_partial})");
            };
            assert_eq!(
                resp.status, 500,
                "abrupt drop must return HTTP 500 (send_partial={send_partial})"
            );
            let body: Value =
                serde_json::from_slice(&resp.body).expect("parse error JSON response");
            assert_eq!(
                body["error"]["code"], "engine_closed",
                "error code must be engine_closed (send_partial={send_partial})"
            );
        }
    }
}
