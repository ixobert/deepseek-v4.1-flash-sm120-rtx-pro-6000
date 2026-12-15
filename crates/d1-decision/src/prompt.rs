//! Exact Rust port of LiquidAI/d1-3B's `prompt.py` and `api.py`.
//!
//! Preserves exact prompt formatting, option alias assignment, single-token
//! readout groups, max-pooled option softmax, and typed `noul` / `choice` /
//! `score` response schemas.

use std::collections::HashSet;

use crate::nums::{count_f64, dim_u8, token_i32, token_usize, tree_i32};
use std::path::Path;

use anyhow::{Context, Result, bail};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

/// Fixed instruction-turn start marker of the d1-3B chatt template.
pub const IM_START: &str = "<|im_start|>";
/// Fixed instruction-turn end marker of the d1-3B chatt template.
pub const IM_END: &str = "<|im_end|>";
/// Beginning-of-sequence token the prompt prefix opens with.
pub const BOS_TOKEN: &str = "<|startoftext|>";
/// Full native decision context, never truncated (32,768 tokens).
pub const MAX_CONTEXT_TOKENS: usize = 32_768;

const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];
#[expect(
    clippy::exhaustive_enums,
    reason = "every match over this schema must render each of the three answer shapes, so an unhandled future variant has to be a compile error, not a silent default"
)]

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
/// One decision question exactly as the d1-3B `api.py` accepts it.
pub enum QuestionSpec {
/// Yes/no question scored through one calibrated probability.
    Noul {
/// Question text sent before the answer block.
        instructions: String,
        #[serde(default)]
/// Optional descriptions of what the two answers mean.
        criteria: Option<NoulCriteria>,
    },
/// Ordered multiple-choice question over the option codes.
    Choice {
/// Question text sent before the option block.
        instructions: String,
/// Ordered option label -> optional description map.
        criteria: IndexMap<String, Option<String>>,
    },
/// Ordinal score question over 2..=10 named levels.
    Score {
/// Question text sent before the level legend.
        instructions: String,
/// Level names ordered from the lowest to the highest score.
        criteria: Vec<String>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
/// Optional yes/no answer descriptions of a `noul` question.
pub struct NoulCriteria {
    #[serde(rename = "true", default)]
/// Description of what a `true` answer means, when supplied.
    pub true_desc: Option<String>,
    #[serde(rename = "false", default)]
/// Description of what a `false` answer means, when supplied.
    pub false_desc: Option<String>,
}

impl QuestionSpec {
/// Rejicts a question the chatt template cannot render.
///
/// # Errors
///
/// Fails when the question text is empty, when a choice question carries no option, or when a score question has fewer than 2 or more than 10 levels.
    pub fn validate(&self, name: &str) -> Result<()> {
        match self {
            QuestionSpec::Noul { instructions, .. } => {
                if instructions.trim().is_empty() {
                    bail!("question '{name}' has empty instructions");
                }
            }
            QuestionSpec::Choice {
                instructions,
                criteria,
            } => {
                if instructions.trim().is_empty() {
                    bail!("question '{name}' has empty instructions");
                }
                if criteria.is_empty() {
                    bail!("choice question '{name}' must have at least 1 option in criteria");
                }
            }
            QuestionSpec::Score {
                instructions,
                criteria,
            } => {
                if instructions.trim().is_empty() {
                    bail!("question '{name}' has empty instructions");
                }
                if !(2..=10).contains(&criteria.len()) {
                    bail!(
                        "score question '{name}' must have between 2 and 10 levels (got {})",
                        criteria.len()
                    );
                }
            }
        }
        Ok(())
    }
}

/// Wrapper over the checkpoient tokenizer, pinned to the d1-3B special tokens.
#[derive(Debug)]
pub struct D1Tokenizer {
    /// Opaque tokenizer handle loaded from the fixed model symlink.
    inner: Tokenizer,
    /// Beginning-of-sequence token the prompt prefix opens with.
    bos: String,
}

impl D1Tokenizer {
/// Loads `tokenizer.json` from the fixed model symlink.
///
/// # Errors
///
/// Fails when the tokenizer file is missing or unreadable, never falling back to another path or checkpooint.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tok_path.display()))?;
        Ok(Self {
            inner,
            bos: BOS_TOKEN.to_string(),
        })
    }

/// Returns the beginning-of-sequence token the prompt prefix opens with.
    pub fn bos(&self) -> &str {
        &self.bos
    }

/// Encodes text without special tokens into the `i32` ids the tree kernels read.
///
/// # Errors
///
/// Propagates any error of the tokenizer encode.
    pub fn encode_no_special(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| token_i32(id)).collect())
    }

    fn single_token_ids(&self, texts: &[&str]) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for &t in texts {
            let ids = self.encode_no_special(t)?;
            if ids.len() == 1 {
                let id = token_usize(ids[0]);
                if seen.insert(id) {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// Exact port of `prompt.py:option_codes`.
    pub fn option_codes(labels: &[String]) -> Vec<String> {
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
                .map(|i| char::from(b'A' + dim_u8(i)).to_string())
                .collect();
        }
        (0..labs.len()).map(|i| format!("{i:02}")).collect()
    }

    /// Exact port of `prompt.py:aliases`.
/// # Errors
///
/// Fails when no single-token alias is left for the option codes, which would silently merge two options into one code.
    pub fn aliases(&self, labels: &[String]) -> Result<Vec<(String, usize)>> {
        let codes = Self::option_codes(labels);
        let mut used: HashSet<usize> = HashSet::new();
        let mut out: Vec<(String, usize)> = Vec::with_capacity(codes.len());

        let mut try_take = |raw: &str| -> Result<bool> {
            let ids = self.encode_no_special(raw)?;
            if ids.len() != 1 {
                return Ok(false);
            }
            let id = token_usize(ids[0]);
            if used.contains(&id) {
                return Ok(false);
            }
            used.insert(id);
            out.push((raw.to_string(), id));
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
                bail!("no single-token alias left for {} options", codes.len());
            }
        }
        Ok(out)
    }

    /// Exact port of `prompt.py:readout_ids`.
/// # Errors
///
/// Fails when the tokenizer has no single-token yes/no form, or no single-token digit/alias for a score level or a choice option.
    pub fn readout_ids(&self, q: &QuestionSpec) -> Result<Vec<Vec<usize>>> {
        match q {
            QuestionSpec::Noul { .. } => {
                let yes = self.single_token_ids(&YES_FORMS)?;
                let no = self.single_token_ids(&NO_FORMS)?;
                if yes.is_empty() || no.is_empty() {
                    bail!("tokenizer has no single-token yes/no");
                }
                Ok(vec![yes, no])
            }
            QuestionSpec::Score { criteria, .. } => {
                let mut groups = Vec::with_capacity(criteria.len());
                for i in 0..criteria.len() {
                    let s = i.to_string();
                    let g = self.single_token_ids(&[s.as_str()])?;
                    if g.is_empty() {
                        bail!("score with {} levels needs single-token digits", criteria.len());
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
            QuestionSpec::Choice { criteria, .. } => {
                let labels: Vec<String> = criteria.keys().cloned().collect();
                let aliased = self.aliases(&labels)?;
                if aliased.is_empty() {
                    bail!("choice with no options");
                }
                let mut groups = Vec::with_capacity(aliased.len());
                for (code, tid) in aliased {
                    let spaced = format!(" {code}");
                    let extra = self.single_token_ids(&[spaced.as_str()])?;
                    let mut g = vec![tid];
                    for id in extra {
                        if id != tid {
                            g.push(id);
                        }
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
        }
    }

/// Renders the shared prompt prefix: the state block plus the instruction turn start.
///
/// # Errors
///
/// Propagates any error of serializing the state JSON.
    pub fn prefix_text(&self, state: &Option<Value>) -> Result<String> {
        let body = match state {
            None | Some(Value::Null) => String::new(),
            Some(v) => format!("{}\nQUESTION:\n", state_block(v)?),
        };
        Ok(format!("{}{IM_START}user\n{body}", self.bos))
    }

/// Renders one question's suffix block up to the assistant turn start.
///
/// # Errors
///
/// Propagates every error of rendering that question's block.
    pub fn suffix_text(&self, q: &QuestionSpec) -> Result<String> {
        let body = self.question_block(q)?;
        Ok(format!("{body}{IM_END}\n{IM_START}assistant\n"))
    }

/// Renders the question block itself: the option list, the yes/no pair, or the level legend.
///
/// # Errors
///
/// Propagates every error of resolving the option codes.
    pub fn question_block(&self, q: &QuestionSpec) -> Result<String> {
        match q {
            QuestionSpec::Choice {
                instructions,
                criteria,
            } => {
                let labels: Vec<String> = criteria.keys().cloned().collect();
                let codes = self.aliases(&labels)?;
                let mut lines = Vec::with_capacity(labels.len());
                for (i, lab) in labels.iter().enumerate() {
                    let desc = criteria.get(lab).and_then(|o| o.as_deref());
                    let text = match desc {
                        Some(d) if !d.is_empty() => d.to_string(),
                        _ => lab.replace('_', " "),
                    };
                    lines.push(format!("{} {}", codes[i].0, text));
                }
                Ok(format!(
                    "{instructions}\n\nOptions:\n{}\n\nReply with the option code only.",
                    lines.join("\n")
                ))
            }
            QuestionSpec::Noul {
                instructions,
                criteria,
            } => {
                let extra = match criteria {
                    Some(c) => {
                        let t = c.true_desc.as_deref().unwrap_or("None");
                        let f = c.false_desc.as_deref().unwrap_or("None");
                        format!("\nYes: {t}\nNo: {f}")
                    }
                    None => String::new(),
                };
                Ok(format!("{instructions}{extra}\n\nReply with yes or no only."))
            }
            QuestionSpec::Score {
                instructions,
                criteria,
            } => {
                let legend: Vec<String> = criteria
                    .iter()
                    .enumerate()
                    .map(|(i, name)| format!("{i} {name}"))
                    .collect();
                Ok(format!(
                    "{instructions}\n\n{}\n\nReply with a single digit 0-{} only.",
                    legend.join("\n"),
                    criteria.len() - 1
                ))
            }
        }
    }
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

/// Exact port of `prompt.py:state_block` with `style = "json_only"`.
/// # Errors
///
/// Fails when the state cannot be serialized as JSON.
pub fn state_block(state: &Value) -> Result<String> {
    if let Some(s) = state.as_str() {
        return Ok(format!("{s}\n\n"));
    }
    let pretty = serde_json::to_string_pretty(state).context("serialize state JSON")?;
    Ok(format!("{pretty}\n\n"))
}

/// Compute calibrated option probabilities from full-vocabulary FP32 logits
/// using max-pooling over each option's token alias group followed by softmax.
pub fn readout_probs(logits: &[f32], groups: &[Vec<usize>]) -> Vec<f64> {
    let scores: Vec<f64> = groups
        .iter()
        .map(|g| {
            g.iter()
                .map(|&tid| f64::from(logits[tid]))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Exact port of `api.py:answer`.
pub fn format_answer(q: &QuestionSpec, probs: &[f64]) -> Value {
    match q {
        QuestionSpec::Noul { .. } => json!({
            "type": "noul",
            "noul": probs[0],
        }),
        QuestionSpec::Choice { criteria, .. } => {
            let names: Vec<&String> = criteria.keys().collect();
            let best = argmax_first(probs);
            let mut prob_map = Map::new();
            for (name, &p) in names.iter().zip(probs.iter()) {
                prob_map.insert((*name).clone(), json!(p));
            }
            json!({
                "type": "choice",
                "choice": names[best],
                "confidence": probs[best],
                "probabilities": Value::Object(prob_map),
            })
        }
        QuestionSpec::Score { criteria, .. } => {
            let best = argmax_first(probs);
            let expected: f64 = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| count_f64(i) * p)
                .sum();
            let mut prob_map = Map::new();
            let mut legend_map = Map::new();
            for (i, (&p, text)) in probs.iter().zip(criteria.iter()).enumerate() {
                prob_map.insert(i.to_string(), json!(p));
                legend_map.insert(i.to_string(), json!(text));
            }
            json!({
                "type": "score",
                "score": expected,
                "confidence": probs[best],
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

/// Prepared tokenized tree for one decision request (shared trunk + N question branches).
#[derive(Debug, Clone)]
pub struct PreparedDecision {
/// Names of the questions, in the order their branches were queued.
    pub question_names: Vec<String>,
/// Question specifications, index-aligned with `question_names`.
    pub questions: Vec<QuestionSpec>,
/// Shared trunk token ids (the rendered prompt prefix).
    pub trunk_ids: Vec<i32>,
/// Per-question branch token ids, index-aligned with `question_names`.
    pub branch_ids: Vec<Vec<i32>>,
/// Per-question readout token-id groups, index-aligned with `question_names`.
    pub readout_groups: Vec<Vec<Vec<usize>>>,
/// Tokens the whole packed request carries: the trunk plus every branch.
    pub input_tokens: usize,
}

impl PreparedDecision {
/// Pess decision questions against one state and readout schemas.
///
/// # Errors
///
/// Fails when no question was given, when any question is unrenderable, or when the packed request would exceed the 32,768-token native context.
    pub fn prepare(
        tok: &D1Tokenizer,
        state: &Option<Value>,
        questions: &IndexMap<String, QuestionSpec>,
    ) -> Result<Self> {
        if questions.is_empty() {
            bail!("questions must be a non-empty object");
        }
        for (name, q) in questions {
            q.validate(name)?;
        }

        let pref = tok.prefix_text(state)?;
        let trunk_ids = tok.encode_no_special(&pref)?;

        let mut question_names = Vec::with_capacity(questions.len());
        let mut q_specs = Vec::with_capacity(questions.len());
        let mut branch_ids = Vec::with_capacity(questions.len());
        let mut readout_groups = Vec::with_capacity(questions.len());
        let mut total_branch_tokens = 0usize;

        for (name, q) in questions {
            let suff = tok.suffix_text(q)?;
            let ids = tok.encode_no_special(&suff)?;
            if ids.is_empty() {
                bail!("question '{name}' tokenized to 0 tokens");
            }
            let max_single_len = trunk_ids.len() + ids.len();
            if max_single_len > MAX_CONTEXT_TOKENS {
                bail!(
                    "context_length_exceeded: question '{name}' requires {max_single_len} tokens (max {MAX_CONTEXT_TOKENS})"
                );
            }
            total_branch_tokens += ids.len();
            let groups = tok.readout_ids(q)?;
            question_names.push(name.clone());
            q_specs.push(q.clone());
            branch_ids.push(ids);
            readout_groups.push(groups);
        }

        let input_tokens = trunk_ids.len() + total_branch_tokens;
        if input_tokens > MAX_CONTEXT_TOKENS {
            bail!(
                "context_length_exceeded: packed request requires {input_tokens} tokens (max {MAX_CONTEXT_TOKENS})"
            );
        }

        Ok(Self {
            question_names,
            questions: q_specs,
            trunk_ids,
            branch_ids,
            readout_groups,
            input_tokens,
        })
    }
}

/// Tree metadata arrays passed to `SM120a` `ShortConv` and Attention kernels.
#[derive(Debug, Clone)]
pub struct TreeSchedule {
/// Tokens in the shared trunk.
    pub trunk_len: usize,
/// Tokens in the trunk plus every branch.
    pub total_tokens: usize,
/// Token ids in tree order: the trunk first, then each branch.
    pub token_ids: Vec<i32>,
/// Position of every token, so a branch token shares the trunk's positions.
    pub positions: Vec<i32>,
/// First parent index of every token (-1 at the sequence start).
    pub prev1: Vec<i32>,
/// Second parent index of every token (-1 below two parents).
    pub prev2: Vec<i32>,
/// Branch start index of every token (0 for trunk tokens).
    pub branch_start: Vec<i32>,
/// Index of each branch's last token, i.e. the readout leaf.
    pub leaf_indices: Vec<i32>,
}

impl TreeSchedule {
/// Builds the schedule for one trunck plus its independent branches.
    pub fn from_trunk_and_branches(trunk: &[i32], branches: &[Vec<i32>]) -> Self {
        let p = trunk.len();
        let total: usize = p + branches.iter().map(std::vec::Vec::len).sum::<usize>();
        let mut token_ids = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut prev1 = Vec::with_capacity(total);
        let mut prev2 = Vec::with_capacity(total);
        let mut branch_start = Vec::with_capacity(total);
        let mut leaf_indices = Vec::with_capacity(branches.len());

        // Trunk tokens [0..p)
        for (i, &tid) in trunk.iter().enumerate() {
            token_ids.push(tid);
            positions.push(tree_i32(i));
            prev1.push(if i >= 1 { tree_i32(i - 1) } else { -1 });
            prev2.push(if i >= 2 { tree_i32(i - 2) } else { -1 });
            branch_start.push(0);
        }

        // Branch tokens
        let mut cursor = p;
        for b in branches {
            let bs = cursor;
            for (off, &tid) in b.iter().enumerate() {
                let t = bs + off;
                token_ids.push(tid);
                positions.push(tree_i32(p + off));
                let p1 = if off >= 1 {
                    tree_i32(t - 1)
                } else if p >= 1 {
                    tree_i32(p - 1)
                } else {
                    -1
                };
                let p2 = if off >= 2 {
                    tree_i32(t - 2)
                } else if off == 1 {
                    if p >= 1 { tree_i32(p - 1) } else { -1 }
                } else if p >= 2 {
                    tree_i32(p - 2)
                } else {
                    -1
                };
                prev1.push(p1);
                prev2.push(p2);
                branch_start.push(tree_i32(bs));
                cursor += 1;
            }
            leaf_indices.push(tree_i32(cursor - 1));
        }

        Self {
            trunk_len: p,
            total_tokens: total,
            token_ids,
            positions,
            prev1,
            prev2,
            branch_start,
            leaf_indices,
        }
    }

    /// Pack multiple independent single-question rows with zero padding
    /// (sharing any common prefix tokens as the trunk).
    pub fn from_packed_rows(rows: &[Vec<i32>]) -> Self {
        if rows.len() == 1 {
            return Self::from_trunk_and_branches(&[], rows);
        }
        let min_len = rows.iter().map(std::vec::Vec::len).min().unwrap_or(0);
        let mut shared = 0usize;
        while shared + 1 < min_len {
            let first = rows[0][shared];
            if rows.iter().all(|r| r[shared] == first) {
                shared += 1;
            } else {
                break;
            }
        }
        let trunk = &rows[0][..shared];
        let branches: Vec<Vec<i32>> = rows.iter().map(|r| r[shared..].to_vec()).collect();
        Self::from_trunk_and_branches(trunk, &branches)
    }
}

/// Keep a tiny helper for deterministic mock probabilities in CPU unit tests.
pub fn uniform_probs(n: usize) -> Vec<f64> {
    let p = 1.0 / count_f64(n.max(1));
    vec![p; n]
}

