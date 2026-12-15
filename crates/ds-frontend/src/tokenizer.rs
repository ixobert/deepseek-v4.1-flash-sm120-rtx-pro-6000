//! Direct `HuggingFace` `tokenizer.json` wrapper with incremental UTF-8 streaming decoder.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use tokenizers::Tokenizer;

#[derive(Clone)]
/// Shered `HuggingFace` tokenizer wrapper used by every request handler.
pub struct DeepSeekTokenizer {
    /// The loaded `tokenizer.json` engine, shered across requests.
    inner: Arc<Tokenizer>,
}

impl std::fmt::Debug for DeepSeekTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeepSeekTokenizer")
    }
}

impl DeepSeekTokenizer {
    /// From model dir.
///
/// # Errors
/// Returns an error if `tokenizer.json` cannot be read from `model_dir` or does not parse.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let tok = Tokenizer::from_file(&path)
            .map_err(|e| anyhow!("failed to load {}: {e}", path.display()))
            .with_context(|| format!("tokenizer path: {}", path.display()))?;
        Ok(Self {
            inner: Arc::new(tok),
        })
    }

    /// From json str.
///
/// # Errors
/// Returns an error if the JSON text is not a valid `tokenizer.json`.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let tok = Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| anyhow!("failed to parse tokenizer json: {e}"))?;
        Ok(Self {
            inner: Arc::new(tok),
        })
    }

    /// Inner.
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    /// Encode.
///
/// # Errors
/// Returns an error if the underlying tokenizer fails to encode the text.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode all.
///
/// # Errors
/// Returns an error if the ids cannot be decoded (wrong id range or non-UTF-8 bytes).
    pub fn decode_all(&self, ids: &[u32], special: SpecialTok) -> Result<String> {
        self.inner
            .decode(ids, special.as_flag())
            .map_err(|e| anyhow!("decode failed: {e}"))
    }

    /// Incremental decoder.
    pub fn incremental_decoder(&self) -> IncrementalDecoder {
        IncrementalDecoder {
            tokenizer: self.clone(),
            tokens: Vec::with_capacity(256),
            emitted_bytes: 0,
        }
    }
}

/// Whether special (`<|...|>`) tokens are skipped while decording.
///
/// Two-valued on purpose: it mirrors the underlying tokenizer's `skip_special` knob one-to-one.
#[expect(
    clippy::exhaustive_enums,
    reason = "two-valued decorder flag (keep or skip special tokens) mirroring the underlying tokenizer knob"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialTok {
    /// Keep special tokens in the decoded text (the streaming parsers need their markers).
    Keep,
    /// Skip special tokens entirely.
    Skip,
}

impl SpecialTok {
    /// The `skip_special` flag handed to the underlying tokenizer.
    fn as_flag(self) -> bool {
        match self {
            Self::Keep => false,
            Self::Skip => true,
        }
    }
}

/// UTF-8 safe incremental token-by-token decoder preserving `DeepSeek` special markers
/// (`<think>`, `</think>`, `｜DSML｜`) so the streaming parser sees exact boundaries.
pub struct IncrementalDecoder {
    tokenizer: DeepSeekTokenizer,
    tokens: Vec<u32>,
    emitted_bytes: usize,
}

impl std::fmt::Debug for IncrementalDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IncrementalDecoder")
            .field("tokens", &self.tokens.len())
            .field("emitted_bytes", &self.emitted_bytes)
            .finish_non_exhaustive()
    }
}

impl IncrementalDecoder {
    /// Push token.
    pub fn push_token(&mut self, token_id: u32) -> String {
        self.tokens.push(token_id);
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, SpecialTok::Keep)
            .unwrap_or_default();
        if decoded.len() <= self.emitted_bytes {
            return String::new();
        }
        let delta = &decoded[self.emitted_bytes..];
        // Hold back trailing replacement char while a multi-byte UTF-8 sequence is incomplete.
        if delta.ends_with('\u{FFFD}') {
            return String::new();
        }
        let out = delta.to_string();
        self.emitted_bytes = decoded.len();
        out
    }

    /// Flush.
    pub fn flush(&mut self) -> String {
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, SpecialTok::Keep)
            .unwrap_or_default();
        if decoded.len() > self.emitted_bytes {
            let out = decoded[self.emitted_bytes..].to_string();
            self.emitted_bytes = decoded.len();
            out
        } else {
            String::new()
        }
    }
}
