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
            tokens: Vec::with_capacity(MAX_PENDING_TOKENS),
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

/// Maximum number of pending tokens held back while waiting for a split multi-byte UTF-8
/// sequence to complete. A valid UTF-8 scalar is at most 4 bytes (<= 4 single-byte tokens),
/// so bounding holdback at 8 guarantees strictly O(1) time/memory per token even on long
/// 131K-token generations or invalid UTF-8 byte streams.
const MAX_PENDING_TOKENS: usize = 8;
/// Maximum trailing tokens that could form the incomplete lead bytes of a valid 4-byte UTF-8 char.
const UTF8_MAX_LEAD_TOKENS: usize = 3;

/// UTF-8 safe `O(1)` incremental token-by-token decoder preserving `DeepSeek` special markers
/// (`<think>`, `</think>`, `｜DSML｜`) so the streaming parser sees exact boundaries.
pub struct IncrementalDecoder {
    tokenizer: DeepSeekTokenizer,
    tokens: Vec<u32>,
    emitted_bytes: usize,
}

impl std::fmt::Debug for IncrementalDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IncrementalDecoder")
            .field("pending_tokens", &self.tokens.len())
            .field("emitted_bytes", &self.emitted_bytes)
            .finish_non_exhaustive()
    }
}

impl IncrementalDecoder {
    /// Push one token and emit any complete UTF-8 delta in `O(1)` time.
    ///
    /// DeepSeek's `ByteLevel` decoder is stateless across complete UTF-8 character boundaries,
    /// so clearing the pending token buffer after every emitted boundary avoids `O(N^2)`
    /// re-decoding on long (65K–131K token) completions that would otherwise stall the Monoio
    /// worker event loop.
    pub fn push_token(&mut self, token_id: u32) -> String {
        self.tokens.push(token_id);
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, SpecialTok::Keep)
            .unwrap_or_default();
        if decoded.is_empty() {
            if self.tokens.len() == 1 || self.tokens.len() >= MAX_PENDING_TOKENS {
                self.tokens.clear();
                self.emitted_bytes = 0;
            }
            return String::new();
        }
        // Hold back only the final incomplete UTF-8 char (`'\u{FFFD}'`): under maximal-subpart
        // lossy decoding, at most ONE trailing replacement char can still be completed by future
        // continuation bytes; every preceding byte (including earlier invalid-byte FFFDs) is final.
        if decoded.ends_with('\u{FFFD}') {
            let fffd_len = '\u{FFFD}'.len_utf8();
            let safe_end = decoded.len().saturating_sub(fffd_len);
            let mut out = String::new();
            if safe_end > self.emitted_bytes
                && let Some(delta) = decoded.get(self.emitted_bytes..safe_end)
            {
                out.push_str(delta);
                self.emitted_bytes = safe_end;
            }
            if self.tokens.len() >= MAX_PENDING_TOKENS {
                let flush_n = self.tokens.len() - UTF8_MAX_LEAD_TOKENS;
                self.tokens.drain(..flush_n);
                let rem = self
                    .tokenizer
                    .decode_all(&self.tokens, SpecialTok::Keep)
                    .unwrap_or_default();
                if rem.ends_with('\u{FFFD}') {
                    self.emitted_bytes = rem.len().saturating_sub(fffd_len);
                } else {
                    // Trailing tokens decoded to empty; the held-back FFFD came from drained tokens.
                    out.push('\u{FFFD}');
                    self.emitted_bytes = rem.len();
                }
            }
            return out;
        }
        let delta = decoded
            .get(self.emitted_bytes..)
            .unwrap_or_default()
            .to_string();
        self.tokens.clear();
        self.emitted_bytes = 0;
        delta
    }

    /// Flush any trailing incomplete UTF-8 tokens at end-of-stream.
    pub fn flush(&mut self) -> String {
        if self.tokens.is_empty() {
            return String::new();
        }
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, SpecialTok::Keep)
            .unwrap_or_default();
        let delta = decoded
            .get(self.emitted_bytes..)
            .unwrap_or_default()
            .to_string();
        self.tokens.clear();
        self.emitted_bytes = 0;
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal ByteLevel BPE tokenizer covering ASCII, split 4-byte UTF-8 emoji bytes
    /// (`😀` = F0 9F 98 80 -> ByteLevel chars `ð`, `Ł`, `ĺ`, `Ģ`), invalid UTF-8 byte (`FF` -> `ÿ`),
    /// and `<think>`/`</think>` special tokens.
    fn test_bytelevel_tokenizer() -> DeepSeekTokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 10, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 11, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {
                    "hello": 0,
                    "Ġworld": 1,
                    "ð": 2,
                    "Ł": 3,
                    "ĺ": 4,
                    "Ģ": 5,
                    "ÿ": 6,
                    "ŁĺĢð": 7
                },
                "merges": []
            }
        }"#;
        DeepSeekTokenizer::from_json_str(json).expect("valid test bytelevel tokenizer json")
    }

    #[test]
    fn incremental_decoder_handles_split_utf8_specials_and_invalid_byte_floods() {
        let tok = test_bytelevel_tokenizer();
        // <think> hello world 😀 </think> + 20 invalid 0xFF bytes + hello
        let mut ids = vec![10u32, 0, 1, 2, 3, 4, 5, 11];
        ids.extend(std::iter::repeat_n(6u32, 20));
        ids.push(0);

        let full = tok
            .decode_all(&ids, SpecialTok::Keep)
            .expect("decode_all must succeed");
        let mut dec = tok.incremental_decoder();
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&dec.push_token(id));
            assert!(
                dec.tokens.len() < MAX_PENDING_TOKENS,
                "pending token holdback must stay strictly bounded (< {MAX_PENDING_TOKENS})"
            );
        }
        out.push_str(&dec.flush());
        assert_eq!(
            out, full,
            "O(1) incremental decoder must match decode_all bit-for-bit"
        );
        assert!(
            out.contains("😀"),
            "split 4-byte UTF-8 emoji must reassemble cleanly"
        );
    }

    #[test]
    fn incremental_decoder_scales_linearly_to_50k_tokens() {
        let tok = test_bytelevel_tokenizer();
        let mut dec = tok.incremental_decoder();
        let t0 = std::time::Instant::now();
        let mut total_bytes = 0usize;
        for i in 0..50_000usize {
            let tid = if i % 2 == 0 { 0u32 } else { 1u32 };
            total_bytes += dec.push_token(tid).len();
        }
        total_bytes += dec.flush().len();
        let elapsed = t0.elapsed();
        assert_eq!(
            total_bytes,
            25_000 * 5 + 25_000 * 6,
            "all 50K tokens must decode without loss"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "50K incremental decodes must stay O(N), took {elapsed:?}"
        );
    }

    #[test]
    fn incremental_decoder_preserves_long_straddling_multibyte_bpe_chains() {
        let tok = test_bytelevel_tokenizer();
        // 12 consecutive 4-byte emojis where every intermediate token (7 = [9F,98,80,F0])
        // straddles a UTF-8 character boundary (> MAX_PENDING_TOKENS without a clean token cut).
        let mut ids = vec![2u32];
        ids.extend(std::iter::repeat_n(7u32, 11));
        ids.extend_from_slice(&[3, 4, 5, 0]);

        let full = tok
            .decode_all(&ids, SpecialTok::Keep)
            .expect("decode_all must succeed");
        let mut dec = tok.incremental_decoder();
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&dec.push_token(id));
            assert!(
                dec.tokens.len() < MAX_PENDING_TOKENS,
                "pending token holdback must stay strictly bounded (< {MAX_PENDING_TOKENS})"
            );
        }
        out.push_str(&dec.flush());
        assert_eq!(
            out, full,
            "straddling multi-byte BPE chain must match decode_all bit-for-bit without spurious FFFD"
        );
        assert_eq!(
            out,
            format!("{}hello", "😀".repeat(12)),
            "all 12 split emojis must decode cleanly"
        );

        // Edge case 1: valid 3-byte continuation split right across the MAX_PENDING_TOKENS=8 drain boundary.
        let split_at_cap = [2u32, 7, 7, 7, 7, 7, 3, 4, 5];
        let full1 = tok
            .decode_all(&split_at_cap, SpecialTok::Keep)
            .expect("decode_all split_at_cap");
        let mut dec1 = tok.incremental_decoder();
        let mut out1 = String::new();
        for &id in &split_at_cap {
            out1.push_str(&dec1.push_token(id));
            assert!(dec1.tokens.len() < MAX_PENDING_TOKENS, "holdback must stay bounded");
        }
        out1.push_str(&dec1.flush());
        assert_eq!(out1, full1, "split-at-cap multi-byte sequence must match decode_all bit-for-bit");

        // Edge case 2: valid straddling tokens immediately followed by invalid 0xFF bytes at cap.
        let mixed_invalid = [2u32, 7, 7, 7, 7, 7, 6, 6];
        let full2 = tok
            .decode_all(&mixed_invalid, SpecialTok::Keep)
            .expect("decode_all mixed_invalid");
        let mut dec2 = tok.incremental_decoder();
        let mut out2 = String::new();
        for &id in &mixed_invalid {
            out2.push_str(&dec2.push_token(id));
            assert!(dec2.tokens.len() < MAX_PENDING_TOKENS, "holdback must stay bounded");
        }
        out2.push_str(&dec2.flush());
        assert_eq!(out2, full2, "mixed straddling + invalid byte flood must match decode_all bit-for-bit");
    }
}
