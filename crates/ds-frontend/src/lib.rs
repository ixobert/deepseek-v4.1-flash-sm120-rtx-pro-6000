//! Direct DeepSeek-V4.1 frontend: Responses API types, arena-backed hardcoded template
//! formatter (no template parser), streaming `<think>` + DSML parser, and tokenizer.

pub mod parser;
pub mod template;
pub mod tokenizer;
pub mod types;
pub mod vision;

pub use parser::{DeepSeekV41OutputParser, ParseTools, ParsedEvent, Thinking};
pub use template::{FormattedPrompt, format_deepseek_v41_prompt, validate_v41_reasoning_effort};
pub use tokenizer::{DeepSeekTokenizer, IncrementalDecoder, SpecialTok};
pub use types::*;
pub use vision::{
    PreparedImage, PreparedImageCache, decode_image_url, global_prepared_image_cache,
    preprocess_image_bytes,
};
