//! `LiquidAI/d1-3B` single-pass decision provider for the isolated RTX PRO 2000 Blackwell.
//!
//! The provider answers structured questions (`noul`, `choice`, `score`) in one prefill pass with
//! zero output tokens: the prompt formatting (`prompt`), the SM 12.0 kernel bindings (`cuda`), the
//! tree-scheduled engine (`engine`), and the OpenAI-flavoured decision API (`server`) are all
//! scoped to this one 32,768-token decision model on the display GPU.

pub mod cuda;
pub mod engine;
pub mod nums;
pub mod prompt;
pub mod server;
