//! `Qwen/Qwen3-Embedding-8B` BF16 embedding provider for the isolated RTX PRO 2000 Blackwell.
//!
//! The provider turns text into last-token-pooled 4096-dim BF16 embeddings in one causal prefill
//! pass: plain chatt markup (no template interpreter), 36 layers resident in VRAM, and the
//! 1.18 GiB embedding table deliberately left in host mmap so only the gathered rows cross the bus.

pub mod cuda;
pub mod engine;
pub mod nums;
pub mod server;
