//! `ds-embed` — Native BF16 `Qwen/Qwen3-Embedding-8B` server on RTX PRO 2000 Blackwell (`SM120a`).

use std::net::SocketAddr;

use anyhow::Result;
use clap::Parser;
use qwen3_embed::engine::{EmbedBackend, Qwen3EmbedGpu, require_embed_model_dir};
use qwen3_embed::server::{DEFAULT_WORKERS, EmbedServerState, serve};
use tracing::info;

#[derive(Parser)]
#[command(name = "ds-embed", about = "Qwen3-Embedding-8B SM120a BF16 embeddings server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 18004)]
    port: u16,
    #[arg(long, default_value_t = DEFAULT_WORKERS)]
    workers: usize,
    /// Auto-exit after N seconds of inactivity to release RTX PRO 2000 VRAM (0 = never).
    #[arg(long, default_value_t = 0)]
    idle_timeout_secs: u64,
    /// Deterministic CPU mock backend for API testing without GPU allocation.
    #[arg(long, default_value_t = false)]
    mock: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = Args::parse();
    let backend = if args.mock {
        EmbedBackend::Mock
    } else {
        let model_dir = require_embed_model_dir()?;
        EmbedBackend::Gpu(Box::new(Qwen3EmbedGpu::load(&model_dir)?))
    };

    let state = EmbedServerState::start(backend);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!(
        "ds-embed listening on http://{addr} (monoio io_uring, workers={}, idle_timeout_secs={})",
        args.workers, args.idle_timeout_secs
    );
    serve(addr, &state, args.workers, args.idle_timeout_secs)
}
