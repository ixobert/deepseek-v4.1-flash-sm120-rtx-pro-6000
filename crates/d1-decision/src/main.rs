//! `ds-d1`: standalone native Rust + SM 12.0 CUDA + Monoio `io_uring` decision server
//! for `LiquidAI/d1-3B` on NVIDIA RTX PRO 2000 Blackwell.

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use d1_decision::cuda::enforce_rtx2000_env;
use d1_decision::engine::{
    DecisionBackend, DecisionService, MockDecisionBackend, Rtx2000Engine, resolve_model_dir,
};
use d1_decision::prompt::D1Tokenizer;
use d1_decision::server::{
    AppState, DEFAULT_HTTP_WORKERS, MAX_CONCURRENT_DECISIONS, serve,
};
use tracing::info;

#[derive(Debug, Parser)]
#[command(name = "ds-d1", about = "LiquidAI/d1-3B decision endpoint on RTX PRO 2000 Blackwell")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8003)]
    port: u16,
    #[arg(long, default_value_t = DEFAULT_HTTP_WORKERS)]
    workers: usize,
    /// Auto-exit after N seconds of inactivity to release RTX PRO 2000 VRAM (0 = never).
    #[arg(long, default_value_t = 0)]
    idle_timeout_secs: u64,
    /// Run with deterministic CPU mock backend (API development/testing only).
    #[arg(long, default_value_t = false)]
    mock: bool,
}

fn main() -> Result<()> {
    if std::env::args().any(|a| a == "--model-dir" || a.starts_with("--model-dir=")) {
        anyhow::bail!("--model-dir is forbidden; symlink checkpoint at ./models/d1-3b");
    }

    let args = Args::parse();

    if !args.mock {
        enforce_rtx2000_env()?;
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let model_dir = resolve_model_dir()?;
    let tokenizer = Arc::new(D1Tokenizer::from_model_dir(&model_dir)?);

    let backend: Arc<dyn DecisionBackend> = if args.mock {
        info!("starting ds-d1 in mock mode (CPU only)");
        Arc::new(MockDecisionBackend)
    } else {
        info!("loading LiquidAI/d1-3B BF16 text backbone onto RTX PRO 2000 Blackwell...");
        let engine = Rtx2000Engine::load_from_dir(&model_dir)?;
        info!(
            load_s = format!("{:.2}", engine.load_seconds),
            vram_used_mib = format!("{:.1}", engine.vram_used_mib),
            "LiquidAI/d1-3B loaded on RTX PRO 2000 Blackwell (SM 12.0)"
        );
        Arc::new(engine)
    };

    let service = DecisionService {
        tokenizer,
        backend,
        model_id: "LiquidAI/d1-3B".to_string(),
        served_models: vec!["LiquidAI/d1-3B".to_string(), "d1-3b".to_string()],
    };

    let state = AppState::new(service, MAX_CONCURRENT_DECISIONS);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!(
        "ds-d1 listening on http://{addr} (monoio io_uring, workers={}, idle_timeout_secs={})",
        args.workers, args.idle_timeout_secs
    );
    serve(addr, &state, args.workers, args.idle_timeout_secs)
}
