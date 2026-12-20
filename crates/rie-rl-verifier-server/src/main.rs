//! CLI entrypoint for `rie-rl-verifier-server`.
//!
//! Example:
//! ```bash
//! cargo run -p rie-rl-verifier-server --release -- --bind 127.0.0.1:8091 --max-concurrency 32
//! ```

use std::env;
use std::net::SocketAddr;
use std::process::ExitCode;

use rie_rl_verifier_server::ServerConfig;
use rie_rl_verifier_server::server::{AppState, build_router};
use tokio::net::TcpListener;

struct CliArgs {
  bind: SocketAddr,
  config: ServerConfig,
}

fn parse_cli_args() -> Result<CliArgs, String> {
  let default_bind = env::var("VERIFIER_BIND").unwrap_or_else(|_| "127.0.0.1:8091".to_string());
  let mut bind: SocketAddr =
    default_bind.parse().map_err(|e| format!("invalid default bind '{default_bind}': {e}"))?;
  let mut config = ServerConfig::default();

  if let Ok(raw) = env::var("VERIFIER_MAX_CONCURRENCY") {
    config.max_concurrency =
      raw.parse().map_err(|e| format!("invalid VERIFIER_MAX_CONCURRENCY '{raw}': {e}"))?;
  }

  let mut args = env::args().skip(1);
  while let Some(flag) = args.next() {
    match flag.as_str() {
      "--bind" => {
        let val = args.next().ok_or_else(|| "--bind requires host:port".to_string())?;
        bind = val.parse().map_err(|e| format!("invalid --bind '{val}': {e}"))?;
      }
      "--max-concurrency" => {
        let val = args.next().ok_or_else(|| "--max-concurrency requires usize".to_string())?;
        config.max_concurrency =
          val.parse().map_err(|e| format!("invalid --max-concurrency '{val}': {e}"))?;
      }
      "--timeout-ms" => {
        let val = args.next().ok_or_else(|| "--timeout-ms requires u64".to_string())?;
        config.default_timeout_ms =
          val.parse().map_err(|e| format!("invalid --timeout-ms '{val}': {e}"))?;
      }
      "--max-batch-size" => {
        let val = args.next().ok_or_else(|| "--max-batch-size requires usize".to_string())?;
        config.max_batch_size =
          val.parse().map_err(|e| format!("invalid --max-batch-size '{val}': {e}"))?;
      }
      "--help" | "-h" => {
        return Err(
          "Usage: rie-rl-verifier-server [--bind 127.0.0.1:8091] [--max-concurrency N] [--timeout-ms MS] [--max-batch-size N]"
            .to_string(),
        );
      }
      other => return Err(format!("unknown argument: {other}")),
    }
  }

  Ok(CliArgs { bind, config })
}

#[tokio::main]
async fn main() -> ExitCode {
  let cli = match parse_cli_args() {
    Ok(v) => v,
    Err(msg) => {
      eprintln!("{msg}");
      return if msg.starts_with("Usage:") { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
  };

  let listener = match TcpListener::bind(cli.bind).await {
    Ok(l) => l,
    Err(err) => {
      eprintln!("failed to bind {}: {err}", cli.bind);
      return ExitCode::FAILURE;
    }
  };

  let local_addr = match listener.local_addr() {
    Ok(addr) => addr,
    Err(err) => {
      eprintln!("failed to inspect local address: {err}");
      return ExitCode::FAILURE;
    }
  };

  eprintln!(
    "rie-rl-verifier-server listening on http://{local_addr} (max_concurrency={}, default_timeout_ms={}ms)",
    cli.config.max_concurrency, cli.config.default_timeout_ms
  );

  let router = build_router(AppState::new(cli.config));
  let server = axum::serve(listener, router).with_graceful_shutdown(async {
    let _ = tokio::signal::ctrl_c().await;
  });

  if let Err(err) = server.await {
    eprintln!("server error: {err}");
    return ExitCode::FAILURE;
  }

  ExitCode::SUCCESS
}
