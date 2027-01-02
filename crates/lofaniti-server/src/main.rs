//! HTTP moderation server.
//!
//!   POST /v1/check       one message: `{"text": "..."}` or a plain text body, up to 64 KiB
//!   POST /v1/batch       up to 512 messages: `{"texts": ["...", "..."]}`, up to 512 KiB
//!   GET  /               playground
//!   GET  /health         status, version and preset
//!   GET  /metrics        Prometheus counters
//!   GET  /openapi.json   OpenAPI 3.1 schema
//!
//! Settings:
//!   LOFANITI_ADDR        bind address (default `127.0.0.1:8088`)
//!   LOFANITI_PRESET      `balanced` (default), `strict` or `permissive`
//!   LOFANITI_ALLOWLIST   words and phrases to always accept, separated by commas
//!   LOFANITI_BLOCKLIST   words and phrases to always block, separated by commas
//!   LOFANITI_API_KEY     when set, `/v1/*` needs `Authorization: Bearer` or `X-API-Key`
//!
//! `lofaniti-server --healthcheck` asks a running server for its health, for containers.

mod api;

use std::env;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use lofaniti::{Config, Moderator, PolicyPreset};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

const MAX_CONNECTIONS: usize = 4096;
const MAX_HEADER_BYTES: usize = 32 * 1024;
/// For the headers of a request, and for a kept connection that sends nothing.
const HEADER_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(8);

fn main() -> ExitCode {
    let addr = env::var("LOFANITI_ADDR").unwrap_or_else(|_| "127.0.0.1:8088".into());
    if env::args().any(|a| a == "--healthcheck") {
        return if is_healthy(&addr).unwrap_or(false) { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    match serve(&addr) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("lofaniti-server: {e}");
            ExitCode::FAILURE
        }
    }
}

#[tokio::main]
async fn serve(addr: &str) -> Result<(), String> {
    let (config, preset) = read_config(|name| env::var(name).ok())?;
    let api_key = env::var("LOFANITI_API_KEY").ok().filter(|k| !k.trim().is_empty());
    let has_key = api_key.is_some();
    let router = api::router(Moderator::embedded_with_config(config)?, preset, api_key);

    let listener = TcpListener::bind(addr).await.map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    let mut stop = StopSignal::register()?;
    let version = env!("CARGO_PKG_VERSION");
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    println!(
        "lofaniti-server {version} on http://{addr} (preset {preset}, API key {})",
        if has_key { "on" } else { "off" }
    );

    let mut http = hyper::server::conn::http1::Builder::new();
    http.timer(TokioTimer::new()).header_read_timeout(HEADER_TIMEOUT).max_buf_size(MAX_HEADER_BYTES);
    let slots = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    let open = GracefulShutdown::new();
    loop {
        let accepted = tokio::select! {
            accepted = async {
                let slot = slots.clone().acquire_owned().await.expect("the semaphore is never closed");
                (slot, listener.accept().await)
            } => accepted,
            _ = stop.wait() => break,
        };
        let (slot, stream) = match accepted {
            (slot, Ok((stream, _))) => (slot, stream),
            (_, Err(e)) => {
                // Out of file descriptors, or the client has already left.
                eprintln!("accept: {e}");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let connection = http.serve_connection(TokioIo::new(stream), TowerToHyperService::new(router.clone()));
        let connection = open.watch(connection);
        tokio::spawn(async move {
            // An error here is the client's: a dropped connection or a malformed request.
            let _ = connection.await;
            drop(slot);
        });
    }
    drop(listener);
    let _ = tokio::time::timeout(SHUTDOWN_GRACE, open.shutdown()).await;
    Ok(())
}

fn read_config(var: impl Fn(&str) -> Option<String>) -> Result<(Config, &'static str), String> {
    let preset = var("LOFANITI_PRESET").unwrap_or_default().trim().to_ascii_lowercase();
    let (preset, name) = match preset.as_str() {
        "" | "balanced" => (PolicyPreset::Balanced, "balanced"),
        "strict" => (PolicyPreset::Strict, "strict"),
        "permissive" => (PolicyPreset::Permissive, "permissive"),
        other => return Err(format!("LOFANITI_PRESET is {other:?}. Use strict, balanced or permissive.")),
    };
    let list = |name| {
        let raw = var(name).unwrap_or_default();
        raw.split(',').map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect::<Vec<_>>()
    };
    let mut config = Config::from_preset(preset);
    config.extra_allowlist.extend(list("LOFANITI_ALLOWLIST"));
    config.extra_blocklist.extend(list("LOFANITI_BLOCKLIST"));
    Ok((config, name))
}

struct StopSignal {
    #[cfg(unix)]
    terminate: tokio::signal::unix::Signal,
    #[cfg(unix)]
    interrupt: tokio::signal::unix::Signal,
}

impl StopSignal {
    fn register() -> Result<Self, String> {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            Ok(Self {
                terminate: signal(SignalKind::terminate()).map_err(|e| e.to_string())?,
                interrupt: signal(SignalKind::interrupt()).map_err(|e| e.to_string())?,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {})
        }
    }

    async fn wait(&mut self) {
        #[cfg(unix)]
        {
            tokio::select! {
                _ = self.terminate.recv() => {}
                _ = self.interrupt.recv() => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}

fn is_healthy(addr: &str) -> std::io::Result<bool> {
    let addr = addr.replace("0.0.0.0:", "127.0.0.1:").replace("[::]:", "[::1]:");
    let sock = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no socket address"))?;
    let timeout = Duration::from_secs(2);
    let mut stream = TcpStream::connect_timeout(&sock, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer)?;
    Ok(answer.starts_with("HTTP/1.1 200"))
}
