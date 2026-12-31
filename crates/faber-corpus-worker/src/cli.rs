//! Command-line parsing and entrypoint for `faber-corpus-worker`.

#[cfg(test)]
#[path = "cli_test.rs"]
mod tests;

use crate::checker::{build_checkers, probe_capabilities};
use crate::worker::{
    DEFAULT_COORD_NODE_ID, TlsOptions, WorkerConnectConfig, run_target_worker_with_link_timeout,
};
use clap::Parser;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

const DEFAULT_MAX_INFLIGHT_BYTES: usize = 64 * 1024 * 1024;

/// Standalone `FCH1` corpus target worker joining a remote coordinator over `faber:mesh`.
#[derive(Clone, Debug, Parser)]
#[command(name = "faber-corpus-worker", version, about)]
pub struct Cli {
    /// Coordinator endpoint (`unix://...`, `tcp://...`, `tls://...`, `wss://...`, `ws://...`).
    #[arg(long)]
    pub connect: Option<String>,

    /// Local listener endpoint for this worker node.
    #[arg(long, default_value = "tcp://127.0.0.1:0")]
    pub listen: String,

    /// Worker identifier advertised as `corpus:w/<worker-id>`.
    #[arg(long)]
    pub worker_id: Option<String>,

    /// Mesh node ID (`< coord-node-id` for `unix://`, `tcp://`, and `tls://` dials).
    #[arg(long, default_value_t = 1)]
    pub node_id: u16,

    /// Coordinator mesh node ID.
    #[arg(long, default_value_t = DEFAULT_COORD_NODE_ID)]
    pub coord_node_id: u16,

    /// Comma-separated target filter (default: advertise all installed toolchains).
    #[arg(long)]
    pub targets: Option<String>,

    /// Maximum concurrent check-tier jobs executed on this worker.
    #[arg(long)]
    pub slots: Option<usize>,

    /// Maximum total in-flight payload bytes buffered on this worker.
    #[arg(long, default_value_t = DEFAULT_MAX_INFLIGHT_BYTES)]
    pub max_inflight_bytes: usize,

    /// PEM path or raw PEM text for TLS CA trust store.
    #[arg(long)]
    pub tls_ca: Option<String>,

    /// PEM path or raw PEM text for TLS client/server certificate.
    #[arg(long)]
    pub tls_cert: Option<String>,

    /// PEM path or raw PEM text for TLS client/server private key.
    #[arg(long)]
    pub tls_key: Option<String>,

    /// TLS SNI server name override.
    #[arg(long)]
    pub tls_server_name: Option<String>,

    /// Expected SHA-256 hex digest of peer leaf certificate (repeatable).
    #[arg(long = "tls-pinned-peer")]
    pub tls_pinned_peers: Vec<String>,

    /// Custom HTTP Upgrade header for `ws://` / `wss://` (`KEY=VALUE` or `KEY: VALUE`).
    #[arg(long = "ws-header")]
    pub ws_headers: Vec<String>,

    /// Maximum reconnect attempts after transient link drops.
    #[arg(long, default_value_t = 5)]
    pub max_reconnect_attempts: u32,

    /// Initial exponential backoff delay in milliseconds between reconnect attempts.
    #[arg(long, default_value_t = 100)]
    pub reconnect_base_ms: u64,

    /// Maximum exponential backoff delay in milliseconds between reconnect attempts.
    #[arg(long, default_value_t = 5_000)]
    pub reconnect_max_ms: u64,

    /// Timeout in milliseconds waiting for coordinator route or registration ack.
    #[arg(long, default_value_t = 5_000)]
    pub link_timeout_ms: u64,

    /// Probe installed toolchains, print JSON capabilities, and exit.
    #[arg(long, default_value_t = false)]
    pub probe_only: bool,
}

/// Parse a repeatable `--ws-header` value accepting either `KEY=VALUE` or `KEY: VALUE`.
///
/// # Errors
/// Returns an error if the separator is missing or the header name is empty.
pub fn parse_header_pair(raw: &str) -> Result<(String, String), String> {
    let pair = match (raw.find('='), raw.find(':')) {
        (Some(eq), Some(colon)) if colon < eq => raw.split_once(':'),
        (Some(_), _) => raw.split_once('='),
        (None, Some(_)) => raw.split_once(':'),
        (None, None) => None,
    };
    let Some((k, v)) = pair else {
        return Err(format!("invalid --ws-header `{raw}`: expected KEY=VALUE"));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(format!("invalid --ws-header `{raw}`: empty header name"));
    }
    Ok((key.to_owned(), v.trim().to_owned()))
}

/// Split an optional comma-separated `--targets` argument into clean target names.
pub fn parse_targets(raw: Option<&str>) -> Vec<String> {
    raw.into_iter()
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Build a [`WorkerConnectConfig`] from parsed CLI flags.
///
/// # Errors
/// Returns an error if `--connect` is missing or any header pair is malformed.
pub fn build_connect_config(cli: &Cli) -> Result<WorkerConnectConfig, String> {
    let coord_endpoint = cli
        .connect
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "--connect is required unless --probe-only is set".to_owned())?
        .to_owned();
    let mut ws_headers = BTreeMap::new();
    for raw in &cli.ws_headers {
        let (k, v) = parse_header_pair(raw)?;
        ws_headers.insert(k, v);
    }
    let tls = (cli.tls_ca.is_some()
        || cli.tls_cert.is_some()
        || cli.tls_key.is_some()
        || cli.tls_server_name.is_some()
        || !cli.tls_pinned_peers.is_empty())
    .then(|| TlsOptions {
        cert: cli.tls_cert.clone(),
        key: cli.tls_key.clone(),
        ca: cli.tls_ca.clone(),
        server_name: cli.tls_server_name.clone(),
        pinned_peers: cli.tls_pinned_peers.clone(),
    });
    let worker_id = cli
        .worker_id
        .clone()
        .unwrap_or_else(|| format!("cw-{}", std::process::id()));
    let default_slots = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    Ok(WorkerConnectConfig {
        worker_id,
        node_id: cli.node_id,
        coord_node_id: cli.coord_node_id,
        coord_endpoint,
        listen_endpoint: cli.listen.clone(),
        slots: cli.slots.unwrap_or(default_slots),
        max_inflight_bytes: cli.max_inflight_bytes,
        tls,
        ws_headers,
        max_reconnect_attempts: cli.max_reconnect_attempts,
        reconnect_base_delay: Duration::from_millis(cli.reconnect_base_ms),
        reconnect_max_delay: Duration::from_millis(cli.reconnect_max_ms),
    })
}

/// Execute the CLI workflow.
///
/// # Errors
/// Returns an error if arguments, capability probing, or worker execution fails.
pub fn run_cli(cli: &Cli) -> Result<(), String> {
    let selected = parse_targets(cli.targets.as_deref());
    if cli.probe_only {
        let caps = probe_capabilities(&selected)?;
        let json = serde_json::to_string_pretty(&caps)
            .map_err(|e| format!("serialize capabilities: {e}"))?;
        println!("{json}");
        return Ok(());
    }
    let cfg = build_connect_config(cli)?;
    let checkers = build_checkers(&selected)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let stats = run_target_worker_with_link_timeout(
        cfg,
        checkers,
        cancel,
        Duration::from_millis(cli.link_timeout_ms),
    )?;
    if stats.advertised_targets.is_empty() {
        return Err("no installed target toolchains matched selection".to_owned());
    }
    Ok(())
}
