//! Public types shared by [`crate::worker`] and [`crate::worker_pool`].

use crate::protocol::{TargetCapability, TargetJobRequest, TargetJobResponse};
use std::collections::BTreeMap;
use std::time::Duration;

/// Target-specific check-tier implementation hosted by the standalone FCH1 worker loop.
pub trait TargetChecker: Send + Sync {
    /// Probe host toolchains once at startup; return empty when unavailable.
    fn capabilities(&self) -> Vec<TargetCapability>;
    /// Execute one check-tier job synchronously on a bounded worker thread.
    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse;
}

/// Optional TLS 1.3 / mTLS settings passed to `faber:mesh` endpoints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TlsOptions {
    pub cert: Option<String>,
    pub key: Option<String>,
    pub ca: Option<String>,
    pub server_name: Option<String>,
    pub pinned_peers: Vec<String>,
}

/// Configuration for running an FCH1 target worker over a `faber:mesh` link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerConnectConfig {
    pub worker_id: String,
    /// Must be `< coord_node_id` for `unix://`, `tcp://`, and `tls://` outbound dials.
    pub node_id: u16,
    pub coord_node_id: u16,
    pub coord_endpoint: String,
    pub listen_endpoint: String,
    pub slots: usize,
    pub max_inflight_bytes: usize,
    pub tls: Option<TlsOptions>,
    pub ws_headers: BTreeMap<String, String>,
    pub max_reconnect_attempts: u32,
    pub reconnect_base_delay: Duration,
    pub reconnect_max_delay: Duration,
}

/// Summary counters returned when [`crate::worker::run_target_worker`] shuts down cleanly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerStats {
    pub jobs_completed: u64,
    pub jobs_failed: u64,
    pub jobs_timed_out: u64,
    pub jobs_rejected: u64,
    pub registrations: u64,
    pub reconnects: u64,
    pub drain_sent: bool,
    pub advertised_targets: Vec<String>,
    pub bound_addr: String,
}
