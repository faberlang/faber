//! Ephemeral mTLS rendezvous bootstrap (`--cluster env` and `faber worker --join`).
//!
//! Synthesizes validated in-memory `ClusterConfig` and `ClusterWorkerConfig` topologies from
//! standard multi-node rendezvous environment variables (`MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK`,
//! `NUM_NODES`) and an explicit `--token-file <path>` bootstrap secret without writing any
//! private keys to disk.

use super::client::{ClusterConfig, ColocatedWorkerGuard};
use super::config::{
    ClusterWorkerConfig, IdentityFiles, MemberConfig, PartitionConfig, WorkerDeviceKind,
    executable_digest,
};
use super::worker::{probe_local_partitions, run_worker_with_listener};
use radix_device_cluster as wire;
use std::collections::BTreeSet;
use std::io::Read as _;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs as _};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};
use wire::bootstrap::{
    BOOTSTRAP_PROTOCOL_VERSION, BootstrapAssignment, BootstrapMember, BootstrapToken, Challenge,
    EphemeralPki, JoinPartitionSpec, JoinReply, JoinRequest, authenticate_join_request,
    fill_random, open_join_reply, read_frame, receive_join_reply, receive_join_request,
    seal_join_reply, verify_join_request, write_frame,
};
use wire::{Credentials, WorkerId};

const DEFAULT_JOIN_TIMEOUT_MS: u64 = 60_000;
const MIN_JOIN_TIMEOUT_MS: u64 = 1_000;
const MAX_JOIN_TIMEOUT_MS: u64 = 600_000;
pub(super) const DEFAULT_WORKER_TIMEOUT_MS: u64 = 30_000;
const MAX_TOKEN_FILE_BYTES: u64 = 4096;

/// Load the shared cluster bootstrap token from `--token-file`, failing closed if absent,
/// overly permissive on Unix, oversized (> 4 KiB), non-UTF-8, or empty.
///
/// # Errors
/// Returns a redacted error string without printing secret material.
pub fn load_bootstrap_token(token_file: Option<&Path>) -> Result<BootstrapToken, String> {
    let path = token_file
        .ok_or_else(|| "missing cluster bootstrap secret: pass `--token-file <path>`".to_owned())?;
    let file = std::fs::File::open(path)
        .map_err(|err| format!("cluster token file `{}`: {err}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|err| format!("cluster token file `{}`: {err}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = metadata.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(format!(
                "cluster token file `{}` has overly broad permissions ({mode:04o}); restrict to owner-only (chmod 600)",
                path.display()
            ));
        }
    }
    if metadata.len() > MAX_TOKEN_FILE_BYTES {
        return Err(format!(
            "cluster token file `{}` exceeds maximum size of {MAX_TOKEN_FILE_BYTES} bytes",
            path.display()
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_TOKEN_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("cluster token file `{}`: {err}", path.display()))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_TOKEN_FILE_BYTES {
        return Err(format!(
            "cluster token file `{}` exceeds maximum size of {MAX_TOKEN_FILE_BYTES} bytes",
            path.display()
        ));
    }
    let raw = String::from_utf8(bytes)
        .map_err(|_| format!("cluster token file `{}` is not valid UTF-8", path.display()))?;
    BootstrapToken::new(&raw)
        .map_err(|err| format!("cluster token file `{}`: {err}", path.display()))
}

fn strip_ipv6_brackets(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host)
}

pub(super) fn format_host_port(host: &str, port: u16) -> String {
    if host.starts_with('[') && host.ends_with(']') {
        format!("{host}:{port}")
    } else if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn parse_advertise_addr(raw: &str) -> Result<(IpAddr, Option<u16>), String> {
    let trimmed = raw.trim();
    let parsed = if let Ok(addr) = trimmed.parse::<SocketAddr>() {
        (addr.ip(), Some(addr.port()))
    } else if let Ok(ip) = strip_ipv6_brackets(trimmed).parse::<IpAddr>() {
        (ip, None)
    } else {
        return Err(format!(
            "invalid `--advertise-addr` `{trimmed}` (expected `<ip:port>` or `<ip>`)"
        ));
    };
    if parsed.0.is_unspecified() {
        return Err(format!(
            "`--advertise-addr` `{trimmed}` must be a routable address, not unspecified (`{}`)",
            parsed.0
        ));
    }
    Ok(parsed)
}

fn resolve_node0_endpoint_config(
    master_ip: IpAddr,
    master_port: u16,
    num_nodes: u32,
    worker_port: Option<u16>,
    advertise_addr: Option<&str>,
) -> Result<(IpAddr, u16, bool), String> {
    let advertise = match advertise_addr.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(parse_advertise_addr(raw)?),
        None => None,
    };
    let (advertise_ip, advertise_port, advertise_overridden) = match advertise {
        Some((ip, port)) => (ip, port, true),
        None => (master_ip, None, false),
    };
    let node0_port = match (advertise_port, worker_port) {
        (Some(adv_port), Some(wp)) if adv_port != 0 && wp != 0 && adv_port != wp => {
            return Err(format!(
                "`--worker-port {wp}` conflicts with port `{adv_port}` in `--advertise-addr`"
            ));
        }
        (Some(adv_port), _) if adv_port != 0 => adv_port,
        (_, Some(wp)) => wp,
        _ => 0,
    };
    if num_nodes > 1 && node0_port == master_port && advertise_ip == master_ip {
        return Err(format!(
            "Node 0 worker port `{node0_port}` cannot equal MASTER_PORT `{master_port}` on `{advertise_ip}`"
        ));
    }
    Ok((advertise_ip, node0_port, advertise_overridden))
}

pub(super) fn resolve_join_timeout(explicit_ms: Option<u64>) -> Result<Duration, String> {
    let ms = explicit_ms.unwrap_or(DEFAULT_JOIN_TIMEOUT_MS);
    if !(MIN_JOIN_TIMEOUT_MS..=MAX_JOIN_TIMEOUT_MS).contains(&ms) {
        return Err(format!(
            "`--join-timeout-ms` must be in {MIN_JOIN_TIMEOUT_MS}..={MAX_JOIN_TIMEOUT_MS}"
        ));
    }
    Ok(Duration::from_millis(ms))
}

pub(super) fn resolve_host_ip(host: &str, port: u16) -> Result<IpAddr, String> {
    let unbracketed = strip_ipv6_brackets(host);
    if let Ok(ip) = unbracketed.parse::<IpAddr>() {
        return Ok(ip);
    }
    let mut resolved = (unbracketed, port)
        .to_socket_addrs()
        .map_err(|err| format!("failed to resolve MASTER_ADDR `{host}`: {err}"))?;
    resolved
        .next()
        .map(|addr| addr.ip())
        .ok_or_else(|| format!("MASTER_ADDR `{host}` resolved to no addresses"))
}

pub(super) fn bind_with_fallback(preferred_ip: IpAddr, port: u16) -> Result<TcpListener, String> {
    let preferred = SocketAddr::new(preferred_ip, port);
    match TcpListener::bind(preferred) {
        Ok(listener) => Ok(listener),
        Err(first_err) if !preferred_ip.is_loopback() => {
            let fallback = match preferred_ip {
                IpAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port),
                IpAddr::V6(_) => SocketAddr::new(IpAddr::V6(std::net::Ipv6Addr::UNSPECIFIED), port),
            };
            TcpListener::bind(fallback).map_err(|fallback_err| {
                format!(
                    "bind `{preferred}` failed ({first_err}); fallback `{fallback}` failed ({fallback_err})"
                )
            })
        }
        Err(err) => Err(format!("bind `{preferred}` failed: {err}")),
    }
}

pub(super) fn san_entries_for_endpoint(
    endpoint: SocketAddr,
    server_name: Option<&str>,
) -> Vec<String> {
    let mut entries = vec![endpoint.ip().to_string()];
    if let Some(name) = server_name
        && !name.is_empty()
        && !entries.iter().any(|existing| existing == name)
    {
        entries.push(name.to_owned());
    }
    if endpoint.ip().is_loopback() && !entries.iter().any(|existing| existing == "localhost") {
        entries.push("localhost".to_owned());
    }
    entries
}

/// CLI options forwarded into Node 0's `--cluster env` rendezvous bootstrap.
#[derive(Debug, Clone, Default)]
pub struct EnvBootstrapOptions {
    pub cli_device: Option<String>,
    pub cluster_device: Option<String>,
    pub cluster_mesh: Option<String>,
    pub local_partitions: Option<u32>,
    pub expected_partitions: Option<usize>,
    pub token_file: Option<PathBuf>,
    pub join_timeout_ms: Option<u64>,
    pub partition_budget_bytes: Option<u64>,
    pub worker_port: Option<u16>,
    pub advertise_addr: Option<String>,
}

/// Validated Node 0 rendezvous configuration parsed from environment variables before binding.
#[derive(Debug)]
pub struct EnvRendezvousSpec {
    pub master_addr: String,
    pub master_port: u16,
    pub master_ip: IpAddr,
    pub node0_advertise_ip: IpAddr,
    pub node0_worker_port: u16,
    pub node0_advertise_overridden: bool,
    pub num_nodes: u32,
    pub device: WorkerDeviceKind,
    pub local_partitions: Option<u32>,
    pub expected_partitions: Option<usize>,
    pub partition_budget_bytes: Option<u64>,
    pub token: BootstrapToken,
    pub join_timeout: Duration,
    pub allow_non_loopback: bool,
}

impl EnvRendezvousSpec {
    /// Parse and validate Node 0's `--cluster env` contract without opening any sockets.
    ///
    /// # Errors
    /// Returns descriptive errors for missing/invalid env vars, nonzero `NODE_RANK`, missing
    /// bootstrap secret, or device conflicts.
    pub fn from_env(options: &EnvBootstrapOptions) -> Result<Self, String> {
        let master_addr = std::env::var("MASTER_ADDR")
            .map_err(|_| "missing MASTER_ADDR for `--cluster env`".to_owned())?;
        let master_addr = master_addr.trim().to_owned();
        if master_addr.is_empty() {
            return Err("MASTER_ADDR must be non-empty for `--cluster env`".to_owned());
        }
        let master_port_raw = std::env::var("MASTER_PORT")
            .map_err(|_| "missing MASTER_PORT for `--cluster env`".to_owned())?;
        let master_port = master_port_raw
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("invalid MASTER_PORT `{master_port_raw}`"))?;
        if master_port == 0 {
            return Err("MASTER_PORT must be nonzero for `--cluster env`".to_owned());
        }
        let node_rank_raw = std::env::var("NODE_RANK")
            .map_err(|_| "missing NODE_RANK for `--cluster env`".to_owned())?;
        let node_rank = node_rank_raw
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid NODE_RANK `{node_rank_raw}`"))?;
        let num_nodes_raw = std::env::var("NUM_NODES")
            .map_err(|_| "missing NUM_NODES for `--cluster env`".to_owned())?;
        let num_nodes = num_nodes_raw
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid NUM_NODES `{num_nodes_raw}`"))?;
        if num_nodes == 0 {
            return Err("NUM_NODES must be at least 1 for `--cluster env`".to_owned());
        }
        if node_rank >= num_nodes {
            return Err(format!(
                "NODE_RANK {node_rank} must be less than NUM_NODES {num_nodes}"
            ));
        }
        if node_rank != 0 {
            let join_hint = format_host_port(&master_addr, master_port);
            return Err(format!(
                "NODE_RANK={node_rank} cannot run coordinator `--cluster env`; run `faber worker --join {join_hint}` on non-zero ranks"
            ));
        }
        let cli_device = match options.cli_device.as_deref() {
            Some("auto") | None => None,
            Some(raw) => Some(WorkerDeviceKind::parse(raw)?),
        };
        let device = match options.cluster_device.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                let parsed = WorkerDeviceKind::parse(raw)?;
                if let Some(cli) = cli_device
                    && cli.wire_device_class() != parsed.wire_device_class()
                {
                    return Err(format!(
                        "`--device {}` conflicts with `--cluster-device {}`",
                        cli.as_str(),
                        parsed.as_str()
                    ));
                }
                parsed
            }
            _ => cli_device.unwrap_or(WorkerDeviceKind::Cuda),
        };
        if matches!(options.partition_budget_bytes, Some(0)) {
            return Err("`--partition-budget-bytes` must be nonzero".to_owned());
        }
        if let Some(expected) = options.expected_partitions {
            if expected == 0 {
                return Err("`--partitions` must be nonzero".to_owned());
            }
            let min_total = usize::try_from(num_nodes).unwrap_or(usize::MAX);
            if expected < min_total {
                return Err(format!(
                    "`--partitions {expected}` does not match cluster topology: NUM_NODES={num_nodes} requires at least {num_nodes} partition(s)"
                ));
            }
            if let Some(local) = options.local_partitions {
                let min_with_local = usize::try_from(local)
                    .unwrap_or(usize::MAX)
                    .saturating_add(min_total.saturating_sub(1));
                if expected < min_with_local {
                    return Err(format!(
                        "`--partitions {expected}` does not match cluster topology: `--local-partitions {local}` with NUM_NODES={num_nodes} requires at least {min_with_local} partition(s)"
                    ));
                }
            }
        }
        let token = load_bootstrap_token(options.token_file.as_deref())?;
        let join_timeout = resolve_join_timeout(options.join_timeout_ms)?;
        let master_ip = resolve_host_ip(&master_addr, master_port)?;
        if master_ip.is_unspecified() {
            return Err(format!(
                "MASTER_ADDR `{master_addr}` must be a routable address, not unspecified (`{master_ip}`)"
            ));
        }
        let (node0_advertise_ip, node0_worker_port, node0_advertise_overridden) =
            resolve_node0_endpoint_config(
                master_ip,
                master_port,
                num_nodes,
                options.worker_port,
                options.advertise_addr.as_deref(),
            )?;
        let allow_non_loopback = !master_ip.is_loopback();
        Ok(Self {
            master_addr,
            master_port,
            master_ip,
            node0_advertise_ip,
            node0_worker_port,
            node0_advertise_overridden,
            num_nodes,
            device,
            local_partitions: options.local_partitions,
            expected_partitions: options.expected_partitions,
            partition_budget_bytes: options.partition_budget_bytes,
            token,
            join_timeout,
            allow_non_loopback,
        })
    }

    /// Execute ephemeral PKI generation, rendezvous with `NUM_NODES - 1` remote workers,
    /// start Node 0's co-located worker thread, and synthesize a validated `ClusterConfig`.
    ///
    /// # Errors
    /// Returns errors on device probe, socket bind, authentication/protocol rejection,
    /// rendezvous timeout, or topology validation failure.
    pub fn bootstrap(self) -> Result<ClusterConfig, String> {
        let build = executable_digest()?;
        let local_specs = probe_local_partitions(
            self.device,
            self.local_partitions,
            self.partition_budget_bytes,
        )?;
        let expected_remote = usize::try_from(self.num_nodes - 1)
            .map_err(|_| "NUM_NODES exceeds usize".to_owned())?;
        if let Some(expected) = self.expected_partitions {
            if expected_remote == 0 && local_specs.len() != expected {
                return Err(format!(
                    "`--partitions {expected}` does not match cluster topology partition count {}",
                    local_specs.len()
                ));
            }
            if local_specs.len().saturating_add(expected_remote) > expected {
                return Err(format!(
                    "`--partitions {expected}` does not match cluster topology: node 0 has {} partition(s) and expects {expected_remote} remote node(s)",
                    local_specs.len()
                ));
            }
        }
        let pki = EphemeralPki::generate().map_err(|err| err.to_string())?;

        // Pre-bind Node 0's co-located worker listener before rendezvous so its endpoint is fixed.
        let local_tcp = bind_with_fallback(self.node0_advertise_ip, self.node0_worker_port)?;
        let local_bound = local_tcp
            .local_addr()
            .map_err(|err| format!("node 0 worker local_addr: {err}"))?;
        let node0_endpoint = SocketAddr::new(self.node0_advertise_ip, local_bound.port());
        let node0_allow_non_loopback = !local_bound.ip().is_loopback()
            || !self.node0_advertise_ip.is_loopback()
            || self.allow_non_loopback;
        let node0_listener = wire::Listener::from_tcp(local_tcp, node0_allow_non_loopback)
            .map_err(|err| format!("node 0 worker listener: {err}"))?;

        let node0_server_name = if !self.node0_advertise_overridden
            && strip_ipv6_brackets(&self.master_addr)
                .parse::<IpAddr>()
                .is_err()
        {
            Some(self.master_addr.clone())
        } else {
            None
        };
        let node0_sans = san_entries_for_endpoint(node0_endpoint, node0_server_name.as_deref());
        let (node0_creds, node0_digest, node0_incarnation) = pki
            .issue_worker(WorkerId(1), &node0_sans)
            .map_err(|err| err.to_string())?;

        struct PendingJoiner {
            stream: TcpStream,
            nonce: [u8; 32],
            req: JoinRequest,
            endpoint: SocketAddr,
            worker_id: Option<WorkerId>,
        }

        let mut pending: Vec<PendingJoiner> = Vec::with_capacity(expected_remote);
        let mut claimed_workers: BTreeSet<WorkerId> = BTreeSet::new();
        claimed_workers.insert(WorkerId(1));
        let mut claimed_endpoints: BTreeSet<SocketAddr> = BTreeSet::new();
        claimed_endpoints.insert(node0_endpoint);

        if expected_remote > 0 {
            let rdv_listener = bind_with_fallback(self.master_ip, self.master_port)?;
            rdv_listener
                .set_nonblocking(true)
                .map_err(|err| format!("rendezvous nonblocking: {err}"))?;
            let deadline = Instant::now() + self.join_timeout;
            let max_in_flight = expected_remote.clamp(4, 128);
            let in_flight = Arc::new(AtomicUsize::new(0));
            let (tx, rx) = mpsc::channel::<(TcpStream, [u8; 32], JoinRequest)>();

            struct HandshakePermit(Arc<AtomicUsize>);
            impl Drop for HandshakePermit {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }

            let validate_and_record =
                |mut stream: TcpStream,
                 nonce: [u8; 32],
                 req: JoinRequest,
                 pending: &mut Vec<PendingJoiner>,
                 claimed_endpoints: &mut BTreeSet<SocketAddr>,
                 claimed_workers: &mut BTreeSet<WorkerId>| {
                    let validation: Result<(SocketAddr, Option<WorkerId>), String> =
                        (|| {
                            if req.build != build {
                                return Err("worker executable digest does not match coordinator"
                                    .to_owned());
                            }
                            if req.device != self.device.wire_device_class()
                                || req.device_variant != self.device.as_str()
                            {
                                return Err(format!(
                                    "worker device `{}` does not match coordinator `{}`",
                                    req.device_variant,
                                    self.device.as_str()
                                ));
                            }
                            if req.partitions.is_empty() {
                                return Err("worker reported zero partitions".to_owned());
                            }
                            let endpoint: SocketAddr = req
                                .worker_endpoint
                                .parse()
                                .map_err(|_| "invalid worker endpoint socket address".to_owned())?;
                            if endpoint.ip().is_unspecified() {
                                return Err(
                                    "worker endpoint must be a routable address, not unspecified"
                                        .to_owned(),
                                );
                            }
                            if endpoint.port() == 0 {
                                return Err("worker endpoint port must be nonzero".to_owned());
                            }
                            if claimed_endpoints.contains(&endpoint) {
                                return Err(format!("duplicate worker endpoint `{endpoint}`"));
                            }
                            let assigned = if let Some(rank) = req.node_rank {
                                if rank == 0 || rank >= self.num_nodes {
                                    return Err(format!(
                                        "worker NODE_RANK {rank} out of valid range 1..{}",
                                        self.num_nodes
                                    ));
                                }
                                let wid = WorkerId(u64::from(rank) + 1);
                                if claimed_workers.contains(&wid) {
                                    return Err(format!("duplicate worker NODE_RANK {rank}"));
                                }
                                Some(wid)
                            } else {
                                None
                            };
                            Ok((endpoint, assigned))
                        })();
                    match validation {
                        Ok((endpoint, assigned)) => {
                            claimed_endpoints.insert(endpoint);
                            if let Some(wid) = assigned {
                                claimed_workers.insert(wid);
                            }
                            pending.push(PendingJoiner {
                                stream,
                                nonce,
                                req,
                                endpoint,
                                worker_id: assigned,
                            });
                        }
                        Err(reason) => {
                            if let Ok(sealed) =
                                seal_join_reply(&JoinReply::Rejected(reason), &nonce, &self.token)
                            {
                                drop(write_frame(&mut stream, &sealed, Duration::from_secs(2)));
                            }
                        }
                    }
                };

            while pending.len() < expected_remote {
                let now = Instant::now();
                if now >= deadline {
                    let joined_count = pending.len();
                    for mut joiner in pending.drain(..) {
                        if let Ok(sealed) = seal_join_reply(
                            &JoinReply::Rejected(
                                "rendezvous timed out waiting for all cluster nodes".to_owned(),
                            ),
                            &joiner.nonce,
                            &self.token,
                        ) {
                            drop(write_frame(
                                &mut joiner.stream,
                                &sealed,
                                Duration::from_secs(2),
                            ));
                        }
                    }
                    return Err(format!(
                        "cluster rendezvous timed out after {} ms waiting for {expected_remote} remote worker(s); {joined_count} joined",
                        self.join_timeout.as_millis(),
                    ));
                }

                // Drain authenticated join requests completed by concurrent handshake threads.
                while pending.len() < expected_remote {
                    let Ok((stream, nonce, req)) = rx.try_recv() else {
                        break;
                    };
                    validate_and_record(
                        stream,
                        nonce,
                        req,
                        &mut pending,
                        &mut claimed_endpoints,
                        &mut claimed_workers,
                    );
                }
                if pending.len() >= expected_remote {
                    break;
                }

                // Accept up to available permit slots without ever accepting and dropping
                // a legitimate worker socket when the in-flight pool is saturated.
                let mut accepted_any = false;
                while in_flight.load(Ordering::Acquire) < max_in_flight {
                    match rdv_listener.accept() {
                        Ok((mut stream, _peer)) => {
                            accepted_any = true;
                            in_flight.fetch_add(1, Ordering::AcqRel);
                            let permit = HandshakePermit(in_flight.clone());
                            let token = self.token.clone();
                            let tx_clone = tx.clone();
                            let io_budget = deadline
                                .saturating_duration_since(Instant::now())
                                .min(Duration::from_secs(5));
                            drop(std::thread::spawn(move || {
                                let _permit = permit;
                                if stream.set_nonblocking(false).is_err() {
                                    return;
                                }
                                let mut nonce = [0u8; 32];
                                if fill_random(&mut nonce).is_err() {
                                    return;
                                }
                                let challenge = Challenge {
                                    protocol: BOOTSTRAP_PROTOCOL_VERSION,
                                    nonce,
                                };
                                if write_frame(&mut stream, &challenge, io_budget).is_err() {
                                    return;
                                }
                                let Ok(auth) = receive_join_request(&mut stream, io_budget) else {
                                    return;
                                };
                                let Ok(req) = verify_join_request(&auth, &nonce, &token) else {
                                    // Fail closed immediately on invalid token: never issue certs
                                    // and never reveal secret details.
                                    return;
                                };
                                drop(tx_clone.send((stream, nonce, req)));
                            }));
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            break;
                        }
                        Err(err) => {
                            return Err(format!("cluster rendezvous accept failed: {err}"));
                        }
                    }
                }

                if !accepted_any {
                    let wait_for = deadline
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(5));
                    if !wait_for.is_zero()
                        && let Ok((stream, nonce, req)) = rx.recv_timeout(wait_for)
                    {
                        validate_and_record(
                            stream,
                            nonce,
                            req,
                            &mut pending,
                            &mut claimed_endpoints,
                            &mut claimed_workers,
                        );
                    }
                }
            }
            // Rendezvous listener closes immediately on drop here.
            drop(rdv_listener);
        }

        // Validate total partition count against `--partitions` BEFORE sending assignments so
        // mismatched topologies reject waiting workers cleanly instead of stranding them.
        if let Some(expected) = self.expected_partitions {
            let remote_partitions: usize = pending.iter().map(|j| j.req.partitions.len()).sum();
            let total_partitions = local_specs.len().saturating_add(remote_partitions);
            if total_partitions != expected {
                let reason = format!(
                    "`--partitions {expected}` does not match cluster topology partition count {total_partitions}"
                );
                for mut joiner in pending.drain(..) {
                    if let Ok(sealed) = seal_join_reply(
                        &JoinReply::Rejected(reason.clone()),
                        &joiner.nonce,
                        &self.token,
                    ) {
                        drop(write_frame(
                            &mut joiner.stream,
                            &sealed,
                            Duration::from_secs(2),
                        ));
                    }
                }
                return Err(reason);
            }
        }

        // Assign deterministic WorkerIds (`2..=num_nodes`) to any joiner without explicit NODE_RANK.
        let mut next_free = 2u64;
        for joiner in &mut pending {
            if joiner.worker_id.is_none() {
                while claimed_workers.contains(&WorkerId(next_free)) {
                    next_free = next_free.saturating_add(1);
                }
                let wid = WorkerId(next_free);
                claimed_workers.insert(wid);
                joiner.worker_id = Some(wid);
            }
        }
        pending.sort_by_key(|j| j.worker_id.unwrap_or(WorkerId(u64::MAX)));

        // Issue ephemeral leaf credentials for every remote worker and assemble shared membership.
        struct IssuedRemote {
            joiner: PendingJoiner,
            worker_id: WorkerId,
            incarnation: wire::Incarnation,
            creds: Credentials,
            digest: wire::Digest,
            partitions: Vec<(u32, JoinPartitionSpec)>,
        }

        let mut next_part_id = 0u32;
        let mut node0_parts = Vec::with_capacity(local_specs.len());
        for spec in &local_specs {
            node0_parts.push(PartitionConfig {
                id: next_part_id,
                threads: spec.threads,
                budget_bytes: spec.budget_bytes,
                device_ordinal: spec.device_ordinal,
            });
            next_part_id = next_part_id
                .checked_add(1)
                .ok_or_else(|| "cluster global partition ID overflow".to_owned())?;
        }

        // Assign deterministic partition IDs before parallel certificate issuance.
        struct PlannedRemote {
            joiner: PendingJoiner,
            worker_id: WorkerId,
            partitions: Vec<(u32, JoinPartitionSpec)>,
        }
        let mut planned_remotes = Vec::with_capacity(pending.len());
        for joiner in pending {
            let worker_id = joiner
                .worker_id
                .ok_or_else(|| "internal error: missing assigned worker id".to_owned())?;
            let mut parts = Vec::with_capacity(joiner.req.partitions.len());
            for spec in &joiner.req.partitions {
                parts.push((next_part_id, spec.clone()));
                next_part_id = next_part_id
                    .checked_add(1)
                    .ok_or_else(|| "cluster global partition ID overflow".to_owned())?;
            }
            planned_remotes.push(PlannedRemote {
                joiner,
                worker_id,
                partitions: parts,
            });
        }

        // Issue ephemeral leaf credentials concurrently across a bounded thread pool
        // while preserving exact worker order.
        let issue_threads = planned_remotes.len().min(16).max(1);
        let planned_slots: Vec<std::sync::Mutex<Option<PlannedRemote>>> = planned_remotes
            .into_iter()
            .map(|item| std::sync::Mutex::new(Some(item)))
            .collect();
        let issued_slots: Vec<std::sync::Mutex<Option<Result<IssuedRemote, String>>>> = (0
            ..planned_slots.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let issue_cursor = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..issue_threads {
                scope.spawn(|| {
                    loop {
                        let idx = issue_cursor.fetch_add(1, Ordering::AcqRel);
                        if idx >= planned_slots.len() {
                            break;
                        }
                        let Some(planned) = planned_slots[idx]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take()
                        else {
                            continue;
                        };
                        let sans = san_entries_for_endpoint(
                            planned.joiner.endpoint,
                            planned.joiner.req.server_name.as_deref(),
                        );
                        let outcome = pki
                            .issue_worker(planned.worker_id, &sans)
                            .map_err(|err| err.to_string())
                            .map(|(creds, digest, incarnation)| IssuedRemote {
                                joiner: planned.joiner,
                                worker_id: planned.worker_id,
                                incarnation,
                                creds,
                                digest,
                                partitions: planned.partitions,
                            });
                        *issued_slots[idx]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(outcome);
                    }
                });
            }
        });
        let mut issued_remotes = Vec::with_capacity(issued_slots.len());
        for slot in issued_slots {
            let outcome = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .ok_or_else(|| "internal error: missing issued worker slot".to_owned())?;
            issued_remotes.push(outcome?);
        }

        let mut members = Vec::with_capacity(1 + 1 + issued_remotes.len());
        members.push(MemberConfig {
            worker: WorkerId(0),
            incarnation: pki.coordinator_incarnation(),
            endpoint: String::new(),
            certificate_sha256: pki.coordinator_digest(),
            server_name: None,
        });
        members.push(MemberConfig {
            worker: WorkerId(1),
            incarnation: node0_incarnation,
            endpoint: node0_endpoint.to_string(),
            certificate_sha256: node0_digest,
            server_name: node0_server_name,
        });
        for remote in &issued_remotes {
            members.push(MemberConfig {
                worker: remote.worker_id,
                incarnation: remote.incarnation,
                endpoint: remote.joiner.endpoint.to_string(),
                certificate_sha256: remote.digest,
                server_name: remote.joiner.req.server_name.clone(),
            });
        }

        let wire_members: Vec<BootstrapMember> = members
            .iter()
            .map(|m| BootstrapMember {
                worker: m.worker,
                incarnation: m.incarnation,
                endpoint: m.endpoint.clone(),
                certificate_sha256: m.certificate_sha256,
                server_name: m.server_name.clone(),
            })
            .collect();

        // Build per-worker configs and deliver AEAD-sealed assignments to every remote worker.
        let mut workers = Vec::with_capacity(1 + issued_remotes.len());
        let node0_worker_cfg = ClusterWorkerConfig {
            job: pki.job(),
            session: pki.session(),
            worker: WorkerId(1),
            incarnation: node0_incarnation,
            endpoint: node0_endpoint.to_string(),
            device: self.device,
            partitions: node0_parts,
            identity: IdentityFiles::from_credentials(node0_creds),
            members: members.clone(),
            allow_non_loopback: node0_allow_non_loopback,
            timeout_ms: DEFAULT_WORKER_TIMEOUT_MS,
        };
        workers.push(node0_worker_cfg.clone());

        // Deliver AEAD-sealed assignments concurrently across a bounded thread pool so
        // large clusters do not stall serially shipping membership tables.
        let send_threads = issued_remotes.len().min(16).max(1);
        let send_slots: Vec<std::sync::Mutex<Option<IssuedRemote>>> = issued_remotes
            .into_iter()
            .map(|item| std::sync::Mutex::new(Some(item)))
            .collect();
        let config_slots: Vec<std::sync::Mutex<Option<Result<ClusterWorkerConfig, String>>>> = (0
            ..send_slots.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let send_cursor = AtomicUsize::new(0);
        let job_id = pki.job();
        let session_id = pki.session();
        let device_kind = self.device;
        let token_ref = &self.token;
        let wire_members_ref = &wire_members;
        let members_ref = &members;
        std::thread::scope(|scope| {
            for _ in 0..send_threads {
                scope.spawn(|| {
                    loop {
                        let idx = send_cursor.fetch_add(1, Ordering::AcqRel);
                        if idx >= send_slots.len() {
                            break;
                        }
                        let Some(mut remote) = send_slots[idx]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take()
                        else {
                            continue;
                        };
                        let outcome: Result<ClusterWorkerConfig, String> =
                            (|| {
                                let allow_non_loopback = !remote.joiner.endpoint.ip().is_loopback();
                                let cert_der =
                                    remote.creds.certificate_chain.first().cloned().ok_or_else(
                                        || "missing issued worker certificate".to_owned(),
                                    )?;
                                let ca_der =
                                    remote.creds.trust_roots.first().cloned().ok_or_else(|| {
                                        "missing issued CA certificate".to_owned()
                                    })?;
                                let assignment = BootstrapAssignment {
                                    job: job_id,
                                    session: session_id,
                                    worker: remote.worker_id,
                                    incarnation: remote.incarnation,
                                    endpoint: remote.joiner.endpoint.to_string(),
                                    device_variant: device_kind.as_str().to_owned(),
                                    partitions: remote.partitions.clone(),
                                    certificate_der: cert_der,
                                    private_key_der: remote.creds.private_key_der.clone(),
                                    ca_der,
                                    members: wire_members_ref.clone(),
                                    allow_non_loopback,
                                    timeout_ms: DEFAULT_WORKER_TIMEOUT_MS,
                                };
                                let sealed = seal_join_reply(
                                    &JoinReply::Assigned(assignment),
                                    &remote.joiner.nonce,
                                    token_ref,
                                )
                                .map_err(|err| err.to_string())?;
                                write_frame(
                                    &mut remote.joiner.stream,
                                    &sealed,
                                    Duration::from_secs(15),
                                )
                                .map_err(|err| {
                                    format!(
                                        "failed to send assignment to worker {}: {err}",
                                        remote.worker_id.0
                                    )
                                })?;
                                let part_configs = remote
                                    .partitions
                                    .into_iter()
                                    .map(|(id, spec)| PartitionConfig {
                                        id,
                                        threads: spec.threads,
                                        budget_bytes: spec.budget_bytes,
                                        device_ordinal: spec.device_ordinal,
                                    })
                                    .collect();
                                Ok(ClusterWorkerConfig {
                                    job: job_id,
                                    session: session_id,
                                    worker: remote.worker_id,
                                    incarnation: remote.incarnation,
                                    endpoint: remote.joiner.endpoint.to_string(),
                                    device: device_kind,
                                    partitions: part_configs,
                                    identity: IdentityFiles::from_credentials(remote.creds),
                                    members: members_ref.clone(),
                                    allow_non_loopback,
                                    timeout_ms: DEFAULT_WORKER_TIMEOUT_MS,
                                })
                            })();
                        *config_slots[idx]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(outcome);
                    }
                });
            }
        });
        for slot in config_slots {
            let outcome = slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .ok_or_else(|| "internal error: missing worker assignment result".to_owned())?;
            workers.push(outcome?);
        }

        // Start Node 0's co-located worker on a background thread using its pre-bound listener.
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let thread_cfg = node0_worker_cfg;
        let handle = std::thread::Builder::new()
            .name("faber-node0-worker".to_owned())
            .spawn(move || {
                run_worker_with_listener(&thread_cfg, Some(node0_listener), Some(thread_stop), None)
            })
            .map_err(|err| format!("failed to spawn co-located node 0 worker: {err}"))?;
        let guard = Arc::new(ColocatedWorkerGuard::new(stop, handle));

        let mut cluster = ClusterConfig {
            coordinator: IdentityFiles::from_credentials(pki.coordinator_credentials().clone()),
            workers,
            spawn_local: false,
            local: false,
            colocated_worker: Some(guard),
        };
        cluster.validate_and_sort()?;
        Ok(cluster)
    }
}

/// CLI options for `faber worker --join <host:port>`.
#[derive(Debug, Clone)]
pub struct WorkerJoinOptions {
    pub join: String,
    pub device: String,
    pub bind: Option<String>,
    pub token_file: Option<PathBuf>,
    pub local_partitions: Option<u32>,
    pub join_timeout_ms: Option<u64>,
    pub partition_budget_bytes: Option<u64>,
}

fn parse_optional_worker_node_rank() -> Result<Option<u32>, String> {
    match std::env::var("NODE_RANK") {
        Ok(raw) if !raw.trim().is_empty() => {
            let rank = raw
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid NODE_RANK `{raw}`"))?;
            if rank == 0 {
                return Err(
                    "NODE_RANK=0 is reserved for the coordinator; remote `worker --join` ranks must be >= 1"
                        .to_owned(),
                );
            }
            Ok(Some(rank))
        }
        _ => Ok(None),
    }
}

pub(super) fn bind_worker_listener(
    explicit_bind: Option<&str>,
    routed_local_ip: IpAddr,
) -> Result<(TcpListener, SocketAddr, bool, Option<String>), String> {
    let listener = if let Some(raw) = explicit_bind {
        let trimmed = raw.trim();
        if let Ok(addr) = trimmed.parse::<SocketAddr>() {
            TcpListener::bind(addr)
                .map_err(|err| format!("worker --bind `{addr}` failed: {err}"))?
        } else if let Ok(ip) = strip_ipv6_brackets(trimmed).parse::<IpAddr>() {
            let addr = SocketAddr::new(ip, 0);
            TcpListener::bind(addr)
                .map_err(|err| format!("worker --bind `{addr}` failed: {err}"))?
        } else {
            return Err(format!(
                "invalid `--bind` address `{trimmed}` (expected `<ip:port>` or `<ip>`)"
            ));
        }
    } else {
        let addr = SocketAddr::new(routed_local_ip, 0);
        TcpListener::bind(addr).map_err(|err| format!("worker bind `{addr}` failed: {err}"))?
    };
    let bound = listener
        .local_addr()
        .map_err(|err| format!("worker local_addr: {err}"))?;
    // Never advertise an unspecified wildcard address (`0.0.0.0` / `::`) to peers;
    // pair a wildcard listener with the OS-routed local IP facing the coordinator.
    let advertised = if bound.ip().is_unspecified() {
        if routed_local_ip.is_unspecified() {
            return Err(
                "cannot advertise an unspecified worker endpoint; pass a routable IP via `--bind`"
                    .to_owned(),
            );
        }
        if bound.is_ipv4() != routed_local_ip.is_ipv4() {
            return Err(format!(
                "worker `--bind` address family (`{bound}`) does not match routed local IP family (`{routed_local_ip}`)"
            ));
        }
        SocketAddr::new(routed_local_ip, bound.port())
    } else {
        bound
    };
    let listener_allows_non_loopback = !bound.ip().is_loopback();
    Ok((listener, advertised, listener_allows_non_loopback, None))
}

fn is_retryable_rendezvous_io(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::ConnectionRefused
            | std::io::ErrorKind::TimedOut
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::UnexpectedEof
            | std::io::ErrorKind::WouldBlock
            | std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::AddrNotAvailable
    )
}

fn rendezvous_retry_delay(attempt: u32, deadline: Instant) -> Duration {
    let jitter = u64::from(
        std::process::id()
            .wrapping_mul(31)
            .wrapping_add(attempt.wrapping_mul(17))
            % 64,
    );
    let base = 20u64.saturating_mul(1u64 << attempt.min(3));
    Duration::from_millis(base.saturating_add(jitter))
        .min(deadline.saturating_duration_since(Instant::now()))
}

fn connect_rendezvous(master: &str, deadline: Instant) -> Result<TcpStream, String> {
    let mut attempt = 0u32;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(format!(
                "timed out connecting to coordinator rendezvous `{master}`"
            ));
        }
        let addrs: Vec<SocketAddr> = master
            .to_socket_addrs()
            .map_err(|err| format!("invalid `--join` address `{master}`: {err}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!(
                "`--join` address `{master}` resolved to no sockets"
            ));
        }
        let mut last_err = None;
        for addr in addrs {
            let attempt_timeout = remaining.min(Duration::from_secs(2));
            match TcpStream::connect_timeout(&addr, attempt_timeout) {
                Ok(stream) => return Ok(stream),
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }
        if let Some(err) = last_err {
            if !is_retryable_rendezvous_io(&err) || Instant::now() >= deadline {
                return Err(format!(
                    "failed to connect to coordinator rendezvous `{master}`: {err}"
                ));
            }
            let delay = rendezvous_retry_delay(attempt, deadline);
            attempt = attempt.saturating_add(1);
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
    }
}

/// Join a Node 0 ephemeral rendezvous listener, receive signed mTLS credentials in memory,
/// and serve authenticated cluster work until coordinator shutdown.
///
/// # Errors
/// Returns setup, auth, rejection, timeout, or worker service errors as strings.
pub fn run_worker_join(opts: &WorkerJoinOptions) -> Result<(), String> {
    let token = load_bootstrap_token(opts.token_file.as_deref())?;
    let device = WorkerDeviceKind::parse(&opts.device)?;
    let partitions =
        probe_local_partitions(device, opts.local_partitions, opts.partition_budget_bytes)?;
    let node_rank = parse_optional_worker_node_rank()?;
    let join_timeout = resolve_join_timeout(opts.join_timeout_ms)?;
    let build = executable_digest()?;

    let deadline = Instant::now() + join_timeout;
    let mut challenge_attempt = 0u32;
    let (mut stream, challenge) = loop {
        let mut stream = connect_rendezvous(&opts.join, deadline)?;
        let challenge_budget = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(5));
        match read_frame::<Challenge>(&mut stream, challenge_budget) {
            Ok(challenge) => break (stream, challenge),
            Err(wire::bootstrap::BootstrapError::Io(ref io_err))
                if is_retryable_rendezvous_io(io_err) && Instant::now() < deadline =>
            {
                drop(stream);
                let delay = rendezvous_retry_delay(challenge_attempt, deadline);
                challenge_attempt = challenge_attempt.saturating_add(1);
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
            }
            Err(err) => return Err(format!("rendezvous challenge failed: {err}")),
        }
    };
    if challenge.protocol != BOOTSTRAP_PROTOCOL_VERSION {
        return Err(format!(
            "rendezvous protocol version mismatch: coordinator sent {}",
            challenge.protocol
        ));
    }
    let routed_local_ip = stream
        .local_addr()
        .map_err(|err| format!("rendezvous local_addr: {err}"))?
        .ip();
    let (tcp_listener, advertised_endpoint, listener_allows_non_loopback, server_name) =
        bind_worker_listener(opts.bind.as_deref(), routed_local_ip)?;

    let request = JoinRequest {
        protocol: BOOTSTRAP_PROTOCOL_VERSION,
        node_rank,
        worker_endpoint: advertised_endpoint.to_string(),
        server_name,
        device: device.wire_device_class(),
        device_variant: device.as_str().to_owned(),
        partitions,
        build,
        sub_cluster: None,
    };
    let auth = authenticate_join_request(&request, &challenge.nonce, &token)
        .map_err(|err| err.to_string())?;
    write_frame(
        &mut stream,
        &auth,
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|err| format!("rendezvous request send failed: {err}"))?;

    let sealed = receive_join_reply(
        &mut stream,
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|err| format!("rendezvous reply failed (check bootstrap token): {err}"))?;
    drop(stream);

    let reply = open_join_reply(&sealed, &challenge.nonce, &token)
        .map_err(|err| format!("rendezvous reply authentication failed: {err}"))?;
    let assignment = match reply {
        JoinReply::Assigned(assignment) => assignment,
        JoinReply::Rejected(reason) => {
            return Err(format!("coordinator rejected worker join: {reason}"));
        }
    };

    let assigned_device = WorkerDeviceKind::parse(&assignment.device_variant)?;
    let creds = Credentials {
        certificate_chain: vec![assignment.certificate_der],
        private_key_der: assignment.private_key_der,
        trust_roots: vec![assignment.ca_der],
    };
    let members = assignment
        .members
        .into_iter()
        .map(|m| MemberConfig {
            worker: m.worker,
            incarnation: m.incarnation,
            endpoint: m.endpoint,
            certificate_sha256: m.certificate_sha256,
            server_name: m.server_name,
        })
        .collect();
    let part_configs = assignment
        .partitions
        .into_iter()
        .map(|(id, spec)| PartitionConfig {
            id,
            threads: spec.threads,
            budget_bytes: spec.budget_bytes,
            device_ordinal: spec.device_ordinal,
        })
        .collect();
    let worker_cfg = ClusterWorkerConfig {
        job: assignment.job,
        session: assignment.session,
        worker: assignment.worker,
        incarnation: assignment.incarnation,
        endpoint: assignment.endpoint,
        device: assigned_device,
        partitions: part_configs,
        identity: IdentityFiles::from_credentials(creds),
        members,
        allow_non_loopback: assignment.allow_non_loopback,
        timeout_ms: assignment.timeout_ms,
    };
    worker_cfg.validate()?;

    let listener = wire::Listener::from_tcp(
        tcp_listener,
        worker_cfg.allow_non_loopback || listener_allows_non_loopback,
    )
    .map_err(|err| format!("worker listener setup: {err}"))?;
    run_worker_with_listener(
        &worker_cfg,
        Some(listener),
        None,
        Some(Duration::from_millis(worker_cfg.timeout_ms)),
    )
}

#[cfg(test)]
#[path = "bootstrap_test.rs"]
mod tests;
