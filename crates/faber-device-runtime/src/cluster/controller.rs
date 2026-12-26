//! Generic recursive sub-cluster controller daemon (`faber controller`) and hierarchical
//! mesh rendezvous bootstrap (`--cluster env --cluster-mesh <shape>`).
//!
//! Every intermediate tier of an N-dimensional `DeviceMesh` (`[P, W, K]`, `[Z, P, W, K]`, ...)
//! runs the exact same recursive controller implementation:
//! - Admits its `D` direct children (leaf `faber worker` processes when `mesh_slice.rank() == 2`,
//!   or deeper `faber controller` processes when `mesh_slice.rank() >= 3`) on `--listen`;
//! - Opens its inner `SpanningRuntime` (`open_gpu_cluster` or `open_subcluster_mesh`);
//! - Joins its parent coordinator/controller on `--join` advertising `JoinSubClusterSpec`;
//! - Serves parent `AllocSlabWindow`, `SubmitSubSpan`, `Write`, `Read`, `Sync`, `Inspect`, and
//!   direct controller-to-controller peer collectives (`BeginBroadcastPeer`, `BeginCollectivePlan`)
//!   until clean-EOF shutdown.

use super::bootstrap::{
    DEFAULT_WORKER_TIMEOUT_MS, EnvBootstrapOptions, bind_with_fallback, bind_worker_listener,
    load_bootstrap_token, resolve_host_ip, resolve_join_timeout, san_entries_for_endpoint,
};
use super::client::ClusterConfig;
use super::config::{
    ClusterWorkerConfig, IdentityFiles, MemberConfig, PartitionConfig, WorkerDeviceKind,
    executable_digest,
};
use super::controller_server::{ControllerMeta, ControllerState, serve_controller_channel};
use super::remote::open_gpu_cluster;
use super::subcluster::{SubClusterMeshConfig, open_subcluster_mesh};
use super::worker::PeerChannelPool;
use radix_device_cluster as wire;
use radix_device_core::mesh::DeviceMesh;
use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::{
    Arc, Condvar, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};
use wire::bootstrap::{
    BOOTSTRAP_PROTOCOL_VERSION, BootstrapAssignment, BootstrapMember, BootstrapToken, Challenge,
    EphemeralPki, JoinPartitionSpec, JoinReply, JoinRequest, JoinSubClusterSpec,
    authenticate_join_request, fill_random, open_join_reply, read_frame, receive_join_reply,
    receive_join_request, seal_join_reply, verify_join_request, write_frame,
};
use wire::transport::TransportError;
use wire::{Channel, Credentials, Digest, Listener, PartitionDescriptor, WorkerId};

/// CLI options for `faber controller`.
#[derive(Debug, Clone)]
pub struct ControllerJoinOptions {
    /// Parent coordinator or parent controller rendezvous address (`<host:port>`).
    pub join: String,
    /// Local rendezvous listen address (`<ip:port>`) where this controller accepts direct children.
    pub listen: String,
    /// Inner mesh slice owned by this controller (for example `64x8` or `2x2x2`).
    pub mesh_slice: String,
    /// Backend device variant hosted by leaf workers (`cuda`, `metal`, `fake-cuda`).
    pub device: String,
    /// Optional explicit parent/peer-facing listen address (`<ip:port>` or `<ip>`).
    pub bind: Option<String>,
    /// Shared bootstrap secret file (required).
    pub token_file: Option<PathBuf>,
    /// Optional explicit outer coordinate rank (`0..parent_axis_size - 1`).
    pub rank: Option<u32>,
    /// Startup deadline in milliseconds for child rendezvous and parent join.
    pub join_timeout_ms: Option<u64>,
}

/// Result of admitting one tier of direct children along axis 0 of `mesh`.
enum ChildTopology {
    FlatWorkers {
        cluster: ClusterConfig,
        per_partition_budget_bytes: u64,
        total_budget_bytes: u64,
    },
    SubClusters(SubClusterMeshConfig),
}

fn parse_host_port_addr(raw: &str, flag_name: &str) -> Result<(String, u16, IpAddr), String> {
    let trimmed = raw.trim();
    let (host, port_str) = if let Some(rest) = trimmed.strip_prefix('[') {
        let (ip_part, port_part) = rest
            .split_once("]:")
            .ok_or_else(|| format!("invalid `{flag_name}` `{trimmed}` (expected `[ipv6]:port`)"))?;
        (ip_part.to_owned(), port_part)
    } else {
        let (host_part, port_part) = trimmed
            .rsplit_once(':')
            .ok_or_else(|| format!("invalid `{flag_name}` `{trimmed}` (expected `<host:port>`)"))?;
        (host_part.to_owned(), port_part)
    };
    let port = port_str
        .parse::<u16>()
        .map_err(|_| format!("invalid `{flag_name}` port `{port_str}`"))?;
    if port == 0 {
        return Err(format!("`{flag_name}` port must be nonzero"));
    }
    let ip = resolve_host_ip(&host, port)?;
    if ip.is_unspecified() {
        return Err(format!(
            "`{flag_name}` `{trimmed}` must be a routable address, not unspecified (`{ip}`)"
        ));
    }
    Ok((host, port, ip))
}

/// Run an ephemeral mTLS rendezvous listener on `listen_ip:listen_port` admitting
/// `mesh.axes()[0].size()` direct children (leaf workers for `rank == 2`, child controllers
/// for `rank >= 3`).
fn accept_child_rendezvous(
    mesh: &DeviceMesh,
    device: WorkerDeviceKind,
    listen_ip: IpAddr,
    listen_port: u16,
    token: &BootstrapToken,
    join_timeout: Duration,
) -> Result<ChildTopology, String> {
    let Some((outer_axis, inner_mesh)) = mesh.split_outer() else {
        return Err("hierarchical rendezvous requires mesh rank >= 2".to_owned());
    };
    let expected_children = usize::try_from(outer_axis.size())
        .map_err(|_| "mesh outer dimension overflows usize".to_owned())?;
    let expect_subclusters = mesh.rank() >= 3;
    let expected_leaf_per_worker = if expect_subclusters {
        0
    } else {
        usize::try_from(inner_mesh.axes()[0].size())
            .map_err(|_| "mesh inner dimension overflows usize".to_owned())?
    };
    let expected_child_shape = inner_mesh.shape();
    let expected_child_total = u32::try_from(inner_mesh.total_partitions())
        .map_err(|_| "inner mesh partition count overflows u32".to_owned())?;

    let build = executable_digest()?;
    let pki = EphemeralPki::generate().map_err(|err| err.to_string())?;
    let allow_non_loopback = !listen_ip.is_loopback();

    struct PendingChild {
        stream: TcpStream,
        nonce: [u8; 32],
        req: JoinRequest,
        endpoint: SocketAddr,
        worker_id: Option<WorkerId>,
    }

    let rdv_listener = bind_with_fallback(listen_ip, listen_port)?;
    rdv_listener
        .set_nonblocking(true)
        .map_err(|err| format!("controller rendezvous nonblocking: {err}"))?;
    let deadline = Instant::now() + join_timeout;
    let max_in_flight = expected_children.clamp(4, 128);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel::<(TcpStream, [u8; 32], JoinRequest)>();

    struct HandshakePermit(Arc<AtomicUsize>);
    impl Drop for HandshakePermit {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    let mut pending: Vec<PendingChild> = Vec::with_capacity(expected_children);
    let mut claimed_workers: BTreeSet<WorkerId> = BTreeSet::new();
    let mut claimed_endpoints: BTreeSet<SocketAddr> = BTreeSet::new();

    let validate_and_record =
        |mut stream: TcpStream,
         nonce: [u8; 32],
         req: JoinRequest,
         pending: &mut Vec<PendingChild>,
         claimed_endpoints: &mut BTreeSet<SocketAddr>,
         claimed_workers: &mut BTreeSet<WorkerId>| {
            let validation: Result<(SocketAddr, Option<WorkerId>), String> = (|| {
                if req.build != build {
                    return Err("child executable digest does not match parent".to_owned());
                }
                if req.device != device.wire_device_class() || req.device_variant != device.as_str()
                {
                    return Err(format!(
                        "child device `{}` does not match parent `{}`",
                        req.device_variant,
                        device.as_str()
                    ));
                }
                if expect_subclusters {
                    let Some(sub) = &req.sub_cluster else {
                        return Err(format!(
                            "expected sub-cluster controller for inner mesh {:?}, got leaf worker",
                            expected_child_shape
                        ));
                    };
                    if sub.mesh_shape != expected_child_shape
                        || sub.total_partitions != expected_child_total
                    {
                        return Err(format!(
                            "child controller mesh {:?} ({} partitions) does not match expected {:?} ({expected_child_total} partitions)",
                            sub.mesh_shape, sub.total_partitions, expected_child_shape
                        ));
                    }
                } else {
                    if req.sub_cluster.is_some() {
                        return Err(
                        "leaf pod controller expected `faber worker`, got nested `faber controller`"
                            .to_owned(),
                    );
                    }
                    if req.partitions.len() != expected_leaf_per_worker {
                        return Err(format!(
                            "worker reported {} partition(s), expected {expected_leaf_per_worker} for mesh slice {:?}",
                            req.partitions.len(),
                            mesh.shape()
                        ));
                    }
                }
                let endpoint: SocketAddr = req
                    .worker_endpoint
                    .parse()
                    .map_err(|_| "invalid child endpoint socket address".to_owned())?;
                if endpoint.ip().is_unspecified() || endpoint.port() == 0 {
                    return Err("child endpoint must be a routable nonzero port".to_owned());
                }
                if claimed_endpoints.contains(&endpoint) {
                    return Err(format!("duplicate child endpoint `{endpoint}`"));
                }
                let assigned = if let Some(rank) = req.node_rank {
                    if expect_subclusters {
                        if rank >= outer_axis.size() {
                            return Err(format!(
                                "child controller rank {rank} out of bounds for axis `{}` of size {}",
                                outer_axis.name(),
                                outer_axis.size()
                            ));
                        }
                        let wid = WorkerId(u64::from(rank) + 1);
                        if claimed_workers.contains(&wid) {
                            return Err(format!("duplicate child controller rank {rank}"));
                        }
                        Some(wid)
                    } else {
                        if rank == 0 || rank > outer_axis.size() {
                            return Err(format!(
                                "leaf worker NODE_RANK={rank} out of bounds for axis `{}` of size {} (expected 1..={})",
                                outer_axis.name(),
                                outer_axis.size(),
                                outer_axis.size()
                            ));
                        }
                        let wid = WorkerId(u64::from(rank));
                        if claimed_workers.contains(&wid) {
                            return Err(format!("duplicate leaf worker NODE_RANK={rank}"));
                        }
                        Some(wid)
                    }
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
                    pending.push(PendingChild {
                        stream,
                        nonce,
                        req,
                        endpoint,
                        worker_id: assigned,
                    });
                }
                Err(reason) => {
                    if let Ok(sealed) = seal_join_reply(&JoinReply::Rejected(reason), &nonce, token)
                    {
                        drop(write_frame(&mut stream, &sealed, Duration::from_secs(2)));
                    }
                }
            }
        };

    while pending.len() < expected_children {
        while let Ok((stream, nonce, req)) = rx.try_recv() {
            if pending.len() < expected_children {
                validate_and_record(
                    stream,
                    nonce,
                    req,
                    &mut pending,
                    &mut claimed_endpoints,
                    &mut claimed_workers,
                );
            } else if let Ok(sealed) = seal_join_reply(
                &JoinReply::Rejected("tier is already full".to_owned()),
                &nonce,
                token,
            ) {
                let mut stream = stream;
                drop(write_frame(&mut stream, &sealed, Duration::from_secs(2)));
            }
        }
        if pending.len() >= expected_children {
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "hierarchical rendezvous timed out waiting for children on `{listen_ip}:{listen_port}` ({}/{expected_children} joined for mesh {:?})",
                pending.len(),
                mesh.shape()
            ));
        }
        let mut accepted_any = false;
        while in_flight.load(Ordering::Acquire) < max_in_flight {
            match rdv_listener.accept() {
                Ok((stream, _peer_addr)) => {
                    accepted_any = true;
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    in_flight.fetch_add(1, Ordering::AcqRel);
                    let permit = HandshakePermit(in_flight.clone());
                    let tx = tx.clone();
                    let token = token.clone();
                    let hs_timeout = remaining.min(Duration::from_secs(10));
                    let _handle = std::thread::spawn(move || {
                        let _permit = permit;
                        let mut stream = stream;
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
                        if write_frame(&mut stream, &challenge, hs_timeout).is_err() {
                            return;
                        }
                        let Ok(auth) = receive_join_request(&mut stream, hs_timeout) else {
                            return;
                        };
                        let Ok(req) = verify_join_request(&auth, &nonce, &token) else {
                            return;
                        };
                        drop(tx.send((stream, nonce, req)));
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(format!("controller rendezvous accept failed: {err}")),
            }
        }
        if !accepted_any {
            let sleep_for =
                Duration::from_millis(5).min(deadline.saturating_duration_since(Instant::now()));
            if let Ok((stream, nonce, req)) = rx.recv_timeout(sleep_for) {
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

    // Assign deterministic WorkerIds (`1..=expected_children`) to any joiner without explicit rank.
    let mut next_free = 1u64;
    for child in &mut pending {
        if child.worker_id.is_none() {
            while claimed_workers.contains(&WorkerId(next_free)) {
                next_free = next_free.saturating_add(1);
            }
            let wid = WorkerId(next_free);
            claimed_workers.insert(wid);
            child.worker_id = Some(wid);
        }
    }
    pending.sort_by_key(|c| c.worker_id.unwrap_or(WorkerId(u64::MAX)));

    struct PlannedChild {
        child: PendingChild,
        worker_id: WorkerId,
        partitions: Vec<(u32, JoinPartitionSpec)>,
    }
    let mut planned = Vec::with_capacity(pending.len());
    let mut next_part_id = 0u32;
    let mut min_leaf_budget = u64::MAX;
    let mut total_budget = 0u64;

    for child in pending {
        let worker_id = child
            .worker_id
            .ok_or_else(|| "internal error: missing child worker id".to_owned())?;
        let parts = if expect_subclusters {
            let sub = child
                .req
                .sub_cluster
                .as_ref()
                .ok_or_else(|| "internal error: missing sub_cluster spec".to_owned())?;
            min_leaf_budget = min_leaf_budget.min(sub.per_partition_budget_bytes);
            total_budget = total_budget
                .checked_add(sub.total_budget_bytes)
                .ok_or_else(|| "cluster total memory budget overflows u64".to_owned())?;
            let slot_id = next_part_id;
            next_part_id = next_part_id
                .checked_add(1)
                .ok_or_else(|| "controller slot ID overflow".to_owned())?;
            vec![(
                slot_id,
                JoinPartitionSpec {
                    device_ordinal: None,
                    budget_bytes: sub.total_budget_bytes,
                    threads: 0,
                },
            )]
        } else {
            let mut list = Vec::with_capacity(child.req.partitions.len());
            for spec in &child.req.partitions {
                min_leaf_budget = min_leaf_budget.min(spec.budget_bytes);
                total_budget = total_budget
                    .checked_add(spec.budget_bytes)
                    .ok_or_else(|| "cluster total memory budget overflows u64".to_owned())?;
                list.push((next_part_id, spec.clone()));
                next_part_id = next_part_id
                    .checked_add(1)
                    .ok_or_else(|| "cluster partition ID overflow".to_owned())?;
            }
            list
        };
        planned.push(PlannedChild {
            child,
            worker_id,
            partitions: parts,
        });
    }

    struct IssuedChild {
        child: PendingChild,
        worker_id: WorkerId,
        incarnation: wire::Incarnation,
        creds: Credentials,
        digest: Digest,
        partitions: Vec<(u32, JoinPartitionSpec)>,
    }

    let issue_threads = planned.len().min(16).max(1);
    let planned_slots: Vec<Mutex<Option<PlannedChild>>> = planned
        .into_iter()
        .map(|item| Mutex::new(Some(item)))
        .collect();
    let issued_slots: Vec<Mutex<Option<Result<IssuedChild, String>>>> =
        (0..planned_slots.len()).map(|_| Mutex::new(None)).collect();
    let cursor = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..issue_threads {
            scope.spawn(|| {
                loop {
                    let idx = cursor.fetch_add(1, Ordering::AcqRel);
                    if idx >= planned_slots.len() {
                        break;
                    }
                    let Some(item) = planned_slots[idx]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                    else {
                        continue;
                    };
                    let sans = san_entries_for_endpoint(
                        item.child.endpoint,
                        item.child.req.server_name.as_deref(),
                    );
                    let outcome = pki
                        .issue_worker(item.worker_id, &sans)
                        .map_err(|err| err.to_string())
                        .map(|(creds, digest, incarnation)| IssuedChild {
                            child: item.child,
                            worker_id: item.worker_id,
                            incarnation,
                            creds,
                            digest,
                            partitions: item.partitions,
                        });
                    *issued_slots[idx]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = Some(outcome);
                }
            });
        }
    });
    let mut issued = Vec::with_capacity(issued_slots.len());
    for slot in issued_slots {
        let outcome = slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| "internal error: missing issued child slot".to_owned())?;
        issued.push(outcome?);
    }

    let mut members = Vec::with_capacity(1 + issued.len());
    members.push(MemberConfig {
        worker: WorkerId(0),
        incarnation: pki.coordinator_incarnation(),
        endpoint: String::new(),
        certificate_sha256: pki.coordinator_digest(),
        server_name: None,
    });
    for item in &issued {
        members.push(MemberConfig {
            worker: item.worker_id,
            incarnation: item.incarnation,
            endpoint: item.child.endpoint.to_string(),
            certificate_sha256: item.digest,
            server_name: item.child.req.server_name.clone(),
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

    let send_threads = issued.len().min(32).max(1);
    let send_slots: Vec<Mutex<Option<IssuedChild>>> = issued
        .into_iter()
        .map(|item| Mutex::new(Some(item)))
        .collect();
    let cfg_slots: Vec<Mutex<Option<Result<ClusterWorkerConfig, String>>>> =
        (0..send_slots.len()).map(|_| Mutex::new(None)).collect();
    let send_cursor = AtomicUsize::new(0);
    let job = pki.job();
    let session = pki.session();
    let device_str = device.as_str().to_owned();
    std::thread::scope(|scope| {
        for _ in 0..send_threads {
            scope.spawn(|| {
                loop {
                    let idx = send_cursor.fetch_add(1, Ordering::AcqRel);
                    if idx >= send_slots.len() {
                        break;
                    }
                    let Some(mut item) = send_slots[idx]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                    else {
                        continue;
                    };
                    let outcome = (|| -> Result<ClusterWorkerConfig, String> {
                        let cert_der =
                            item.creds
                                .certificate_chain
                                .first()
                                .cloned()
                                .ok_or_else(|| {
                                    "issued child credentials missing leaf cert".to_owned()
                                })?;
                        let ca_der =
                            item.creds.trust_roots.first().cloned().ok_or_else(|| {
                                "issued child credentials missing CA cert".to_owned()
                            })?;
                        let rpc_timeout_ms = u64::try_from(join_timeout.as_millis())
                            .unwrap_or(DEFAULT_WORKER_TIMEOUT_MS)
                            .clamp(DEFAULT_WORKER_TIMEOUT_MS, 300_000);
                        let assignment = BootstrapAssignment {
                            job,
                            session,
                            worker: item.worker_id,
                            incarnation: item.incarnation,
                            endpoint: item.child.endpoint.to_string(),
                            device_variant: device_str.clone(),
                            partitions: item.partitions.clone(),
                            certificate_der: cert_der,
                            private_key_der: item.creds.private_key_der.clone(),
                            ca_der,
                            members: wire_members.clone(),
                            allow_non_loopback,
                            timeout_ms: rpc_timeout_ms,
                        };
                        let sealed = seal_join_reply(
                            &JoinReply::Assigned(assignment),
                            &item.child.nonce,
                            token,
                        )
                        .map_err(|err| err.to_string())?;
                        write_frame(&mut item.child.stream, &sealed, Duration::from_secs(10))
                            .map_err(|err| {
                                format!(
                                    "failed sending assignment to child {}: {err}",
                                    item.worker_id.0
                                )
                            })?;
                        Ok(ClusterWorkerConfig {
                            job,
                            session,
                            worker: item.worker_id,
                            incarnation: item.incarnation,
                            endpoint: item.child.endpoint.to_string(),
                            device,
                            partitions: item
                                .partitions
                                .iter()
                                .map(|(id, spec)| PartitionConfig {
                                    id: *id,
                                    threads: spec.threads,
                                    budget_bytes: spec.budget_bytes,
                                    device_ordinal: spec.device_ordinal,
                                })
                                .collect(),
                            identity: IdentityFiles::from_credentials(item.creds),
                            members: members.clone(),
                            allow_non_loopback,
                            timeout_ms: rpc_timeout_ms,
                        })
                    })();
                    *cfg_slots[idx]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = Some(outcome);
                }
            });
        }
    });

    let mut worker_configs = Vec::with_capacity(cfg_slots.len());
    for slot in cfg_slots {
        let outcome = slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(|| "internal error: missing child config slot".to_owned())?;
        worker_configs.push(outcome?);
    }

    let mut cluster = ClusterConfig {
        coordinator: IdentityFiles::from_credentials(pki.coordinator_credentials().clone()),
        workers: worker_configs,
        spawn_local: false,
        local: false,
        colocated_worker: None,
    };
    cluster.validate_and_sort()?;

    if expect_subclusters {
        Ok(ChildTopology::SubClusters(SubClusterMeshConfig {
            mesh: mesh.clone(),
            device,
            cluster,
            child_mesh_shape: expected_child_shape,
            per_partition_budget_bytes: min_leaf_budget,
            total_budget_bytes: total_budget,
        }))
    } else {
        Ok(ChildTopology::FlatWorkers {
            cluster,
            per_partition_budget_bytes: min_leaf_budget,
            total_budget_bytes: total_budget,
        })
    }
}

/// Parse `--cluster env --cluster-mesh <SHAPE>` (`rank >= 3`) root rendezvous contract without
/// binding sockets, returning `(mesh, device, master_ip, master_port, token, join_timeout)`.
fn parse_mesh_root_env(
    options: &EnvBootstrapOptions,
    mesh_spec: &str,
) -> Result<
    (
        DeviceMesh,
        WorkerDeviceKind,
        IpAddr,
        u16,
        BootstrapToken,
        Duration,
    ),
    String,
> {
    let mesh = DeviceMesh::parse(mesh_spec).map_err(|err| err.message)?;
    if mesh.rank() < 3 {
        return Err(format!(
            "`--cluster-mesh {mesh_spec}` has rank {}; multi-tier controllers activate for rank >= 3 (omit `--cluster-mesh` for flat `[W, K]` clusters)",
            mesh.rank()
        ));
    }
    if let Some(expected) = options.expected_partitions
        && expected != mesh.total_partitions()
    {
        return Err(format!(
            "`--partitions {expected}` does not match `--cluster-mesh {mesh_spec}` total partitions {}",
            mesh.total_partitions()
        ));
    }
    let master_addr = std::env::var("MASTER_ADDR")
        .map_err(|_| "missing MASTER_ADDR for `--cluster env --cluster-mesh`".to_owned())?;
    let master_addr = master_addr.trim().to_owned();
    if master_addr.is_empty() {
        return Err("MASTER_ADDR must be non-empty".to_owned());
    }
    let master_port_raw = std::env::var("MASTER_PORT")
        .map_err(|_| "missing MASTER_PORT for `--cluster env --cluster-mesh`".to_owned())?;
    let master_port = master_port_raw
        .trim()
        .parse::<u16>()
        .map_err(|_| format!("invalid MASTER_PORT `{master_port_raw}`"))?;
    if master_port == 0 {
        return Err("MASTER_PORT must be nonzero".to_owned());
    }
    let master_ip = resolve_host_ip(&master_addr, master_port)?;
    if master_ip.is_unspecified() {
        return Err(format!(
            "MASTER_ADDR `{master_addr}` must be a routable address, not unspecified (`{master_ip}`)"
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
    if !device.is_gpu() {
        return Err("hierarchical `--cluster-mesh` currently supports GPU backends (`cuda`, `metal`, `fake-cuda`)".to_owned());
    }
    let token = load_bootstrap_token(options.token_file.as_deref())?;
    let join_timeout = resolve_join_timeout(options.join_timeout_ms)?;
    Ok((mesh, device, master_ip, master_port, token, join_timeout))
}

/// Validate `--cluster env --cluster-mesh <SHAPE>` without opening sockets.
///
/// # Errors
/// Returns env, mesh, device, or token validation errors.
pub fn validate_mesh_root_env(
    options: &EnvBootstrapOptions,
    mesh_spec: &str,
) -> Result<bool, String> {
    let (_, device, ..) = parse_mesh_root_env(options, mesh_spec)?;
    Ok(device.is_gpu())
}

/// Bootstrap a root coordinator for `--cluster env --cluster-mesh <SHAPE>` (`rank >= 3`),
/// admitting `mesh.axes()[0].size()` child `faber controller` daemons.
///
/// # Errors
/// Returns env, mesh, token, rendezvous, or validation errors.
pub fn bootstrap_mesh_root(
    options: &EnvBootstrapOptions,
    mesh_spec: &str,
) -> Result<SubClusterMeshConfig, String> {
    let (mesh, device, master_ip, master_port, token, join_timeout) =
        parse_mesh_root_env(options, mesh_spec)?;
    match accept_child_rendezvous(&mesh, device, master_ip, master_port, &token, join_timeout)? {
        ChildTopology::SubClusters(cfg) => Ok(cfg),
        ChildTopology::FlatWorkers { .. } => {
            Err("internal error: rank >= 3 mesh bootstrap produced flat worker topology".to_owned())
        }
    }
}

/// Run a recursive sub-cluster controller daemon (`faber controller ...`).
///
/// 1. Admits direct children (`faber worker`s at leaf pod tier, or deeper `faber controller`s at
///    higher tiers) on `--listen`.
/// 2. Opens its inner `SpanningRuntime` over those children.
/// 3. Joins its parent on `--join` advertising `JoinSubClusterSpec`.
/// 4. Serves parent and sibling peer-controller mTLS channels until clean shutdown, then tears down
///    its inner children cleanly.
///
/// # Errors
/// Returns configuration, bootstrap, network, admission, or service errors as strings.
pub fn run_controller(opts: &ControllerJoinOptions) -> Result<(), String> {
    let device = WorkerDeviceKind::parse(&opts.device)?;
    if !device.is_gpu() {
        return Err(format!(
            "`faber controller` requires a GPU device backend (`cuda`, `metal`, or `fake-cuda`), got `{}`",
            device.as_str()
        ));
    }
    let mesh = DeviceMesh::parse(&opts.mesh_slice).map_err(|err| err.message)?;
    if mesh.rank() < 2 {
        return Err(format!(
            "`--mesh-slice {}` must have rank >= 2 (for example `64x8` or `2x2x2`)",
            opts.mesh_slice
        ));
    }
    let token = load_bootstrap_token(opts.token_file.as_deref())?;
    let join_timeout = resolve_join_timeout(opts.join_timeout_ms)?;
    let (_, listen_port, listen_ip) = parse_host_port_addr(&opts.listen, "--listen")?;
    let (_, parent_port, parent_ip) = parse_host_port_addr(&opts.join, "--join")?;
    let parent_addr = SocketAddr::new(parent_ip, parent_port);

    let rank = match opts.rank {
        Some(r) => Some(r),
        None => match std::env::var("NODE_RANK") {
            Ok(raw) if !raw.trim().is_empty() => Some(
                raw.trim()
                    .parse::<u32>()
                    .map_err(|_| format!("invalid NODE_RANK `{raw}`"))?,
            ),
            _ => None,
        },
    };

    // Step 1: Admit direct children on `--listen` and open our inner spanning runtime.
    let child_topology =
        accept_child_rendezvous(&mesh, device, listen_ip, listen_port, &token, join_timeout)?;
    let (opened, per_partition_budget_bytes, total_budget_bytes) = match child_topology {
        ChildTopology::FlatWorkers {
            cluster,
            per_partition_budget_bytes,
            total_budget_bytes,
        } => {
            let (opened, _receipt, _nodes) =
                open_gpu_cluster(cluster).map_err(|err| err.message)?;
            (opened, per_partition_budget_bytes, total_budget_bytes)
        }
        ChildTopology::SubClusters(sub_cfg) => {
            let per_part = sub_cfg.per_partition_budget_bytes;
            let total = sub_cfg.total_budget_bytes;
            let (opened, _receipt) = open_subcluster_mesh(sub_cfg).map_err(|err| err.message)?;
            (opened, per_part, total)
        }
    };

    // Derive representative hardware descriptor from the inner opened device.
    let caps = opened.device.capabilities();
    let representative_descriptor = PartitionDescriptor {
        id: 0,
        memory_bytes: per_partition_budget_bytes,
        compute_major: caps.compute_capability.major,
        compute_minor: caps.compute_capability.minor,
        sm_count: caps.sm_count,
        max_threads_per_workgroup: caps.max_threads_per_workgroup.max(1),
        shared_memory_min_bytes: caps.workgroup_shared_memory_min_bytes,
        shared_memory_max_bytes: caps
            .workgroup_shared_memory_max_bytes
            .max(caps.workgroup_shared_memory_min_bytes),
        collective_width: caps.collective_width.max(1),
        unified_memory: caps.unified_memory,
        supports_fp16: caps.dtype_surface.f16,
        supports_bf16: caps.dtype_surface.bf16,
        supports_fp64: caps.dtype_surface.f64,
    };

    // Step 2: Connect to parent rendezvous listener, bind our parent/peer service socket, and join.
    let deadline = Instant::now() + join_timeout;
    let mut stream = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(format!(
                "timed out connecting controller to parent rendezvous `{parent_addr}`"
            ));
        }
        match TcpStream::connect_timeout(&parent_addr, remaining.min(Duration::from_secs(2))) {
            Ok(s) => break s,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::ConnectionRefused
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::AddrNotAvailable
                ) =>
            {
                std::thread::sleep(Duration::from_millis(25).min(remaining));
            }
            Err(err) => {
                return Err(format!(
                    "controller failed to connect to parent `{parent_addr}`: {err}"
                ));
            }
        }
    };
    let challenge: Challenge = read_frame(
        &mut stream,
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|err| format!("controller rendezvous challenge failed: {err}"))?;
    if challenge.protocol != BOOTSTRAP_PROTOCOL_VERSION {
        return Err(format!(
            "controller bootstrap protocol version mismatch: {}",
            challenge.protocol
        ));
    }
    let routed_local_ip = stream
        .local_addr()
        .map_err(|err| format!("controller local_addr: {err}"))?
        .ip();
    let (tcp_listener, advertised_endpoint, listener_allows_non_loopback, server_name) =
        bind_worker_listener(opts.bind.as_deref(), routed_local_ip)?;

    let build = executable_digest()?;
    let total_partitions = u32::try_from(mesh.total_partitions())
        .map_err(|_| "controller mesh partition count overflows u32".to_owned())?;
    let request = JoinRequest {
        protocol: BOOTSTRAP_PROTOCOL_VERSION,
        node_rank: rank,
        worker_endpoint: advertised_endpoint.to_string(),
        server_name,
        device: device.wire_device_class(),
        device_variant: device.as_str().to_owned(),
        partitions: vec![JoinPartitionSpec {
            device_ordinal: None,
            budget_bytes: total_budget_bytes,
            threads: 0,
        }],
        build,
        sub_cluster: Some(JoinSubClusterSpec {
            mesh_shape: mesh.shape(),
            total_partitions,
            per_partition_budget_bytes,
            total_budget_bytes,
        }),
    };
    let auth = authenticate_join_request(&request, &challenge.nonce, &token)
        .map_err(|err| err.to_string())?;
    write_frame(
        &mut stream,
        &auth,
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|err| format!("controller join send failed: {err}"))?;
    let sealed = receive_join_reply(
        &mut stream,
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|err| format!("controller join reply failed: {err}"))?;
    drop(stream);

    let reply = open_join_reply(&sealed, &challenge.nonce, &token)
        .map_err(|err| format!("controller join reply auth failed: {err}"))?;
    let assignment = match reply {
        JoinReply::Assigned(a) => a,
        JoinReply::Rejected(reason) => {
            return Err(format!("parent rejected controller join: {reason}"));
        }
    };

    let credentials = Credentials {
        certificate_chain: vec![assignment.certificate_der],
        private_key_der: assignment.private_key_der,
        trust_roots: vec![assignment.ca_der],
    };
    let controller_cfg = ClusterWorkerConfig {
        job: assignment.job,
        session: assignment.session,
        worker: assignment.worker,
        incarnation: assignment.incarnation,
        endpoint: assignment.endpoint,
        device,
        partitions: assignment
            .partitions
            .into_iter()
            .map(|(id, spec)| PartitionConfig {
                id,
                threads: spec.threads,
                budget_bytes: spec.budget_bytes,
                device_ordinal: spec.device_ordinal,
            })
            .collect(),
        identity: IdentityFiles::from_credentials(credentials),
        members: assignment
            .members
            .into_iter()
            .map(|m| MemberConfig {
                worker: m.worker,
                incarnation: m.incarnation,
                endpoint: m.endpoint,
                certificate_sha256: m.certificate_sha256,
                server_name: m.server_name,
            })
            .collect(),
        allow_non_loopback: assignment.allow_non_loopback || listener_allows_non_loopback,
        timeout_ms: assignment.timeout_ms,
    };
    controller_cfg.validate()?;

    let tls = controller_cfg.server_tls()?;
    let listener = Listener::from_tcp(tcp_listener, controller_cfg.allow_non_loopback)
        .map_err(|err| format!("controller listener: {err:?}"))?;
    let bound = listener
        .local_addr()
        .map_err(|err| format!("controller listener addr: {err:?}"))?;

    let state = Arc::new(ControllerState {
        inner: Mutex::new(opened),
        meta: Mutex::new(ControllerMeta::new()),
        completion_notify: Condvar::new(),
        peer_pool: Arc::new(PeerChannelPool::default()),
        config: controller_cfg.clone(),
        representative_descriptor,
        mesh: mesh.clone(),
        build,
    });
    let stop = Arc::new(AtomicBool::new(false));
    let primary_claimed = Arc::new(AtomicBool::new(false));

    eprintln!(
        "controller ready: worker={} mesh={} partitions={total_partitions} endpoint={bound}",
        controller_cfg.worker.0, opts.mesh_slice
    );

    let mut handles = Vec::new();
    let poll_timeout = Duration::from_millis(50);
    let handshake_timeout = Duration::from_millis(controller_cfg.timeout_ms);
    while !stop.load(Ordering::Acquire) {
        let socket = match listener.accept_socket(poll_timeout) {
            Ok(sock) => sock,
            Err(TransportError::Deadline) => continue,
            Err(err) => {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                return Err(format!("controller accept failed: {err:?}"));
            }
        };
        let tls = tls.clone();
        let st = state.clone();
        let stop_flag = stop.clone();
        let primary = primary_claimed.clone();
        handles.push(std::thread::spawn(move || {
            let Ok(channel) =
                Channel::accept(socket, &tls, wire::Limits::default(), handshake_timeout)
            else {
                return;
            };
            drop(serve_controller_channel(channel, st, stop_flag, primary));
        }));
    }

    state.peer_pool.close_all(&controller_cfg);
    for handle in handles {
        drop(handle.join());
    }
    // Dropping `state` cleanly drops `inner: OpenedDevice`, closing all child controllers/workers.
    drop(state);
    Ok(())
}

#[cfg(test)]
#[path = "controller_test.rs"]
mod tests;
