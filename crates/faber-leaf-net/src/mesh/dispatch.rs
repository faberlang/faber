//! Multi-node handle registry, default-node fallback selection, argument validation,
//! and command dispatch for `faber:mesh/*`.

use super::names::auth::NameTrustConfig;
use super::names::publish::NamePublishError;
use super::names::resolve::ResolveError;
use super::node::{InboundLimits, spawn_node_instance_with_options};
use super::ssh::{
    DEFAULT_CONNECT_TIMEOUT_SECS, SshDialProfile, SshIngressError, SshPeerTarget, SshPolicyError,
    SshSupervisorError,
};
use super::types::{MeshReadinessFilter, MeshWait, NodeCmd, NodeHandle, OpenNamedError};
use crate::channel::codec::{
    arg_to_value, encode_fallback_payload, transport_call_error, unpack_args, value_to_reply,
};
use crate::channel::tls::{build_client_bundle, build_server_bundle, parse_tls_options};
use crate::channel::transport::{resolve_bind_endpoint, resolve_endpoint};
use crate::channel::ws::parse_ws_headers;
use crate::error::{LeafError, LeafErrorKind};
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
use crate::value::{Arg, Reply};
use faber_channel_wire::Value;
use faber_channel_wire::routing::{MAX_LSA_ENDPOINTS, valid_mesh_endpoint};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, mpsc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DefaultNodePolicy {
    /// Automatically forward external routes when exactly one local mesh node is running.
    AutoSingle,
    /// Explicitly pinned to one running mesh node handle id.
    Pinned(i64),
    /// Explicitly cleared (or pinned node stopped while other nodes remain active).
    Cleared,
}

struct NodeRegistry {
    next_id: i64,
    nodes: HashMap<i64, Arc<NodeHandle>>,
    hosted_nodes: HashSet<i64>,
    default_policy: DefaultNodePolicy,
}

impl Default for NodeRegistry {
    fn default() -> Self {
        Self {
            next_id: 1,
            nodes: HashMap::new(),
            hosted_nodes: HashSet::new(),
            default_policy: DefaultNodePolicy::AutoSingle,
        }
    }
}

static NODES: OnceLock<Mutex<NodeRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<NodeRegistry> {
    NODES.get_or_init(|| Mutex::new(NodeRegistry::default()))
}

pub(super) fn subscribe_readiness(
    handle_id: i64,
    filter: MeshReadinessFilter,
    mode: SubscriptionMode,
    target: WakeTarget,
) -> RegisterStatus {
    let Ok(node) = lookup_node("mesh:readiness", handle_id) else {
        return RegisterStatus::Closed;
    };
    node.subscribe_readiness(filter, mode, target)
}

pub(super) fn rearm_readiness(
    handle_id: i64,
    lease: SubscriptionLease,
    filter: MeshReadinessFilter,
) -> RearmStatus {
    let Ok(node) = lookup_node("mesh:readiness", handle_id) else {
        return RearmStatus::Rejected;
    };
    node.rearm_readiness(lease, filter)
}

pub(super) fn cancel_readiness(handle_id: i64, lease: SubscriptionLease) -> bool {
    let Ok(node) = lookup_node("mesh:readiness", handle_id) else {
        return false;
    };
    node.cancel_readiness(lease)
}

fn lookup_node(route: &'static str, handle_id: i64) -> Result<Arc<NodeHandle>, LeafError> {
    let guard = match registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.nodes.get(&handle_id).cloned().ok_or_else(|| {
        LeafError::unavailable(route, format!("unknown mesh node handle {handle_id}"))
    })
}

fn lookup_unhosted_node(route: &'static str, handle_id: i64) -> Result<Arc<NodeHandle>, LeafError> {
    let guard = match registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.hosted_nodes.contains(&handle_id) {
        return Err(LeafError::unavailable(
            route,
            format!("unknown mesh node handle {handle_id}"),
        ));
    }
    guard.nodes.get(&handle_id).cloned().ok_or_else(|| {
        LeafError::unavailable(route, format!("unknown mesh node handle {handle_id}"))
    })
}

#[cfg(test)]
pub(super) fn start_node_with_ssh_test_config(
    node_id: u16,
    raw_endpoint: &str,
    routes: Vec<String>,
    accept_peers: bool,
    ssh_test_config: super::ssh::client::TestSupervisorConfig,
) -> Result<i64, LeafError> {
    const R: &str = "mesh:start_node";
    let target = resolve_bind_endpoint(raw_endpoint).map_err(|err| {
        if err.kind() == io::ErrorKind::InvalidInput {
            LeafError::invalid_argument(R, err.to_string())
        } else {
            LeafError::from_io(R, raw_endpoint, &err)
        }
    })?;
    let handle = super::node::spawn_node_instance_with_ssh_test_config(
        node_id,
        target,
        routes,
        accept_peers,
        ssh_test_config,
    )
    .map_err(|err| LeafError::from_io(R, raw_endpoint, &err))?;
    let mut guard = match registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.nodes.len() == guard.hosted_nodes.len()
        && guard.default_policy == DefaultNodePolicy::Cleared
    {
        guard.default_policy = DefaultNodePolicy::AutoSingle;
    }
    let handle_id = guard.next_id;
    guard.next_id = guard.next_id.saturating_add(1);
    guard.nodes.insert(handle_id, handle);
    Ok(handle_id)
}

#[cfg(test)]
pub(super) fn queued_item_count(handle_id: i64, stream_id: i64) -> usize {
    let Ok(node) = lookup_node("mesh:test", handle_id) else {
        return 0;
    };
    node.events
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter_items()
        .filter(|event| {
            event.value.get_str("kind") == Some("item")
                && event.value.get_i64("stream_id") == Some(stream_id)
        })
        .count()
}

pub(super) fn bind_wait(
    handle_id: i64,
    filter: MeshReadinessFilter,
) -> Result<MeshWait, LeafError> {
    let guard = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let node = guard.nodes.get(&handle_id).ok_or_else(|| {
        LeafError::unavailable(
            "mesh:next_events",
            format!("unknown mesh node handle {handle_id}"),
        )
    })?;
    Ok(MeshWait::new(node, filter))
}

#[cfg(test)]
pub(super) fn queued_replies(handle_id: i64) -> usize {
    lookup_node("mesh:test", handle_id).map_or(0, |node| node.queued_replies())
}

fn active_fallback_node() -> Option<Arc<NodeHandle>> {
    let reg = NODES.get()?;
    let guard = match reg.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    match guard.default_policy {
        DefaultNodePolicy::Pinned(id) => guard.nodes.get(&id).cloned(),
        DefaultNodePolicy::AutoSingle => {
            let mut eligible = guard
                .nodes
                .iter()
                .filter(|(id, _)| !guard.hosted_nodes.contains(id));
            let first = eligible.next().map(|(_, node)| Arc::clone(node));
            if eligible.next().is_none() {
                first
            } else {
                None
            }
        }
        DefaultNodePolicy::Cleared => None,
    }
}

pub(super) fn has_fallback_node() -> bool {
    active_fallback_node().is_some()
}

pub(super) fn call_external_route(
    target_route: &str,
    opener: &[Arg],
) -> Option<Result<Reply, LeafError>> {
    if !target_route.starts_with('@') {
        return None;
    }
    let node = active_fallback_node()?;
    let payload = encode_fallback_payload(opener);
    Some(call_node_sync(&node, target_route, payload))
}

fn call_node_sync(
    node: &NodeHandle,
    target_route: &str,
    payload: Value,
) -> Result<Reply, LeafError> {
    const R: &str = "mesh:call";
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::CallSync {
        route: target_route.to_owned(),
        payload,
        tx,
    }) {
        return Err(LeafError::with_kind_and_path(
            LeafErrorKind::Unavailable,
            R,
            target_route,
            "mesh node stopped",
        ));
    }
    match rx.recv() {
        Ok(Ok(val)) => Ok(value_to_reply(val)),
        Ok(Err(msg)) => Err(transport_call_error(R, target_route, msg)),
        Err(_) => Err(LeafError::with_kind_and_path(
            LeafErrorKind::Unavailable,
            R,
            target_route,
            "mesh node stopped",
        )),
    }
}

fn stop_one_node(handle_id: i64) -> bool {
    let Some(reg) = NODES.get() else {
        return false;
    };
    let mut guard = match reg.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(handle) = guard.nodes.remove(&handle_id) {
        guard.hosted_nodes.remove(&handle_id);
        if guard.default_policy == DefaultNodePolicy::Pinned(handle_id) {
            guard.default_policy = if guard.nodes.len() == guard.hosted_nodes.len() {
                DefaultNodePolicy::AutoSingle
            } else {
                DefaultNodePolicy::Cleared
            };
        }
        drop(guard);
        handle.stop();
        true
    } else {
        false
    }
}

pub(super) fn stop_all_nodes() {
    let Some(reg) = NODES.get() else {
        return;
    };
    let handles: Vec<Arc<NodeHandle>> = {
        let mut guard = match reg.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.default_policy = DefaultNodePolicy::AutoSingle;
        guard.hosted_nodes.clear();
        guard.nodes.drain().map(|(_, h)| h).collect()
    };
    for handle in handles {
        handle.stop();
    }
}

fn io_err(route: &'static str, msg: String) -> LeafError {
    LeafError::from_io(route, "", &io::Error::other(msg))
}

fn arg_str<'a>(
    route: &'static str,
    args: &'a [Arg],
    idx: usize,
    name: &str,
) -> Result<&'a str, LeafError> {
    match args.get(idx) {
        Some(Arg::Str(s)) => Ok(s.as_str()),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be string"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

fn arg_int(route: &'static str, args: &[Arg], idx: usize, name: &str) -> Result<i64, LeafError> {
    match args.get(idx) {
        Some(Arg::Int(v)) => Ok(*v),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be int"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

fn arg_u16(route: &'static str, args: &[Arg], idx: usize, name: &str) -> Result<u16, LeafError> {
    let raw = arg_int(route, args, idx, name)?;
    u16::try_from(raw)
        .map_err(|_| LeafError::invalid_argument(route, format!("{name} must be within 0..=65535")))
}

/// Dispatch a `mesh:*` route.
pub(super) fn serve(route: &str, opener: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if !super::is_route(route) {
        return None;
    }
    let args = unpack_args(opener);
    let res = match route {
        "mesh:start_node" => serve_start_node(&args),
        "mesh:stop_node" => serve_stop_node(&args),
        "mesh:addr" => serve_addr(&args),
        "mesh:set_default_node" => serve_set_default_node(&args),
        "mesh:add_link" => serve_add_link(&args),
        "mesh:add_link_ssh" => serve_add_link_ssh(&args),
        "mesh:accept_link_ssh" => serve_accept_link_ssh(&args),
        "mesh:drop_link" => serve_drop_link(&args),
        "mesh:set_endpoints" => serve_set_endpoints(&args),
        "mesh:endpoints" => serve_endpoints(&args),
        "mesh:configure_names" => serve_configure_names(&args),
        "mesh:set_names" => serve_set_names(&args),
        "mesh:clear_names" => serve_clear_names(&args),
        "mesh:resolve_name" => serve_resolve_name(&args),
        "mesh:add_route" => serve_add_route(&args),
        "mesh:remove_route" => serve_remove_route(&args),
        "mesh:call_async" => serve_call_async(&args),
        "mesh:call_named" => serve_call_named(&args),
        "mesh:cancel_call" => serve_cancel_call(&args),
        "mesh:open" => serve_open(&args),
        "mesh:open_named" => serve_open_named(&args),
        "mesh:send" => serve_send(&args),
        "mesh:finish_send" => serve_finish_send(&args),
        "mesh:close" => serve_close(&args),
        "mesh:reply" => serve_reply(&args),
        "mesh:reply_error" => serve_reply_error(&args),
        "mesh:push_item" => serve_push_item(&args),
        "mesh:finish" => serve_finish(&args),
        "mesh:next_events" => serve_next_events(&args),
        "mesh:routes" => serve_routes(&args),
        "mesh:stats" => serve_stats(&args),
        _ => return None,
    };
    Some(res)
}

fn serve_start_node(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:start_node";
    let node_id = arg_u16(R, args, 0, "node_id")?;
    let raw_endpoint = arg_str(R, args, 1, "endpoint")?.to_owned();
    let routes = match args.get(2) {
        None | Some(Arg::Nil) => Vec::new(),
        Some(Arg::Str(csv)) => csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect(),
        Some(Arg::Strs(list)) => list.clone(),
        Some(Arg::List(items)) => items
            .iter()
            .filter_map(|it| match it {
                Arg::Str(s) if !s.is_empty() => Some(s.clone()),
                _ => None,
            })
            .collect(),
        Some(_) => {
            return Err(LeafError::invalid_argument(
                R,
                "routes must be csv string or list<string>",
            ));
        }
    };
    let tls_opts = parse_tls_options(R, args.get(3))?;
    let headers = parse_ws_headers(R, args.get(4))?;
    let accept_peers = match args.get(5) {
        None | Some(Arg::Nil) => false,
        Some(Arg::Bool(v)) => *v,
        Some(_) => {
            return Err(LeafError::invalid_argument(R, "accept_peers must be bool"));
        }
    };
    let inbound_limits = match args.get(6) {
        None | Some(Arg::Nil) => None,
        Some(Arg::Map(entries)) => {
            let read = |key: &str| -> Result<usize, LeafError> {
                match entries.iter().find(|(name, _)| name == key).map(|(_, v)| v) {
                    Some(Arg::Int(n)) if *n > 0 => usize::try_from(*n)
                        .map_err(|_| LeafError::invalid_argument(R, "invalid inbound limit")),
                    _ => Err(LeafError::invalid_argument(
                        R,
                        "missing or invalid inbound limit",
                    )),
                }
            };
            Some(InboundLimits {
                per_connection: read("per_connection")?,
                global: read("global")?,
                payload_bytes: read("payload_bytes")?,
            })
        }
        _ => {
            return Err(LeafError::invalid_argument(
                R,
                "inbound limits must be a map",
            ));
        }
    };
    let target = resolve_bind_endpoint(&raw_endpoint).map_err(|err| {
        if err.kind() == io::ErrorKind::InvalidInput {
            LeafError::invalid_argument(R, err.to_string())
        } else {
            LeafError::from_io(R, &raw_endpoint, &err)
        }
    })?;
    if !target.is_tls() && tls_opts.is_some() {
        return Err(LeafError::invalid_argument(
            R,
            "tls config requires a tls:// or wss:// endpoint",
        ));
    }
    if !target.is_ws() && !headers.is_empty() {
        return Err(LeafError::invalid_argument(
            R,
            "headers require a ws:// or wss:// endpoint",
        ));
    }
    let (tls_server, tls_client) = if target.is_tls() {
        let opts = tls_opts.ok_or_else(|| {
            LeafError::invalid_argument(
                R,
                "tls:// or wss:// mesh node requires TlsConfig with cert and key",
            )
        })?;
        (
            Some(build_server_bundle(R, &opts)?),
            Some(build_client_bundle(R, Some(&opts))?),
        )
    } else {
        (None, None)
    };
    let handle = spawn_node_instance_with_options(
        node_id,
        target,
        routes,
        tls_server,
        tls_client,
        headers,
        accept_peers,
        inbound_limits,
    )
    .map_err(|err| LeafError::from_io(R, &raw_endpoint, &err))?;
    let mut guard = match registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if inbound_limits.is_none()
        && guard.nodes.len() == guard.hosted_nodes.len()
        && guard.default_policy == DefaultNodePolicy::Cleared
    {
        guard.default_policy = DefaultNodePolicy::AutoSingle;
    }
    let handle_id = guard.next_id;
    guard.next_id = guard.next_id.saturating_add(1);
    if inbound_limits.is_some() {
        guard.hosted_nodes.insert(handle_id);
    }
    guard.nodes.insert(handle_id, handle);
    Ok(Reply::Int(handle_id))
}

fn serve_stop_node(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:stop_node";
    let handle_id = arg_int(R, args, 0, "handle")?;
    Ok(Reply::Bool(stop_one_node(handle_id)))
}

fn serve_addr(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:addr";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let node = lookup_node(R, handle_id)?;
    Ok(Reply::Str(node.bound_addr().to_owned()))
}

fn serve_set_default_node(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:set_default_node";
    let mut guard = match registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    match args.first() {
        None | Some(Arg::Nil | Arg::Int(0)) => {
            guard.default_policy = DefaultNodePolicy::Cleared;
            Ok(Reply::Unit)
        }
        Some(Arg::Int(id)) if *id > 0 => {
            if !guard.nodes.contains_key(id) || guard.hosted_nodes.contains(id) {
                return Err(LeafError::unavailable(
                    R,
                    format!("unknown mesh node handle {id}"),
                ));
            }
            guard.default_policy = DefaultNodePolicy::Pinned(*id);
            Ok(Reply::Unit)
        }
        Some(_) => Err(LeafError::invalid_argument(
            R,
            "handle must be positive node id, 0, or nil",
        )),
    }
}

fn serve_add_link(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:add_link";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let peer_id = arg_u16(R, args, 1, "peer_id")?;
    let raw_endpoint = arg_str(R, args, 2, "endpoint")?.to_owned();
    let tls_opts = parse_tls_options(R, args.get(3))?;
    let headers = parse_ws_headers(R, args.get(4))?;
    let target = resolve_endpoint(&raw_endpoint).map_err(|err| {
        if err.kind() == io::ErrorKind::InvalidInput {
            LeafError::invalid_argument(R, err.to_string())
        } else {
            LeafError::from_io(R, &raw_endpoint, &err)
        }
    })?;
    let is_tls = target.is_tls();
    if !is_tls && tls_opts.is_some() {
        return Err(LeafError::invalid_argument(
            R,
            "tls config requires a tls:// or wss:// endpoint",
        ));
    }
    if !target.is_ws() && !headers.is_empty() {
        return Err(LeafError::invalid_argument(
            R,
            "headers require a ws:// or wss:// endpoint",
        ));
    }
    let node = lookup_node(R, handle_id)?;
    let tls = if is_tls {
        if let Some(opts) = tls_opts.as_ref() {
            Some(build_client_bundle(R, Some(opts))?)
        } else if node.has_tls_client() {
            None
        } else {
            Some(build_client_bundle(R, None)?)
        }
    } else {
        None
    };
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::AddLink {
        peer_id,
        target,
        tls,
        headers,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(ok)) => Ok(Reply::Bool(ok)),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn parse_ssh_dial_config(
    route: &'static str,
    raw_endpoint: &str,
    config_arg: &Arg,
) -> Result<SshDialProfile, LeafError> {
    let Arg::Map(entries) = config_arg else {
        return Err(LeafError::invalid_argument(
            route,
            "ssh config must be a map",
        ));
    };
    let mut user: Option<&str> = None;
    let mut identity_file: Option<&str> = None;
    let mut known_hosts_file: Option<&str> = None;
    let mut connect_timeout_secs: Option<Option<u16>> = None;

    for (key, val) in entries {
        match key.as_str() {
            "user" => {
                if user.is_some() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "duplicate user in ssh config",
                    ));
                }
                let Arg::Str(s) = val else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "ssh config user must be string",
                    ));
                };
                user = Some(s.as_str());
            }
            "identity_file" => {
                if identity_file.is_some() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "duplicate identity_file in ssh config",
                    ));
                }
                let Arg::Str(s) = val else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "ssh config identity_file must be string",
                    ));
                };
                identity_file = Some(s.as_str());
            }
            "known_hosts_file" => {
                if known_hosts_file.is_some() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "duplicate known_hosts_file in ssh config",
                    ));
                }
                let Arg::Str(s) = val else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "ssh config known_hosts_file must be string",
                    ));
                };
                known_hosts_file = Some(s.as_str());
            }
            "connect_timeout_secs" => {
                if connect_timeout_secs.is_some() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "duplicate connect_timeout_secs in ssh config",
                    ));
                }
                match val {
                    Arg::Nil => connect_timeout_secs = Some(None),
                    Arg::Int(v) => {
                        let secs = u16::try_from(*v).map_err(|_| {
                            LeafError::invalid_argument(
                                route,
                                "ssh connect timeout must be between 1 and 60 seconds",
                            )
                        })?;
                        connect_timeout_secs = Some(Some(secs));
                    }
                    _ => {
                        return Err(LeafError::invalid_argument(
                            route,
                            "ssh config connect_timeout_secs must be int or nil",
                        ));
                    }
                }
            }
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    "unexpected field in ssh config",
                ));
            }
        }
    }

    let user =
        user.ok_or_else(|| LeafError::invalid_argument(route, "missing user in ssh config"))?;
    let identity_file = identity_file
        .ok_or_else(|| LeafError::invalid_argument(route, "missing identity_file in ssh config"))?;
    let known_hosts_file = known_hosts_file.ok_or_else(|| {
        LeafError::invalid_argument(route, "missing known_hosts_file in ssh config")
    })?;

    let profile = SshDialProfile::new(raw_endpoint, user, identity_file, known_hosts_file)
        .map_err(|err| LeafError::invalid_argument(route, err.to_string()))?;
    let timeout = connect_timeout_secs
        .flatten()
        .unwrap_or(DEFAULT_CONNECT_TIMEOUT_SECS);
    profile
        .with_connect_timeout_secs(timeout)
        .map_err(|err| LeafError::invalid_argument(route, err.to_string()))
}

fn map_ssh_cmd_error(route: &'static str, msg: &str) -> LeafError {
    let (kind, text): (LeafErrorKind, String) = if msg == SshPolicyError::SelfPeer.to_string()
        || msg == SshPolicyError::InvalidSocketPath.to_string()
        || msg == SshIngressError::InvalidSocketPath.to_string()
    {
        (LeafErrorKind::InvalidArgument, msg.to_owned())
    } else if msg == SshPolicyError::RoleConflict.to_string()
        || msg == SshIngressError::PathAlreadyExists.to_string()
    {
        (LeafErrorKind::AlreadyExists, msg.to_owned())
    } else if msg == SshIngressError::PathAlreadyBound.to_string() {
        (LeafErrorKind::AddrInUse, msg.to_owned())
    } else if msg == SshIngressError::ParentMissing.to_string() {
        (LeafErrorKind::NotFound, msg.to_owned())
    } else if msg == SshIngressError::ParentNotDirectory.to_string() {
        (LeafErrorKind::NotADirectory, msg.to_owned())
    } else if msg == SshIngressError::ParentWrongOwner.to_string()
        || msg == SshIngressError::ParentUnsafePermissions.to_string()
        || msg == SshIngressError::PermissionFailed.to_string()
    {
        (LeafErrorKind::Permission, msg.to_owned())
    } else if msg == SshIngressError::TokenExhausted.to_string()
        || msg == SshSupervisorError::QueueFull.to_string()
        || msg == SshSupervisorError::Closed.to_string()
        || msg == SshSupervisorError::InitFailed.to_string()
    {
        (LeafErrorKind::Unavailable, msg.to_owned())
    } else if msg == SshIngressError::MetadataFailed.to_string()
        || msg == SshIngressError::BindFailed.to_string()
        || msg == "failed to allocate ssh dial attempt"
        || msg == "ssh dial generation mismatch"
        || msg == "failed to register ssh ingress listener with reactor"
    {
        (LeafErrorKind::Io, msg.to_owned())
    } else {
        (LeafErrorKind::Io, "ssh link operation failed".to_owned())
    };
    LeafError::with_kind_and_path(kind, route, "", text)
}

fn serve_add_link_ssh(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:add_link_ssh";
    if args.len() != 4 {
        return Err(LeafError::invalid_argument(
            R,
            "mesh:add_link_ssh requires exactly 4 arguments",
        ));
    }
    let handle_id = arg_int(R, args, 0, "handle")?;
    let peer_id = arg_u16(R, args, 1, "peer_id")?;
    let raw_endpoint = arg_str(R, args, 2, "endpoint")?;
    let profile = parse_ssh_dial_config(R, raw_endpoint, &args[3])?;
    let node = lookup_unhosted_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::AddLinkSsh {
        peer_id,
        profile,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(ok)) => Ok(Reply::Bool(ok)),
        Ok(Err(msg)) => Err(map_ssh_cmd_error(R, &msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_accept_link_ssh(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:accept_link_ssh";
    if args.len() != 3 {
        return Err(LeafError::invalid_argument(
            R,
            "mesh:accept_link_ssh requires exactly 3 arguments",
        ));
    }
    let handle_id = arg_int(R, args, 0, "handle")?;
    let peer_id = arg_u16(R, args, 1, "peer_id")?;
    let raw_socket_path = arg_str(R, args, 2, "socket_path")?;
    let socket_path = SshPeerTarget::validate_ingress_socket_path(Path::new(raw_socket_path))
        .map_err(|err| LeafError::invalid_argument(R, err.to_string()))?;
    let node = lookup_unhosted_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::AcceptLinkSsh {
        peer_id,
        socket_path,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(ok)) => Ok(Reply::Bool(ok)),
        Ok(Err(msg)) => Err(map_ssh_cmd_error(R, &msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_drop_link(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:drop_link";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let peer_id = arg_u16(R, args, 1, "peer_id")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::DropLink { peer_id, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    Ok(Reply::Bool(rx.recv().unwrap_or(false)))
}

fn serve_add_route(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:add_route";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let route = arg_str(R, args, 1, "route")?.trim().to_owned();
    if route.is_empty() {
        return Err(LeafError::invalid_argument(R, "route must be non-empty"));
    }
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::AddRoute { route, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    rx.recv()
        .map(Reply::Bool)
        .map_err(|_| LeafError::unavailable(R, "mesh node stopped"))
}

fn serve_remove_route(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:remove_route";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let route = arg_str(R, args, 1, "route")?.trim().to_owned();
    if route.is_empty() {
        return Err(LeafError::invalid_argument(R, "route must be non-empty"));
    }
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::RemoveRoute { route, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    Ok(Reply::Bool(rx.recv().unwrap_or(false)))
}

fn serve_call_async(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:call_async";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let req_id = arg_int(R, args, 1, "req_id")?;
    let target_route = arg_str(R, args, 2, "route")?.to_owned();
    let payload = args.get(3).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    if !node.send_cmd(NodeCmd::CallAsync {
        req_id,
        route: target_route,
        payload,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    Ok(Reply::Unit)
}

fn serve_call_named(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:call_named";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let req_id = arg_int(R, args, 1, "req_id")?;
    let name = arg_str(R, args, 2, "name")?.to_owned();
    let route = arg_str(R, args, 3, "operation")?.to_owned();
    let payload = args.get(4).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    if !node.send_cmd(NodeCmd::CallNamed {
        req_id,
        name,
        route,
        payload,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    Ok(Reply::Unit)
}

fn serve_cancel_call(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:cancel_call";
    let node = lookup_node(R, arg_int(R, args, 0, "handle")?)?;
    let req_id = arg_int(R, args, 1, "req_id")?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::CancelCall { req_id, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    rx.recv_timeout(std::time::Duration::from_millis(50))
        .map(Reply::Bool)
        .map_err(|_| LeafError::unavailable(R, "mesh cancellation unconfirmed"))
}

fn serve_open(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:open";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let target_route = arg_str(R, args, 1, "route")?.to_owned();
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Open {
        route: target_route.clone(),
        payload,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(stream_id)) => Ok(Reply::Int(stream_id)),
        Ok(Err(msg)) => Err(transport_call_error(R, &target_route, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn map_open_named_error(
    route: &'static str,
    name: &str,
    operation: &str,
    err: OpenNamedError,
) -> LeafError {
    match err {
        OpenNamedError::Resolve(resolve_err) => {
            let (kind, msg) = match &resolve_err {
                ResolveError::Denied => (LeafErrorKind::Permission, "naming_disabled"),
                ResolveError::Invalid(_) => (LeafErrorKind::InvalidArgument, "invalid_name"),
                ResolveError::Missing => (LeafErrorKind::NotFound, "name_not_found"),
                ResolveError::Ambiguous(_) => (LeafErrorKind::AlreadyExists, "name_ambiguous"),
            };
            LeafError::with_kind_and_path(kind, route, name, msg)
        }
        OpenNamedError::Delivery(msg) => {
            let kind = match msg.as_str() {
                "naming_disabled" => LeafErrorKind::Permission,
                "malformed_named_open" | "nested_named_open" | "wrong_node_id" => {
                    LeafErrorKind::InvalidArgument
                }
                "stale_incarnation" | "missing_local_operation" | "no_route" => {
                    LeafErrorKind::NotFound
                }
                _ => LeafErrorKind::Io,
            };
            LeafError::with_kind_and_path(kind, route, operation, msg)
        }
    }
}

fn serve_open_named(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:open_named";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let name = arg_str(R, args, 1, "name")?.to_owned();
    let operation = arg_str(R, args, 2, "operation")?.to_owned();
    let payload = args.get(3).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::OpenNamed {
        name: name.clone(),
        route: operation.clone(),
        payload,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(stream_id)) => Ok(Reply::Int(stream_id)),
        Ok(Err(err)) => Err(map_open_named_error(R, &name, &operation, err)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_send(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:send";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let stream_id = arg_int(R, args, 1, "stream_id")?;
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Send {
        stream_id,
        payload,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_finish_send(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:finish_send";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let stream_id = arg_int(R, args, 1, "stream_id")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::FinishSend { stream_id, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_close(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:close";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let stream_id = arg_int(R, args, 1, "stream_id")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Close { stream_id, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

const REPLY_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

fn recv_reply_ack(
    route: &'static str,
    rx: &mpsc::Receiver<Result<(), String>>,
) -> Result<Reply, LeafError> {
    match rx.recv_timeout(REPLY_ACK_TIMEOUT) {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(route, msg)),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(LeafError::unavailable(route, "mesh node stopped"))
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            Err(LeafError::unavailable(route, "mesh reply unconfirmed"))
        }
    }
}

fn serve_reply(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:reply";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let in_id = arg_int(R, args, 1, "in_id")?;
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Reply { in_id, payload, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    recv_reply_ack(R, &rx)
}

fn serve_reply_error(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:reply_error";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let in_id = arg_int(R, args, 1, "in_id")?;
    let message = arg_str(R, args, 2, "message")?.to_owned();
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::ReplyError { in_id, message, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    recv_reply_ack(R, &rx)
}

fn serve_push_item(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:push_item";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let in_id = arg_int(R, args, 1, "in_id")?;
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::PushItem { in_id, payload, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(sent)) => Ok(Reply::Bool(sent)),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_finish(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:finish";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let in_id = arg_int(R, args, 1, "in_id")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Finish { in_id, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_next_events(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:next_events";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let timeout_ms = match args.get(1) {
        Some(Arg::Int(v)) => *v,
        None | Some(Arg::Nil) => 50,
        Some(_) => return Err(LeafError::invalid_argument(R, "timeout_ms must be int")),
    };
    let max_batch = match args.get(2) {
        Some(Arg::Int(v)) if *v > 0 => usize::try_from(*v).unwrap_or(128),
        None | Some(Arg::Nil | Arg::Int(_)) => 128,
        Some(_) => return Err(LeafError::invalid_argument(R, "max_batch must be int")),
    };
    let server_only = match args.get(3) {
        None | Some(Arg::Nil) => false,
        Some(Arg::Bool(v)) => *v,
        Some(_) => return Err(LeafError::invalid_argument(R, "server_only must be bool")),
    };
    let node = lookup_node(R, handle_id)?;
    let evs = node.next_events_filtered_result(timeout_ms, max_batch, server_only)?;
    Ok(Reply::List(evs.into_iter().map(value_to_reply).collect()))
}

fn serve_set_endpoints(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:set_endpoints";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let mut endpoints = match args.get(1) {
        Some(Arg::Strs(items)) => items.clone(),
        Some(Arg::List(items)) => items
            .iter()
            .map(|item| match item {
                Arg::Str(s) => Ok(s.clone()),
                _ => Err(LeafError::invalid_argument(
                    R,
                    "endpoints must contain only strings",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(LeafError::invalid_argument(
                R,
                "endpoints must be a string list",
            ));
        }
    };
    if endpoints.len() > MAX_LSA_ENDPOINTS
        || !endpoints
            .iter()
            .all(|endpoint| valid_mesh_endpoint(endpoint))
    {
        return Err(LeafError::invalid_argument(R, "invalid endpoints"));
    }
    endpoints.sort();
    endpoints.dedup();
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::SetEndpoints { endpoints, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    rx.recv()
        .map(Reply::Bool)
        .map_err(|_| LeafError::unavailable(R, "mesh node stopped"))
}

fn serve_endpoints(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:endpoints";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Endpoints { tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    rx.recv()
        .map(value_to_reply)
        .map_err(|_| LeafError::unavailable(R, "mesh node stopped"))
}

fn map_publish_error(route: &'static str, err: &NamePublishError) -> LeafError {
    let kind = match err {
        NamePublishError::NotConfigured => LeafErrorKind::Permission,
        NamePublishError::OriginMismatch
        | NamePublishError::InvalidConfig(_)
        | NamePublishError::InvalidNames(_) => LeafErrorKind::InvalidArgument,
        NamePublishError::SealFailed(_) => LeafErrorKind::Io,
    };
    LeafError::with_kind_and_path(kind, route, "", err.to_string())
}

fn map_resolve_error(route: &'static str, err: &ResolveError) -> LeafError {
    let kind = match err {
        ResolveError::Invalid(_) => LeafErrorKind::InvalidArgument,
        ResolveError::Denied => LeafErrorKind::Permission,
        ResolveError::Missing => LeafErrorKind::NotFound,
        ResolveError::Ambiguous(_) => LeafErrorKind::AlreadyExists,
    };
    LeafError::with_kind_and_path(kind, route, "", err.to_string())
}

fn parse_key_32(route: &'static str, arg: &Arg, field: &str) -> Result<[u8; 32], LeafError> {
    let Arg::Bytes(bytes) = arg else {
        return Err(LeafError::invalid_argument(
            route,
            format!("{field} must be 32 bytes"),
        ));
    };
    bytes.as_slice().try_into().map_err(|_| {
        LeafError::invalid_argument(route, format!("{field} must be exactly 32 bytes"))
    })
}

fn parse_pin_origin(route: &'static str, key: &str) -> Result<u16, LeafError> {
    if key.is_empty()
        || !key.bytes().all(|b| b.is_ascii_digit())
        || (key.len() > 1 && key.starts_with('0'))
    {
        return Err(LeafError::invalid_argument(
            route,
            "config.pins keys must be canonical decimal u16 strings",
        ));
    }
    key.parse::<u16>().map_err(|_| {
        LeafError::invalid_argument(
            route,
            "config.pins keys must be canonical decimal u16 strings",
        )
    })
}

fn parse_name_config(
    route: &'static str,
    entries: &[(String, Arg)],
    local_origin: u16,
) -> Result<NameTrustConfig, LeafError> {
    let mut scope_id: Option<String> = None;
    let mut epoch: Option<u64> = None;
    let mut signing_seed: Option<[u8; 32]> = None;
    let mut directory_key: Option<[u8; 32]> = None;
    let mut pins: Option<BTreeMap<u16, [u8; 32]>> = None;

    for (key, val) in entries {
        match key.as_str() {
            "scope" => {
                if scope_id.is_some() {
                    return Err(LeafError::invalid_argument(route, "duplicate config.scope"));
                }
                let Arg::Str(s) = val else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "config.scope must be string",
                    ));
                };
                if s.is_empty() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "config.scope must be non-empty",
                    ));
                }
                scope_id = Some(s.clone());
            }
            "epoch" => {
                if epoch.is_some() {
                    return Err(LeafError::invalid_argument(route, "duplicate config.epoch"));
                }
                let Arg::Int(n) = val else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "config.epoch must be non-negative int",
                    ));
                };
                let parsed = u64::try_from(*n).map_err(|_| {
                    LeafError::invalid_argument(route, "config.epoch must be non-negative int")
                })?;
                epoch = Some(parsed);
            }
            "signing_key" => {
                if signing_seed.is_some() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "duplicate config.signing_key",
                    ));
                }
                signing_seed = Some(parse_key_32(route, val, "config.signing_key")?);
            }
            "directory_key" => {
                if directory_key.is_some() {
                    return Err(LeafError::invalid_argument(
                        route,
                        "duplicate config.directory_key",
                    ));
                }
                directory_key = Some(parse_key_32(route, val, "config.directory_key")?);
            }
            "pins" => {
                if pins.is_some() {
                    return Err(LeafError::invalid_argument(route, "duplicate config.pins"));
                }
                let Arg::Map(pin_entries) = val else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "config.pins must be map",
                    ));
                };
                let mut map = BTreeMap::new();
                for (origin_str, key_arg) in pin_entries {
                    let origin = parse_pin_origin(route, origin_str)?;
                    let key_bytes = parse_key_32(route, key_arg, "config.pins entry")?;
                    if map.insert(origin, key_bytes).is_some() {
                        return Err(LeafError::invalid_argument(
                            route,
                            "duplicate origin in config.pins",
                        ));
                    }
                }
                pins = Some(map);
            }
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    "unexpected field in config",
                ));
            }
        }
    }

    Ok(NameTrustConfig {
        scope_id: scope_id
            .ok_or_else(|| LeafError::invalid_argument(route, "missing config.scope"))?,
        epoch: epoch.ok_or_else(|| LeafError::invalid_argument(route, "missing config.epoch"))?,
        local_origin,
        signing_seed: signing_seed
            .ok_or_else(|| LeafError::invalid_argument(route, "missing config.signing_key"))?,
        directory_key: directory_key
            .ok_or_else(|| LeafError::invalid_argument(route, "missing config.directory_key"))?,
        pins: pins.ok_or_else(|| LeafError::invalid_argument(route, "missing config.pins"))?,
    })
}

fn serve_configure_names(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:configure_names";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let node = lookup_node(R, handle_id)?;
    match args.get(1) {
        None | Some(Arg::Nil) => {
            let (tx, rx) = mpsc::channel();
            if !node.send_cmd(NodeCmd::DisableNames { tx }) {
                return Err(LeafError::unavailable(R, "mesh node stopped"));
            }
            rx.recv()
                .map(|_| Reply::Unit)
                .map_err(|_| LeafError::unavailable(R, "mesh node stopped"))
        }
        Some(Arg::Map(entries)) => {
            let config = parse_name_config(R, entries, node.node_id())?;
            let (tx, rx) = mpsc::channel();
            if !node.send_cmd(NodeCmd::ConfigureNames { config, tx }) {
                return Err(LeafError::unavailable(R, "mesh node stopped"));
            }
            match rx.recv() {
                Ok(Ok(())) => Ok(Reply::Unit),
                Ok(Err(err)) => Err(map_publish_error(R, &err)),
                Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
            }
        }
        Some(_) => Err(LeafError::invalid_argument(
            R,
            "config must be a NameConfig record or nil",
        )),
    }
}

fn serve_set_names(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:set_names";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let primary = arg_str(R, args, 1, "primary")?.to_owned();
    let aliases = match args.get(2) {
        None | Some(Arg::Nil) => Vec::new(),
        Some(Arg::Strs(v)) => v.clone(),
        Some(Arg::List(items)) => items
            .iter()
            .map(|item| match item {
                Arg::Str(s) => Ok(s.clone()),
                _ => Err(LeafError::invalid_argument(
                    R,
                    "aliases must contain only strings",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => {
            return Err(LeafError::invalid_argument(
                R,
                "aliases must be a string list or nil",
            ));
        }
    };
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::SetNames {
        primary,
        aliases,
        tx,
    }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(_names)) => Ok(Reply::Unit),
        Ok(Err(err)) => Err(map_publish_error(R, &err)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_clear_names(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:clear_names";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::ClearNames { tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(changed)) => Ok(Reply::Bool(changed)),
        Ok(Err(err)) => Err(map_publish_error(R, &err)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_resolve_name(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:resolve_name";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let name = arg_str(R, args, 1, "name")?.to_owned();
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::ResolveName { name, tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    match rx.recv() {
        Ok(Ok(identity)) => Ok(Reply::Map(vec![
            (
                "node_id".to_owned(),
                Reply::Int(i64::from(identity.node_id)),
            ),
            (
                "incarnation".to_owned(),
                Reply::Str(identity.incarnation.to_string()),
            ),
            ("primary".to_owned(), Reply::Str(identity.primary)),
            (
                "aliases".to_owned(),
                Reply::List(identity.aliases.into_iter().map(Reply::Str).collect()),
            ),
        ])),
        Ok(Err(err)) => Err(map_resolve_error(R, &err)),
        Err(_) => Err(LeafError::unavailable(R, "mesh node stopped")),
    }
}

fn serve_routes(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:routes";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Routes { tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    rx.recv()
        .map(value_to_reply)
        .map_err(|_| LeafError::unavailable(R, "mesh node stopped"))
}

fn serve_stats(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:stats";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::Stats { tx }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    rx.recv()
        .map(value_to_reply)
        .map_err(|_| LeafError::unavailable(R, "mesh node stopped"))
}
