//! Public `faber_leaf_net::mesh::serve` helpers, RAII node-handle cleanup, and bounded polling
//! utilities for live OpenSSH mesh integration tests.

use faber_leaf_net::mesh::{reset_handles, serve};
use faber_leaf_net::{Arg, Reply, TEST_LOCK};
use std::path::Path;
use std::sync::MutexGuard;
use std::thread;
use std::time::{Duration, Instant};

/// RAII test serialization and handle cleanup guard using `faber_leaf_net::TEST_LOCK`.
pub struct MeshSuiteGuard {
    _lock: MutexGuard<'static, ()>,
}

impl MeshSuiteGuard {
    /// Acquire `TEST_LOCK` and reset all active mesh handles before starting a test.
    pub fn acquire() -> Self {
        let lock = match TEST_LOCK.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        reset_handles();
        Self { _lock: lock }
    }
}

impl Drop for MeshSuiteGuard {
    fn drop(&mut self) {
        reset_handles();
    }
}

/// Dispatch a public `mesh:*` route via `faber_leaf_net::mesh::serve`.
///
/// # Errors
///
/// Returns an error if the route is unrecognized or returns a `LeafError`.
pub fn mesh_call(route: &str, args: &[Arg]) -> Result<Reply, String> {
    let outcome = serve(route, args).ok_or_else(|| format!("unknown mesh route: {route}"))?;
    outcome.map_err(|err| format!("{route} failed: {err}"))
}

/// Start a mesh node on a private Unix domain socket (zero IP listeners) with optional routes.
///
/// # Errors
///
/// Returns an error if `mesh:start_node` fails or returns an unexpected reply type.
pub fn start_unix_node(node_id: u16, sock_path: &Path, routes: &[&str]) -> Result<i64, String> {
    start_unix_node_with_accept(node_id, sock_path, routes, false)
}

/// Start a mesh node on a private Unix domain socket with `accept_peers = true`.
///
/// # Errors
///
/// Returns an error if `mesh:start_node` fails or returns an unexpected reply type.
pub fn start_unix_node_accepting(
    node_id: u16,
    sock_path: &Path,
    routes: &[&str],
) -> Result<i64, String> {
    start_unix_node_with_accept(node_id, sock_path, routes, true)
}

fn start_unix_node_with_accept(
    node_id: u16,
    sock_path: &Path,
    routes: &[&str],
    accept_peers: bool,
) -> Result<i64, String> {
    let sock_str = sock_path
        .to_str()
        .ok_or_else(|| "unix socket path is not valid UTF-8".to_owned())?
        .to_owned();
    let route_list: Vec<String> = routes.iter().map(|r| (*r).to_owned()).collect();
    let reply = mesh_call(
        "mesh:start_node",
        &[
            Arg::Int(i64::from(node_id)),
            Arg::Str(sock_str),
            Arg::Strs(route_list),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(accept_peers),
        ],
    )?;
    match reply {
        Reply::Int(handle) => Ok(handle),
        other => Err(format!(
            "mesh:start_node returned unexpected reply: {other:?}"
        )),
    }
}

/// Link two nodes bidirectionally over their private Unix primary sockets.
///
/// # Errors
///
/// Returns an error if either `mesh:add_link` call fails.
pub fn link_unix_pair(
    h_a: i64,
    id_a: u16,
    sock_a: &Path,
    h_b: i64,
    id_b: u16,
    sock_b: &Path,
) -> Result<(), String> {
    let a_str = sock_a
        .to_str()
        .ok_or_else(|| "sock_a is not valid UTF-8".to_owned())?
        .to_owned();
    let b_str = sock_b
        .to_str()
        .ok_or_else(|| "sock_b is not valid UTF-8".to_owned())?
        .to_owned();
    if mesh_call(
        "mesh:add_link",
        &[Arg::Int(h_a), Arg::Int(i64::from(id_b)), Arg::Str(b_str)],
    )? != Reply::Bool(true)
    {
        return Err(format!("mesh:add_link failed linking {id_a} -> {id_b}"));
    }
    if mesh_call(
        "mesh:add_link",
        &[Arg::Int(h_b), Arg::Int(i64::from(id_a)), Arg::Str(a_str)],
    )? != Reply::Bool(true)
    {
        return Err(format!("mesh:add_link failed linking {id_b} -> {id_a}"));
    }
    Ok(())
}

/// Assert `route` is currently absent from `handle`'s routing table.
///
/// # Errors
///
/// Returns an error if querying `mesh:routes` fails or `route` is present.
pub fn assert_route_absent(handle: i64, route: &str) -> Result<(), String> {
    let reply = mesh_call("mesh:routes", &[Arg::Int(handle)])?;
    let Some(Reply::List(rows)) = field(&reply, "routes") else {
        return Err(format!("mesh:routes missing list on handle {handle}"));
    };
    if rows
        .iter()
        .any(|row| field_str(row, "route") == Some(route))
    {
        return Err(format!(
            "route `{route}` unexpectedly present on handle {handle}"
        ));
    }
    Ok(())
}

/// Read an integer field from `mesh:stats` on `handle`.
///
/// # Errors
///
/// Returns an error if `mesh:stats` fails or the requested field is absent.
pub fn stats_i64(handle: i64, key: &str) -> Result<i64, String> {
    let stats = mesh_call("mesh:stats", &[Arg::Int(handle)])?;
    field_i64(&stats, key)
        .ok_or_else(|| format!("mesh:stats missing integer field `{key}` on handle {handle}"))
}

/// Configure `mesh:accept_link_ssh` for `(peer_id, sock)` on `handle`.
///
/// # Errors
///
/// Returns an error if the call fails or returns an unexpected reply.
pub fn accept_link_ssh(handle: i64, peer_id: u16, sock: &Path) -> Result<bool, String> {
    let sock_str = sock
        .to_str()
        .ok_or_else(|| "ingress socket path is not valid UTF-8".to_owned())?
        .to_owned();
    match mesh_call(
        "mesh:accept_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(i64::from(peer_id)),
            Arg::Str(sock_str),
        ],
    )? {
        Reply::Bool(b) => Ok(b),
        other => Err(format!(
            "mesh:accept_link_ssh returned unexpected reply: {other:?}"
        )),
    }
}

/// Configure `mesh:add_link_ssh` for `(peer_id, endpoint, login, key, kh)` on `handle`.
///
/// # Errors
///
/// Returns an error if the call fails or returns an unexpected reply.
pub fn add_link_ssh(
    handle: i64,
    peer_id: u16,
    endpoint: &str,
    login: &str,
    identity_file: &Path,
    known_hosts_file: &Path,
) -> Result<bool, String> {
    let cfg = ssh_config_arg(login, identity_file, known_hosts_file)?;
    match mesh_call(
        "mesh:add_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(i64::from(peer_id)),
            Arg::Str(endpoint.to_owned()),
            cfg,
        ],
    )? {
        Reply::Bool(b) => Ok(b),
        other => Err(format!(
            "mesh:add_link_ssh returned unexpected reply: {other:?}"
        )),
    }
}

/// Drop `peer_id` on `handle` via `mesh:drop_link`.
///
/// # Errors
///
/// Returns an error if the call fails or returns an unexpected reply.
pub fn drop_link(handle: i64, peer_id: u16) -> Result<bool, String> {
    match mesh_call(
        "mesh:drop_link",
        &[Arg::Int(handle), Arg::Int(i64::from(peer_id))],
    )? {
        Reply::Bool(b) => Ok(b),
        other => Err(format!(
            "mesh:drop_link returned unexpected reply: {other:?}"
        )),
    }
}

/// Add an ordinary link via `mesh:add_link`.
///
/// # Errors
///
/// Returns an error if `mesh:add_link` rejects the request or path is invalid.
pub fn add_link_plain(handle: i64, peer_id: u16, endpoint: &Path) -> Result<bool, String> {
    let ep_str = endpoint
        .to_str()
        .ok_or_else(|| "endpoint path is not valid UTF-8".to_owned())?
        .to_owned();
    match mesh_call(
        "mesh:add_link",
        &[
            Arg::Int(handle),
            Arg::Int(i64::from(peer_id)),
            Arg::Str(ep_str),
        ],
    )? {
        Reply::Bool(b) => Ok(b),
        other => Err(format!(
            "mesh:add_link returned unexpected reply: {other:?}"
        )),
    }
}

/// Stop a running mesh node via `mesh:stop_node`.
///
/// # Errors
///
/// Returns an error if `mesh:stop_node` fails or returns `false`.
pub fn stop_node(handle: i64) -> Result<(), String> {
    match mesh_call("mesh:stop_node", &[Arg::Int(handle)])? {
        Reply::Bool(true) => Ok(()),
        Reply::Bool(false) => Err(format!("mesh:stop_node returned false for handle {handle}")),
        other => Err(format!(
            "mesh:stop_node returned unexpected reply: {other:?}"
        )),
    }
}

/// Build the `mesh:add_link_ssh` configuration map argument.
///
/// # Errors
///
/// Returns an error if either path is not valid UTF-8.
pub fn ssh_config_arg(
    login: &str,
    identity_file: &Path,
    known_hosts_file: &Path,
) -> Result<Arg, String> {
    let id_str = identity_file
        .to_str()
        .ok_or_else(|| "identity_file is not valid UTF-8".to_owned())?
        .to_owned();
    let kh_str = known_hosts_file
        .to_str()
        .ok_or_else(|| "known_hosts_file is not valid UTF-8".to_owned())?
        .to_owned();
    Ok(Arg::Map(vec![
        ("user".to_owned(), Arg::Str(login.to_owned())),
        ("identity_file".to_owned(), Arg::Str(id_str)),
        ("known_hosts_file".to_owned(), Arg::Str(kh_str)),
    ]))
}

/// Look up a map field on a [`Reply`].
pub fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Look up a string field on a [`Reply`].
pub fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key)? {
        Reply::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Look up an integer field on a [`Reply`].
pub fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key)? {
        Reply::Int(v) => Some(*v),
        _ => None,
    }
}

/// Look up a boolean field on a [`Reply`].
pub fn field_bool(reply: &Reply, key: &str) -> Option<bool> {
    match field(reply, key)? {
        Reply::Bool(v) => Some(*v),
        _ => None,
    }
}

/// Poll `mesh:routes` until `route` matches `(hops, next_hop)` or `timeout` elapses.
///
/// # Errors
///
/// Returns an error if querying `mesh:routes` fails or the route does not converge in time.
pub fn wait_route(
    handle: i64,
    route: &str,
    want_hops: u8,
    want_next_hop: u16,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    let hops_i64 = i64::from(want_hops);
    let nh_i64 = i64::from(want_next_hop);
    loop {
        let reply = mesh_call("mesh:routes", &[Arg::Int(handle)])?;
        if let Some(Reply::List(rows)) = field(&reply, "routes")
            && rows.iter().any(|row| {
                field_str(row, "route") == Some(route)
                    && field_i64(row, "hops") == Some(hops_i64)
                    && field_i64(row, "next_hop") == Some(nh_i64)
            })
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for route `{route}` (hops={want_hops}, next_hop={want_next_hop}) on handle {handle}"
            ));
        }
        thread::sleep(Duration::from_millis(15));
    }
}

/// Poll `mesh:routes` until `route` is absent or `timeout` elapses.
///
/// # Errors
///
/// Returns an error if querying `mesh:routes` fails or the route remains present past `timeout`.
pub fn wait_route_absent(handle: i64, route: &str, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        let reply = mesh_call("mesh:routes", &[Arg::Int(handle)])?;
        if let Some(Reply::List(rows)) = field(&reply, "routes")
            && rows
                .iter()
                .all(|row| field_str(row, "route") != Some(route))
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for withdrawal of route `{route}` on handle {handle}"
            ));
        }
        thread::sleep(Duration::from_millis(15));
    }
}

/// Poll `mesh:endpoints` until `(node_id, endpoint, hops, next_hop)` is present or `timeout` elapses.
///
/// # Errors
///
/// Returns an error if querying `mesh:endpoints` fails or the endpoint does not converge in time.
pub fn wait_endpoint_present(
    handle: i64,
    node_id: u16,
    endpoint: &str,
    want_hops: u8,
    want_next_hop: u16,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    let id_i64 = i64::from(node_id);
    let hops_i64 = i64::from(want_hops);
    let nh_i64 = i64::from(want_next_hop);
    loop {
        let reply = mesh_call("mesh:endpoints", &[Arg::Int(handle)])?;
        if let Reply::List(rows) = &reply
            && rows.iter().any(|row| {
                field_i64(row, "node_id") == Some(id_i64)
                    && field_str(row, "endpoint") == Some(endpoint)
                    && field_i64(row, "hops") == Some(hops_i64)
                    && field_i64(row, "next_hop") == Some(nh_i64)
            })
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for endpoint `{endpoint}` from node {node_id} on handle {handle}"
            ));
        }
        thread::sleep(Duration::from_millis(15));
    }
}

/// Poll `mesh:endpoints` until no row matches `node_id` or `timeout` elapses.
///
/// # Errors
///
/// Returns an error if querying `mesh:endpoints` fails or `node_id` remains present past `timeout`.
pub fn wait_endpoint_absent(handle: i64, node_id: u16, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    let id_i64 = i64::from(node_id);
    loop {
        let reply = mesh_call("mesh:endpoints", &[Arg::Int(handle)])?;
        if let Reply::List(rows) = &reply
            && rows
                .iter()
                .all(|row| field_i64(row, "node_id") != Some(id_i64))
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for endpoint withdrawal of node {node_id} on handle {handle}"
            ));
        }
        thread::sleep(Duration::from_millis(15));
    }
}

/// Drain up to `max_batch` events from `handle` with `timeout_ms` wait.
///
/// # Errors
///
/// Returns an error if `mesh:next_events` fails or returns a non-list reply.
pub fn next_events(handle: i64, timeout_ms: i64, max_batch: i64) -> Result<Vec<Reply>, String> {
    match mesh_call(
        "mesh:next_events",
        &[Arg::Int(handle), Arg::Int(timeout_ms), Arg::Int(max_batch)],
    )? {
        Reply::List(evs) => Ok(evs),
        other => Err(format!("mesh:next_events returned non-list: {other:?}")),
    }
}

/// Execute one single-reply RPC from `caller_handle` to `responder_handle` on `route`,
/// asserting exact `expected_hops` and round-trip payload equality.
///
/// # Errors
///
/// Returns an error if any `mesh:*` call fails, payload mismatches, or timeout expires.
pub fn run_roundtrip_rpc(
    caller_handle: i64,
    responder_handle: i64,
    req_id: i64,
    route: &str,
    payload: Arg,
    expected_hops: u8,
    timeout: Duration,
) -> Result<(), String> {
    let expected_reply = arg_to_expected_reply(&payload)?;
    mesh_call(
        "mesh:call_async",
        &[
            Arg::Int(caller_handle),
            Arg::Int(req_id),
            Arg::Str(route.to_owned()),
            payload,
        ],
    )?;

    let deadline = Instant::now() + timeout;
    let mut replied = false;
    while Instant::now() < deadline {
        if !replied {
            for ev in next_events(responder_handle, 15, 16)? {
                if field_str(&ev, "kind") == Some("request")
                    && field_str(&ev, "route") == Some(route)
                {
                    let in_id = field_i64(&ev, "in_id")
                        .ok_or_else(|| "request event missing in_id".to_owned())?;
                    let hops = field_i64(&ev, "hops")
                        .ok_or_else(|| "request event missing hops".to_owned())?;
                    if hops != i64::from(expected_hops) {
                        return Err(format!(
                            "responder observed hops={hops}, expected {expected_hops} on `{route}`"
                        ));
                    }
                    let req_body = field(&ev, "payload")
                        .ok_or_else(|| "request event missing payload".to_owned())?;
                    if req_body != &expected_reply {
                        return Err(format!("request payload mismatch on `{route}`"));
                    }
                    let reply_arg = reply_to_arg(req_body)?;
                    mesh_call(
                        "mesh:reply",
                        &[Arg::Int(responder_handle), Arg::Int(in_id), reply_arg],
                    )?;
                    replied = true;
                }
            }
        }
        for ev in next_events(caller_handle, 15, 16)? {
            if field_str(&ev, "kind") == Some("reply") && field_i64(&ev, "req_id") == Some(req_id) {
                if field_bool(&ev, "ok") != Some(true) {
                    return Err(format!("RPC `{route}` failed: {ev:?}"));
                }
                let hops =
                    field_i64(&ev, "hops").ok_or_else(|| "reply event missing hops".to_owned())?;
                if hops != i64::from(expected_hops) {
                    return Err(format!(
                        "caller observed hops={hops}, expected {expected_hops} on `{route}`"
                    ));
                }
                let data =
                    field(&ev, "data").ok_or_else(|| "reply event missing data".to_owned())?;
                if data != &expected_reply {
                    return Err(format!("reply payload mismatch on `{route}`"));
                }
                return Ok(());
            }
        }
    }
    Err(format!(
        "RPC `{route}` timed out after {}ms",
        timeout.as_millis()
    ))
}

fn arg_to_expected_reply(arg: &Arg) -> Result<Reply, String> {
    match arg {
        Arg::Str(s) => Ok(Reply::Str(s.clone())),
        Arg::Bytes(b) => Ok(Reply::Bytes(b.clone())),
        Arg::Int(v) => Ok(Reply::Int(*v)),
        Arg::Bool(v) => Ok(Reply::Bool(*v)),
        Arg::Nil => Ok(Reply::Nil),
        other => Err(format!("unsupported test arg variant: {other:?}")),
    }
}

fn reply_to_arg(reply: &Reply) -> Result<Arg, String> {
    match reply {
        Reply::Str(s) => Ok(Arg::Str(s.clone())),
        Reply::Bytes(b) => Ok(Arg::Bytes(b.clone())),
        Reply::Int(v) => Ok(Arg::Int(*v)),
        Reply::Bool(v) => Ok(Arg::Bool(*v)),
        Reply::Nil => Ok(Arg::Nil),
        other => Err(format!("unsupported test reply variant: {other:?}")),
    }
}
