//! Multi-node handle registry, argument validation, and command dispatch for `faber:mesh/*`.

use super::admin::{AdminCmd, admin_client};
use super::node::spawn_node_instance;
use super::types::{NodeCmd, NodeHandle};
use crate::channel::codec::{arg_to_value, unpack_args, value_to_reply};
use crate::error::LeafError;
use crate::value::{Arg, Reply};
use faber_channel_wire::Value;
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

struct NodeRegistry {
    next_id: i64,
    nodes: HashMap<i64, Arc<NodeHandle>>,
}

impl Default for NodeRegistry {
    fn default() -> Self {
        Self {
            next_id: 1,
            nodes: HashMap::new(),
        }
    }
}

static NODES: OnceLock<Mutex<NodeRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<NodeRegistry> {
    NODES.get_or_init(|| Mutex::new(NodeRegistry::default()))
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

fn stop_one_node(handle_id: i64) -> bool {
    let Some(reg) = NODES.get() else {
        return false;
    };
    let mut guard = match reg.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(handle) = guard.nodes.remove(&handle_id) {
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
    if route == "mesh:admin_call_many" {
        return Some(serve_admin_call_many(opener));
    }
    let args = unpack_args(opener);
    let res = match route {
        "mesh:start_node" => serve_start_node(&args),
        "mesh:stop_node" => serve_stop_node(&args),
        "mesh:add_link" => serve_add_link(&args),
        "mesh:drop_link" => serve_drop_link(&args),
        "mesh:call_async" => serve_call_async(&args),
        "mesh:reply" => serve_reply(&args),
        "mesh:reply_error" => serve_reply_error(&args),
        "mesh:next_events" => serve_next_events(&args),
        "mesh:routes" => serve_routes(&args),
        "mesh:stats" => serve_stats(&args),
        "mesh:admin_connect" => serve_admin_connect(&args),
        "mesh:admin_disconnect" => serve_admin_disconnect(&args),
        "mesh:admin_call" => serve_admin_call(&args),
        _ => return None,
    };
    Some(res)
}

fn serve_start_node(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:start_node";
    let node_id = arg_u16(R, args, 0, "node_id")?;
    let sock_path = arg_str(R, args, 1, "sock_path")?.to_owned();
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
    let handle = spawn_node_instance(node_id, sock_path.clone(), routes)
        .map_err(|err| LeafError::from_io(R, &sock_path, &err))?;
    let mut guard = match registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let handle_id = guard.next_id;
    guard.next_id = guard.next_id.saturating_add(1);
    guard.nodes.insert(handle_id, handle);
    Ok(Reply::Int(handle_id))
}

fn serve_stop_node(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:stop_node";
    let handle_id = arg_int(R, args, 0, "handle")?;
    Ok(Reply::Bool(stop_one_node(handle_id)))
}

fn serve_add_link(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:add_link";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let peer_id = arg_u16(R, args, 1, "peer_id")?;
    let sock_path = arg_str(R, args, 2, "sock_path")?.to_owned();
    let node = lookup_node(R, handle_id)?;
    let (tx, rx) = mpsc::channel();
    if !node.send_cmd(NodeCmd::AddLink {
        peer_id,
        sock_path,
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

fn serve_reply(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:reply";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let in_id = arg_int(R, args, 1, "in_id")?;
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let node = lookup_node(R, handle_id)?;
    if !node.send_cmd(NodeCmd::Reply { in_id, payload }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    Ok(Reply::Unit)
}

fn serve_reply_error(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:reply_error";
    let handle_id = arg_int(R, args, 0, "handle")?;
    let in_id = arg_int(R, args, 1, "in_id")?;
    let message = arg_str(R, args, 2, "message")?.to_owned();
    let node = lookup_node(R, handle_id)?;
    if !node.send_cmd(NodeCmd::ReplyError { in_id, message }) {
        return Err(LeafError::unavailable(R, "mesh node stopped"));
    }
    Ok(Reply::Unit)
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
    let node = lookup_node(R, handle_id)?;
    let evs = node.next_events(timeout_ms, max_batch);
    Ok(Reply::List(evs.into_iter().map(value_to_reply).collect()))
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

fn serve_admin_connect(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:admin_connect";
    let name = arg_str(R, args, 0, "name")?.to_owned();
    let sock_path = arg_str(R, args, 1, "sock_path")?.to_owned();
    let admin = admin_client().map_err(|m| LeafError::unavailable(R, m))?;
    let (tx, rx) = mpsc::channel();
    admin
        .send_cmd(AdminCmd::Connect {
            name,
            sock_path: sock_path.clone(),
            tx,
        })
        .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(ok)) => Ok(Reply::Bool(ok)),
        Ok(Err(err)) => Err(LeafError::from_io(R, &sock_path, &err)),
        Err(_) => Err(LeafError::unavailable(R, "mesh admin reactor stopped")),
    }
}

fn serve_admin_disconnect(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:admin_disconnect";
    let name = arg_str(R, args, 0, "name")?.to_owned();
    let admin = admin_client().map_err(|m| LeafError::unavailable(R, m))?;
    let (tx, rx) = mpsc::channel();
    admin
        .send_cmd(AdminCmd::Disconnect { name, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    Ok(Reply::Bool(rx.recv().unwrap_or(false)))
}

fn serve_admin_call(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:admin_call";
    let peer_name = arg_str(R, args, 0, "peer")?.to_owned();
    let target_route = arg_str(R, args, 1, "route")?.to_owned();
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let admin = admin_client().map_err(|m| LeafError::unavailable(R, m))?;
    let (tx, rx) = mpsc::channel();
    admin
        .send_cmd(AdminCmd::Call {
            peer_name,
            route: target_route,
            payload,
            tx,
        })
        .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(val)) => Ok(value_to_reply(val)),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "mesh admin reactor stopped")),
    }
}

fn serve_admin_call_many(opener: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "mesh:admin_call_many";
    let admin = admin_client().map_err(|m| LeafError::unavailable(R, m))?;
    let items: &[Arg] = match opener {
        [Arg::List(inner)]
            if inner
                .first()
                .is_some_and(|first| matches!(first, Arg::List(_) | Arg::Map(_))) =>
        {
            inner.as_slice()
        }
        other => other,
    };
    let mut receivers = Vec::with_capacity(items.len());
    for raw_item in items {
        let item = arg_to_value(raw_item);
        let (peer_name, target_route, payload) = if let Some(tuple) = item.as_list() {
            (
                tuple
                    .first()
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                tuple
                    .get(1)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                tuple.get(2).cloned().unwrap_or(Value::Nil),
            )
        } else if item.as_map().is_some() {
            (
                item.get_str("peer").unwrap_or("").to_owned(),
                item.get_str("route").unwrap_or("").to_owned(),
                item.get("payload").cloned().unwrap_or(Value::Nil),
            )
        } else {
            continue;
        };
        let (tx, rx) = mpsc::channel();
        admin
            .send_cmd(AdminCmd::Call {
                peer_name: peer_name.clone(),
                route: target_route,
                payload,
                tx,
            })
            .map_err(|m| LeafError::unavailable(R, m))?;
        receivers.push((peer_name, rx));
    }
    let mut results = Vec::with_capacity(receivers.len());
    for (peer_name, rx) in receivers {
        let row = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(val)) => Reply::Map(vec![
                ("peer".to_owned(), Reply::Str(peer_name)),
                ("ok".to_owned(), Reply::Bool(true)),
                ("data".to_owned(), value_to_reply(val)),
            ]),
            Ok(Err(err)) => Reply::Map(vec![
                ("peer".to_owned(), Reply::Str(peer_name)),
                ("ok".to_owned(), Reply::Bool(false)),
                ("error".to_owned(), Reply::Str(err)),
            ]),
            Err(_) => Reply::Map(vec![
                ("peer".to_owned(), Reply::Str(peer_name)),
                ("ok".to_owned(), Reply::Bool(false)),
                ("error".to_owned(), Reply::Str("timeout".to_owned())),
            ]),
        };
        results.push(row);
    }
    Ok(Reply::List(results))
}
