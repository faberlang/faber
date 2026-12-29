//! Route parsing, argument validation, safe `discover` scanning, and command
//! dispatch bridging `faber_leaf::serve` to `ChannelClient`.

use super::codec::{
    arg_to_value, encode_fallback_payload, transport_call_error, unpack_args, value_to_reply,
};
use super::conn::is_unix_socket;
use super::tls::{TlsClientBundle, build_client_bundle, build_server_bundle, parse_tls_options};
use super::transport::{ResolvedEndpoint, resolve_bind_endpoint, resolve_endpoint};
use super::types::ChannelCmd;
use super::unix_client::{client, default_peer_name, set_default_peer};
use super::ws::parse_ws_headers;
use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use faber_channel_wire::Value;
use std::io;
use std::sync::mpsc;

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

fn connect_raw(
    route: &'static str,
    name: String,
    endpoint: String,
    target: ResolvedEndpoint,
    tls: Option<TlsClientBundle>,
    headers: Vec<(String, String)>,
) -> Result<io::Result<bool>, LeafError> {
    let ch = client(route)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Connect {
        name,
        endpoint,
        target,
        tls,
        headers,
        tx,
    })
    .map_err(|m| LeafError::unavailable(route, m))?;
    rx.recv()
        .map_err(|_| LeafError::unavailable(route, "channel reactor stopped"))
}

fn discover_dir(dir: &str) -> Result<Reply, LeafError> {
    const ROUTE: &str = "channel:discover";
    let entries = std::fs::read_dir(dir).map_err(|err| LeafError::from_io(ROUTE, dir, &err))?;
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("sock") && is_unix_socket(&p) {
            paths.push(p);
        }
    }
    paths.sort();
    let mut live = Vec::new();
    for path in paths {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let sock_str = path.to_string_lossy().into_owned();
        let target = ResolvedEndpoint::Unix(sock_str.clone());
        match connect_raw(
            ROUTE,
            stem.to_owned(),
            sock_str.clone(),
            target,
            None,
            Vec::new(),
        )? {
            Ok(_) => {
                live.push(Reply::Map(vec![
                    ("peer".to_owned(), Reply::Str(stem.to_owned())),
                    ("sock".to_owned(), Reply::Str(sock_str)),
                ]));
            }
            Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                // Only unlink verified Unix sockets whose listener refused connections.
                if is_unix_socket(&path) {
                    drop(std::fs::remove_file(&path));
                }
            }
            Err(err) => {
                return Err(LeafError::from_io(ROUTE, &sock_str, &err));
            }
        }
    }
    Ok(Reply::List(live))
}

/// Dispatch a `channel:*` route.
pub(super) fn serve(route: &str, opener: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if !super::is_route(route) {
        return None;
    }
    let args = unpack_args(opener);
    let res = match route {
        "channel:connect" => serve_connect(&args),
        "channel:disconnect" => serve_disconnect(&args),
        "channel:discover" => serve_discover(&args),
        "channel:call" => serve_call(&args),
        "channel:open" => serve_open(&args),
        "channel:send" => serve_send(&args),
        "channel:close" => serve_close(&args),
        "channel:next_events" => serve_next_events(&args),
        "channel:listen" => serve_listen(&args),
        "channel:listener_addr" => serve_listener_addr(&args),
        "channel:stop_listen" => serve_stop_listen(&args),
        "channel:reply" => serve_reply(&args),
        "channel:reply_error" => serve_reply_error(&args),
        "channel:push_item" => serve_push_item(&args),
        "channel:finish" => serve_finish(&args),
        "channel:set_default_peer" => serve_set_default_peer(&args),
        _ => return None,
    };
    Some(res)
}

fn serve_connect(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:connect";
    let name = arg_str(R, args, 0, "peer")?.to_owned();
    let endpoint = arg_str(R, args, 1, "endpoint")?.to_owned();
    let tls_opts = parse_tls_options(R, args.get(2))?;
    let headers = parse_ws_headers(R, args.get(3))?;
    let target = resolve_endpoint(&endpoint).map_err(|err| {
        if err.kind() == io::ErrorKind::InvalidInput {
            LeafError::invalid_argument(R, err.to_string())
        } else {
            LeafError::from_io(R, &endpoint, &err)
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
    let tls = if target.is_tls() {
        Some(build_client_bundle(R, tls_opts.as_ref())?)
    } else {
        None
    };
    match connect_raw(R, name, endpoint.clone(), target, tls, headers)? {
        Ok(ok) => Ok(Reply::Bool(ok)),
        Err(err) => Err(LeafError::from_io(R, &endpoint, &err)),
    }
}

fn serve_disconnect(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:disconnect";
    let name = arg_str(R, args, 0, "peer")?.to_owned();
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Disconnect { name, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    Ok(Reply::Bool(rx.recv().unwrap_or(false)))
}

fn serve_discover(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:discover";
    let dir = arg_str(R, args, 0, "dir")?;
    discover_dir(dir)
}

fn serve_call(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:call";
    let peer_name = arg_str(R, args, 0, "peer")?.to_owned();
    let target_route = arg_str(R, args, 1, "route")?;
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    call_peer(R, peer_name, target_route, payload)
}

fn call_peer(
    route: &'static str,
    peer_name: String,
    target_route: &str,
    payload: Value,
) -> Result<Reply, LeafError> {
    let ch = client(route)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Call {
        peer_name,
        route: target_route.to_owned(),
        payload,
        tx,
    })
    .map_err(|m| {
        LeafError::with_kind_and_path(LeafErrorKind::Unavailable, route, target_route, m)
    })?;
    match rx.recv() {
        Ok(Ok(val)) => Ok(value_to_reply(val)),
        Ok(Err(msg)) => Err(transport_call_error(route, target_route, msg)),
        Err(_) => Err(LeafError::with_kind_and_path(
            LeafErrorKind::Unavailable,
            route,
            target_route,
            "channel reactor stopped",
        )),
    }
}

fn serve_open(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:open";
    let peer_name = arg_str(R, args, 0, "peer")?.to_owned();
    let target_route = arg_str(R, args, 1, "route")?.to_owned();
    let payload = args.get(2).map_or(Value::Nil, arg_to_value);
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Open {
        peer_name,
        route: target_route,
        payload,
        sink: None,
        tx,
    })
    .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(stream_id)) => Ok(Reply::Int(stream_id)),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_send(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:send";
    let stream_id = arg_int(R, args, 0, "stream_id")?;
    let payload = args.get(1).map_or(Value::Nil, arg_to_value);
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Send {
        stream_id,
        payload,
        tx,
    })
    .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_close(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:close";
    let stream_id = arg_int(R, args, 0, "stream_id")?;
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Close { stream_id, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_next_events(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:next_events";
    let timeout_ms = match args.first() {
        Some(Arg::Int(v)) => *v,
        None | Some(Arg::Nil) => 100,
        Some(_) => return Err(LeafError::invalid_argument(R, "timeout_ms must be int")),
    };
    let max_batch = match args.get(1) {
        Some(Arg::Int(v)) if *v > 0 => usize::try_from(*v).unwrap_or(64),
        None | Some(Arg::Nil | Arg::Int(_)) => 64,
        Some(_) => return Err(LeafError::invalid_argument(R, "max_batch must be int")),
    };
    let listener_filter = match args.get(2) {
        None | Some(Arg::Nil) => None,
        Some(Arg::Str(s)) if s.is_empty() => None,
        Some(Arg::Str(s)) => Some(s.as_str()),
        Some(_) => return Err(LeafError::invalid_argument(R, "listener must be string")),
    };
    let ch = client(R)?;
    let evs = ch.next_events_filtered(timeout_ms, max_batch, listener_filter);
    Ok(Reply::List(evs.into_iter().map(value_to_reply).collect()))
}

fn serve_listen(args: &[Arg]) -> Result<Reply, LeafError> {
    serve_listen_with_resolver(args, resolve_bind_endpoint)
}

pub(super) fn serve_listen_with_resolver(
    args: &[Arg],
    resolver: impl FnOnce(&str) -> io::Result<ResolvedEndpoint>,
) -> Result<Reply, LeafError> {
    const R: &str = "channel:listen";
    let name = arg_str(R, args, 0, "name")?.to_owned();
    let raw_endpoint = arg_str(R, args, 1, "endpoint")?.to_owned();
    let same_uid_only = match args.get(2) {
        Some(Arg::Bool(v)) => *v,
        None | Some(Arg::Nil) => true,
        Some(_) => return Err(LeafError::invalid_argument(R, "same_uid_only must be bool")),
    };
    let managed = match args.get(3) {
        Some(Arg::Bool(v)) => *v,
        None | Some(Arg::Nil) => false,
        Some(_) => return Err(LeafError::invalid_argument(R, "managed must be bool")),
    };
    let tls_opts = parse_tls_options(R, args.get(4))?;
    let headers = parse_ws_headers(R, args.get(5))?;
    // Resolve hostnames on the caller thread before dispatching `ChannelCmd::Listen`
    // so a slow DNS lookup never stalls active connections on the reactor thread.
    let target = resolver(&raw_endpoint).map_err(|err| {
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
    let tls = if target.is_tls() {
        let opts = tls_opts.ok_or_else(|| {
            LeafError::invalid_argument(
                R,
                "tls:// or wss:// listener requires TlsConfig with cert and key",
            )
        })?;
        Some(build_server_bundle(R, &opts)?)
    } else {
        None
    };
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Listen {
        name,
        target,
        same_uid_only,
        managed,
        tls,
        headers,
        tx,
    })
    .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(ok)) => Ok(Reply::Bool(ok)),
        Ok(Err(err)) => Err(LeafError::from_io(R, &raw_endpoint, &err)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_listener_addr(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:listener_addr";
    let name = arg_str(R, args, 0, "name")?.to_owned();
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::ListenerAddr {
        name: name.clone(),
        tx,
    })
    .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Some(addr)) => Ok(Reply::Str(addr)),
        Ok(None) => Err(LeafError::with_kind_and_path(
            LeafErrorKind::NotFound,
            R,
            &name,
            format!("unknown listener: {name}"),
        )),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_stop_listen(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:stop_listen";
    let name = arg_str(R, args, 0, "name")?.to_owned();
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::StopListen { name, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    Ok(Reply::Bool(rx.recv().unwrap_or(false)))
}

fn serve_reply(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:reply";
    let in_id = arg_int(R, args, 0, "in_id")?;
    let payload = args.get(1).map_or(Value::Nil, arg_to_value);
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Reply { in_id, payload, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_reply_error(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:reply_error";
    let in_id = arg_int(R, args, 0, "in_id")?;
    let message = arg_str(R, args, 1, "message")?.to_owned();
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::ReplyError { in_id, message, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_push_item(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:push_item";
    let in_id = arg_int(R, args, 0, "in_id")?;
    let payload = args.get(1).map_or(Value::Nil, arg_to_value);
    let shed_on_backpressure = match args.get(2) {
        Some(Arg::Bool(v)) => *v,
        None | Some(Arg::Nil) => true,
        Some(_) => {
            return Err(LeafError::invalid_argument(
                R,
                "shed_on_backpressure must be bool",
            ));
        }
    };
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::PushItem {
        in_id,
        payload,
        shed_on_backpressure,
        tx,
    })
    .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(sent)) => Ok(Reply::Bool(sent)),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_finish(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:finish";
    let in_id = arg_int(R, args, 0, "in_id")?;
    let ch = client(R)?;
    let (tx, rx) = mpsc::channel();
    ch.send_cmd(ChannelCmd::Finish { in_id, tx })
        .map_err(|m| LeafError::unavailable(R, m))?;
    match rx.recv() {
        Ok(Ok(())) => Ok(Reply::Unit),
        Ok(Err(msg)) => Err(io_err(R, msg)),
        Err(_) => Err(LeafError::unavailable(R, "channel reactor stopped")),
    }
}

fn serve_set_default_peer(args: &[Arg]) -> Result<Reply, LeafError> {
    const R: &str = "channel:set_default_peer";
    let peer = match args.first() {
        None | Some(Arg::Nil) => None,
        Some(Arg::Str(s)) if s.is_empty() => None,
        Some(Arg::Str(s)) => Some(s.clone()),
        Some(_) => return Err(LeafError::invalid_argument(R, "peer must be string or nil")),
    };
    set_default_peer(R, peer)?;
    Ok(Reply::Unit)
}

/// Forward an unmatched scoped `@owner/pkg:...` route over the registered default peer, if any.
pub(super) fn call_default_peer(
    target_route: &str,
    opener: &[Arg],
) -> Option<Result<Reply, LeafError>> {
    if !target_route.starts_with('@') {
        return None;
    }
    let peer_name = default_peer_name()?;
    let payload = encode_fallback_payload(opener);
    Some(call_peer("channel:call", peer_name, target_route, payload))
}
