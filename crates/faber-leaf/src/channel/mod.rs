//! Non-blocking Unix-domain multiplexed client & server channels (`faber:channel/*`).
//!
//! Speaks the canonical `FCH1` wire format (`crates/faber-channel-wire`) over
//! one lazily started `kqueue`/`epoll` background reactor thread. Supports both
//! outbound peer connections (`connect`, `discover`, `call`, `open`, `send`, `close`)
//! and inbound UDS listeners (`listen`, `stop_listen`, `reply`, `reply_error`,
//! `push_item`, `finish`) with peer-UID verification and credit-paced flow control.

pub(crate) mod codec;
#[cfg(unix)]
mod conn;
#[cfg(unix)]
mod engine;

#[cfg(test)]
#[path = "channel_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};

/// Route names owned by the channel transport leaf under `channel:*`.
pub(crate) const ROUTES: &[&str] = &[
    "channel:connect",
    "channel:disconnect",
    "channel:discover",
    "channel:call",
    "channel:open",
    "channel:send",
    "channel:close",
    "channel:next_events",
    "channel:listen",
    "channel:stop_listen",
    "channel:reply",
    "channel:reply_error",
    "channel:push_item",
    "channel:finish",
    "channel:set_default_peer",
];

/// Whether `route` belongs to the channel transport leaf.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

#[cfg(unix)]
mod unix_client {
    use super::codec::{arg_to_value, unpack_args, value_to_reply};
    use super::conn::EventInbox;
    use super::engine::{ChannelCmd, remove_stale_socket, run_channel_thread};
    use crate::error::LeafError;
    use crate::value::{Arg, Reply};
    use faber_channel_wire::Value;
    use faber_channel_wire::sys::{make_wake_pipe, trigger_wake};
    use std::os::unix::io::RawFd;
    use std::path::Path;
    use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
    use std::time::{Duration, Instant};

    struct ChannelClient {
        cmd_tx: Mutex<mpsc::Sender<ChannelCmd>>,
        wake_tx: RawFd,
        events: Arc<(Mutex<EventInbox>, Condvar)>,
        default_peer: Mutex<Option<String>>,
    }

    static CLIENT: OnceLock<Result<ChannelClient, String>> = OnceLock::new();

    impl ChannelClient {
        fn start() -> Result<Self, String> {
            let (wake_rx, wake_tx) =
                make_wake_pipe().map_err(|err| format!("channel wake pipe: {err}"))?;
            let (cmd_tx, cmd_rx) = mpsc::channel::<ChannelCmd>();
            let events = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
            let events_bg = Arc::clone(&events);

            std::thread::Builder::new()
                .name("faber-channel".to_owned())
                .spawn(move || run_channel_thread(wake_rx, cmd_rx, events_bg))
                .map_err(|err| format!("spawn faber-channel: {err}"))?;

            Ok(Self {
                cmd_tx: Mutex::new(cmd_tx),
                wake_tx,
                events,
                default_peer: Mutex::new(None),
            })
        }

        fn send_cmd(&self, cmd: ChannelCmd) -> Result<(), String> {
            let guard = match self.cmd_tx.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard
                .send(cmd)
                .map_err(|_| "channel reactor stopped".to_owned())?;
            drop(guard);
            trigger_wake(self.wake_tx);
            Ok(())
        }

        fn next_events(&self, timeout_ms: i64, max_batch: usize) -> Vec<Value> {
            let (lock, cvar) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.is_empty() && timeout_ms != 0 {
                if timeout_ms < 0 {
                    while guard.is_empty() {
                        guard = match cvar.wait(guard) {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                } else if let Ok(ms) = u64::try_from(timeout_ms) {
                    let deadline = Instant::now() + Duration::from_millis(ms);
                    while guard.is_empty() {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            break;
                        };
                        if rem.is_zero() {
                            break;
                        }
                        let (g, res) = match cvar.wait_timeout(guard, rem) {
                            Ok(pair) => pair,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        guard = g;
                        if res.timed_out() {
                            break;
                        }
                    }
                }
            }
            let (out, grants) = guard.pop_batch(max_batch);
            drop(guard);
            if !grants.is_empty() {
                drop(self.send_cmd(ChannelCmd::GrantCredit { grants }));
            }
            out
        }
    }

    fn client(route: &'static str) -> Result<&'static ChannelClient, LeafError> {
        match CLIENT.get_or_init(ChannelClient::start) {
            Ok(c) => Ok(c),
            Err(msg) => Err(LeafError::unavailable(route, msg.clone())),
        }
    }

    fn io_err(route: &'static str, msg: String) -> LeafError {
        LeafError::from_io(route, "", &std::io::Error::other(msg))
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

    fn arg_int(
        route: &'static str,
        args: &[Arg],
        idx: usize,
        name: &str,
    ) -> Result<i64, LeafError> {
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

    fn connect_one(
        route: &'static str,
        name: String,
        sock_path: String,
    ) -> Result<bool, LeafError> {
        let ch = client(route)?;
        let (tx, rx) = mpsc::channel();
        ch.send_cmd(ChannelCmd::Connect {
            name,
            sock_path,
            tx,
        })
        .map_err(|m| LeafError::unavailable(route, m))?;
        match rx.recv() {
            Ok(Ok(ok)) => Ok(ok),
            Ok(Err(msg)) => Err(io_err(route, msg)),
            Err(_) => Err(LeafError::unavailable(route, "channel reactor stopped")),
        }
    }

    fn discover_dir(dir: &str) -> Result<Reply, LeafError> {
        const ROUTE: &str = "channel:discover";
        let entries = std::fs::read_dir(dir).map_err(|err| LeafError::from_io(ROUTE, dir, &err))?;
        let mut paths = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("sock") {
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
            if connect_one(ROUTE, stem.to_owned(), sock_str.clone()).is_ok() {
                live.push(Reply::Map(vec![
                    ("peer".to_owned(), Reply::Str(stem.to_owned())),
                    ("sock".to_owned(), Reply::Str(sock_str)),
                ]));
            } else {
                remove_stale_socket(Path::new(&sock_str));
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
            "channel:connect" => {
                const R: &str = "channel:connect";
                let name = match arg_str(R, &args, 0, "peer") {
                    Ok(v) => v.to_owned(),
                    Err(e) => return Some(Err(e)),
                };
                let sock = match arg_str(R, &args, 1, "sock") {
                    Ok(v) => v.to_owned(),
                    Err(e) => return Some(Err(e)),
                };
                connect_one(R, name, sock).map(Reply::Bool)
            }
            "channel:disconnect" => {
                const R: &str = "channel:disconnect";
                let name = match arg_str(R, &args, 0, "peer") {
                    Ok(v) => v.to_owned(),
                    Err(e) => return Some(Err(e)),
                };
                let ch = match client(R) {
                    Ok(c) => c,
                    Err(e) => return Some(Err(e)),
                };
                let (tx, rx) = mpsc::channel();
                if let Err(m) = ch.send_cmd(ChannelCmd::Disconnect { name, tx }) {
                    return Some(Err(LeafError::unavailable(R, m)));
                }
                Ok(Reply::Bool(rx.recv().unwrap_or(false)))
            }
            "channel:discover" => {
                const R: &str = "channel:discover";
                let dir = match arg_str(R, &args, 0, "dir") {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                discover_dir(dir)
            }
            "channel:call" => serve_call(&args),
            "channel:open" => serve_open(&args),
            "channel:send" => serve_send(&args),
            "channel:close" => serve_close(&args),
            "channel:next_events" => serve_next_events(&args),
            "channel:listen" => serve_listen(&args),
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

    fn serve_call(args: &[Arg]) -> Result<Reply, LeafError> {
        const R: &str = "channel:call";
        let peer_name = arg_str(R, args, 0, "peer")?.to_owned();
        let target_route = arg_str(R, args, 1, "route")?.to_owned();
        let payload = args.get(2).map_or(Value::Nil, arg_to_value);
        call_peer(R, peer_name, target_route, payload)
    }

    fn call_peer(
        route: &'static str,
        peer_name: String,
        target_route: String,
        payload: Value,
    ) -> Result<Reply, LeafError> {
        let ch = client(route)?;
        let (tx, rx) = mpsc::channel();
        ch.send_cmd(ChannelCmd::Call {
            peer_name,
            route: target_route,
            payload,
            tx,
        })
        .map_err(|m| LeafError::unavailable(route, m))?;
        match rx.recv() {
            Ok(Ok(val)) => Ok(value_to_reply(val)),
            Ok(Err(msg)) => Err(io_err(route, msg)),
            Err(_) => Err(LeafError::unavailable(route, "channel reactor stopped")),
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
        let ch = client(R)?;
        let evs = ch.next_events(timeout_ms, max_batch);
        Ok(Reply::List(evs.into_iter().map(value_to_reply).collect()))
    }

    fn serve_listen(args: &[Arg]) -> Result<Reply, LeafError> {
        const R: &str = "channel:listen";
        let name = arg_str(R, args, 0, "name")?.to_owned();
        let sock_path = arg_str(R, args, 1, "sock")?.to_owned();
        let same_uid_only = match args.get(2) {
            Some(Arg::Bool(v)) => *v,
            None | Some(Arg::Nil) => true,
            Some(_) => {
                return Err(LeafError::invalid_argument(R, "same_uid_only must be bool"));
            }
        };
        let ch = client(R)?;
        let (tx, rx) = mpsc::channel();
        ch.send_cmd(ChannelCmd::Listen {
            name,
            sock_path,
            same_uid_only,
            tx,
        })
        .map_err(|m| LeafError::unavailable(R, m))?;
        match rx.recv() {
            Ok(Ok(ok)) => Ok(Reply::Bool(ok)),
            Ok(Err(msg)) => Err(io_err(R, msg)),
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
        let ch = client(R)?;
        let (tx, rx) = mpsc::channel();
        ch.send_cmd(ChannelCmd::PushItem { in_id, payload, tx })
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
        let ch = client(R)?;
        let mut guard = match ch.default_peer.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = peer;
        Ok(Reply::Unit)
    }

    /// Forward an unmatched scoped route (`@owner/pkg:...`) to the registered default peer, if any.
    pub(super) fn call_default_peer(
        target_route: &str,
        opener: &[Arg],
    ) -> Option<Result<Reply, LeafError>> {
        let ch = CLIENT.get()?.as_ref().ok()?;
        let peer_name = {
            let guard = match ch.default_peer.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()?
        };
        let payload = match opener {
            [] => Value::Nil,
            [single] => arg_to_value(single),
            many => Value::List(many.iter().map(arg_to_value).collect()),
        };
        Some(call_peer(
            "channel:call",
            peer_name,
            target_route.to_owned(),
            payload,
        ))
    }

    /// Close all active channel peers, listeners, and queued events between execution runs.
    pub(super) fn reset_handles() {
        if let Some(Ok(ch)) = CLIENT.get() {
            let mut guard = match ch.default_peer.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = None;
            drop(guard);
            let (tx, rx) = mpsc::channel();
            if ch.send_cmd(ChannelCmd::Reset { tx }).is_ok() {
                rx.recv_timeout(Duration::from_secs(5)).ok();
            }
        }
    }
}

/// Dispatch a `channel:*` route.
#[cfg(unix)]
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    unix_client::serve(route, args)
}

/// Non-Unix stub rejecting `channel:*` routes with `Unavailable`.
#[cfg(not(unix))]
pub fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if is_route(route) {
        Some(Err(LeafError::unavailable(
            route,
            "channel UDS transport requires Unix",
        )))
    } else {
        None
    }
}

/// Forward an unmatched scoped `@owner/pkg:...` route over the registered default peer, if any.
#[cfg(unix)]
pub fn call_default_peer(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    unix_client::call_default_peer(route, args)
}

/// Non-Unix stub returning `None`.
#[cfg(not(unix))]
pub fn call_default_peer(_route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    None
}

/// Reset active channel listeners, connections, and default peer between executions.
#[cfg(unix)]
pub fn reset_handles() {
    unix_client::reset_handles();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub fn reset_handles() {}
