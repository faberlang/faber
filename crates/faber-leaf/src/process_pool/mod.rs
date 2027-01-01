//! Non-blocking supervised child-process pool exposed through `faber:process/pool_*`.
//!
//! Spawns one lazily initialized background `kqueue`/`epoll` reactor thread
//! ([`engine`]) on Unix hosts and returns `LeafErrorKind::Unavailable` on
//! non-Unix hosts. Calling [`reset_pool`] tears down any live children and
//! clears queued events between test/execution boundaries.

#[cfg(unix)]
mod engine;

#[cfg(test)]
#[path = "process_pool_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
use crate::value::{Arg, Reply};

/// Route suffixes owned by the process pool under the `processus:` namespace.
pub(crate) const ROUTES: &[&str] = &[
    "processus:pool_spawn",
    "processus:pool_list",
    "processus:pool_replay",
    "processus:pool_send",
    "processus:pool_eof",
    "processus:pool_signal",
    "processus:pool_cancel",
    "processus:pool_ack",
    "processus:pool_next_events",
    "processus:pool_shutdown",
];

#[cfg(unix)]
mod unix_client {
    use super::engine::{EventQueue, PoolCmd, SpawnSpec, run_pool_thread};
    use crate::error::LeafError;
    use crate::reactor_wake::{CommandSender, wake_channel};
    #[cfg(test)]
    use crate::readiness::HubStats;
    use crate::readiness::{
        RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
    };
    use crate::value::{Arg, Reply};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
    use std::time::{Duration, Instant};

    const DEFAULT_RING_BYTES: usize = 128 * 1024;
    const DEFAULT_TOMBSTONE_MS: u64 = 300_000;
    const DEFAULT_GRACE_MS: u64 = 1_500;

    struct PoolClient {
        cmd_sender: CommandSender<PoolCmd>,
        events: Arc<(Mutex<EventQueue>, Condvar)>,
    }

    static POOL: OnceLock<Result<PoolClient, String>> = OnceLock::new();

    impl PoolClient {
        fn start() -> Result<Self, String> {
            let (cmd_sender, mut cmd_rx) =
                wake_channel::<PoolCmd>().map_err(|err| format!("pool wake pipe: {err}"))?;
            let events = Arc::new((Mutex::new(EventQueue::new()), Condvar::new()));
            let events_bg = Arc::clone(&events);

            if let Err(err) = std::thread::Builder::new()
                .name("faber-process-pool".to_owned())
                .spawn(move || run_pool_thread(&mut cmd_rx, events_bg))
            {
                cmd_sender.close_write_fd();
                return Err(format!("spawn faber-process-pool: {err}"));
            }

            Ok(Self { cmd_sender, events })
        }

        fn send_cmd(&self, cmd: PoolCmd) -> Result<(), String> {
            if self.cmd_sender.send(cmd).is_accepted() {
                Ok(())
            } else {
                Err("process pool reactor stopped".to_owned())
            }
        }

        fn next_events(&self, timeout_ms: i64, max_batch: usize) -> Vec<Reply> {
            self.next_events_attached(timeout_ms, max_batch, || {})
        }

        fn next_events_attached(
            &self,
            timeout_ms: i64,
            max_batch: usize,
            attached: impl FnOnce(),
        ) -> Vec<Reply> {
            let (lock, cvar) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let generation = guard.generation();
            attached();
            if guard.is_empty() && timeout_ms != 0 {
                if timeout_ms < 0 {
                    while guard.is_empty() && guard.generation() == generation {
                        guard = match cvar.wait(guard) {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                } else if let Ok(ms) = u64::try_from(timeout_ms) {
                    let deadline = Instant::now() + Duration::from_millis(ms);
                    while guard.is_empty() && guard.generation() == generation {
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
            if guard.generation() == generation {
                guard.pop_batch(max_batch)
            } else {
                Vec::new()
            }
        }
    }

    /// A handle bound to one pool queue generation.
    #[derive(Clone)]
    pub struct PoolWait {
        events: Arc<(Mutex<EventQueue>, Condvar)>,
        generation: u64,
    }

    impl PoolWait {
        /// Drain events only while the attached generation remains live.
        pub fn drain(&self, max_events: usize) -> Result<Vec<Reply>, LeafError> {
            let mut queue = self.events.0.lock().unwrap_or_else(|e| e.into_inner());
            Ok(if queue.generation() == self.generation {
                queue.pop_batch(max_events)
            } else {
                Vec::new()
            })
        }

        /// Subscribe to this generation's readiness.
        pub fn subscribe(&self, mode: SubscriptionMode, target: WakeTarget) -> RegisterStatus {
            let mut queue = self.events.0.lock().unwrap_or_else(|e| e.into_inner());
            if queue.generation() == self.generation {
                queue.subscribe(mode, target)
            } else {
                RegisterStatus::Closed
            }
        }

        /// Rearm a subscription belonging to this generation.
        pub fn rearm(&self, lease: SubscriptionLease) -> RearmStatus {
            let mut queue = self.events.0.lock().unwrap_or_else(|e| e.into_inner());
            if queue.generation() == self.generation {
                queue.rearm(lease)
            } else {
                RearmStatus::Closed
            }
        }

        /// Cancel a subscription belonging to this generation.
        pub fn cancel(&self, lease: SubscriptionLease) -> bool {
            let mut queue = self.events.0.lock().unwrap_or_else(|e| e.into_inner());
            queue.generation() == self.generation && queue.cancel(lease)
        }
    }

    pub(super) fn bind_pool_wait() -> Result<PoolWait, LeafError> {
        let pool = client(READINESS_ROUTE)?;
        let queue = pool.events.0.lock().unwrap_or_else(|e| e.into_inner());
        Ok(PoolWait {
            events: Arc::clone(&pool.events),
            generation: queue.generation(),
        })
    }

    #[cfg(test)]
    #[path = "attachment_test.rs"]
    mod attachment_tests;

    fn not_found(route: &'static str, msg: String) -> LeafError {
        LeafError::from_io(
            route,
            "",
            &std::io::Error::new(std::io::ErrorKind::NotFound, msg),
        )
    }

    fn client(route: &'static str) -> Result<&'static PoolClient, LeafError> {
        match POOL.get_or_init(PoolClient::start) {
            Ok(pool) => Ok(pool),
            Err(msg) => Err(LeafError::unavailable(route, msg.clone())),
        }
    }

    fn expect_str_at<'a>(
        route: &'static str,
        args: &'a [Arg],
        index: usize,
        name: &str,
    ) -> Result<&'a str, LeafError> {
        match args.get(index) {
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

    fn expect_argv_arg(route: &'static str, arg: Option<&Arg>) -> Result<Vec<String>, LeafError> {
        let Some(arg) = arg else {
            return Err(LeafError::invalid_argument(route, "missing argv"));
        };
        let argv = match arg {
            Arg::Strs(items) => items.clone(),
            Arg::List(items) => items
                .iter()
                .map(|item| match item {
                    Arg::Str(s) => Ok(s.clone()),
                    _ => Err(LeafError::invalid_argument(
                        route,
                        "argv elements must be strings",
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => {
                return Err(LeafError::invalid_argument(
                    route,
                    "argv must be list<string>",
                ));
            }
        };
        if argv.is_empty() || argv[0].is_empty() {
            return Err(LeafError::invalid_argument(route, "empty argv"));
        }
        Ok(argv)
    }

    fn parse_env(
        route: &'static str,
        arg: Option<&Arg>,
    ) -> Result<Vec<(String, String)>, LeafError> {
        match arg {
            None | Some(Arg::Nil) => Ok(Vec::new()),
            Some(arg) => arg.as_string_map().ok_or_else(|| {
                LeafError::invalid_argument(route, "env must be map<string, string>")
            }),
        }
    }

    fn parse_spawn_spec(route: &'static str, args: &[Arg]) -> Result<SpawnSpec, LeafError> {
        let id = expect_str_at(route, args, 0, "id")?.to_owned();
        let spec_hash = match args.get(1) {
            Some(Arg::Str(s)) => s.clone(),
            None | Some(Arg::Nil) => String::new(),
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    route,
                    "spec_hash must be string",
                ));
            }
        };
        let argv = expect_argv_arg(route, args.get(2))?;
        let cwd = match args.get(3) {
            Some(Arg::Str(s)) if !s.is_empty() => Some(s.clone()),
            None | Some(Arg::Nil | Arg::Str(_)) => None,
            Some(_) => return Err(LeafError::invalid_argument(route, "cwd must be string")),
        };
        let env = parse_env(route, args.get(4))?;
        let timeout_ms = match args.get(5) {
            Some(Arg::Int(v)) => *v,
            None | Some(Arg::Nil) => -1,
            Some(_) => {
                return Err(LeafError::invalid_argument(route, "timeout_ms must be int"));
            }
        };
        let ring_bytes = match args.get(6) {
            Some(Arg::Int(v)) if *v > 0 => usize::try_from(*v).unwrap_or(DEFAULT_RING_BYTES),
            None | Some(Arg::Nil | Arg::Int(_)) => DEFAULT_RING_BYTES,
            Some(_) => {
                return Err(LeafError::invalid_argument(route, "ring_bytes must be int"));
            }
        };
        let tombstone_ms = match args.get(7) {
            Some(Arg::Int(v)) if *v >= 0 => u64::try_from(*v).unwrap_or(DEFAULT_TOMBSTONE_MS),
            None | Some(Arg::Nil | Arg::Int(_)) => DEFAULT_TOMBSTONE_MS,
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    route,
                    "tombstone_ms must be int",
                ));
            }
        };
        let log_path = match args.get(8) {
            Some(Arg::Str(s)) if !s.is_empty() => Some(s.clone()),
            None | Some(Arg::Nil | Arg::Str(_)) => None,
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    route,
                    "log_path must be string",
                ));
            }
        };
        let replace_exited = match args.get(9) {
            Some(Arg::Bool(v)) => *v,
            None | Some(Arg::Nil) => true,
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    route,
                    "replace_exited must be bool",
                ));
            }
        };
        Ok(SpawnSpec {
            id,
            spec_hash,
            argv,
            cwd,
            env,
            timeout_ms,
            ring_bytes,
            tombstone_ms,
            log_path,
            replace_exited,
        })
    }

    /// Dispatch a `processus:pool_*` route.
    pub(super) fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
        let res = match route {
            "processus:pool_spawn" => serve_spawn(args),
            "processus:pool_list" => serve_list(args),
            "processus:pool_replay" => serve_replay(args),
            "processus:pool_send" => serve_send(args),
            "processus:pool_eof" => serve_eof(args),
            "processus:pool_signal" => serve_signal(args),
            "processus:pool_cancel" => serve_cancel(args),
            "processus:pool_ack" => serve_ack(args),
            "processus:pool_next_events" => serve_next_events(args),
            "processus:pool_shutdown" => serve_shutdown(args),
            _ => return None,
        };
        Some(res)
    }

    fn serve_spawn(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_spawn";
        let spec = parse_spawn_spec(ROUTE, args)?;
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::Spawn { spec, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(msg)) => Err(LeafError::from_io(ROUTE, "", &std::io::Error::other(msg))),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_list(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_list";
        if !args.is_empty() {
            return Err(LeafError::invalid_argument(ROUTE, "unexpected arguments"));
        }
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::List { tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        rx.recv()
            .map_err(|_| LeafError::unavailable(ROUTE, "process pool stopped"))
    }

    fn serve_replay(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_replay";
        let id = expect_str_at(ROUTE, args, 0, "id")?.to_owned();
        let after_seq = match args.get(1) {
            Some(Arg::Int(v)) => u32::try_from(*v).unwrap_or(0),
            None | Some(Arg::Nil) => 0,
            Some(_) => return Err(LeafError::invalid_argument(ROUTE, "after_seq must be int")),
        };
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::Replay { id, after_seq, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(msg)) => Err(not_found(ROUTE, msg)),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_send(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_send";
        let (id, data) = match args {
            [Arg::Strs(pair)] if pair.len() == 2 => (pair[0].clone(), pair[1].as_bytes().to_vec()),
            _ => {
                let id = expect_str_at(ROUTE, args, 0, "id")?.to_owned();
                let data = match args.get(1) {
                    Some(Arg::Bytes(b)) => b.clone(),
                    Some(Arg::Str(s)) => s.as_bytes().to_vec(),
                    Some(_) => {
                        return Err(LeafError::invalid_argument(
                            ROUTE,
                            "data must be string or bytes",
                        ));
                    }
                    None => return Err(LeafError::invalid_argument(ROUTE, "missing data")),
                };
                (id, data)
            }
        };
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::SendStdin { id, data, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(())) => Ok(Reply::Unit),
            Ok(Err(msg)) => Err(not_found(ROUTE, msg)),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_eof(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_eof";
        let id = expect_str_at(ROUTE, args, 0, "id")?.to_owned();
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::SendEof { id, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(())) => Ok(Reply::Unit),
            Ok(Err(msg)) => Err(not_found(ROUTE, msg)),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_signal(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_signal";
        let id = expect_str_at(ROUTE, args, 0, "id")?.to_owned();
        let signal = match args.get(1) {
            Some(Arg::Int(v)) => i32::try_from(*v)
                .map_err(|_| LeafError::invalid_argument(ROUTE, "invalid signal"))?,
            Some(_) => return Err(LeafError::invalid_argument(ROUTE, "signal must be int")),
            None => return Err(LeafError::invalid_argument(ROUTE, "missing signal")),
        };
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::Signal { id, signal, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(())) => Ok(Reply::Unit),
            Ok(Err(msg)) => Err(not_found(ROUTE, msg)),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_cancel(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_cancel";
        let id = expect_str_at(ROUTE, args, 0, "id")?.to_owned();
        let grace_ms = match args.get(1) {
            Some(Arg::Int(v)) if *v >= 0 => u64::try_from(*v).unwrap_or(DEFAULT_GRACE_MS),
            None | Some(Arg::Nil) => DEFAULT_GRACE_MS,
            Some(_) => return Err(LeafError::invalid_argument(ROUTE, "grace_ms must be int")),
        };
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::Cancel { id, grace_ms, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(msg)) => Err(not_found(ROUTE, msg)),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_ack(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_ack";
        let id = expect_str_at(ROUTE, args, 0, "id")?.to_owned();
        let pool = client(ROUTE)?;
        let (tx, rx) = mpsc::channel();
        pool.send_cmd(PoolCmd::Ack { id, tx })
            .map_err(|msg| LeafError::unavailable(ROUTE, msg))?;
        match rx.recv() {
            Ok(Ok(code)) => Ok(Reply::Int(code)),
            Ok(Err(msg)) => Err(LeafError::from_io(ROUTE, "", &std::io::Error::other(msg))),
            Err(_) => Err(LeafError::unavailable(ROUTE, "process pool stopped")),
        }
    }

    fn serve_next_events(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_next_events";
        let timeout_ms = match args.first() {
            Some(Arg::Int(v)) => *v,
            None | Some(Arg::Nil) => 100,
            Some(_) => {
                return Err(LeafError::invalid_argument(ROUTE, "timeout_ms must be int"));
            }
        };
        let max_batch = match args.get(1) {
            Some(Arg::Int(v)) if *v > 0 => usize::try_from(*v).unwrap_or(64),
            None | Some(Arg::Nil | Arg::Int(_)) => 64,
            Some(_) => {
                return Err(LeafError::invalid_argument(ROUTE, "max_batch must be int"));
            }
        };
        let pool = client(ROUTE)?;
        Ok(Reply::List(pool.next_events(timeout_ms, max_batch)))
    }

    fn serve_shutdown(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "processus:pool_shutdown";
        let kill_children = match args.first() {
            Some(Arg::Bool(v)) => *v,
            None | Some(Arg::Nil) => true,
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    "kill_children must be bool",
                ));
            }
        };
        if let Some(Ok(pool)) = POOL.get() {
            let (tx, rx) = mpsc::channel();
            if pool
                .send_cmd(PoolCmd::Shutdown { kill_children, tx })
                .is_ok()
            {
                rx.recv_timeout(Duration::from_secs(5)).ok();
            }
        }
        Ok(Reply::Unit)
    }

    /// Kill and reap any live pool children and clear queued events on execution reset.
    pub(super) fn reset_pool() {
        if let Some(Ok(pool)) = POOL.get() {
            let (tx, rx) = mpsc::channel();
            if pool
                .send_cmd(PoolCmd::Shutdown {
                    kill_children: true,
                    tx,
                })
                .is_ok()
            {
                rx.recv_timeout(Duration::from_secs(5)).ok();
            }
        }
    }

    const READINESS_ROUTE: &str = "processus:pool_next_events";

    pub(super) fn subscribe_readiness(
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> Result<RegisterStatus, LeafError> {
        let pool = client(READINESS_ROUTE)?;
        let (lock, _) = &*pool.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard.subscribe(mode, target))
    }

    pub(super) fn rearm_readiness(lease: SubscriptionLease) -> Result<RearmStatus, LeafError> {
        let pool = match POOL.get() {
            Some(Ok(pool)) => pool,
            Some(Err(msg)) => return Err(LeafError::unavailable(READINESS_ROUTE, msg.clone())),
            None => return Ok(RearmStatus::Rejected),
        };
        let (lock, _) = &*pool.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard.rearm(lease))
    }

    pub(super) fn cancel_readiness(lease: SubscriptionLease) -> Result<bool, LeafError> {
        let pool = match POOL.get() {
            Some(Ok(pool)) => pool,
            Some(Err(msg)) => return Err(LeafError::unavailable(READINESS_ROUTE, msg.clone())),
            None => return Ok(false),
        };
        let (lock, _) = &*pool.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard.cancel(lease))
    }

    #[cfg(test)]
    pub(super) fn readiness_stats() -> Option<HubStats> {
        let Some(Ok(pool)) = POOL.get() else {
            return None;
        };
        let (lock, _) = &*pool.events;
        let guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Some(guard.readiness_stats())
    }
}

/// Look up the static route name owned by the process pool leaf.
pub(crate) fn static_route(route: &str) -> Option<&'static str> {
    ROUTES.iter().copied().find(|&candidate| candidate == route)
}

/// Dispatch a `processus:pool_*` route.
#[cfg(unix)]
pub(crate) fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    unix_client::serve(route, args)
}

/// Non-Unix stub rejecting `processus:pool_*` with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let static_route = static_route(route)?;
    Some(Err(LeafError::unavailable(
        static_route,
        "non-blocking process pool requires Unix",
    )))
}

/// Reset process-pool state between test or execution runs.
#[cfg(unix)]
pub(crate) fn reset_pool() {
    unix_client::reset_pool();
}

/// Non-Unix no-op reset stub.
#[cfg(not(unix))]
pub(crate) fn reset_pool() {}

/// Subscribe to supervised process pool event-queue readiness.
#[cfg(unix)]
pub(crate) fn subscribe_readiness(
    mode: SubscriptionMode,
    target: WakeTarget,
) -> Result<RegisterStatus, LeafError> {
    unix_client::subscribe_readiness(mode, target)
}

/// Non-Unix stub rejecting pool readiness subscriptions with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn subscribe_readiness(
    _mode: SubscriptionMode,
    _target: WakeTarget,
) -> Result<RegisterStatus, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}

/// Re-arm a persistent supervised process pool readiness subscription.
#[cfg(unix)]
pub(crate) fn rearm_readiness(lease: SubscriptionLease) -> Result<RearmStatus, LeafError> {
    unix_client::rearm_readiness(lease)
}

/// Non-Unix stub rejecting pool readiness re-arm with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn rearm_readiness(_lease: SubscriptionLease) -> Result<RearmStatus, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}

/// Cancel a live supervised process pool readiness subscription.
#[cfg(unix)]
pub(crate) fn cancel_readiness(lease: SubscriptionLease) -> Result<bool, LeafError> {
    unix_client::cancel_readiness(lease)
}

/// Non-Unix stub rejecting pool readiness cancellation with `Unavailable`.
#[cfg(not(unix))]
pub(crate) fn cancel_readiness(_lease: SubscriptionLease) -> Result<bool, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}

#[cfg(all(test, unix))]
pub(super) fn readiness_stats() -> Option<crate::readiness::HubStats> {
    unix_client::readiness_stats()
}

#[cfg(unix)]
pub use unix_client::PoolWait;

#[cfg(unix)]
pub(crate) fn bind_pool_wait() -> Result<PoolWait, LeafError> {
    unix_client::bind_pool_wait()
}

/// A process pool wait attachment on unsupported platforms.
#[cfg(not(unix))]
#[derive(Clone)]
pub struct PoolWait;

#[cfg(not(unix))]
impl PoolWait {
    /// Drain events from the attachment.
    pub fn drain(&self, _max_events: usize) -> Result<Vec<Reply>, LeafError> {
        Err(LeafError::unavailable(
            "processus:pool_next_events",
            "non-blocking process pool requires Unix",
        ))
    }
    /// Subscribe to readiness.
    pub fn subscribe(&self, _mode: SubscriptionMode, _target: WakeTarget) -> RegisterStatus {
        RegisterStatus::Closed
    }
    /// Rearm a subscription.
    pub fn rearm(&self, _lease: SubscriptionLease) -> RearmStatus {
        RearmStatus::Closed
    }
    /// Cancel a subscription.
    pub fn cancel(&self, _lease: SubscriptionLease) -> bool {
        false
    }
}

#[cfg(not(unix))]
pub(crate) fn bind_pool_wait() -> Result<PoolWait, LeafError> {
    Err(LeafError::unavailable(
        "processus:pool_next_events",
        "non-blocking process pool requires Unix",
    ))
}
