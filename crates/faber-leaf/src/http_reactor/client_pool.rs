//! Thread-safe handle owning a dedicated non-blocking HTTP/1.1 + WebSocket client
//! reactor thread, wake pipe, command channel, event queue, and atomic counters.

#[cfg(unix)]
mod unix_pool {
    use super::super::client_dns::DnsResolver;
    use super::super::client_engine::WAKE_TOKEN;
    use super::super::client_state::ReactorState;
    use super::super::client_types::{
        ClientCmd, ClientEvent, ClientPoolConfig, ClientStats, ClientStatsSnapshot,
    };
    use super::super::slab::{DeadlineHeap, Slab};
    use super::super::sys::{build_http_client_tls, ignore_sigpipe};
    use crate::reactor_wake::{CommandSender, wake_channel_from_pipe};
    use faber_channel_wire::reactor::Reactor;
    use faber_channel_wire::sys::{close_fd, make_wake_pipe};
    use std::collections::{HashMap, VecDeque};
    use std::io;
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    /// Global request / WebSocket identifier counter (survives pool resets).
    static NEXT_CLIENT_ID: AtomicI64 = AtomicI64::new(1);

    /// Allocate the next positive request or WebSocket handle id.
    pub(crate) fn next_client_id() -> i64 {
        NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed)
    }

    /// Running non-blocking HTTP/1.1 + WebSocket client pool handle.
    pub(crate) struct ClientPool {
        stats: Arc<ClientStats>,
        cmd_sender: CommandSender<ClientCmd>,
        events: Arc<(Mutex<VecDeque<ClientEvent>>, Condvar)>,
        closed: Arc<AtomicBool>,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    impl ClientPool {
        /// Spawn a new dedicated reactor thread for this connection pool.
        pub(crate) fn open(config: ClientPoolConfig) -> io::Result<Self> {
            ignore_sigpipe();
            let tls_config = if config.ca_pem.is_some() {
                Some(build_http_client_tls(config.ca_pem.as_deref())?)
            } else {
                None
            };
            let (wake_read_fd, wake_write_fd) = make_wake_pipe()?;
            let dns = match DnsResolver::new(wake_write_fd) {
                Ok(d) => d,
                Err(err) => {
                    close_fd(wake_read_fd);
                    close_fd(wake_write_fd);
                    return Err(err);
                }
            };
            let stats = Arc::new(ClientStats::default());
            let events = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
            let closed = Arc::new(AtomicBool::new(false));
            let (cmd_sender, mut cmd_receiver) =
                wake_channel_from_pipe::<ClientCmd>(wake_read_fd, wake_write_fd);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<io::Result<()>>(1);

            let stats_thread = Arc::clone(&stats);
            let events_thread = Arc::clone(&events);
            let closed_thread = Arc::clone(&closed);

            let worker = match thread::Builder::new()
                .name("faber-http-client".to_owned())
                .spawn(move || {
                    let mut reactor = match Reactor::new() {
                        Ok(r) => r,
                        Err(err) => {
                            cmd_receiver.close_read_fd();
                            drop(ready_tx.send(Err(err)));
                            return;
                        }
                    };
                    if let Err(err) = reactor.add_read(wake_read_fd, WAKE_TOKEN) {
                        cmd_receiver.close_read_fd();
                        drop(ready_tx.send(Err(err)));
                        return;
                    }
                    drop(ready_tx.send(Ok(())));
                    let reactor_state = ReactorState {
                        reactor,
                        conns: Slab::with_capacity(64),
                        timers: DeadlineHeap::new(),
                        idle_pools: HashMap::new(),
                        req_index: HashMap::new(),
                        ws_index: HashMap::new(),
                        dns,
                        tls_config,
                        config,
                        stats: stats_thread,
                        event_queue: events_thread,
                        pending_events: Vec::new(),
                    };
                    reactor_state.run(&mut cmd_receiver, &closed_thread);
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    cmd_sender.close_write_fd();
                    return Err(err);
                }
            };

            match ready_rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    drop(worker.join());
                    cmd_sender.close_write_fd();
                    return Err(err);
                }
                Err(_) => {
                    drop(worker.join());
                    cmd_sender.close_write_fd();
                    return Err(io::Error::other("client reactor failed to start"));
                }
            }

            Ok(Self {
                stats,
                cmd_sender,
                events,
                closed,
                worker: Mutex::new(Some(worker)),
            })
        }

        /// Enqueue a command onto the reactor thread and ring its wake pipe.
        pub(crate) fn send_cmd(&self, cmd: ClientCmd) -> bool {
            self.cmd_sender.send(cmd).is_accepted()
        }

        /// Wait up to `timeout_ms` and drain up to `max_events` queued client events.
        pub(crate) fn next_events(&self, timeout_ms: i64, max_events: i64) -> Vec<ClientEvent> {
            let limit = if max_events > 0 {
                usize::try_from(max_events).unwrap_or(64)
            } else {
                64
            };
            let (lock, cvar) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if guard.is_empty() && timeout_ms > 0 && !self.closed.load(Ordering::Acquire) {
                let wait = Duration::from_millis(u64::try_from(timeout_ms).unwrap_or(0));
                let res = cvar.wait_timeout_while(guard, wait, |q| {
                    q.is_empty() && !self.closed.load(Ordering::Acquire)
                });
                guard = match res {
                    Ok((g, _)) => g,
                    Err(p) => p.into_inner().0,
                };
            }
            let take = guard.len().min(limit);
            guard.drain(..take).collect()
        }

        /// Snapshot lock-free atomic pool statistics.
        pub(crate) fn stats(&self) -> ClientStatsSnapshot {
            self.stats.snapshot()
        }

        /// Enqueue a fire-and-forget command onto the reactor thread.
        pub(crate) fn notify_cmd(&self, cmd: ClientCmd) {
            if !self.send_cmd(cmd) {
                // Pool is already shutting down or closed.
            }
        }

        /// Gracefully stop the reactor thread, close all sockets, and join cleanly.
        pub(crate) fn close(&self) {
            self.closed.store(true, Ordering::Release);
            self.cmd_sender.begin_shutdown(Some(ClientCmd::Shutdown));
            let (_lock, cvar) = &*self.events;
            cvar.notify_all();
            let handle = {
                let mut guard = match self.worker.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                guard.take()
            };
            if let Some(h) = handle {
                drop(h.join());
            }
            self.cmd_sender.close_write_fd();
        }
    }

    impl Drop for ClientPool {
        fn drop(&mut self) {
            self.close();
        }
    }
}

#[cfg(unix)]
pub(crate) use unix_pool::{ClientPool, next_client_id};
