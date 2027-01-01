//! Thread-safe handle owning a dedicated non-blocking HTTP/1.1 + WebSocket client
//! reactor thread, wake pipe, command channel, event queue, and atomic counters.

#[cfg(unix)]
mod unix_pool {
    use super::super::client_dns::DnsResolver;
    #[cfg(test)]
    use super::super::client_dns::LookupFn;
    use super::super::client_engine::WAKE_TOKEN;
    use super::super::client_state::ReactorState;
    use super::super::client_types::{
        ClientCmd, ClientEvent, ClientPoolConfig, ClientStats, ClientStatsSnapshot,
    };
    use super::super::slab::{DeadlineHeap, Slab};
    use super::super::sys::{build_http_client_tls, ignore_sigpipe};
    use crate::reactor_wake::{CommandSender, wake_channel_from_pipe};
    use crate::readiness::{
        ReadinessHub, RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeBatch,
        WakeTarget,
    };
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

    /// Shared event queue and readiness hub for a client reactor pool.
    #[derive(Default)]
    pub(crate) struct ClientEventQueue {
        pub events: VecDeque<ClientEvent>,
        pub closed: bool,
        pub hub: ReadinessHub<()>,
    }

    /// Shared synchronization handle for a client pool's event queue.
    pub(crate) type SharedClientEvents = Arc<(Mutex<ClientEventQueue>, Condvar)>;

    /// Push a batch of client events into the shared queue and flush readiness wakes after unlock.
    pub(crate) fn push_client_events(queue: &SharedClientEvents, events: &mut Vec<ClientEvent>) {
        if events.is_empty() {
            return;
        }
        let mut batch = WakeBatch::new();
        let (lock, cvar) = &**queue;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.events.extend(events.drain(..));
        guard.hub.collect_key(&(), &mut batch);
        drop(guard);
        cvar.notify_all();
        batch.flush();
    }

    /// Mark the client event queue closed, wake condvar waiters, and flush close notifications.
    pub(crate) fn close_client_events(queue: &SharedClientEvents) {
        let mut batch = WakeBatch::new();
        let (lock, cvar) = &**queue;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.closed = true;
        guard.hub.close(&mut batch);
        drop(guard);
        cvar.notify_all();
        batch.flush();
    }

    /// Running non-blocking HTTP/1.1 + WebSocket client pool handle.
    pub(crate) struct ClientPool {
        stats: Arc<ClientStats>,
        cmd_sender: CommandSender<ClientCmd>,
        events: SharedClientEvents,
        closed: Arc<AtomicBool>,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    impl ClientPool {
        /// Spawn a new dedicated reactor thread for this connection pool.
        pub(crate) fn open(config: ClientPoolConfig) -> io::Result<Self> {
            Self::open_inner(config, None)
        }

        /// Spawn a new reactor pool using a deterministic DNS lookup callback.
        #[cfg(test)]
        pub(crate) fn open_with_lookup(
            config: ClientPoolConfig,
            lookup: LookupFn,
        ) -> io::Result<Self> {
            Self::open_inner(config, Some(lookup))
        }

        fn open_inner(
            config: ClientPoolConfig,
            #[cfg(test)] lookup: Option<LookupFn>,
            #[cfg(not(test))] _lookup: Option<()>,
        ) -> io::Result<Self> {
            ignore_sigpipe();
            let tls_config = if config.ca_pem.is_some() {
                Some(build_http_client_tls(config.ca_pem.as_deref())?)
            } else {
                None
            };
            let (wake_read_fd, wake_write_fd) = make_wake_pipe()?;
            #[cfg(test)]
            let dns_res = match lookup {
                Some(f) => DnsResolver::with_lookup(wake_write_fd, f),
                None => DnsResolver::new(wake_write_fd),
            };
            #[cfg(not(test))]
            let dns_res = DnsResolver::new(wake_write_fd);
            let dns = match dns_res {
                Ok(d) => d,
                Err(err) => {
                    close_fd(wake_read_fd);
                    close_fd(wake_write_fd);
                    return Err(err);
                }
            };
            let stats = Arc::new(ClientStats::default());
            let events: SharedClientEvents =
                Arc::new((Mutex::new(ClientEventQueue::default()), Condvar::new()));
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
                        sock_tokens: HashMap::new(),
                        next_sock_token: 1,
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
            if guard.events.is_empty() && timeout_ms > 0 && !self.closed.load(Ordering::Acquire) {
                let wait = Duration::from_millis(u64::try_from(timeout_ms).unwrap_or(0));
                let res = cvar.wait_timeout_while(guard, wait, |q| {
                    q.events.is_empty() && !self.closed.load(Ordering::Acquire)
                });
                guard = match res {
                    Ok((g, _)) => g,
                    Err(p) => p.into_inner().0,
                };
            }
            let take = guard.events.len().min(limit);
            let out = guard.events.drain(..take).collect();
            if guard.events.is_empty() && guard.events.capacity() > 4096 {
                guard.events.shrink_to(1024);
            }
            out
        }

        #[cfg(test)]
        pub(crate) fn push_events_for_test(&self, events: &mut Vec<ClientEvent>) {
            push_client_events(&self.events, events);
        }

        #[cfg(test)]
        pub(crate) fn event_queue_capacity(&self) -> usize {
            let (lock, _) = &*self.events;
            let guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.events.capacity()
        }

        /// Register a readiness subscription on the client pool event queue under its lock.
        pub(crate) fn subscribe_readiness(
            &self,
            mode: SubscriptionMode,
            target: WakeTarget,
        ) -> RegisterStatus {
            let (lock, _) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let ready = !guard.events.is_empty();
            guard.hub.register_and_recheck((), mode, target, ready)
        }

        /// Re-arm a persistent readiness subscription on the client pool event queue.
        pub(crate) fn rearm_readiness(&self, lease: SubscriptionLease) -> RearmStatus {
            let (lock, _) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let ready = !guard.events.is_empty();
            guard.hub.rearm(lease, ready)
        }

        /// Cancel a readiness subscription on the client pool event queue.
        pub(crate) fn cancel_readiness(&self, lease: SubscriptionLease) -> bool {
            let (lock, _) = &*self.events;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.hub.cancel(lease)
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
            close_client_events(&self.events);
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

#[cfg(all(test, unix))]
pub(crate) use unix_pool::ClientEventQueue;
#[cfg(unix)]
pub(crate) use unix_pool::{
    ClientPool, SharedClientEvents, close_client_events, next_client_id, push_client_events,
};
