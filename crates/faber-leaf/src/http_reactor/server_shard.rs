//! Dedicated per-shard `kqueue`/`epoll` event loop managing accepted connections,
//! fairness quanta, deadlines, outbound backpressure, inbound credit, and in-place WS.

#[cfg(unix)]
use super::server_shard_io::{
    Conn, ConnState, ShardEnv, StepOutcome, active_ids, cancel_conn_timers, decrement_state_stat,
    drive_read_step, flush_conn, process_buffered,
};
#[cfg(unix)]
use super::server_types::{
    HandleCleanup, ServerConfig, ServerEvent, ServerStats, ShardCmd, SharedInbox, dec_stat,
    push_events,
};
#[cfg(unix)]
use super::slab::{DeadlineHeap, Slab, SlabKey, TimerKind};
#[cfg(unix)]
use crate::reactor_wake::{CommandReceiver, DrainOutcome};
#[cfg(unix)]
use crate::ready_queue::ReadyQueue;
#[cfg(unix)]
use faber_channel_wire::reactor::Reactor;
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use std::sync::atomic::{AtomicI64, Ordering};
#[cfg(unix)]
use std::time::Instant;

#[cfg(unix)]
const WAKE_TOKEN: u64 = u64::MAX;

#[cfg(unix)]
pub(crate) struct Shard {
    pub(super) listener_id: i64,
    pub(super) worker_idx: usize,
    pub(super) config: ServerConfig,
    pub(super) stats: Arc<ServerStats>,
    pub(super) inbox: SharedInbox,
    pub(super) cleanup: Arc<HandleCleanup>,
    pub(super) next_conn: Arc<AtomicI64>,
    pub(super) next_request: Arc<AtomicI64>,
    pub(super) reactor: Reactor,
    pub(super) conns: Slab<Conn>,
    pub(super) timers: DeadlineHeap,
    pub(super) ready_queue: ReadyQueue<SlabKey>,
    pub(super) events: Vec<ServerEvent>,
    pub(super) scratch: Vec<u8>,
    pub(super) shutdown: bool,
}

#[cfg(unix)]
pub(crate) struct ShardInit {
    pub listener_id: i64,
    pub shard_idx: usize,
    pub config: ServerConfig,
    pub stats: Arc<ServerStats>,
    pub inbox: SharedInbox,
    pub cleanup: Arc<HandleCleanup>,
    pub next_conn: Arc<AtomicI64>,
    pub next_request: Arc<AtomicI64>,
}

#[cfg(unix)]
impl Shard {
    pub(crate) fn new(
        init: ShardInit,
        cmd_rx: &CommandReceiver<ShardCmd>,
    ) -> std::io::Result<Self> {
        let mut reactor = Reactor::new()?;
        if let Some(wake_fd) = cmd_rx.read_fd() {
            reactor.add_read(wake_fd, WAKE_TOKEN)?;
        }
        Ok(Self {
            listener_id: init.listener_id,
            worker_idx: init.shard_idx,
            config: init.config,
            stats: init.stats,
            inbox: init.inbox,
            cleanup: init.cleanup,
            next_conn: init.next_conn,
            next_request: init.next_request,
            reactor,
            conns: Slab::new(),
            timers: DeadlineHeap::new(),
            ready_queue: ReadyQueue::new(),
            events: Vec::with_capacity(64),
            scratch: vec![0u8; 64 * 1024],
            shutdown: false,
        })
    }

    pub(crate) fn run(mut self, cmd_rx: &mut CommandReceiver<ShardCmd>) {
        let mut ready = Vec::with_capacity(256);
        let mut saw_wake = false;
        let mut wake_registered = true;
        while !self.shutdown {
            let outcome = cmd_rx.drain_commands(saw_wake, |cmd| {
                self.handle_cmd(cmd);
            });
            saw_wake = false;
            if outcome == DrainOutcome::WakePipeClosed && wake_registered {
                if let Some(fd) = cmd_rx.read_fd() {
                    self.reactor.del_read(fd);
                }
                wake_registered = false;
            }
            if self.shutdown || outcome == DrainOutcome::Closed {
                break;
            }
            self.drain_fair_queue();
            self.expire_timers();
            push_events(&self.inbox, &mut self.events);
            if self.shutdown || cmd_rx.is_pending() {
                continue;
            }
            let timeout_ms = self.next_wait_ms();
            if self.reactor.wait(&mut ready, timeout_ms).is_err() {
                break;
            }
            for ev in &ready {
                if ev.token == WAKE_TOKEN {
                    saw_wake = true;
                    continue;
                }
                let key = SlabKey::unpack_token(ev.token);
                if ev.is_writable() && self.drive_conn(key, true, false) {
                    self.enqueue_fair(key);
                }
                if (ev.is_readable() || ev.is_hup()) && self.drive_conn(key, false, true) {
                    self.enqueue_fair(key);
                }
            }
            self.drain_fair_queue();
            self.expire_timers();
            push_events(&self.inbox, &mut self.events);
        }
        cmd_rx.drain_commands(saw_wake, |cmd| {
            self.handle_cmd(cmd);
        });
        let live_keys: Vec<SlabKey> = self.conns.iter_mut().map(|(k, _)| k).collect();
        for key in live_keys {
            self.close_conn(key, "listener_stopped", false);
        }
        push_events(&self.inbox, &mut self.events);
        if wake_registered && let Some(fd) = cmd_rx.read_fd() {
            self.reactor.del_read(fd);
        }
        cmd_rx.close_read_fd();
    }

    fn next_wait_ms(&mut self) -> Option<u64> {
        if self.ready_queue.has_ready() {
            return Some(0);
        }
        let now = Instant::now();
        let next = self.timers.next_deadline()?;
        let wait = next.saturating_duration_since(now);
        if wait.is_zero() {
            Some(0)
        } else {
            Some(u64::try_from(wait.as_millis()).unwrap_or(u64::MAX).max(1))
        }
    }

    pub(super) fn enqueue_fair(&mut self, key: SlabKey) {
        if let Some(token) = self.conns.get(key).and_then(|c| c.ready_token) {
            self.ready_queue.mark_ready(token);
        }
    }

    fn drain_fair_queue(&mut self) {
        let count = self.ready_queue.ready_len();
        for _ in 0..count {
            let Some(token) = self.ready_queue.pop_ready() else {
                break;
            };
            let Some(&key) = self.ready_queue.get(token) else {
                continue;
            };
            let Some((has_buf, has_write)) = self.conns.get(key).map(|c| {
                (
                    !c.read_buf.is_empty(),
                    !c.write_buf.is_empty() || c.transport.wants_write(),
                )
            }) else {
                continue;
            };
            let mut yield_again = false;
            if has_write {
                yield_again |= self.drive_conn(key, true, false);
            }
            if has_buf {
                yield_again |= self.drive_buffered(key);
            } else {
                yield_again |= self.drive_conn(key, false, true);
            }
            if yield_again {
                self.ready_queue.finish_turn(token, true);
            }
        }
    }

    fn drive_buffered(&mut self, key: SlabKey) -> bool {
        let Some(conn) = self.conns.get_mut(key) else {
            return false;
        };
        let mut env = ShardEnv {
            listener_id: self.listener_id,
            shard_idx: self.worker_idx,
            config: &self.config,
            stats: &self.stats,
            cleanup: &self.cleanup,
            next_request: &self.next_request,
            reactor: &mut self.reactor,
            timers: &mut self.timers,
            events: &mut self.events,
            scratch: &mut self.scratch,
        };
        let outcome = process_buffered(conn, &mut env);
        match outcome {
            StepOutcome::YieldFair => true,
            other => {
                self.apply_outcome(key, other);
                false
            }
        }
    }

    fn drive_conn(&mut self, key: SlabKey, do_write: bool, do_read: bool) -> bool {
        let outcome = {
            let Some(conn) = self.conns.get_mut(key) else {
                return false;
            };
            let mut env = ShardEnv {
                listener_id: self.listener_id,
                shard_idx: self.worker_idx,
                config: &self.config,
                stats: &self.stats,
                cleanup: &self.cleanup,
                next_request: &self.next_request,
                reactor: &mut self.reactor,
                timers: &mut self.timers,
                events: &mut self.events,
                scratch: &mut self.scratch,
            };
            if do_write {
                let res = flush_conn(conn, &mut env);
                if matches!(res, StepOutcome::Close(..)) {
                    res
                } else if matches!(conn.state, ConnState::TlsHandshake) {
                    let r = drive_read_step(conn, &mut env);
                    if matches!(r, StepOutcome::Continue) {
                        res
                    } else {
                        r
                    }
                } else {
                    res
                }
            } else if do_read {
                drive_read_step(conn, &mut env)
            } else {
                StepOutcome::Continue
            }
        };
        match outcome {
            StepOutcome::YieldFair => true,
            other => {
                self.apply_outcome(key, other);
                false
            }
        }
    }

    pub(super) fn apply_outcome(&mut self, key: SlabKey, outcome: StepOutcome) {
        match outcome {
            StepOutcome::Continue => {}
            StepOutcome::YieldFair => self.enqueue_fair(key),
            StepOutcome::Close(reason, is_reset) => {
                self.close_conn(key, reason, is_reset);
            }
        }
    }

    fn expire_timers(&mut self) {
        let expired = self.timers.pop_expired(Instant::now());
        for (token, kind) in expired {
            let key = SlabKey::unpack_token(token);
            let matches_state = self.conns.get(key).is_some_and(|c| match kind {
                TimerKind::Handshake => matches!(c.state, ConnState::TlsHandshake),
                TimerKind::ReadHeader => matches!(c.state, ConnState::ReadingHead),
                TimerKind::ReadBody => matches!(c.state, ConnState::ReadingBody { .. }),
                TimerKind::Idle => matches!(c.state, ConnState::IdleKeepAlive),
                TimerKind::Write => c.flags.write_timer_armed(),
                TimerKind::Close => matches!(c.state, ConnState::DrainingClose { .. }),
            });
            if !matches_state {
                continue;
            }
            let (reason, stat) = match kind {
                TimerKind::Handshake => ("handshake_timeout", Some(&self.stats.timeouts_handshake)),
                TimerKind::ReadHeader => ("header_timeout", Some(&self.stats.timeouts_header)),
                TimerKind::ReadBody => ("body_timeout", Some(&self.stats.timeouts_body)),
                TimerKind::Idle => ("idle_timeout", Some(&self.stats.timeouts_idle)),
                TimerKind::Write => ("write_timeout", Some(&self.stats.timeouts_write)),
                TimerKind::Close => ("close_timeout", None),
            };
            if let Some(counter) = stat {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            self.close_conn(key, reason, false);
        }
    }

    fn close_conn(&mut self, key: SlabKey, reason: &'static str, is_reset: bool) {
        let Some(conn) = self.conns.remove(key) else {
            return;
        };
        if let Some(ready_token) = conn.ready_token {
            self.ready_queue.unregister(ready_token);
        }
        let token = key.pack_token();
        cancel_conn_timers(token, &mut self.timers);
        let fd = conn.transport.fd();
        self.reactor.del_read(fd);
        if conn.flags.write_armed() {
            drop(self.reactor.set_write(fd, token, false));
        }
        let (req_id, writer_id, ws_id) = active_ids(&conn.state);
        if !req_id.is_empty() {
            self.cleanup.remove_request(&req_id);
        }
        if writer_id != 0 {
            self.cleanup.remove_writer(writer_id);
        }
        if ws_id != 0 {
            self.cleanup.remove_ws(ws_id);
        }
        let emit_closed = matches!(
            conn.state,
            ConnState::InFlight { .. }
                | ConnState::StreamingResponse { .. }
                | ConnState::WebSocket { .. }
                | ConnState::ReadingBody {
                    streaming: true,
                    ..
                }
        );
        decrement_state_stat(&conn.state, &self.stats);
        dec_stat(&self.stats.active_conns);
        if is_reset {
            self.stats.peer_resets.fetch_add(1, Ordering::Relaxed);
        }
        if emit_closed {
            self.events.push(ServerEvent::Closed {
                id: req_id,
                connection: conn.id,
                writer: writer_id,
                ws_id,
                reason: reason.to_owned(),
            });
        }
        conn.transport.close();
    }
}
