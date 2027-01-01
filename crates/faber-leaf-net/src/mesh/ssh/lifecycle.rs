//! Bounded exponential backoff, handshake deadlines, and per-generation
//! lifecycle tracking for `faber:mesh` SSH links.
//!
//! Tracks outbound SSH dial attempts (`InFlight` -> `Live` / `RetryWait`) and
//! inbound SSH ingress pending-handshake sockets keyed by full `u16` peer IDs
//! and `u64` connection IDs without truncation, driving a single earliest-due
//! deadline on `NodeState::deadlines`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Default initial retry delay after an SSH dial attempt fails (`250 ms`).
pub const SSH_RETRY_BASE_MS: u64 = 250;

/// Default maximum retry delay cap for SSH dial exponential backoff (`30 s`).
pub const SSH_RETRY_MAX_MS: u64 = 30_000;

/// Continuous live duration required before resetting SSH failure backoff (`30 s`).
pub const SSH_STABLE_LIVE_SECS: u64 = 30;

/// Default grace period added to `ConnectTimeout` for outbound SSH dial handshakes (`5 s`).
pub const SSH_HANDSHAKE_GRACE_SECS: u64 = 5;

/// Default maximum time an accepted SSH ingress socket may remain un-handshaked (`10 s`).
pub const SSH_INGRESS_HANDSHAKE_TIMEOUT_SECS: u64 = 10;

/// Default bounded jitter percentage (`±20%`).
pub const SSH_RETRY_JITTER_PCT: u8 = 20;

const DEFAULT_JITTER_SALT: u64 = 0x517c_c1b7_2722_0a95;

/// Configurable retry backoff, jitter, stability, and handshake deadline bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshLifecycleConfig {
    pub retry_base: Duration,
    pub retry_max: Duration,
    pub stable_live_interval: Duration,
    pub handshake_grace: Duration,
    pub ingress_handshake_timeout: Duration,
    pub jitter_pct: u8,
    pub jitter_salt: u64,
    #[cfg(test)]
    pub(crate) dial_deadline_override: Option<Duration>,
}

impl Default for SshLifecycleConfig {
    fn default() -> Self {
        Self {
            retry_base: Duration::from_millis(SSH_RETRY_BASE_MS),
            retry_max: Duration::from_millis(SSH_RETRY_MAX_MS),
            stable_live_interval: Duration::from_secs(SSH_STABLE_LIVE_SECS),
            handshake_grace: Duration::from_secs(SSH_HANDSHAKE_GRACE_SECS),
            ingress_handshake_timeout: Duration::from_secs(SSH_INGRESS_HANDSHAKE_TIMEOUT_SECS),
            jitter_pct: SSH_RETRY_JITTER_PCT,
            jitter_salt: DEFAULT_JITTER_SALT,
            #[cfg(test)]
            dial_deadline_override: None,
        }
    }
}

impl SshLifecycleConfig {
    /// Compute the outbound dial handshake timeout for `connect_timeout_secs`.
    #[must_use]
    pub fn dial_handshake_timeout(&self, connect_timeout_secs: u16) -> Duration {
        #[cfg(test)]
        if let Some(override_dur) = self.dial_deadline_override {
            return override_dur;
        }
        Duration::from_secs(u64::from(connect_timeout_secs)).saturating_add(self.handshake_grace)
    }

    /// Compute the outbound dial handshake deadline relative to `now`.
    #[must_use]
    pub fn dial_deadline_at(&self, connect_timeout_secs: u16, now: Instant) -> Instant {
        now + self.dial_handshake_timeout(connect_timeout_secs)
    }

    /// Compute the inbound SSH ingress pending-handshake deadline relative to `now`.
    #[must_use]
    pub fn ingress_deadline_at(&self, now: Instant) -> Instant {
        now + self.ingress_handshake_timeout
    }

    /// Compute the bounded deterministic jittered backoff delay for `failure_count >= 1`.
    #[must_use]
    pub fn compute_backoff_delay(
        &self,
        peer_id: u16,
        generation: u64,
        failure_count: u32,
    ) -> Duration {
        let base_ns = self.retry_base.as_nanos();
        let max_ns = self.retry_max.as_nanos().max(base_ns);
        let shift = failure_count.saturating_sub(1).min(30);
        let factor = 1u128 << shift;
        let nominal_ns = base_ns.saturating_mul(factor).min(max_ns);

        let jitter_pct = u128::from(self.jitter_pct.min(50));
        if jitter_pct == 0 || nominal_ns == 0 {
            let clamped = u64::try_from(nominal_ns).unwrap_or(u64::MAX);
            return Duration::from_nanos(clamped);
        }

        // Apply ±jitter_pct using parts-per-100_000 for smooth resolution across 250ms..30s.
        let half_span = jitter_pct * 1_000;
        let span = half_span * 2 + 1;
        let mixed = mix_jitter_seed(peer_id, generation, failure_count, self.jitter_salt);
        let bucket = u128::from(mixed) % span;
        let offset = i128::try_from(bucket).unwrap_or(0) - i128::try_from(half_span).unwrap_or(0);
        let scale_num = u128::try_from((100_000i128 + offset).max(0)).unwrap_or(100_000);
        let jittered_ns = nominal_ns.saturating_mul(scale_num) / 100_000u128;

        let min_floor_ns = (base_ns.saturating_mul(100 - jitter_pct) / 100).max(1);
        let bounded_ns = jittered_ns.clamp(min_floor_ns, max_ns);
        Duration::from_nanos(u64::try_from(bounded_ns).unwrap_or(u64::MAX))
    }
}

/// Lifecycle state for one outbound SSH dial policy generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SshDialLifecycleState {
    /// Child process launch or FCH1 Hello reply is currently in progress.
    InFlight {
        attempt_id: u64,
        cid: Option<u64>,
        handshake_deadline: Instant,
    },
    /// FCH1 Hello handshake succeeded and the SSH link is currently live.
    Live {
        attempt_id: u64,
        cid: u64,
        established_at: Instant,
    },
    /// Waiting until `retry_at` before launching the next outbound SSH attempt.
    RetryWait { retry_at: Instant },
    /// Retry timer popped and caller is about to launch the next attempt.
    Idle,
}

/// Per-peer outbound SSH dial lifecycle record keyed by full `u16` `peer_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshDialPeerEntry {
    pub generation: u64,
    pub state: SshDialLifecycleState,
    pub failure_count: u32,
    pub last_terminal_attempt: Option<u64>,
}

/// Pending un-handshaked connection accepted on a peer-specific SSH ingress Unix socket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingIngressHandshake {
    pub peer_id: u16,
    pub generation: u64,
    pub deadline: Instant,
}

/// Expired deadlines and due retry launches drained from [`SshLifecycleTable::take_expired`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpiredSshActions {
    pub expired_dial_attempts: Vec<(u16, u64, u64, Option<u64>)>,
    pub expired_ingress_cids: Vec<u64>,
    pub due_retries: Vec<(u16, u64)>,
}

impl ExpiredSshActions {
    /// Whether no expired timers or due retries were drained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.expired_dial_attempts.is_empty()
            && self.expired_ingress_cids.is_empty()
            && self.due_retries.is_empty()
    }
}

/// Node-owned SSH retry, handshake deadline, and deduplicated failure tracker.
#[derive(Debug, Default)]
pub struct SshLifecycleTable {
    config: SshLifecycleConfig,
    dial_peers: HashMap<u16, SshDialPeerEntry>,
    pending_ingress: HashMap<u64, PendingIngressHandshake>,
}

impl SshLifecycleTable {
    /// Create a lifecycle table with default production timing parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(SshLifecycleConfig::default())
    }

    /// Create a lifecycle table with explicit timing configuration.
    #[must_use]
    pub fn with_config(config: SshLifecycleConfig) -> Self {
        Self {
            config,
            dial_peers: HashMap::new(),
            pending_ingress: HashMap::new(),
        }
    }

    /// Borrow the active timing configuration.
    #[must_use]
    pub const fn config(&self) -> &SshLifecycleConfig {
        &self.config
    }

    /// Compute the outbound dial handshake deadline for `connect_timeout_secs` at `now`.
    #[must_use]
    pub fn dial_deadline_at(&self, connect_timeout_secs: u16, now: Instant) -> Instant {
        self.config.dial_deadline_at(connect_timeout_secs, now)
    }

    /// Whether both dial and pending-ingress tracking tables are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dial_peers.is_empty() && self.pending_ingress.is_empty()
    }

    /// Look up the outbound dial lifecycle record for `peer_id`.
    #[must_use]
    pub fn dial_state(&self, peer_id: u16) -> Option<&SshDialPeerEntry> {
        self.dial_peers.get(&peer_id)
    }

    /// Number of un-handshaked inbound SSH ingress connections currently armed.
    #[must_use]
    pub fn pending_ingress_count(&self) -> usize {
        self.pending_ingress.len()
    }

    /// Look up the handshake deadline for a pending SSH ingress connection `cid`.
    #[must_use]
    pub fn pending_ingress_deadline(&self, cid: u64) -> Option<Instant> {
        self.pending_ingress.get(&cid).map(|p| p.deadline)
    }

    /// Record launch of outbound dial attempt `(peer_id, generation, attempt_id)`
    /// with finite `handshake_deadline`.
    ///
    /// Preserves `failure_count` and `last_terminal_attempt` when launching a retry
    /// within the same `generation`; resets both when `generation` advances.
    pub fn on_dial_launched(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        handshake_deadline: Instant,
    ) {
        if let Some(existing) = self.dial_peers.get_mut(&peer_id) {
            if existing.generation > generation {
                return;
            }
            if existing.generation == generation {
                existing.state = SshDialLifecycleState::InFlight {
                    attempt_id,
                    cid: None,
                    handshake_deadline,
                };
                return;
            }
        }
        self.dial_peers.insert(
            peer_id,
            SshDialPeerEntry {
                generation,
                state: SshDialLifecycleState::InFlight {
                    attempt_id,
                    cid: None,
                    handshake_deadline,
                },
                failure_count: 0,
                last_terminal_attempt: None,
            },
        );
    }

    /// Attach supervised stream `cid` to an active `InFlight` attempt while
    /// preserving its finite `handshake_deadline`.
    pub fn on_dial_stream_attached(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        cid: u64,
    ) -> bool {
        let Some(entry) = self.dial_peers.get_mut(&peer_id) else {
            return false;
        };
        if entry.generation != generation {
            return false;
        }
        if let SshDialLifecycleState::InFlight {
            attempt_id: cur,
            cid: attached_cid,
            handshake_deadline: _,
        } = &mut entry.state
            && *cur == attempt_id
        {
            *attached_cid = Some(cid);
            return true;
        }
        false
    }

    /// Promote an authorized `SshDial` attempt to `Live` upon Hello completion.
    ///
    /// Keeps `failure_count` until the link disconnects so healthy links incur
    /// zero periodic wakeup timers; on disconnect, `failure_count` resets to `0`
    /// if the link stayed live for at least `stable_live_interval`.
    pub fn on_dial_established(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        cid: u64,
        now: Instant,
    ) -> bool {
        match self.dial_peers.get_mut(&peer_id) {
            Some(entry) => {
                if entry.generation > generation {
                    return false;
                }
                if entry.generation < generation {
                    entry.generation = generation;
                    entry.failure_count = 0;
                    entry.last_terminal_attempt = None;
                    entry.state = SshDialLifecycleState::Live {
                        attempt_id,
                        cid,
                        established_at: now,
                    };
                    return true;
                }
                if entry.last_terminal_attempt == Some(attempt_id) {
                    return false;
                }
                match entry.state {
                    SshDialLifecycleState::InFlight {
                        attempt_id: cur, ..
                    }
                    | SshDialLifecycleState::Live {
                        attempt_id: cur, ..
                    } if cur == attempt_id => {
                        entry.state = SshDialLifecycleState::Live {
                            attempt_id,
                            cid,
                            established_at: now,
                        };
                        true
                    }
                    _ => false,
                }
            }
            None => {
                self.dial_peers.insert(
                    peer_id,
                    SshDialPeerEntry {
                        generation,
                        state: SshDialLifecycleState::Live {
                            attempt_id,
                            cid,
                            established_at: now,
                        },
                        failure_count: 0,
                        last_terminal_attempt: None,
                    },
                );
                true
            }
        }
    }

    /// Record failure or disconnect of `(peer_id, generation, attempt_id)` at `now`,
    /// deduplicating repeated signals (`Failed`, `Exited`, `drop_conn`, timeout)
    /// for the same attempt and scheduling bounded exponential backoff.
    ///
    /// Returns `true` if this call newly transitioned the attempt to `RetryWait`,
    /// or `false` if the attempt was already retired or superseded by a newer
    /// attempt or generation.
    pub fn on_dial_failed(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        now: Instant,
    ) -> bool {
        let Some(entry) = self.dial_peers.get_mut(&peer_id) else {
            return false;
        };
        if entry.generation != generation || entry.last_terminal_attempt == Some(attempt_id) {
            return false;
        }
        match entry.state {
            SshDialLifecycleState::InFlight {
                attempt_id: cur, ..
            } if cur == attempt_id => {}
            SshDialLifecycleState::Live {
                attempt_id: cur,
                established_at,
                ..
            } if cur == attempt_id => {
                if now.saturating_duration_since(established_at) >= self.config.stable_live_interval
                {
                    entry.failure_count = 0;
                }
            }
            SshDialLifecycleState::Idle => {}
            SshDialLifecycleState::InFlight { .. }
            | SshDialLifecycleState::Live { .. }
            | SshDialLifecycleState::RetryWait { .. } => return false,
        }

        entry.failure_count = entry.failure_count.saturating_add(1);
        entry.last_terminal_attempt = Some(attempt_id);
        let delay = self
            .config
            .compute_backoff_delay(peer_id, generation, entry.failure_count);
        entry.state = SshDialLifecycleState::RetryWait {
            retry_at: now + delay,
        };
        true
    }

    /// Arm a finite handshake deadline for an accepted `PendingAccept` connection
    /// on an SSH ingress socket.
    pub fn on_ingress_pending(&mut self, cid: u64, peer_id: u16, generation: u64, now: Instant) {
        self.pending_ingress.insert(
            cid,
            PendingIngressHandshake {
                peer_id,
                generation,
                deadline: self.config.ingress_deadline_at(now),
            },
        );
    }

    /// Disarm the pending-handshake deadline when an SSH ingress connection completes Hello.
    pub fn on_ingress_established(&mut self, cid: u64) -> bool {
        self.pending_ingress.remove(&cid).is_some()
    }

    /// Disarm the pending-handshake deadline when an SSH ingress connection is dropped.
    pub fn on_ingress_dropped(&mut self, cid: u64) -> bool {
        self.pending_ingress.remove(&cid).is_some()
    }

    /// Remove all dial and pending-ingress lifecycle state belonging to `peer_id`.
    pub fn remove_peer(&mut self, peer_id: u16) -> bool {
        let removed_dial = self.dial_peers.remove(&peer_id).is_some();
        let before = self.pending_ingress.len();
        self.pending_ingress.retain(|_, p| p.peer_id != peer_id);
        removed_dial || self.pending_ingress.len() != before
    }

    /// Disarm and discard all tracked SSH lifecycle state on node shutdown.
    pub fn clear(&mut self) {
        self.dial_peers.clear();
        self.pending_ingress.clear();
    }

    /// Compute the earliest pending deadline across all `InFlight` handshakes,
    /// `RetryWait` backoffs, and un-handshaked SSH ingress candidates.
    ///
    /// Returns `None` when all SSH links are healthy (`Live`) or idle.
    #[must_use]
    pub fn next_deadline(&self) -> Option<Instant> {
        let mut earliest: Option<Instant> = None;
        for entry in self.dial_peers.values() {
            let candidate = match entry.state {
                SshDialLifecycleState::InFlight {
                    handshake_deadline, ..
                } => Some(handshake_deadline),
                SshDialLifecycleState::RetryWait { retry_at } => Some(retry_at),
                SshDialLifecycleState::Live { .. } | SshDialLifecycleState::Idle => None,
            };
            if let Some(ts) = candidate {
                earliest = Some(earliest.map_or(ts, |cur| cur.min(ts)));
            }
        }
        for pending in self.pending_ingress.values() {
            earliest = Some(earliest.map_or(pending.deadline, |cur| cur.min(pending.deadline)));
        }
        earliest
    }

    /// Drain all expired handshake deadlines, expired ingress candidates, and due
    /// retry timers at `now`.
    pub fn take_expired(&mut self, now: Instant) -> ExpiredSshActions {
        let mut actions = ExpiredSshActions::default();

        // 1. Collect due retries first so a newly timed-out dial attempt cannot also
        //    report due in the same tick even under zero-duration test configs.
        for (&peer_id, entry) in &mut self.dial_peers {
            if let SshDialLifecycleState::RetryWait { retry_at } = entry.state
                && retry_at <= now
            {
                entry.state = SshDialLifecycleState::Idle;
                actions.due_retries.push((peer_id, entry.generation));
            }
        }
        actions.due_retries.sort_unstable();

        // 2. Collect expired outbound dial handshake deadlines and transition each
        //    to deduplicated RetryWait.
        let mut expired_dials: Vec<(u16, u64, u64, Option<u64>)> = self
            .dial_peers
            .iter()
            .filter_map(|(&peer_id, entry)| match entry.state {
                SshDialLifecycleState::InFlight {
                    attempt_id,
                    cid,
                    handshake_deadline,
                } if handshake_deadline <= now => {
                    Some((peer_id, entry.generation, attempt_id, cid))
                }
                _ => None,
            })
            .collect();
        expired_dials.sort_unstable();
        for (peer_id, generation, attempt_id, cid) in expired_dials {
            if self.on_dial_failed(peer_id, generation, attempt_id, now) {
                actions
                    .expired_dial_attempts
                    .push((peer_id, generation, attempt_id, cid));
            }
        }

        // 3. Collect expired silent inbound SSH ingress candidates.
        let mut expired_ingress: Vec<u64> = self
            .pending_ingress
            .iter()
            .filter_map(|(&cid, pending)| (pending.deadline <= now).then_some(cid))
            .collect();
        expired_ingress.sort_unstable();
        for cid in expired_ingress {
            self.pending_ingress.remove(&cid);
            actions.expired_ingress_cids.push(cid);
        }

        actions
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const fn mix_jitter_seed(peer_id: u16, generation: u64, failure_count: u32, salt: u64) -> u64 {
    let mut h = splitmix64(salt ^ (peer_id as u64));
    h = splitmix64(h ^ generation);
    splitmix64(h ^ (failure_count as u64))
}

#[cfg(test)]
#[path = "lifecycle_test.rs"]
mod lifecycle_tests;
