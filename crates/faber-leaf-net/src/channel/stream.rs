//! Dedicated wire-backed bidirectional stream handle over `faber:channel` for
//! live host `open`/`send`/`receive` conversation views.

use super::codec::transport_call_error;
use crate::error::LeafError;
use crate::value::Reply;

/// Next inbound event delivered by a [`ChannelStream`].
#[derive(Debug, PartialEq)]
pub enum StreamEvent {
    /// One decoded item frame pushed by the remote peer.
    Item(Reply),
    /// Normal end-of-stream completion from the remote peer.
    Done,
    /// Fault or transport disconnect reported by the remote peer or reactor.
    Error(String),
}

/// Classify a stream error message into a structured [`LeafError`] naming `target_route`.
#[must_use]
pub fn stream_error(target_route: &str, msg: String) -> LeafError {
    transport_call_error("channel:open", target_route, msg)
}

#[cfg(unix)]
mod unix_stream {
    use super::{StreamEvent, stream_error};
    use crate::channel::codec::{arg_to_value, encode_fallback_payload, value_to_reply};
    use crate::channel::conn::WINDOW_UPDATE_THRESHOLD;
    use crate::channel::types::{ChannelCmd, SinkEvent};
    use crate::channel::unix_client::{client, default_peer_name};
    use crate::error::{LeafError, LeafErrorKind};
    use crate::value::Arg;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, mpsc};

    struct StreamRxState {
        rx: mpsc::Receiver<SinkEvent>,
        pending_credit: u32,
        finished: bool,
    }

    /// Live bidirectional client stream backed by a dedicated per-stream reactor sink.
    ///
    /// Dropping the handle cancels the remote stream if it has not already reached a
    /// terminal event or been explicitly closed.
    pub struct ChannelStream {
        stream_id: i64,
        target_route: String,
        rx_state: Mutex<StreamRxState>,
        closed: AtomicBool,
    }

    impl ChannelStream {
        /// Scoped `@owner/pkg:...` route targeted by this stream.
        #[must_use]
        pub fn target_route(&self) -> &str {
            &self.target_route
        }

        /// Send one outbound payload frame on the open stream.
        ///
        /// # Errors
        ///
        /// Returns [`LeafError`] when the stream is closed, send-finished, or the peer disconnected.
        pub fn send(&self, arg: &Arg) -> Result<(), LeafError> {
            const R: &str = "channel:send";
            let ch = client(R)?;
            let (tx, rx) = mpsc::channel();
            ch.send_cmd(ChannelCmd::Send {
                stream_id: self.stream_id,
                payload: arg_to_value(arg),
                tx,
            })
            .map_err(|m| {
                LeafError::with_kind_and_path(LeafErrorKind::Unavailable, R, &self.target_route, m)
            })?;
            match rx.recv() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(msg)) => Err(stream_error(&self.target_route, msg)),
                Err(_) => Err(LeafError::with_kind_and_path(
                    LeafErrorKind::Unavailable,
                    R,
                    &self.target_route,
                    "channel reactor stopped",
                )),
            }
        }

        /// Half-close the outbound send side by sending a `Done` frame while keeping the
        /// inbound receive side open for remaining server items.
        ///
        /// # Errors
        ///
        /// Returns [`LeafError`] when the stream is closed or the peer disconnected.
        pub fn finish_send(&self) -> Result<(), LeafError> {
            const R: &str = "channel:finish";
            let ch = client(R)?;
            let (tx, rx) = mpsc::channel();
            ch.send_cmd(ChannelCmd::FinishSend {
                stream_id: self.stream_id,
                tx,
            })
            .map_err(|m| {
                LeafError::with_kind_and_path(LeafErrorKind::Unavailable, R, &self.target_route, m)
            })?;
            match rx.recv() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(msg)) => Err(stream_error(&self.target_route, msg)),
                Err(_) => Err(LeafError::with_kind_and_path(
                    LeafErrorKind::Unavailable,
                    R,
                    &self.target_route,
                    "channel reactor stopped",
                )),
            }
        }

        /// Block until the next inbound item, normal completion, or fault arrives.
        ///
        /// Automatically batches and issues `WindowUpdate` flow-control credits as frames
        /// are consumed so multi-megabyte streams never stall on credit exhaustion.
        #[must_use]
        pub fn recv(&self) -> StreamEvent {
            let mut guard = match self.rx_state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.finished {
                return StreamEvent::Done;
            }
            match guard.rx.recv() {
                Ok(SinkEvent::Item(val, credit)) => {
                    let mut grant = 0u32;
                    if credit > 0 {
                        guard.pending_credit = guard.pending_credit.saturating_add(credit);
                        if guard.pending_credit >= WINDOW_UPDATE_THRESHOLD {
                            grant = guard.pending_credit;
                            guard.pending_credit = 0;
                        }
                    }
                    drop(guard);
                    if grant > 0
                        && let Ok(ch) = client("channel:next_events")
                    {
                        drop(ch.send_cmd(ChannelCmd::GrantCredit {
                            grants: vec![(self.stream_id, grant)],
                        }));
                    }
                    StreamEvent::Item(value_to_reply(val))
                }
                Ok(SinkEvent::Done) => {
                    guard.finished = true;
                    self.closed.store(true, Ordering::Release);
                    StreamEvent::Done
                }
                Ok(SinkEvent::Error(msg)) => {
                    guard.finished = true;
                    self.closed.store(true, Ordering::Release);
                    StreamEvent::Error(msg)
                }
                Err(_) => {
                    guard.finished = true;
                    self.closed.store(true, Ordering::Release);
                    StreamEvent::Error("peer_disconnected".to_owned())
                }
            }
        }

        /// Explicitly cancel the remote stream and wait for the reactor to queue the `Cancel` frame.
        pub fn close(&self) {
            if self.closed.swap(true, Ordering::AcqRel) {
                return;
            }
            if let Ok(ch) = client("channel:close") {
                let (tx, rx) = mpsc::channel();
                if ch
                    .send_cmd(ChannelCmd::Close {
                        stream_id: self.stream_id,
                        tx,
                    })
                    .is_ok()
                {
                    drop(rx.recv());
                }
            }
        }
    }

    impl Drop for ChannelStream {
        fn drop(&mut self) {
            if self.closed.swap(true, Ordering::AcqRel) {
                return;
            }
            if let Ok(ch) = client("channel:close") {
                let (tx, _rx) = mpsc::channel();
                drop(ch.send_cmd(ChannelCmd::Close {
                    stream_id: self.stream_id,
                    tx,
                }));
            }
        }
    }

    /// Open a dedicated bidirectional [`ChannelStream`] for an external `@owner/pkg:...`
    /// route over the registered default peer, returning `None` when no default peer is set.
    pub fn open_external_stream(
        target_route: &str,
        opener: &[Arg],
    ) -> Option<Result<ChannelStream, LeafError>> {
        if !target_route.starts_with('@') {
            return None;
        }
        let peer_name = default_peer_name()?;
        let payload = encode_fallback_payload(opener);
        Some(open_peer_stream(peer_name, target_route, payload))
    }

    fn open_peer_stream(
        peer_name: String,
        target_route: &str,
        payload: faber_channel_wire::Value,
    ) -> Result<ChannelStream, LeafError> {
        const R: &str = "channel:open";
        let ch = client(R)?;
        let (sink_tx, sink_rx) = mpsc::channel();
        let (tx, rx) = mpsc::channel();
        ch.send_cmd(ChannelCmd::Open {
            peer_name,
            route: target_route.to_owned(),
            payload,
            sink: Some(sink_tx),
            tx,
        })
        .map_err(|m| {
            LeafError::with_kind_and_path(LeafErrorKind::Unavailable, R, target_route, m)
        })?;
        match rx.recv() {
            Ok(Ok(stream_id)) => Ok(ChannelStream {
                stream_id,
                target_route: target_route.to_owned(),
                rx_state: Mutex::new(StreamRxState {
                    rx: sink_rx,
                    pending_credit: 0,
                    finished: false,
                }),
                closed: AtomicBool::new(false),
            }),
            Ok(Err(msg)) => Err(stream_error(target_route, msg)),
            Err(_) => Err(LeafError::with_kind_and_path(
                LeafErrorKind::Unavailable,
                R,
                target_route,
                "channel reactor stopped",
            )),
        }
    }
}

#[cfg(not(unix))]
mod stub_stream {
    use super::StreamEvent;
    use crate::error::LeafError;
    use crate::value::Arg;

    /// Non-Unix stub for [`ChannelStream`].
    pub struct ChannelStream {
        target_route: String,
    }

    impl ChannelStream {
        #[must_use]
        pub fn target_route(&self) -> &str {
            &self.target_route
        }

        pub fn send(&self, _arg: &Arg) -> Result<(), LeafError> {
            Err(LeafError::unavailable(
                "channel:send",
                "channel UDS transport requires Unix",
            ))
        }

        pub fn finish_send(&self) -> Result<(), LeafError> {
            Err(LeafError::unavailable(
                "channel:finish",
                "channel UDS transport requires Unix",
            ))
        }

        #[must_use]
        pub fn recv(&self) -> StreamEvent {
            StreamEvent::Done
        }

        pub fn close(&self) {}
    }

    pub fn open_external_stream(
        _target_route: &str,
        _opener: &[Arg],
    ) -> Option<Result<ChannelStream, LeafError>> {
        None
    }
}

#[cfg(not(unix))]
pub use stub_stream::{ChannelStream, open_external_stream};
#[cfg(unix)]
pub use unix_stream::{ChannelStream, open_external_stream};
