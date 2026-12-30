//! Live wire-backed bidirectional streaming bridge for CLIF `sermo` send/receive views.
//!
//! Included as a submodule of [`super`] (`sermo.rs`) so wire-stream operations
//! never hold the global `CONVERSATIONS` mutex across blocking channel I/O.
//!
//! # Linker constraint
//!
//! [`Slot`] stores a type-erased [`WireStreamHandle`] trait object and all generic
//! helpers accept `Option<WireStreamHooks>`. Only [`channel_wire_hooks`] references
//! `faber_leaf::channel::*`, and only the isolated full-service wrappers call it.
//! Restricted builds pass `None`, so dead-stripping omits `faber_leaf::channel`
//! completely when channel transport is not selected.

use std::sync::Arc;

use faber_leaf::{Arg, LeafError, LeafErrorKind, Reply};

use super::{CONVERSATIONS, Fault, external_element_arg, reply_element, slot};
use crate::arena::ArenaPointer;
use crate::services::ServiceBinding;

/// Next inbound event delivered by a type-erased [`WireStreamHandle`].
pub(super) enum WireStreamEvent {
    /// One decoded item frame pushed by the remote peer.
    Item(Reply),
    /// Normal end-of-stream completion from the remote peer.
    Done,
    /// Fault or transport disconnect reported by the remote peer or reactor.
    Error(String),
}

/// Type-erased handle for an optional live bidirectional wire stream.
///
/// Restricted builds never construct a concrete implementation, keeping `Slot`,
/// `Slot::drop`, `close`, `release`, and `reset_conversations` free of relocations
/// to `faber_leaf::channel::*`.
pub(super) trait WireStreamHandle: Send + Sync {
    /// Scoped route targeted by this stream.
    fn target_route(&self) -> &str;
    /// Send one outbound payload frame.
    fn send(&self, arg: &Arg) -> Result<(), LeafError>;
    /// Half-close the outbound send side.
    fn finish_send(&self) -> Result<(), LeafError>;
    /// Block until the next inbound event arrives.
    fn recv(&self) -> WireStreamEvent;
    /// Explicitly cancel/close the remote stream.
    fn close(&self);
}

/// Function-pointer table supplying optional live wire-stream transport operations.
#[derive(Copy, Clone)]
pub struct WireStreamHooks {
    pub(super) has_default_peer: fn() -> bool,
    pub(super) open_external_stream:
        fn(&str, &[Arg]) -> Option<Result<Arc<dyn WireStreamHandle>, LeafError>>,
    pub(super) stream_error: fn(&str, String) -> LeafError,
}

/// Whether `route` is a scoped external route eligible for wire-backed streaming
/// under `binding`.
pub(super) fn is_wire_stream_route(binding: ServiceBinding, route: &str) -> bool {
    binding.wire_stream_enabled()
        && binding.allows_scoped_external()
        && route.starts_with('@')
        && !binding.is_leaf_route(route)
}

/// Lazily attach a live [`WireStreamHandle`] to conversation `handle` when it targets an
/// external scoped route and a default transport peer is active.
///
/// Returns `None` when `handle` should keep in-process conversation semantics,
/// `Some(Ok(stream))` when wired, or `Some(Err(()))` after recording an open fault.
fn ensure_wire_stream(
    handle: i64,
    binding: ServiceBinding,
    hooks: Option<WireStreamHooks>,
) -> Option<Result<Arc<dyn WireStreamHandle>, ()>> {
    let hooks = hooks?;
    let (route, opener) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if let Some(stream) = &open.wire_stream {
            return Some(Ok(Arc::clone(stream)));
        }
        if !is_wire_stream_route(binding, open.conversation.route())
            || open.closed
            || open.generator
            || open.handler_reply.is_some()
            || open.handler_error.is_some()
            || open.conversation.served.is_some()
            || open.inbound_terminal.is_some()
            || !(hooks.has_default_peer)()
        {
            return None;
        }
        (
            open.conversation.route().to_owned(),
            open.conversation.opener_arguments().to_vec(),
        )
    };

    let opened = (hooks.open_external_stream)(&route, &opener)?;
    match opened {
        Ok(stream) => {
            let (chosen, need_finish, stale) = {
                let mut table = CONVERSATIONS
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match slot(&mut table, handle) {
                    Some(open) if !open.closed && open.inbound_terminal.is_none() => {
                        if let Some(existing) = &open.wire_stream {
                            (Some(Arc::clone(existing)), false, Some(stream))
                        } else {
                            open.wire_stream = Some(Arc::clone(&stream));
                            (Some(stream), open.meus_closed, None)
                        }
                    }
                    _ => (None, false, Some(stream)),
                }
            };
            if let Some(stale_stream) = stale {
                stale_stream.close();
            }
            let Some(active) = chosen else {
                return Some(Err(()));
            };
            if need_finish {
                drop(active.finish_send());
            }
            Some(Ok(active))
        }
        Err(err) => {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(open) = slot(&mut table, handle) {
                open.fault = Some(Fault::from_leaf(&err));
                open.inbound_terminal = Some(1);
                open.received = true;
            }
            Some(Err(()))
        }
    }
}

/// Forward one outbound `sermo_send` payload over an attached [`WireStreamHandle`],
/// returning `None` if `handle` uses in-process queuing instead.
pub(super) fn wire_send(
    handle: i64,
    tag: i32,
    bits: i64,
    binding: ServiceBinding,
    hooks: Option<WireStreamHooks>,
) -> Option<i8> {
    let stream = match ensure_wire_stream(handle, binding, hooks)? {
        Ok(stream) => stream,
        Err(()) => return Some(0),
    };
    let arg = match external_element_arg(tag, bits) {
        Ok(arg) => arg,
        Err(_) => {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(open) = slot(&mut table, handle) {
                let route = open.conversation.route().to_owned();
                open.fault = Some(Fault::closed(LeafErrorKind::InvalidArgument, &route));
            }
            return Some(0);
        }
    };
    match stream.send(&arg) {
        Ok(()) => Some(1),
        Err(err) => {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(open) = slot(&mut table, handle) {
                open.fault = Some(Fault::from_leaf(&err));
            }
            Some(0)
        }
    }
}

/// Half-close the outbound wire side for `sermo_finish` on a positive handle.
pub(super) fn wire_finish_send(
    handle: i64,
    binding: ServiceBinding,
    hooks: Option<WireStreamHooks>,
) {
    if let Some(Ok(stream)) = ensure_wire_stream(handle, binding, hooks)
        && let Err(err) = stream.finish_send()
    {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(open) = slot(&mut table, handle) {
            open.fault = Some(Fault::from_leaf(&err));
        }
    }
}

/// Cancel the inbound receive view of a wire-backed conversation (whether its
/// [`WireStreamHandle`] is already attached or still unopened) without ever calling
/// `Conversation::reply` or blocking on a remote response.
///
/// Returns `None` when `handle` is not a wire-stream candidate so in-process
/// conversations retain their normal inbound-finish behavior.
pub(super) fn wire_cancel_inbound(
    handle: i64,
    binding: ServiceBinding,
    hooks: Option<WireStreamHooks>,
) -> Option<i32> {
    enum CancelAction {
        AlreadyTerminal(i32),
        CloseExisting(Arc<dyn WireStreamHandle>),
        OpenAndCancel(String, Vec<Arg>, WireStreamHooks),
    }
    let action = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if let Some(terminal) = open.inbound_terminal {
            CancelAction::AlreadyTerminal(terminal)
        } else if let Some(stream) = open.wire_stream.take() {
            open.inbound_terminal = Some(2);
            open.received = true;
            open.generator_result = None;
            open.handler_reply = None;
            CancelAction::CloseExisting(stream)
        } else if let Some(active_hooks) = hooks
            && is_wire_stream_route(binding, open.conversation.route())
            && !open.closed
            && !open.generator
            && open.handler_reply.is_none()
            && open.handler_error.is_none()
            && open.conversation.served.is_none()
            && !open.received
            && (active_hooks.has_default_peer)()
        {
            let route = open.conversation.route().to_owned();
            let opener = open.conversation.opener_arguments().to_vec();
            open.inbound_terminal = Some(2);
            open.received = true;
            open.generator_result = None;
            open.handler_reply = None;
            CancelAction::OpenAndCancel(route, opener, active_hooks)
        } else {
            return None;
        }
    };
    match action {
        CancelAction::AlreadyTerminal(terminal) => Some(terminal),
        CancelAction::CloseExisting(stream) => {
            stream.close();
            Some(2)
        }
        CancelAction::OpenAndCancel(route, opener, active_hooks) => {
            if let Some(Ok(stream)) = (active_hooks.open_external_stream)(&route, &opener) {
                stream.close();
            }
            Some(2)
        }
    }
}

/// Receive the next inbound wire frame without holding `CONVERSATIONS` across blocking I/O.
///
/// Returns `None` if `handle` is not a wire-backed stream.
pub(super) fn wire_receive(
    arena: *const crate::Arena,
    handle: i64,
    binding: ServiceBinding,
    hooks: Option<WireStreamHooks>,
) -> Option<*mut crate::Present> {
    let active_hooks = hooks?;
    let stream = match ensure_wire_stream(handle, binding, Some(active_hooks))? {
        Ok(stream) => stream,
        Err(()) => return Some(std::ptr::null_mut()),
    };
    loop {
        match stream.recv() {
            WireStreamEvent::Item(reply) => {
                if let Some((tag, bits)) = reply_element(arena, &reply) {
                    return Some(arena.put(crate::Present { tag, bits }));
                }
            }
            WireStreamEvent::Done => {
                let mut table = CONVERSATIONS
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(open) = slot(&mut table, handle) {
                    open.inbound_terminal = Some(0);
                    open.received = true;
                    open.wire_stream = None;
                }
                return Some(std::ptr::null_mut());
            }
            WireStreamEvent::Error(msg) => {
                let err = (active_hooks.stream_error)(stream.target_route(), msg.clone());
                let mut table = CONVERSATIONS
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(open) = slot(&mut table, handle) {
                    open.fault = Some(Fault::from_leaf(&err));
                    open.handler_error = Some(msg);
                    open.inbound_terminal = Some(1);
                    open.received = true;
                    open.wire_stream = None;
                }
                return Some(std::ptr::null_mut());
            }
        }
    }
}

/// Isolated `faber:channel` adapter reachable only via [`channel_wire_hooks`].
mod channel_wire {
    use std::sync::Arc;

    use faber_leaf::channel::{
        ChannelStream, StreamEvent, has_default_peer, open_external_stream, stream_error,
    };
    use faber_leaf::{Arg, LeafError};

    use super::{WireStreamEvent, WireStreamHandle, WireStreamHooks};

    struct ChannelStreamAdapter(ChannelStream);

    impl WireStreamHandle for ChannelStreamAdapter {
        fn target_route(&self) -> &str {
            self.0.target_route()
        }

        fn send(&self, arg: &Arg) -> Result<(), LeafError> {
            self.0.send(arg)
        }

        fn finish_send(&self) -> Result<(), LeafError> {
            self.0.finish_send()
        }

        fn recv(&self) -> WireStreamEvent {
            match self.0.recv() {
                StreamEvent::Item(reply) => WireStreamEvent::Item(reply),
                StreamEvent::Done => WireStreamEvent::Done,
                StreamEvent::Error(msg) => WireStreamEvent::Error(msg),
            }
        }

        fn close(&self) {
            self.0.close();
        }
    }

    fn open_stream(
        route: &str,
        opener: &[Arg],
    ) -> Option<Result<Arc<dyn WireStreamHandle>, LeafError>> {
        let opened = open_external_stream(route, opener)?;
        Some(
            opened
                .map(|stream| Arc::new(ChannelStreamAdapter(stream)) as Arc<dyn WireStreamHandle>),
        )
    }

    pub(super) const HOOKS: WireStreamHooks = WireStreamHooks {
        has_default_peer,
        open_external_stream: open_stream,
        stream_error,
    };
}

/// Full `faber:channel` wire-stream hooks.
///
/// Referenced only by the isolated full-service `__faber_clif_v1_sermo_*` wrappers
/// and by channel-enabled restricted consumers that explicitly opt in via
/// `sermo::restricted::*_with_wire`. Restricted `{send, receive, finish}` pass
/// `None` so dead-stripping drops `faber_leaf::channel` when unused.
#[must_use]
pub fn channel_wire_hooks() -> WireStreamHooks {
    channel_wire::HOOKS
}
