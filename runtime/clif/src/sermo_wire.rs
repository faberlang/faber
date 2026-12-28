//! Live wire-backed `faber:channel` streaming bridge for CLIF `sermo` send/receive views.
//!
//! Included as a submodule of [`super`] (`sermo.rs`) so wire-stream operations
//! never hold the global `CONVERSATIONS` mutex across blocking channel I/O.

use std::sync::Arc;

use faber_leaf::channel::{
    ChannelStream, StreamEvent, has_default_peer, open_external_stream, stream_error,
};
use faber_leaf::{self as leaf, LeafErrorKind};

use super::{CONVERSATIONS, Fault, external_element_arg, reply_element, slot};
use crate::arena::ArenaPointer;

/// Whether `route` is a scoped external route eligible for wire-backed streaming.
pub(super) fn is_wire_stream_route(route: &str) -> bool {
    route.starts_with('@') && !leaf::is_route(route)
}

/// Lazily attach a live [`ChannelStream`] to conversation `handle` when it targets an
/// external scoped route and a default `faber:channel` peer is active.
///
/// Returns `None` when `handle` should keep in-process conversation semantics,
/// `Some(Ok(stream))` when wired, or `Some(Err(()))` after recording an open fault.
pub(super) fn ensure_wire_stream(handle: i64) -> Option<Result<Arc<ChannelStream>, ()>> {
    let (route, opener) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if let Some(stream) = &open.wire_stream {
            return Some(Ok(Arc::clone(stream)));
        }
        if !is_wire_stream_route(open.conversation.route())
            || open.closed
            || open.generator
            || open.handler_reply.is_some()
            || open.handler_error.is_some()
            || open.conversation.served.is_some()
            || open.inbound_terminal.is_some()
            || !has_default_peer()
        {
            return None;
        }
        (
            open.conversation.route().to_owned(),
            open.conversation.opener_arguments().to_vec(),
        )
    };

    let opened = open_external_stream(&route, &opener)?;
    match opened {
        Ok(stream) => {
            let stream = Arc::new(stream);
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

/// Forward one outbound `sermo_send` payload over an attached [`ChannelStream`],
/// returning `None` if `handle` uses in-process queuing instead.
pub(super) fn wire_send(handle: i64, tag: i32, bits: i64) -> Option<i8> {
    let stream = match ensure_wire_stream(handle)? {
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
pub(super) fn wire_finish_send(handle: i64) {
    if let Some(Ok(stream)) = ensure_wire_stream(handle)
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
/// [`ChannelStream`] is already attached or still unopened) without ever calling
/// `Conversation::reply` or blocking on a remote response.
///
/// Returns `None` when `handle` is not a wire-stream candidate so in-process
/// conversations retain their normal inbound-finish behavior.
pub(super) fn wire_cancel_inbound(handle: i64) -> Option<i32> {
    enum CancelAction {
        AlreadyTerminal(i32),
        CloseExisting(Arc<ChannelStream>),
        OpenAndCancel(String, Vec<leaf::Arg>),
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
        } else if is_wire_stream_route(open.conversation.route())
            && !open.closed
            && !open.generator
            && open.handler_reply.is_none()
            && open.handler_error.is_none()
            && open.conversation.served.is_none()
            && !open.received
            && has_default_peer()
        {
            let route = open.conversation.route().to_owned();
            let opener = open.conversation.opener_arguments().to_vec();
            open.inbound_terminal = Some(2);
            open.received = true;
            open.generator_result = None;
            open.handler_reply = None;
            CancelAction::OpenAndCancel(route, opener)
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
        CancelAction::OpenAndCancel(route, opener) => {
            if let Some(Ok(stream)) = open_external_stream(&route, &opener) {
                stream.close();
            }
            Some(2)
        }
    }
}

/// Receive the next inbound wire frame without holding `CONVERSATIONS` across blocking I/O.
///
/// Returns `None` if `handle` is not a wire-backed stream.
pub(super) fn wire_receive(arena: *const crate::Arena, handle: i64) -> Option<*mut crate::Present> {
    let stream = match ensure_wire_stream(handle)? {
        Ok(stream) => stream,
        Err(()) => return Some(std::ptr::null_mut()),
    };
    loop {
        match stream.recv() {
            StreamEvent::Item(reply) => {
                if let Some((tag, bits)) = reply_element(arena, &reply) {
                    return Some(arena.put(crate::Present { tag, bits }));
                }
            }
            StreamEvent::Done => {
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
            StreamEvent::Error(msg) => {
                let err = stream_error(stream.target_route(), msg.clone());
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
