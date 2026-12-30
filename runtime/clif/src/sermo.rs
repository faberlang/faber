//! Conversations over the shared native leaves (`faber-leaf`).
//!
//! A CLIF program is single-threaded and synchronous, so a route is a value:
//! [`Conversation::open`] records the route and the opener args, and the active
//! [`crate::services::ServiceBinding`] serves on the first materialization only.
//! The reply, or the fault, is therefore the one the leaf produced once.
//!
//! The C surface is the `__faber_clif_v1_sermo_*` family (which falls back to
//! [`crate::services::full_binding`] only when no [`crate::services::ServiceRunGuard`]
//! is active). Restricted callers use [`restricted`] or `Conversation::*_active` /
//! `*_with`, which never reference `full_binding` or `faber_leaf::channel`.
//!
//! A handle is a run-scoped value containing a generation and a one-based table
//! index; 0 is the fail-closed "no conversation" value. The ABI table in
//! `crates/radix-mir-clif` owns the signatures and export identity, and its
//! `tests/abi_symbols.rs` keeps table and export in agreement.
//!
//! A fault carries the two facts that cross into Faber: the leaf kind (the
//! Norma `IoFault` variant name) and the error path. The platform message
//! never crosses.

use crate::arena::ArenaPointer;
use crate::services::{ServiceBinding, is_echo_route, is_exit_route};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[path = "sermo_restricted.rs"]
pub mod restricted;

#[path = "sermo_wire.rs"]
mod sermo_wire;

use faber_leaf::registry::ServiceFamily;
use faber_leaf::{Arg, LeafError, LeafErrorKind, Reply};
use radix_runtime_contract::clif_shapes::{
    FaberClifRawSlice, FaberClifReplyAggregate, FaberClifReplyField, FaberClifReplyRecord,
    FaberClifReplyValue, FaberClifTextHandle,
};

/// Active per-run binding, failing closed to [`ServiceBinding::empty`] when unset.
///
/// Never references [`crate::services::full_binding`].
#[inline]
pub(super) fn active_or_empty_binding() -> ServiceBinding {
    crate::services::active().unwrap_or_else(ServiceBinding::empty)
}

/// Active per-run binding, falling back to [`crate::services::full_binding`] only
/// on the isolated full-service legacy entrypoints.
fn full_or_active_binding() -> ServiceBinding {
    crate::services::active().unwrap_or_else(crate::services::full_binding)
}

/// Channel wire-stream hooks for the isolated full-service legacy entrypoints.
fn full_or_active_wire_hooks(binding: ServiceBinding) -> Option<sermo_wire::WireStreamHooks> {
    binding
        .wire_stream_enabled()
        .then(sermo_wire::channel_wire_hooks)
}

/// The reply one echo opener value crosses as.
///
/// The runner's builtin answers the opener itself as the one item, so the
/// reply keeps the argument's shape; map rows cross recursively as reply
/// values. A conversation opened and never given an opener has no item.
fn echo_reply(arg: &Arg) -> Reply {
    match arg {
        Arg::Nil => Reply::Nil,
        Arg::Str(value) => Reply::Str(value.clone()),
        Arg::Int(value) => Reply::Int(*value),
        Arg::Float(value) => Reply::Float(*value),
        Arg::Bool(value) => Reply::Bool(*value),
        Arg::Bytes(value) => Reply::Bytes(value.clone()),
        Arg::Strs(value) => Reply::Strs(value.clone()),
        Arg::Map(rows) => Reply::Map(
            rows.iter()
                .map(|(name, value)| (name.clone(), echo_reply(value)))
                .collect(),
        ),
        Arg::List(items) => Reply::List(items.iter().map(echo_reply).collect()),
    }
}

/// A run-time opener value.
///
/// The scalar subset a leaf slot reads, plus the two list shapes the Norma
/// wrappers cross: a list of strings (`solum:iunge` parts, `processus:genera`
/// argv) and a list of openers (`[path, data]` write pairs). A leaf that
/// wants a map or raw bytes positionally reaches it through [`Opener::List`]
/// (`[path, data]` with byte data) or the whole-opener byte rule in
/// [`opener_arguments`].
#[derive(Debug, Clone, PartialEq)]
pub enum Opener {
    /// `nihil`.
    Nil,
    /// `numerus`.
    Int(i64),
    /// `bivalens`.
    Bool(bool),
    /// `textus`.
    Str(String),
    /// A whole `lista<b8>`: one byte argument, not one per byte.
    Bytes(Vec<u8>),
    /// A list of strings: one `Strs` argument.
    Strs(Vec<String>),
    /// A list of openers: one positional list argument.
    List(Vec<Opener>),
}

/// The leaf argument a scalar opener crosses as.
///
/// The mirror of `runtime/rust`'s `valor_to_arg` over the scalar subset.
fn valor_to_arg(value: &Opener) -> Arg {
    match value {
        Opener::Nil => Arg::Nil,
        Opener::Int(value) => Arg::Int(*value),
        Opener::Bool(value) => Arg::Bool(*value),
        Opener::Str(value) => Arg::Str(value.clone()),
        Opener::Bytes(value) => Arg::Bytes(value.clone()),
        Opener::Strs(value) => Arg::Strs(value.clone()),
        Opener::List(value) => Arg::List(value.iter().map(valor_to_arg).collect()),
    }
}

/// One failed leaf call, reduced to the two facts that cross into Faber.
///
/// A route no leaf owns fails closed with itself as the path, and a reply of
/// the wrong shape fails closed the same way, so a fault always names the
/// route it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fault {
    kind: LeafErrorKind,
    path: String,
}

impl Fault {
    /// The kind identity.
    #[must_use]
    pub fn kind(&self) -> LeafErrorKind {
        self.kind
    }

    /// The kind as its Norma `IoFault` variant name.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        self.kind.variant_name()
    }

    /// The path supplied by the leaf, or the route for a synthesized fault.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// A leaf error as its two crossing facts. The platform text is dropped.
    fn from_leaf(error: &LeafError) -> Self {
        Self {
            kind: error.kind(),
            path: error.path().to_owned(),
        }
    }

    /// A fail-closed fault that names `route` as its path.
    fn closed(kind: LeafErrorKind, route: &str) -> Self {
        Self {
            kind,
            path: route.to_owned(),
        }
    }

    /// The two crossing facts as one message: `<kind> <path>`, the kind alone when the path is
    /// empty. The same join the MIR runner's `error_text` applies to a leaf-failure terminal, so
    /// `close()` reports a faulted conversation as the runner does.
    #[must_use]
    fn message(&self) -> String {
        if self.path.is_empty() {
            self.kind.variant_name().to_owned()
        } else {
            format!("{} {}", self.kind.variant_name(), self.path)
        }
    }
}

/// One conversation over a leaf route.
///
/// Opening is lazy: [`Conversation::open`] stores the route and its opener
/// args, and the leaf runs on the first materialization only.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversation {
    route: String,
    opener: Vec<Arg>,
    /// A valor opener may itself be a list; the leaf arguments have its outer
    /// layer flattened, but the echo builtin must return that complete value.
    echo_list: bool,
    served: Option<Result<Reply, Fault>>,
}

impl Conversation {
    /// Open the conversation a leaf route names. Nothing is served yet.
    #[must_use]
    pub fn open(route: &str) -> Self {
        Self {
            route: route.to_owned(),
            opener: Vec::new(),
            echo_list: false,
            served: None,
        }
    }

    /// Open with the positional opener values the leaf slot reads.
    #[must_use]
    pub fn with_opener(mut self, opener: &[Opener]) -> Self {
        self.opener = opener.iter().map(valor_to_arg).collect();
        self.echo_list = opener.len() > 1;
        self.served = None;
        self
    }

    /// The route this conversation was opened on.
    #[must_use]
    pub fn route(&self) -> &str {
        &self.route
    }

    /// The opener arguments this conversation will serve with.
    #[must_use]
    pub fn opener_arguments(&self) -> &[Arg] {
        &self.opener
    }

    /// Reopen on explicit leaf arguments (the shape the valor opener export
    /// decodes a boxed payload into).
    #[must_use]
    pub fn with_arguments(mut self, arguments: Vec<Arg>) -> Self {
        self.opener = arguments;
        self.echo_list = false;
        self.served = None;
        self
    }

    /// The reply, serving through `binding` on the first call only.
    ///
    /// Never references [`crate::services::full_binding`].
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when no
    /// selected leaf or fallback owns it.
    pub fn materialize_with(&mut self, binding: ServiceBinding) -> Result<&Reply, Fault> {
        if self.served.is_none() {
            let opened = self.open_reply_with(binding);
            // The write has consumed its chunk; keep the cached outcome, not the
            // potentially large input, for the remainder of the run.
            if binding.normalize_route(&self.route) == "solum:apponet"
                && !matches!(self.opener.get(1), Some(Arg::Str(_)))
            {
                self.opener = Vec::new();
            }
            self.served = Some(opened);
        }
        match self.served.as_ref() {
            Some(Ok(reply)) => Ok(reply),
            Some(Err(fault)) => Err(fault.clone()),
            None => Err(Fault::closed(LeafErrorKind::Unavailable, &self.route)),
        }
    }

    /// The reply, serving through the active [`ServiceBinding`] (failing closed to
    /// [`ServiceBinding::empty`] when no guard is active).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route.
    pub fn materialize_active(&mut self) -> Result<&Reply, Fault> {
        self.materialize_with(active_or_empty_binding())
    }

    /// The reply, serving the leaf on the first call (full-service fallback when
    /// no [`crate::services::ServiceRunGuard`] is active).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when no
    /// leaf owns it.
    pub fn materialize(&mut self) -> Result<&Reply, Fault> {
        self.materialize_with(full_or_active_binding())
    }

    /// A unit reply served through `binding`, consumed for effects only.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route.
    pub fn unit_with(&mut self, binding: ServiceBinding) -> Result<(), Fault> {
        self.materialize_with(binding).map(|_| ())
    }

    /// A unit reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route.
    pub fn unit_active(&mut self) -> Result<(), Fault> {
        self.unit_with(active_or_empty_binding())
    }

    /// A unit reply, consumed for effects only.
    ///
    /// The reply's shape never matters: the MIR runner's vacuum
    /// materialization drains every content item and keeps `nihil`, so a
    /// route that answers a value (`processus:lege` answers a carrier map a
    /// proof deliberately discards) still drains. Only a leaf fault crosses.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// no leaf owns it.
    pub fn unit(&mut self) -> Result<(), Fault> {
        self.unit_with(full_or_active_binding())
    }

    /// A `bivalens` reply served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `bivalens`.
    pub fn bool_with(&mut self, binding: ServiceBinding) -> Result<bool, Fault> {
        match self.materialize_with(binding)? {
            Reply::Bool(value) => Ok(*value),
            _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
        }
    }

    /// A `bivalens` reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `bivalens`.
    pub fn bool_active(&mut self) -> Result<bool, Fault> {
        self.bool_with(active_or_empty_binding())
    }

    /// A `bivalens` reply.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// the reply is not `bivalens`.
    pub fn bool(&mut self) -> Result<bool, Fault> {
        self.bool_with(full_or_active_binding())
    }

    /// A `numerus` reply served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `numerus`.
    pub fn int_with(&mut self, binding: ServiceBinding) -> Result<i64, Fault> {
        match self.materialize_with(binding)? {
            Reply::Int(value) => Ok(*value),
            _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
        }
    }

    /// A `numerus` reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `numerus`.
    pub fn int_active(&mut self) -> Result<i64, Fault> {
        self.int_with(active_or_empty_binding())
    }

    /// A `numerus` reply.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// the reply is not `numerus`.
    pub fn int(&mut self) -> Result<i64, Fault> {
        self.int_with(full_or_active_binding())
    }

    /// A `fractus` reply served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `fractus`.
    pub fn float_with(&mut self, binding: ServiceBinding) -> Result<f64, Fault> {
        match self.materialize_with(binding)? {
            Reply::Float(value) => Ok(*value),
            _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
        }
    }

    /// A `fractus` reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `fractus`.
    pub fn float_active(&mut self) -> Result<f64, Fault> {
        self.float_with(active_or_empty_binding())
    }

    /// A `fractus` reply.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// the reply is not `fractus`.
    pub fn float(&mut self) -> Result<f64, Fault> {
        self.float_with(full_or_active_binding())
    }

    /// A `lista<b8>` reply served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not a byte list.
    pub fn bytes_with(&mut self, binding: ServiceBinding) -> Result<Vec<u8>, Fault> {
        match self.materialize_with(binding)? {
            Reply::Bytes(value) => Ok(value.clone()),
            Reply::Str(value) => Ok(value.as_bytes().to_vec()),
            Reply::Strs(values) => Ok(values.concat().into_bytes()),
            _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
        }
    }

    /// A `lista<b8>` reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not a byte list.
    pub fn bytes_active(&mut self) -> Result<Vec<u8>, Fault> {
        self.bytes_with(active_or_empty_binding())
    }

    /// A `lista<b8>` reply.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// the reply is not a byte list.
    pub fn bytes(&mut self) -> Result<Vec<u8>, Fault> {
        self.bytes_with(full_or_active_binding())
    }

    /// A list of integer replies served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault for a non-integer item.
    pub fn ints_with(&mut self, binding: ServiceBinding) -> Result<Vec<i64>, Fault> {
        let route = self.route.clone();
        let invalid = || Fault::closed(LeafErrorKind::InvalidArgument, &route);
        match self.materialize_with(binding)? {
            Reply::List(values) => values
                .iter()
                .map(|value| match value {
                    Reply::Int(value) => Ok(*value),
                    _ => Err(invalid()),
                })
                .collect(),
            _ => Err(invalid()),
        }
    }

    /// A list of integer replies served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault for a non-integer item.
    pub fn ints_active(&mut self) -> Result<Vec<i64>, Fault> {
        self.ints_with(active_or_empty_binding())
    }

    /// A list of integer replies, used to materialize a generator as `lista<numerus>`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route for a non-integer item.
    pub fn ints(&mut self) -> Result<Vec<i64>, Fault> {
        self.ints_with(full_or_active_binding())
    }

    /// A list-of-strings reply served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not a list of strings.
    pub fn strs_with(&mut self, binding: ServiceBinding) -> Result<Vec<String>, Fault> {
        match self.materialize_with(binding)? {
            Reply::Strs(value) => Ok(value.clone()),
            Reply::Str(value) => Ok(vec![value.clone()]),
            _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
        }
    }

    /// A list-of-strings reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not a list of strings.
    pub fn strs_active(&mut self) -> Result<Vec<String>, Fault> {
        self.strs_with(active_or_empty_binding())
    }

    /// A list-of-strings reply.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// the reply is not a list of strings.
    pub fn strs(&mut self) -> Result<Vec<String>, Fault> {
        self.strs_with(full_or_active_binding())
    }

    /// The served reply itself through `binding`, for open-data materialization.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route.
    pub fn reply_with(&mut self, binding: ServiceBinding) -> Result<Reply, Fault> {
        self.materialize_with(binding).cloned()
    }

    /// The served reply itself through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route.
    pub fn reply_active(&mut self) -> Result<Reply, Fault> {
        self.reply_with(active_or_empty_binding())
    }

    /// The served reply itself, for open-data materialization.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// no leaf owns it.
    pub fn reply(&mut self) -> Result<Reply, Fault> {
        self.reply_with(full_or_active_binding())
    }

    /// A `textus` reply served through `binding`.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `textus`.
    pub fn text_with(&mut self, binding: ServiceBinding) -> Result<String, Fault> {
        match self.materialize_with(binding)? {
            Reply::Str(value) => Ok(value.clone()),
            // The runner expands `Strs` to successive text frames, and text
            // materialization concatenates those frames without separators.
            Reply::Strs(values) => Ok(values.concat()),
            _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
        }
    }

    /// A `textus` reply served through the active binding (failing closed when unset).
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault when the reply is not `textus`.
    pub fn text_active(&mut self) -> Result<String, Fault> {
        self.text_with(active_or_empty_binding())
    }

    /// A `textus` reply.
    ///
    /// # Errors
    ///
    /// Returns the leaf fault, or a fail-closed fault naming the route when
    /// the reply is not `textus`.
    pub fn text(&mut self) -> Result<String, Fault> {
        self.text_with(full_or_active_binding())
    }

    /// Serve the route once using `binding`.
    ///
    /// The terminal exit route is the process-ending builtin: the Rust runtime's
    /// builtin dispatch and the runner's `Host::exit` end the process there,
    /// so the conversation does too — flush the buffered output first, then
    /// exit under the opener's code. A non-`numerus` opener fails closed. The
    /// echo route is the other builtin: it answers in-process as well.
    ///
    /// A recognized leaf error (`Some(Err(..))`) returns immediately and never
    /// retries another descriptor or falls back to an external transport.
    fn open_reply_with(&self, binding: ServiceBinding) -> Result<Reply, Fault> {
        if is_exit_route(&self.route) {
            return match self.opener.as_slice() {
                [Arg::Int(code)] => {
                    super::flush();
                    #[allow(clippy::cast_possible_truncation)] // the runner's own crossing
                    std::process::exit(*code as i32);
                }
                _ => Err(Fault::closed(LeafErrorKind::InvalidArgument, &self.route)),
            };
        }
        if let Some(reply) = self.open_builtin() {
            return Ok(reply);
        }
        match binding
            .serve_leaf(&self.route, &self.opener)
            .or_else(|| binding.serve_external_fallback(&self.route, &self.opener))
        {
            Some(Ok(reply)) => Ok(reply),
            Some(Err(error)) => Err(Fault::from_leaf(&error)),
            None => Err(Fault::closed(LeafErrorKind::Unavailable, &self.route)),
        }
    }

    /// Serve one of the in-process builtins, `None` when the route is not one.
    ///
    /// The echo route answers the opener itself as the one item, exactly as
    /// the MIR runner's tier-2 builtin and the Rust runtime's builtin dispatch
    /// do.
    fn open_builtin(&self) -> Option<Reply> {
        if self.route == "runtime:has_static_route" {
            let present = match self.opener.first() {
                Some(Arg::Str(route)) => super::sermo_static::has_static_route(route),
                _ => false,
            };
            return Some(Reply::Bool(present));
        }
        if is_echo_route(&self.route) {
            if self.echo_list {
                return Some(Reply::List(self.opener.iter().map(echo_reply).collect()));
            }
            return Some(self.opener.first().map_or(Reply::Unit, echo_reply));
        }
        None
    }
}

/// One open conversation and the fault it last produced.
//
// The fields are read by the accessor exports of the next unit; the tests use
// them today.
#[allow(dead_code)]
struct Slot {
    conversation: Conversation,
    /// The materialization fault. A later unit records leaf faults here.
    fault: Option<Fault>,
    /// Scalar conversion status, distinct from leaf/frame faults.
    integer_status: i32,
    /// Exact alternate-exit text from a statically dispatched Faber handler.
    handler_error: Option<String>,
    /// Cached native CLIF `(tag, bits)` reply from a single-turn Faber handler, preserving
    /// aggregate handles (`TAG_LIST`, `TAG_STRUCT`, `TAG_TUPLE`, `TAG_MAP`, `TAG_OPT`, etc.)
    /// losslessly across the handler-to-caller boundary.
    handler_reply: Option<(i32, i64)>,
    /// A parked generator and its arena-owned trampoline environment.
    producer: Option<(i64, usize, i64, bool)>,
    /// CLIF runtime cell tag of items yielded by this route's generator handler.
    generator_tag: i32,
    /// This route uses a generator, even after its producer is retired.
    generator: bool,
    /// A completed list materialization remains readable after the producer is released.
    generator_result: Option<Vec<(i32, i64)>>,
    /// Whether an explicit close already ended this conversation. A closed slot keeps its cached
    /// reply for the handle that outlives the conversation, exactly as a completed conversation
    /// stays readable as its result.
    closed: bool,
    /// The shared close/resource error mailbox: the error the conversation ended with, kept for
    /// the close-failed flag and consumed by the close-error export. A resource-ID failure would
    /// record here too, the same mailbox the MIR runner's conversation shares between the two.
    close_error: Option<String>,
    /// Whether a received frame has already been consumed. This one-shot runtime exposes the
    /// cached reply as one inbound frame; a later receive observes the terminal.
    received: bool,
    /// Terminal observed by an inbound finish; aliases must see the same result.
    inbound_terminal: Option<i32>,
    /// Whether the outbound (`meus`) direction was finished. The runner keeps this flag on the
    /// shared conversation, so every view of one conversation sees it; a send or flush on a
    /// closed send half traps with the shared closed-half contract error.
    meus_closed: bool,
    /// Outbound `(tag, bits)` frames queued via `meus.sink(...)` / `out ⇇ ...`.
    /// Builtin `runtime:echo` drains these in FIFO order after the opener frame.
    outgoing: VecDeque<(i32, i64)>,
    /// Live bidirectional wire stream attached when streaming over a default peer.
    wire_stream: Option<Arc<dyn sermo_wire::WireStreamHandle>>,
    /// Global table coordinates `(generation, slot_index)` recorded on registration
    /// so `Drop` can tombstone the matching entry before its arena resets or frees.
    registered: Option<(u32, usize)>,
}

impl Slot {
    /// A fresh open slot: nothing served, nothing failed, nothing closed.
    fn new(conversation: Conversation) -> Self {
        Self {
            conversation,
            fault: None,
            integer_status: 0,
            handler_error: None,
            handler_reply: None,
            producer: None,
            generator_tag: super::TAG_INT,
            generator: false,
            generator_result: None,
            closed: false,
            close_error: None,
            received: false,
            inbound_terminal: None,
            meus_closed: false,
            outgoing: VecDeque::new(),
            wire_stream: None,
            registered: None,
        }
    }

    /// The error the conversation ended with, as `close()` reports it: a Faber handler's exact
    /// alternate-exit text, or a served leaf fault joined as its message. A conversation that
    /// never served, or served successfully, ended without an error, so a wrong-shape
    /// materialization fault (a successful serve the caller could not read) is not one.
    fn ending_error(&self) -> Option<String> {
        if let Some(message) = &self.handler_error {
            return Some(message.clone());
        }
        match self.conversation.served.as_ref() {
            Some(Err(fault)) => Some(fault.message()),
            _ => None,
        }
    }
    /// Drop all heap-owned payloads and clear registration so a later arena drop is a no-op.
    fn release_payload(&mut self) -> (Option<i64>, Option<Arc<dyn sermo_wire::WireStreamHandle>>) {
        self.closed = true;
        self.conversation.served = None;
        self.conversation.opener = Vec::new();
        self.conversation.route = String::new();
        self.fault = None;
        self.handler_error = None;
        self.handler_reply = None;
        self.generator_result = None;
        self.close_error = None;
        self.outgoing = VecDeque::new();
        (
            self.producer.take().map(|(id, _, _, _)| id),
            self.wire_stream.take(),
        )
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some((generation, index)) = self.registered.take() {
            let slot_addr = std::ptr::from_mut(self) as usize;
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            table.tombstone(generation, index, slot_addr);
        }
        self.closed = true;
        if let Some(stream) = self.wire_stream.take() {
            stream.close();
        }
        if let Some((producer, _, _, _)) = self.producer.take() {
            // SAFETY: `producer_finish` ignores `_arena`, cancels outside the
            // `CONVERSATIONS` lock, and joins the worker thread before the
            // arena's chunks (including the copied producer env) are reset or freed.
            unsafe {
                super::producer::__faber_clif_v1_producer_finish(std::ptr::null(), producer);
            }
        }
    }
}

/// One entry in [`ConversationTable`].
struct TableEntry {
    /// Generation encoded into the handle issued for this slot. Strictly
    /// increases on every reuse of an index so stale handles never alias.
    generation: u32,
    /// Address of the live arena-owned [`Slot`], or `0` when tombstoned/free.
    slot: usize,
    owner: Option<std::thread::ThreadId>,
}

/// The process-global conversation table. Handles combine a generation with a
/// one-based slot index, so neither a run reset nor child-slot reuse can make
/// an old handle resolve to a slot installed later.
struct ConversationTable {
    generation: u32,
    slots: Vec<TableEntry>,
    free: Vec<usize>,
}

const HANDLE_INDEX_MASK: u64 = u32::MAX as u64;
const MAX_HANDLE_GENERATION: u32 = (i64::MAX as u64 >> 32) as u32;

impl ConversationTable {
    const fn new() -> Self {
        Self {
            generation: 1,
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    /// Invalidate this thread's handles while preserving foreign-owned stackless handlers.
    /// Retain slot generations so a later registration cannot revive a stale handle.
    fn reset(&mut self) {
        self.free.clear();
        let current = std::thread::current().id();
        for (index, entry) in self.slots.iter_mut().enumerate() {
            if entry.slot != 0 && entry.owner.is_some_and(|owner| owner != current) {
                continue;
            }
            entry.slot = 0;
            entry.owner = None;
            self.free.push(index);
        }
        self.generation = if self.generation == 0 || self.generation == MAX_HANDLE_GENERATION {
            0
        } else {
            self.generation + 1
        };
    }

    /// Register an arena-owned slot and return its run-scoped handle, or 0 if
    /// the generation or slot index cannot be represented by the ABI handle.
    fn register(&mut self, slot: *mut Slot) -> i64 {
        if self.generation == 0 || slot.is_null() {
            return 0;
        }
        let (slot_idx, slot_gen, bump_gen) = if let Some(&free_idx) = self.free.last() {
            let prev_gen = self.slots[free_idx].generation;
            if prev_gen == self.generation {
                if self.generation == MAX_HANDLE_GENERATION {
                    return 0;
                }
                (free_idx, self.generation + 1, true)
            } else {
                (free_idx, self.generation, false)
            }
        } else {
            (self.slots.len(), self.generation, false)
        };
        let Some(index) = u32::try_from(slot_idx)
            .ok()
            .and_then(|idx| idx.checked_add(1))
        else {
            return 0;
        };
        let encoded = (u64::from(slot_gen) << 32) | u64::from(index);
        let Ok(handle) = i64::try_from(encoded) else {
            return 0;
        };
        if bump_gen {
            self.generation = slot_gen;
        }
        if slot_idx == self.slots.len() {
            self.slots.push(TableEntry {
                generation: slot_gen,
                slot: slot as usize,
                owner: None,
            });
        } else {
            self.free.pop();
            self.slots[slot_idx] = TableEntry {
                generation: slot_gen,
                slot: slot as usize,
                owner: None,
            };
        }
        // SAFETY: `slot` is freshly allocated and exclusively referenced here.
        unsafe {
            (*slot).registered = Some((slot_gen, slot_idx));
        }
        handle
    }

    /// Tombstone `index` when it still matches `(generation, slot_addr)`,
    /// leaving `entry.generation` intact so the next reuse bumps past it.
    fn tombstone(&mut self, generation: u32, index: usize, slot_addr: usize) -> bool {
        let Some(entry) = self.slots.get_mut(index) else {
            return false;
        };
        if entry.generation != generation || entry.slot != slot_addr {
            return false;
        }
        entry.slot = 0;
        self.free.push(index);
        true
    }
}

static CONVERSATIONS: Mutex<ConversationTable> = Mutex::new(ConversationTable::new());

pub(crate) fn reset_conversations() {
    CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .reset();
    super::sermo_static::reset_static_routes();
}

/// The slot a run-scoped handle names.
///
/// Both signs identify the same slot; negative handles are inbound views. Zero, `i64::MIN`,
/// a handle from another generation, a tombstoned slot, or a handle past the table end are invalid.
#[allow(dead_code)]
fn slot(table: &mut ConversationTable, handle: i64) -> Option<&mut Slot> {
    let encoded = handle.checked_abs().and_then(|h| u64::try_from(h).ok())?;
    let generation = u32::try_from(encoded >> 32).ok()?;
    if generation == 0 {
        return None;
    }
    let index = usize::try_from(encoded & HANDLE_INDEX_MASK)
        .ok()?
        .checked_sub(1)?;
    let entry = table.slots.get(index)?;
    if entry.slot == 0
        || entry.generation != generation
        || entry
            .owner
            .is_some_and(|owner| owner != std::thread::current().id())
    {
        return None;
    }
    let slot = entry.slot as *mut Slot;
    // SAFETY: every non-zero entry is installed from a live `Slot` allocated by
    // the arena and tombstoned to `0` by `Slot::drop` before its arena resets or drops.
    Some(unsafe { &mut *slot })
}

/// Reopen a slot on the opener values a leaf slot reads.
///
/// The route is unchanged, the conversation is unserved again, and the fault
/// a previous call recorded is dropped.
fn reopen(slot: &mut Slot, opener: &[Opener]) {
    slot.conversation = Conversation::open(slot.conversation.route()).with_opener(opener);
    slot.fault = None;
    slot.handler_error = None;
    slot.handler_reply = None;
    slot.received = false;
    slot.outgoing.clear();
    slot.generator_result = None;
}

/// Reopen a slot on explicit leaf arguments (the decoded valor payload).
fn reopen_arguments(slot: &mut Slot, arguments: Vec<Arg>, echo_list: bool) {
    slot.conversation = Conversation::open(slot.conversation.route()).with_arguments(arguments);
    slot.conversation.echo_list = echo_list;
    slot.fault = None;
    slot.handler_error = None;
    slot.handler_reply = None;
    slot.received = false;
    slot.outgoing.clear();
    slot.generator_result = None;
}

/// The positional leaf arguments a boxed opener payload carries.
///
/// Mirrors the MIR runner's `opener_leaf_args`: a list crosses positionally
/// (one argument per element), and every other payload is its single argument.
/// Elements no leaf argument can carry are dropped, exactly as the runner's
/// `filter_map` drops them. Only a payload the lowering proved is a static
/// `lista<b8>` takes [`byte_list_arguments`] instead, so a positional frame of
/// small integers is never mistaken for its bytes.
fn opener_arguments(present: &super::Present) -> Vec<Arg> {
    if present.tag == super::TAG_PACKED_BYTES {
        return unsafe {
            super::packed_byte_list::packed_bytes(
                present.bits as *const super::packed_byte_list::PackedByteList,
            )
        }
        .iter()
        .map(|&byte| Arg::Int(i64::from(byte)))
        .collect();
    }
    if present.tag == super::TAG_LIST {
        return list_elements(present.bits)
            .iter()
            .filter_map(|(tag, bits)| element_arg(*tag, *bits))
            .collect();
    }
    if present.tag == super::values::TAG_MATRIX {
        return matrix_elements(present.bits)
            .iter()
            .filter_map(|(tag, bits)| element_arg(*tag, *bits))
            .collect();
    }
    element_arg(present.tag, present.bits).into_iter().collect()
}

/// The one byte argument a statically byte-typed list opener carries.
///
/// The lowering names the byte-specific set-opener export only when the opener
/// expression's static type is `lista<b8>`, which is the type the runner's
/// whole-opener byte rule requires. Boxing that list into open data ticks each
/// byte as a bit pattern or a widened integer, sometimes behind a transparent
/// optional box, so every element is unboxed first. A null box, a non-list
/// payload, an empty list, or an element outside `0..=255` returns `None` and
/// leaves the caller's positional crossing in place.
fn byte_list_arguments(present: &super::Present) -> Option<Vec<Arg>> {
    if present.tag == super::TAG_PACKED_BYTES {
        let bytes = unsafe {
            super::packed_byte_list::packed_bytes(
                present.bits as *const super::packed_byte_list::PackedByteList,
            )
        };
        if bytes.is_empty() {
            return None;
        }
        return Some(vec![Arg::Bytes(bytes.to_vec())]);
    }
    if present.tag != super::TAG_LIST {
        return None;
    }
    let items = list_elements(present.bits);
    if items.is_empty() {
        return None;
    }
    let bytes = items
        .iter()
        .map(|&(tag, bits)| {
            let (tag, bits) = unbox_open_element(tag, bits)?;
            match tag {
                super::TAG_BITS | super::TAG_INT => u8::try_from(bits).ok(),
                _ => None,
            }
        })
        .collect::<Option<Vec<u8>>>()?;
    Some(vec![Arg::Bytes(bytes)])
}

/// Remove the transparent open-data boxes before byte-list detection.
fn unbox_open_element(mut tag: i32, mut bits: i64) -> Option<(i32, i64)> {
    while tag == super::TAG_OPT {
        // SAFETY: a TAG_OPT element is null (nihil) or a live Present box
        // created by the valor boxing path.
        let present = unsafe { (bits as *const super::Present).as_ref() }?;
        (tag, bits) = (present.tag, present.bits);
    }
    Some((tag, bits))
}

/// The positional leaf arguments a boxed opener payload carries for `db:*` routes.
///
/// Mirrors `radix-mir-values`'s `db_opener_args`: nested parameter arrays stay
/// `Arg::List` (never coerced to `Arg::Strs` or `Arg::Bytes`), and `null`
/// (`TAG_OPT` with null pointer) crosses as `Arg::Nil` rather than being dropped.
fn db_opener_arguments(present: &super::Present) -> Vec<Arg> {
    if present.tag == super::TAG_PACKED_BYTES {
        return unsafe {
            super::packed_byte_list::packed_bytes(
                present.bits as *const super::packed_byte_list::PackedByteList,
            )
        }
        .iter()
        .map(|&byte| Arg::Int(i64::from(byte)))
        .collect();
    }
    if present.tag == super::TAG_LIST {
        return list_elements(present.bits)
            .iter()
            .filter_map(|&(tag, bits)| db_element_arg(tag, bits))
            .collect();
    }
    if present.tag == super::TAG_OPT && present.bits == 0 {
        return Vec::new();
    }
    db_element_arg(present.tag, present.bits)
        .into_iter()
        .collect()
}

/// Convert one CLIF tagged value into a strict `db:*` leaf argument.
fn db_element_arg(tag: i32, bits: i64) -> Option<Arg> {
    match tag {
        super::TAG_INT => Some(Arg::Int(bits)),
        super::TAG_FLOAT | super::TAG_FLOAT32 => {
            Some(Arg::Float(f64::from_bits(bits.cast_unsigned())))
        }
        super::TAG_BOOL => Some(Arg::Bool(bits != 0)),
        super::TAG_TEXT => Some(Arg::Str(unsafe {
            super::text_str(super::text_bytes(bits as *const u8)).into_owned()
        })),
        super::TAG_OPT => {
            // SAFETY: a TAG_OPT element is null (nihil) or a live Present box.
            let Some(present) = (unsafe { (bits as *const super::Present).as_ref() }) else {
                return Some(Arg::Nil);
            };
            db_element_arg(present.tag, present.bits)
        }
        super::TAG_PACKED_BYTES => Some(Arg::List(
            unsafe {
                super::packed_byte_list::packed_bytes(
                    bits as *const super::packed_byte_list::PackedByteList,
                )
            }
            .iter()
            .map(|&byte| Arg::Int(i64::from(byte)))
            .collect(),
        )),
        super::TAG_LIST => Some(Arg::List(
            list_elements(bits)
                .iter()
                .filter_map(|&(el_tag, el_bits)| db_element_arg(el_tag, el_bits))
                .collect(),
        )),
        super::values::TAG_MATRIX => Some(Arg::List(
            matrix_elements(bits)
                .iter()
                .filter_map(|&(el_tag, el_bits)| db_element_arg(el_tag, el_bits))
                .collect(),
        )),
        super::TAG_MAP => db_tagged_blob_arg(bits),
        _ => None,
    }
}

/// Decode `{kind: "Blob", value: [...]}` into `Arg::Bytes` for `db:*` routes.
fn db_tagged_blob_arg(bits: i64) -> Option<Arg> {
    // SAFETY: a TAG_MAP payload is null or a live runtime map.
    let entries = unsafe { (bits as *const super::Map).as_ref() }
        .map_or(&[][..], |map| map.entries.as_slice());
    if entries.len() != 2 {
        return None;
    }
    let mut is_blob = false;
    let mut raw_value = None;
    for &(key_tag, key, val_tag, val) in entries {
        if key_tag != super::TAG_TEXT {
            return None;
        }
        let key_str = unsafe { super::text_str(super::text_bytes(key as *const u8)) };
        if key_str == "kind" {
            let (vt, vb) = unbox_open_element(val_tag, val)?;
            if vt != super::TAG_TEXT {
                return None;
            }
            is_blob = unsafe { super::text_str(super::text_bytes(vb as *const u8)) } == "Blob";
        } else if key_str == "value" {
            raw_value = Some((val_tag, val));
        }
    }
    if !is_blob {
        return None;
    }
    let (val_tag, val_bits) = unbox_open_element(raw_value?.0, raw_value?.1)?;
    if val_tag == super::TAG_PACKED_BYTES {
        let bytes = unsafe {
            super::packed_byte_list::packed_bytes(
                val_bits as *const super::packed_byte_list::PackedByteList,
            )
        };
        return Some(Arg::Bytes(bytes.to_vec()));
    }
    if val_tag != super::TAG_LIST {
        return None;
    }
    let bytes = list_elements(val_bits)
        .iter()
        .map(|&(t, b)| {
            let (t, b) = unbox_open_element(t, b)?;
            match t {
                super::TAG_BITS | super::TAG_INT => u8::try_from(b).ok(),
                _ => None,
            }
        })
        .collect::<Option<Vec<u8>>>()?;
    Some(Arg::Bytes(bytes))
}

/// One leaf argument for a tagged list element (the runner's `value_to_arg`).
fn element_arg(tag: i32, bits: i64) -> Option<Arg> {
    match tag {
        super::TAG_INT => Some(Arg::Int(bits)),
        super::TAG_FLOAT | super::TAG_FLOAT32 => {
            Some(Arg::Float(f64::from_bits(bits.cast_unsigned())))
        }
        super::TAG_BOOL => Some(Arg::Bool(bits != 0)),
        super::TAG_TEXT | super::TAG_CHAR => Some(Arg::Str(unsafe {
            super::text_str(super::text_bytes(bits as *const u8)).into_owned()
        })),
        super::TAG_OPT => {
            // SAFETY: a TAG_OPT element is null (nihil) or a live Present the
            // valor boxing built; a null element crosses as Arg::Nil.
            let Some(present) = (unsafe { (bits as *const super::Present).as_ref() }) else {
                return Some(Arg::Nil);
            };
            element_arg(present.tag, present.bits)
        }
        super::TAG_PACKED_BYTES => Some(Arg::Bytes(
            unsafe {
                super::packed_byte_list::packed_bytes(
                    bits as *const super::packed_byte_list::PackedByteList,
                )
            }
            .to_vec(),
        )),
        super::TAG_LIST => list_arg(list_elements(bits)),
        super::values::TAG_MATRIX => list_arg(&matrix_elements(bits)),
        super::TAG_MAP | super::TAG_LEDGER => Some(map_arg(bits)),
        super::TAG_STRUCT => struct_arg(bits),
        _ => None,
    }
}

fn list_arg(items: &[(i32, i64)]) -> Option<Arg> {
    if items.iter().all(|(tag, _)| *tag == super::TAG_TEXT) {
        return Some(Arg::Strs(
            items
                .iter()
                .map(|(_, bits)| unsafe {
                    super::text_str(super::text_bytes(*bits as *const u8)).into_owned()
                })
                .collect(),
        ));
    }
    // A nested list of byte-valued cells is one byte argument (the runner's
    // `octeti_bytes` rule: `solum:funde` data arrives boxed inside a write pair,
    // each byte its own open-data box carrying a bit pattern or widened integer).
    // Unbox first; any out-of-range integer keeps the positional crossing.
    let bytes = items
        .iter()
        .map(|&(tag, bits)| {
            let (tag, bits) = unbox_open_element(tag, bits)?;
            match tag {
                super::TAG_BITS | super::TAG_INT => u8::try_from(bits).ok(),
                _ => None,
            }
        })
        .collect::<Option<Vec<u8>>>();
    if let Some(bytes) = bytes {
        return Some(Arg::Bytes(bytes));
    }
    let inner = items
        .iter()
        .filter_map(|(tag, bits)| element_arg(*tag, *bits))
        .collect();
    Some(Arg::List(inner))
}

/// A text-keyed map or ledger as one recursive `Arg::Map`.
///
/// Entries keep their insertion order and each value crosses recursively via [`element_arg`]
/// (unboxing `TAG_OPT` so `null` crosses as `Arg::Nil`, while scalars, bytes, lists, and nested
/// maps cross losslessly); non-text keys and unsupported value tags are skipped.
fn map_arg(bits: i64) -> Arg {
    // SAFETY: a TAG_MAP / TAG_LEDGER payload is null or a live runtime map.
    let entries = unsafe { (bits as *const super::Map).as_ref() }
        .map_or(&[][..], |map| map.entries.as_slice());
    Arg::Map(
        entries
            .iter()
            .filter_map(|&(key_tag, key, value_tag, value)| {
                let (key_tag, key) = unbox_open_element(key_tag, key)?;
                if key_tag != super::TAG_TEXT && key_tag != super::TAG_CHAR {
                    return None;
                }
                // SAFETY: `key_tag` is TAG_TEXT or TAG_CHAR, so `key` is a live runtime text handle.
                let key =
                    unsafe { super::text_str(super::text_bytes(key as *const u8)).into_owned() };
                let value = element_arg(value_tag, value)?;
                Some((key, value))
            })
            .collect(),
    )
}

/// A named runtime record (`class`) as one recursive `Arg::Map` of its initialized fields.
fn struct_arg(bits: i64) -> Option<Arg> {
    // SAFETY: a TAG_STRUCT payload is null or a live runtime Record.
    let record = unsafe { (bits as *const super::Record).as_ref() }?;
    if record.variant {
        return None;
    }
    Some(Arg::Map(
        record
            .fields
            .as_slice()
            .iter()
            .filter(|field| field.initialized != 0 && !field.name.is_null())
            .filter_map(|field| {
                // SAFETY: initialized record fields carry live CLIF text handles as names.
                let name = unsafe { super::text_str(super::text_bytes(field.name)).into_owned() };
                let value = element_arg(field.tag, field.bits)?;
                Some((name, value))
            })
            .collect(),
    ))
}

/// Losslessly convert a boxed CLIF opener for an external `@owner/pkg:*` route.
///
/// Unlike generic native-leaf openers, integer lists such as `[4, 8]` stay
/// `Arg::List` (never coerced to `Arg::Bytes`), `TAG_PACKED_BYTES` stays
/// `Arg::Bytes`, and non-text map keys or unsupported value tags return `Err`
/// instead of being silently dropped.
fn external_opener_arguments(present: &super::Present) -> Result<Vec<Arg>, &'static str> {
    if present.tag == super::TAG_LIST {
        return list_elements(present.bits)
            .iter()
            .map(|&(tag, bits)| external_element_arg(tag, bits))
            .collect();
    }
    if present.tag == super::TAG_OPT && present.bits == 0 {
        return Ok(Vec::new());
    }
    Ok(vec![external_element_arg(present.tag, present.bits)?])
}

fn external_element_arg(tag: i32, bits: i64) -> Result<Arg, &'static str> {
    match tag {
        super::TAG_INT => Ok(Arg::Int(bits)),
        super::TAG_FLOAT | super::TAG_FLOAT32 => {
            Ok(Arg::Float(f64::from_bits(bits.cast_unsigned())))
        }
        super::TAG_BOOL => Ok(Arg::Bool(bits != 0)),
        super::TAG_TEXT | super::TAG_CHAR => Ok(Arg::Str(unsafe {
            super::text_str(super::text_bytes(bits as *const u8)).into_owned()
        })),
        super::TAG_OPT => {
            // SAFETY: a TAG_OPT element is null (nihil) or a live Present box.
            let Some(present) = (unsafe { (bits as *const super::Present).as_ref() }) else {
                return Ok(Arg::Nil);
            };
            external_element_arg(present.tag, present.bits)
        }
        super::TAG_PACKED_BYTES => Ok(Arg::Bytes(
            unsafe {
                super::packed_byte_list::packed_bytes(
                    bits as *const super::packed_byte_list::PackedByteList,
                )
            }
            .to_vec(),
        )),
        super::TAG_LIST => list_elements(bits)
            .iter()
            .map(|&(el_tag, el_bits)| external_element_arg(el_tag, el_bits))
            .collect::<Result<Vec<Arg>, _>>()
            .map(Arg::List),
        super::TAG_MAP | super::TAG_LEDGER => external_map_arg(bits),
        super::TAG_STRUCT => external_struct_arg(bits),
        _ => Err("unsupported external route argument tag"),
    }
}

fn external_map_arg(bits: i64) -> Result<Arg, &'static str> {
    // SAFETY: a TAG_MAP / TAG_LEDGER payload is null or a live runtime map.
    let entries = unsafe { (bits as *const super::Map).as_ref() }
        .map_or(&[][..], |map| map.entries.as_slice());
    let mut fields = Vec::with_capacity(entries.len());
    for &(key_tag, key, value_tag, value) in entries {
        let Some((key_tag, key)) = unbox_open_element(key_tag, key) else {
            return Err("external route map key cannot be null");
        };
        if key_tag != super::TAG_TEXT && key_tag != super::TAG_CHAR {
            return Err("external route map keys must be text");
        }
        // SAFETY: `key_tag` is TAG_TEXT or TAG_CHAR, so `key` is a live runtime text handle.
        let name = unsafe { super::text_str(super::text_bytes(key as *const u8)).into_owned() };
        fields.push((name, external_element_arg(value_tag, value)?));
    }
    Ok(Arg::Map(fields))
}

fn external_struct_arg(bits: i64) -> Result<Arg, &'static str> {
    // SAFETY: a TAG_STRUCT payload is null or a live runtime Record.
    let Some(record) = (unsafe { (bits as *const super::Record).as_ref() }) else {
        return Err("external route struct payload cannot be null");
    };
    if record.variant {
        return Err("external route union variant payload is not supported");
    }
    let fields = record.fields.as_slice();
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        if field.initialized == 0 || field.name.is_null() {
            continue;
        }
        // SAFETY: initialized record fields carry live CLIF text handles as names.
        let name = unsafe { super::text_str(super::text_bytes(field.name)).into_owned() };
        out.push((name, external_element_arg(field.tag, field.bits)?));
    }
    Ok(Arg::Map(out))
}

/// The tagged elements of a runtime list payload.
///
/// # Safety
///
/// `bits` is null or a live runtime list the valor boxing built.
fn list_elements(bits: i64) -> &'static [(i32, i64)] {
    // SAFETY: the caller guarantees the handle; a null handle has no elements.
    unsafe { (bits as *const super::List).as_ref() }.map_or(&[], |list| list.items.as_slice())
}

/// List nesting depth of one tagged reply value: a list is 1 plus the deepest
/// element depth (an empty list is 1), an optional-transparent box forwards its
/// payload depth, and every other value is 0. Handler replies reach here as
/// deep-copied trees, so the walk terminates on the value's own nesting.
fn tagged_reply_depth(tag: i32, bits: i64) -> i32 {
    match tag {
        super::TAG_LIST => {
            1 + list_elements(bits)
                .iter()
                .map(|&(item_tag, item_bits)| tagged_reply_depth(item_tag, item_bits))
                .max()
                .unwrap_or(0)
        }
        super::TAG_OPT => {
            // SAFETY: a non-null optional payload is a live boxed present.
            match unsafe { (bits as *const super::Present).as_ref() } {
                Some(present) => tagged_reply_depth(present.tag, present.bits),
                None => 0,
            }
        }
        _ => 0,
    }
}

/// List nesting depth of one leaf [`Reply`]: a list reply is 1 plus the deepest
/// item depth, byte/text-list replies are flat lists of scalars, and every
/// other reply is 0.
fn reply_depth(reply: &Reply) -> i32 {
    match reply {
        Reply::List(items) => 1 + items.iter().map(reply_depth).max().unwrap_or(0),
        Reply::Bytes(_) | Reply::Strs(_) => 1,
        _ => 0,
    }
}

fn matrix_elements(bits: i64) -> Vec<(i32, i64)> {
    // SAFETY: a matrix tag carries a live matrix handle or null.
    unsafe { (bits as *const super::values::Matrix).as_ref() }
        .map(|matrix| {
            matrix
                .cells
                .iter()
                .map(|&cell| {
                    let tag = if matrix.element_tag == super::TAG_BITS {
                        super::TAG_INT
                    } else {
                        matrix.element_tag
                    };
                    (tag, cell)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Open a conversation on `route` and return its one-based handle.
///
/// 0 is the fail-closed "no conversation" value: a null pointer, a negative
/// length, non-UTF-8 bytes, or an unscoped route no shared leaf or builtin owns.
/// Scoped `@owner/pkg:...` external host routes open a conversation handle so
/// unwired routes fault cleanly through the normal error channel on materialization.
///
/// # Safety
///
/// When it is not null, `route` must point at `route_len` readable bytes.
pub(self) unsafe fn open_with(
    arena: *const super::Arena,
    route: *const u8,
    route_len: i64,
    binding: ServiceBinding,
) -> i64 {
    let Ok(length) = usize::try_from(route_len) else {
        return 0;
    };
    if route.is_null() {
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(route, length) };
    let Ok(route) = std::str::from_utf8(bytes) else {
        return 0;
    };
    if !binding.recognizes_route(route) {
        return 0;
    }
    let slot = arena.put_drop(Slot::new(Conversation::open(route)));
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    table.register(slot)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_open(
    arena: *const super::Arena,
    route: *const u8,
    route_len: i64,
) -> i64 {
    unsafe { open_with(arena, route, route_len, full_or_active_binding()) }
}

/// Open a conversation owned by a statically dispatched Faber handler.
///
/// # Safety
///
/// When it is not null, `route` must point at `route_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_open_handler(
    arena: *const super::Arena,
    route: *const u8,
    route_len: i64,
) -> i64 {
    let Ok(length) = usize::try_from(route_len) else {
        return 0;
    };
    if route.is_null() {
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(route, length) };
    let Ok(route) = std::str::from_utf8(bytes) else {
        return 0;
    };
    let slot = arena.put_drop(Slot::new(Conversation::open(route)));
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    table.register(slot)
}

/// Deep-copy one CLIF tagged reply value into `arena` so aggregate handles cannot alias
/// across the handler-to-caller boundary. Scalars, unit, and null handles pass through.
fn duplicate_reply_value(arena: *const super::Arena, tag: i32, bits: i64) -> i64 {
    if bits == 0 || tag == super::TAG_UNIT {
        return bits;
    }
    super::values::duplicate(arena, tag, bits)
}

/// Box one native CLIF `(tag, bits)` reply into the `*mut Present` frame payload expected
/// by `__faber_clif_v1_sermo_receive` (`runtime_sermo_receive`).
fn present_for_receive(arena: *const super::Arena, tag: i32, bits: i64) -> *mut super::Present {
    if tag == super::TAG_UNIT {
        return std::ptr::null_mut();
    }
    if tag == super::TAG_OPT {
        return if bits == 0 {
            arena.put(super::Present {
                tag: super::TAG_OPT,
                bits: 0,
            })
        } else {
            duplicate_reply_value(arena, super::TAG_OPT, bits) as *mut super::Present
        };
    }
    let copied = duplicate_reply_value(arena, tag, bits);
    arena.put(super::Present { tag, bits: copied })
}

/// Whether a runtime element tag `have` is compatible with a requested list element tag `want`.
const fn tags_compatible(have: i32, want: i32) -> bool {
    have == want
        || want == super::TAG_OPT
        || (matches!(have, super::TAG_FLOAT | super::TAG_FLOAT32)
            && matches!(want, super::TAG_FLOAT | super::TAG_FLOAT32))
        || (matches!(have, super::TAG_TEXT | super::TAG_CHAR)
            && matches!(want, super::TAG_TEXT | super::TAG_CHAR))
}

/// Convert one native `(tag, bits)` value into a deep-copied list cell matching `expected_tag`.
fn normalize_list_item(
    arena: *const super::Arena,
    tag: i32,
    bits: i64,
    expected_tag: i32,
) -> Option<(i32, i64)> {
    if !tags_compatible(tag, expected_tag) {
        return None;
    }
    let copied = duplicate_reply_value(arena, tag, bits);
    if expected_tag == super::TAG_OPT && tag != super::TAG_OPT {
        let boxed = arena.put(super::Present { tag, bits: copied }) as i64;
        return Some((super::TAG_OPT, boxed));
    }
    let cell_tag = if matches!(
        expected_tag,
        super::TAG_TEXT | super::TAG_FLOAT | super::TAG_FLOAT32
    ) {
        expected_tag
    } else {
        tag
    };
    Some((cell_tag, copied))
}

/// Record an `InvalidArgument` fault naming the conversation's route.
fn record_invalid_argument(handle: i64) {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        let route = open.conversation.route().to_owned();
        open.fault = Some(Fault::closed(LeafErrorKind::InvalidArgument, &route));
    }
}

/// Clear any recorded fault on conversation `handle`.
fn clear_fault(handle: i64) {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        open.fault = None;
    }
}

/// Map a scalar, unit, or optional-scalar native reply into `faber_leaf::Reply` so
/// existing scalar materializers keep their exact leaf-compatible semantics.
fn leaf_reply_from_tagged(tag: i32, bits: i64) -> Option<Reply> {
    match tag {
        super::TAG_INT => Some(Reply::Int(bits)),
        super::TAG_FLOAT | super::TAG_FLOAT32 => {
            Some(Reply::Float(f64::from_bits(bits.cast_unsigned())))
        }
        super::TAG_BOOL => Some(Reply::Bool(bits != 0)),
        super::TAG_TEXT | super::TAG_CHAR => Some(Reply::Str(unsafe {
            super::text_str(super::text_bytes(bits as *const u8)).into_owned()
        })),
        super::TAG_PACKED_BYTES => Some(Reply::Bytes(
            unsafe {
                super::packed_byte_list::packed_bytes(
                    bits as *const super::packed_byte_list::PackedByteList,
                )
            }
            .to_vec(),
        )),
        super::TAG_UNIT => Some(Reply::Unit),
        super::TAG_OPT => match unsafe { (bits as *const super::Present).as_ref() } {
            None => Some(Reply::Nil),
            Some(present) => leaf_reply_from_tagged(present.tag, present.bits),
        },
        _ => None,
    }
}

/// Attach a parked generator, copying its trampoline environment into the run arena.
///
/// # Safety
/// `env` must address `size` initialized bytes in 16-byte words; `body` must be a
/// producer trampoline valid for the lifetime of the run. If `error_offset` is not -1,
/// the trampoline must write a valid text handle at that environment offset on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_conversation_set_handler_producer(
    arena: *const super::Arena,
    handle: i64,
    body: Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> i64>,
    env: *const u128,
    size: i64,
    error_offset: i64,
    reply_tag: i32,
) -> i64 {
    unsafe {
        install_handler_producer(
            arena,
            handle,
            HandlerBody::Threaded(body),
            env,
            size,
            error_offset,
            reply_tag,
        )
    }
}

/// Attach a stackless callback using an arena-owned copy of its frame.
///
/// # Safety
/// The callback and initialized frame must obey the stackless producer ABI. Its arena
/// must remain live through completion or owner-thread cancellation and be destroyed on
/// the installing thread. On failure with `error_offset >= 0`, the callback must return
/// a valid text handle (or zero for an empty message) as its raw payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_conversation_set_handler_stackless(
    arena: *const super::Arena,
    handle: i64,
    body: Option<unsafe extern "C" fn(*mut u8, *mut i64, i8) -> i8>,
    env: *const u128,
    size: i64,
    error_offset: i64,
    reply_tag: i32,
) -> i64 {
    unsafe {
        install_handler_producer(
            arena,
            handle,
            HandlerBody::Stackless(body),
            env,
            size,
            error_offset,
            reply_tag,
        )
    }
}

enum HandlerBody {
    Threaded(Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> i64>),
    Stackless(Option<unsafe extern "C" fn(*mut u8, *mut i64, i8) -> i8>),
}

unsafe fn install_handler_producer(
    arena: *const super::Arena,
    handle: i64,
    body: HandlerBody,
    env: *const u128,
    size: i64,
    error_offset: i64,
    reply_tag: i32,
) -> i64 {
    let Ok(size) = usize::try_from(size) else {
        return 0;
    };
    if env.is_null() || (env as usize) % 16 != 0 || size == 0 || size % 16 != 0 {
        return 0;
    }
    if error_offset != -1
        && (error_offset < 16
            || error_offset as usize % 16 != 0
            || error_offset as usize > size - 8)
    {
        return 0;
    }
    // SAFETY: the caller supplies initialized, aligned environment words.
    let words = unsafe { std::slice::from_raw_parts(env, size / 16) };
    let copied = arena.put_slice(words) as *mut u128;
    let (producer, stackless) = match body {
        HandlerBody::Threaded(body) => (
            unsafe { super::producer::__faber_clif_v1_producer_start(arena, body, copied.cast()) },
            false,
        ),
        HandlerBody::Stackless(body) => (
            unsafe {
                super::producer::__faber_clif_v1_producer_start_stackless(
                    arena,
                    body,
                    copied.cast(),
                )
            },
            true,
        ),
    };
    if producer == 0 {
        return 0;
    }
    let (installed, finish_producer) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = match slot(&mut table, handle) {
            None => (false, Some(producer)),
            Some(open) => {
                let replaced = open
                    .producer
                    .replace((producer, copied as usize, error_offset, stackless))
                    .map(|(old, _, _, _)| old);
                open.generator_tag = reply_tag;
                open.generator = true;
                open.generator_result = None;
                open.handler_reply = None;
                open.handler_error = None;
                open.fault = None;
                open.received = false;
                (true, replaced)
            }
        };
        if result.0 && stackless {
            let encoded = handle.unsigned_abs();
            let index = ((encoded & HANDLE_INDEX_MASK) - 1) as usize;
            table.slots[index].owner = Some(std::thread::current().id());
        }
        result
    };
    if let Some(old) = finish_producer {
        unsafe { super::producer::__faber_clif_v1_producer_finish(arena, old) };
    }
    if installed && !stackless {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let encoded = handle.unsigned_abs();
        let index = ((encoded & HANDLE_INDEX_MASK) - 1) as usize;
        let still_installed = slot(&mut table, handle)
            .and_then(|open| open.producer.as_ref())
            .is_some_and(|(id, _, _, _)| *id == producer);
        if still_installed {
            table.slots[index].owner = None;
        }
    }
    i64::from(installed)
}

/// Pull one generator frame without holding the conversation lock while its body runs.
fn generator_next(arena: *const super::Arena, handle: i64) -> Option<Option<(i32, i64)>> {
    let (producer, tag) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if !open.generator {
            return None;
        }
        if open.closed || open.inbound_terminal.is_some() {
            return Some(None);
        }
        (open.producer.take(), open.generator_tag)
    };
    let Some((id, env, error_offset, stackless)) = producer else {
        return Some(None);
    };
    let mut value = 0;
    // SAFETY: `value` is writable and the producer owns its copied environment.
    let status = unsafe { super::producer::__faber_clif_v1_producer_next(arena, id, &mut value) };
    let (finish_id, result) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match slot(&mut table, handle) {
            None => ((status == 1).then_some(id), Some(None)),
            Some(open) if status == 1 && !open.closed && open.inbound_terminal.is_none() => {
                open.producer = Some((id, env, error_offset, stackless));
                (None, Some(Some(value)))
            }
            Some(open) => {
                let finish_id = (status == 1).then_some(id);
                if status == -1 && error_offset >= 0 {
                    if stackless {
                        // The callback returns its raw payload separately from the status.
                        unsafe {
                            *((env as *mut u8).add(error_offset as usize) as *mut i64) = value
                        };
                    }
                    // SAFETY: the trampoline stores its text error into this environment word
                    // before the terminal rendezvous, which synchronizes with this read.
                    let message = unsafe {
                        *((env as *const u8).add(error_offset as usize) as *const *const u8)
                    };
                    let text = if message.is_null() {
                        String::new()
                    } else {
                        unsafe { super::text_str(super::text_bytes(message)).into_owned() }
                    };
                    open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, &text));
                    open.handler_error = Some(text);
                }
                (finish_id, Some(None))
            }
        }
    };
    if let Some(id) = finish_id {
        unsafe { super::producer::__faber_clif_v1_producer_finish(arena, id) };
    }
    // Deep-copy aggregate yields after releasing the table lock while the producer stays
    // parked at its yield point, so subsequent producer mutations never corrupt yielded items.
    result.map(|item| item.map(|bits| (tag, duplicate_reply_value(arena, tag, bits))))
}

/// Drain a generator conversation to completion, caching its yielded `(tag, bits)` items so
/// repeated materialization remains readable after the producer is retired.
///
/// Returns `None` when `handle` is not a generator conversation, `Some(Err(()))` when the
/// generator ended with an error (fault recorded on the slot), or `Some(Ok(items))`.
/// Unwrap one `TAG_OPT` valor box for echo-stream materialization while keeping
/// a null optional (`TAG_OPT` with `bits == 0`) intact.
fn unwrap_echo_item(tag: i32, bits: i64) -> (i32, i64) {
    if tag == super::TAG_OPT && bits != 0 {
        let present = unsafe { &*(bits as *const super::Present) };
        (present.tag, present.bits)
    } else {
        (tag, bits)
    }
}

/// Drain a multi-frame stream (a generator handler, or builtin `runtime:echo` once outbound
/// frames have been queued via `meus.sink(...)`). Returns `None` for single-turn leaves/handlers
/// with no queued outbound echo frames.
fn drain_generator(arena: *const super::Arena, handle: i64) -> Option<Result<Vec<(i32, i64)>, ()>> {
    {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if matches!(open.inbound_terminal, Some(1 | 2)) {
            return Some(Err(()));
        }
        if !open.generator {
            if !is_echo_route(open.conversation.route())
                || open.handler_reply.is_some()
                || (open.outgoing.is_empty() && open.generator_result.is_none())
            {
                return None;
            }
            if open.handler_error.is_some() || open.fault.is_some() {
                return Some(Err(()));
            }
            if open.outgoing.is_empty()
                && let Some(cached) = &open.generator_result
            {
                return Some(Ok(cached.clone()));
            }
            let mut values = open.generator_result.take().unwrap_or_default();
            if !open.received {
                open.received = true;
                match record(open, |conversation| {
                    conversation.reply_with(ServiceBinding::empty())
                }) {
                    Ok(reply) => {
                        if let Some(item) = reply_element(arena, &reply) {
                            values.push(item);
                        }
                    }
                    Err(_) => return Some(Err(())),
                }
            }
            for (tag, bits) in open.outgoing.drain(..) {
                values.push(unwrap_echo_item(tag, bits));
            }
            if !open.closed {
                open.generator_result = Some(values.clone());
            }
            return Some(Ok(values));
        }
        if open.handler_error.is_some() || open.fault.is_some() {
            return Some(Err(()));
        }
        if let Some(cached) = &open.generator_result {
            return Some(Ok(cached.clone()));
        }
    }
    let mut values = Vec::new();
    while let Some(item) = generator_next(arena, handle).flatten() {
        values.push(item);
    }
    if __faber_clif_v1_sermo_failed(arena, handle) != 0 {
        return Some(Err(()));
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle)
        && !open.closed
    {
        open.generator_result = Some(values.clone());
    }
    Some(Ok(values))
}

/// Cache a statically executed handler's tagged reply for normal materialization and receive.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_set_handler_reply(
    arena: *const super::Arena,
    handle: i64,
    tag: i32,
    bits: i64,
) {
    let copied_bits = duplicate_reply_value(arena, tag, bits);
    let leaf_reply = leaf_reply_from_tagged(tag, copied_bits);
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return;
    };
    open.handler_reply = Some((tag, copied_bits));
    open.conversation.served = leaf_reply.map(Ok);
    open.fault = None;
    open.handler_error = None;
    open.received = false;
}

/// Cache a statically executed handler's textual alternate exit.
///
/// # Safety
///
/// `message` must be null or a valid live runtime text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_set_handler_error(
    _arena: *const super::Arena,
    handle: i64,
    message: *const u8,
) {
    let message = if message.is_null() {
        String::new()
    } else {
        unsafe { super::text_str(super::text_bytes(message)).into_owned() }
    };
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return;
    };
    open.conversation.served = None;
    open.handler_reply = None;
    open.handler_error = Some(message);
    open.fault = None;
    open.received = false;
}

/// Reopen conversation `handle` with `nihil` as its only opener value.
///
/// An unknown handle is a no-op.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_set_opener_nil(_arena: *const super::Arena, handle: i64) {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        reopen(open, &[Opener::Nil]);
    }
}

/// Reopen conversation `handle` with the `numerus` `value` as its only opener
/// value.
///
/// An unknown handle is a no-op.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_set_opener_i64(
    _arena: *const super::Arena,
    handle: i64,
    value: i64,
) {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        reopen(open, &[Opener::Int(value)]);
    }
}

/// Reopen conversation `handle` with the `valor` payload as its opener
/// value. A null payload becomes `nihil`; a list payload crosses positionally
/// (one leaf argument per element); an unsupported scalar payload becomes
/// `nihil`. An unknown handle is a no-op.
///
/// # Safety
///
/// `boxed` is null or points to a live `Present`; a tagged payload must
/// point to a well-formed runtime value of its tag.
pub(self) unsafe fn set_opener_valor_with(
    arena: *const super::Arena,
    handle: i64,
    boxed: *const super::Present,
    binding: ServiceBinding,
) {
    let invoke_args = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(open) = slot(&mut table, handle) else {
            return;
        };
        if open.conversation.route() == "runtime:invoke_static_route" {
            super::sermo_static::unpack_invoke_args(arena, boxed)
        } else {
            let route = open.conversation.route().to_owned();
            let family = binding.family_of(&route);
            let is_db = family == Some(ServiceFamily::Db);
            let is_transport =
                (family.is_none() && binding.allows_scoped_external() && route.starts_with('@'))
                    || matches!(family, Some(ServiceFamily::Channel | ServiceFamily::Mesh));
            let (arguments, echo_list) = match unsafe { boxed.as_ref() } {
                Some(present) if is_db => (db_opener_arguments(present), false),
                Some(present) if is_transport => match external_opener_arguments(present) {
                    Ok(args) => (args, false),
                    Err(_) => {
                        reopen_arguments(open, Vec::new(), false);
                        open.conversation.served =
                            Some(Err(Fault::closed(LeafErrorKind::InvalidArgument, &route)));
                        return;
                    }
                },
                Some(present) => (
                    opener_arguments(present),
                    matches!(
                        present.tag,
                        super::TAG_LIST | super::TAG_PACKED_BYTES | super::values::TAG_MATRIX
                    ),
                ),
                None => (vec![Arg::Nil], false),
            };
            reopen_arguments(open, arguments, echo_list);
            return;
        }
    };
    let map = match invoke_args {
        Some((route, payload)) => {
            super::sermo_static::invoke_static_route_map(arena, &route, payload)
        }
        None => super::sermo_static::invoke_static_route_map(arena, "", std::ptr::null()),
    };
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        open.handler_reply = Some((super::TAG_MAP, map as i64));
        open.conversation.served = None;
        open.fault = None;
        open.handler_error = None;
        open.received = false;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_set_opener_valor(
    arena: *const super::Arena,
    handle: i64,
    boxed: *const super::Present,
) {
    unsafe { set_opener_valor_with(arena, handle, boxed, full_or_active_binding()) }
}

/// Reopen conversation `handle` with a `valor` payload the lowering proved is
/// a static byte list (`lista<b8>`). A nonempty whole byte payload becomes one
/// byte argument, which is the shape the `fs`/`tcp` write leaves read. Any
/// other payload falls back to the positional crossing of
/// [`__faber_clif_v1_sermo_set_opener_valor`].
///
/// # Safety
///
/// `boxed` is null or points to a live `Present`; a tagged payload must
/// point to a well-formed runtime value of its tag.
pub(self) unsafe fn set_opener_bytes_with(
    handle: i64,
    boxed: *const super::Present,
    binding: ServiceBinding,
) {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return;
    };
    let is_db = binding.family_of(open.conversation.route()) == Some(ServiceFamily::Db);
    let (arguments, echo_list) = match unsafe { boxed.as_ref() } {
        Some(present) if is_db => (db_opener_arguments(present), false),
        // The whole value is the byte list, so the echo builtin returns it as
        // the one item rather than a list wrapping the flattened arguments.
        Some(present) => match byte_list_arguments(present) {
            Some(arguments) => (arguments, false),
            None => (
                opener_arguments(present),
                matches!(
                    present.tag,
                    super::TAG_LIST | super::TAG_PACKED_BYTES | super::values::TAG_MATRIX
                ),
            ),
        },
        None => (vec![Arg::Nil], false),
    };
    reopen_arguments(open, arguments, echo_list);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_set_opener_bytes(
    _arena: *const super::Arena,
    handle: i64,
    boxed: *const super::Present,
) {
    unsafe { set_opener_bytes_with(handle, boxed, full_or_active_binding()) }
}

/// Materialize conversation `handle` as a `numerus`, or reply `fallback`.
///
/// `fallback` is the bottom-recovery value a caller wants when the leaf
/// cannot produce a number. A successful call clears any recorded fault; a
/// leaf fault is recorded on the slot so the `failed` export reports it. An
/// unknown handle returns `fallback` and records nothing.
pub(self) fn materialize_i64_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: i64,
    binding: ServiceBinding,
) -> i64 {
    if let Some(drained) = drain_generator(arena, handle) {
        let Ok(items) = drained else {
            return fallback;
        };
        if let Some((tag, bits)) = items.first().copied()
            && let Some(Reply::Int(value)) = leaf_reply_from_tagged(tag, bits)
        {
            clear_fault(handle);
            return value;
        }
        record_invalid_argument(handle);
        return fallback;
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return fallback;
    };
    record(open, |conversation| conversation.int_with(binding)).unwrap_or(fallback)
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_i64(
    arena: *const super::Arena,
    handle: i64,
    fallback: i64,
) -> i64 {
    materialize_i64_with(arena, handle, fallback, full_or_active_binding())
}

/// Convert one `faber_leaf::Reply` into a checked signed integer interval.
fn reply_into_integer(reply: &Reply, low: i64, high: i64) -> Option<Result<i64, i32>> {
    match reply {
        Reply::Int(value) => {
            if (low..=high).contains(value) {
                Some(Ok(*value))
            } else {
                Some(Err(6))
            }
        }
        Reply::Float(value) => {
            let rounded = value.trunc();
            // Use an exclusive upper bound: i64::MAX rounds up in f64.
            #[allow(clippy::cast_precision_loss)]
            if rounded.is_finite() && rounded >= low as f64 && rounded < (high as f64 + 1.0) {
                Some(Ok(rounded as i64))
            } else {
                Some(Err(7))
            }
        }
        Reply::Str(value) => {
            let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
            if digits.is_empty() || !digits.bytes().all(|ch| ch.is_ascii_digit()) {
                Some(Err(1))
            } else {
                match value.parse::<i64>() {
                    Ok(value) if (low..=high).contains(&value) => Some(Ok(value)),
                    _ => Some(Err(2)),
                }
            }
        }
        _ => None,
    }
}

/// Materialize a scalar reply into a checked integer interval. Conversion status
/// uses the numeric conversion status table; leaf faults remain in the fault mailbox.
pub(self) fn materialize_integer_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: i64,
    low: i64,
    high: i64,
    binding: ServiceBinding,
) -> i64 {
    if let Some(drained) = drain_generator(arena, handle) {
        {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(open) = slot(&mut table, handle) {
                open.integer_status = 0;
            }
        }
        let Ok(items) = drained else {
            return fallback;
        };
        let converted = items
            .first()
            .copied()
            .and_then(|(tag, bits)| leaf_reply_from_tagged(tag, bits))
            .and_then(|reply| reply_into_integer(&reply, low, high));
        match converted {
            Some(Ok(value)) => {
                clear_fault(handle);
                return value;
            }
            Some(Err(status)) => {
                let mut table = CONVERSATIONS
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(open) = slot(&mut table, handle) {
                    open.fault = None;
                    open.integer_status = status;
                }
                return fallback;
            }
            None => {
                record_invalid_argument(handle);
                return fallback;
            }
        }
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return fallback;
    };
    open.integer_status = 0;
    let served = record(open, |conversation| {
        let route = conversation.route.clone();
        let invalid = || Fault::closed(LeafErrorKind::InvalidArgument, &route);
        let reply = conversation.materialize_with(binding)?;
        reply_into_integer(reply, low, high).ok_or_else(invalid)
    });
    match served {
        Ok(Ok(value)) => value,
        Ok(Err(status)) => {
            open.integer_status = status;
            fallback
        }
        Err(_) => fallback,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_integer(
    arena: *const super::Arena,
    handle: i64,
    fallback: i64,
    low: i64,
    high: i64,
) -> i64 {
    materialize_integer_with(arena, handle, fallback, low, high, full_or_active_binding())
}

/// The last scalar integer conversion outcome on this conversation.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_integer_status(
    _arena: *const super::Arena,
    handle: i64,
) -> i32 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot(&mut table, handle).map_or(0, |open| open.integer_status)
}

/// Run one materialization on `open`, clearing or recording its fault.
///
/// The reply value is the caller's to shape; only the fault bookkeeping is
/// shared, so every materialize export reports failures the same way.
fn record<T>(
    open: &mut Slot,
    materialize: impl FnOnce(&mut Conversation) -> Result<T, Fault>,
) -> Result<T, Fault> {
    let served = if let Some(message) = &open.handler_error {
        Err(Fault::closed(LeafErrorKind::Unavailable, message))
    } else {
        materialize(&mut open.conversation)
    };
    match &served {
        Ok(_) => open.fault = None,
        Err(fault) => open.fault = Some(fault.clone()),
    }
    served
}

/// Materialize conversation `handle` as a `bivalens`, or reply `fallback`.
///
/// A successful call clears any recorded fault; a leaf fault is recorded on
/// the slot. An unknown handle returns `fallback` and records nothing.
pub(self) fn materialize_i8_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: i8,
    binding: ServiceBinding,
) -> i8 {
    if let Some(drained) = drain_generator(arena, handle) {
        let Ok(items) = drained else {
            return fallback;
        };
        if let Some((tag, bits)) = items.first().copied()
            && let Some(Reply::Bool(value)) = leaf_reply_from_tagged(tag, bits)
        {
            clear_fault(handle);
            return i8::from(value);
        }
        record_invalid_argument(handle);
        return fallback;
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return fallback;
    };
    match record(open, |conversation| conversation.bool_with(binding)) {
        Ok(value) => i8::from(value),
        Err(_) => fallback,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_i8(
    arena: *const super::Arena,
    handle: i64,
    fallback: i8,
) -> i8 {
    materialize_i8_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize conversation `handle` as a `fractus`, or reply `fallback`.
///
/// A successful call clears any recorded fault; a leaf fault is recorded on
/// the slot. An unknown handle returns `fallback` and records nothing.
pub(self) fn materialize_f64_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: f64,
    binding: ServiceBinding,
) -> f64 {
    if let Some(drained) = drain_generator(arena, handle) {
        let Ok(items) = drained else {
            return fallback;
        };
        if let Some((tag, bits)) = items.first().copied()
            && let Some(Reply::Float(value)) = leaf_reply_from_tagged(tag, bits)
        {
            clear_fault(handle);
            return value;
        }
        record_invalid_argument(handle);
        return fallback;
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return fallback;
    };
    match record(open, |conversation| conversation.float_with(binding)) {
        Ok(value) => value,
        Err(_) => fallback,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_f64(
    arena: *const super::Arena,
    handle: i64,
    fallback: f64,
) -> f64 {
    materialize_f64_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize conversation `handle` as a `textus`, or reply `fallback`.
///
/// Every element crosses as its text handle, so a caller's `⊥` recovery
/// crosses as the text it lowered. A leaf fault is recorded on the slot and
/// answers `fallback` (null is the empty text, the shape a fault-reporting
/// crossing discards); an unknown handle answers `fallback` and records
/// nothing.
pub(self) fn materialize_text_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *const u8,
    binding: ServiceBinding,
) -> *const u8 {
    if let Some(drained) = drain_generator(arena, handle) {
        let Ok(items) = drained else {
            return fallback;
        };
        let mut combined = String::new();
        for (tag, bits) in items {
            let Some(Reply::Str(piece)) = leaf_reply_from_tagged(tag, bits) else {
                record_invalid_argument(handle);
                return fallback;
            };
            combined.push_str(&piece);
        }
        clear_fault(handle);
        return super::text_new(arena, combined.as_bytes());
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let text = match slot(&mut table, handle) {
        Some(open) => record(open, |conversation| conversation.text_with(binding)).ok(),
        None => None,
    };
    match text {
        Some(text) => super::text_new(arena, text.as_bytes()),
        None => fallback,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_text(
    arena: *const super::Arena,
    handle: i64,
    fallback: *const u8,
) -> *const u8 {
    materialize_text_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize a Faber handler conversation (generator or single-turn) as a `list<T>`
/// whose elements match `expected_tag`.
///
/// `target_depth` is the target type's list nesting depth (0 when unknown, as for the
/// scalar-element callers): a single-turn reply nested exactly one level shallower is
/// the collect form `list<R>`, so it is wrapped in one element rather than unwrapped
/// as `R`. Generator drains always collect their frames and ignore the depth.
///
/// Returns `None` if `handle` is a host-leaf conversation (no generator and no cached
/// single-turn handler reply), `Some(Err(()))` on handler error or tag mismatch (with the
/// fault recorded on the slot), or `Some(Ok(list))` on success.
fn materialize_handler_list(
    arena: *const super::Arena,
    handle: i64,
    expected_tag: i32,
    target_depth: i32,
) -> Option<Result<*mut super::List, ()>> {
    if let Some(drained) = drain_generator(arena, handle) {
        let Ok(items) = drained else {
            return Some(Err(()));
        };
        let mut normalized = Vec::with_capacity(items.len());
        for (tag, bits) in items {
            let Some(cell) = normalize_list_item(arena, tag, bits, expected_tag) else {
                record_invalid_argument(handle);
                return Some(Err(()));
            };
            normalized.push(cell);
        }
        clear_fault(handle);
        return Some(Ok(super::list_new_from(arena, &normalized)));
    }
    let handler_state = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let open = slot(&mut table, handle)?;
        if let Some(message) = open.handler_error.clone() {
            open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, &message));
            return Some(Err(()));
        }
        open.handler_reply
    };
    let (tag, bits) = handler_state?;
    if tag == super::TAG_UNIT {
        clear_fault(handle);
        return Some(Ok(super::list_new_from(arena, &[])));
    }
    if tag == super::TAG_PACKED_BYTES && expected_tag == super::TAG_BITS {
        let bytes = unsafe {
            super::packed_byte_list::packed_bytes(
                bits as *const super::packed_byte_list::PackedByteList,
            )
        };
        clear_fault(handle);
        return Some(Ok(byte_list(arena, bytes)));
    }
    if tag == super::TAG_LIST {
        if bits == 0 {
            clear_fault(handle);
            return Some(Ok(super::list_new_from(arena, &[])));
        }
        let items = list_elements(bits);
        if target_depth > 0
            && !items.is_empty()
            && tagged_reply_depth(tag, bits) == target_depth - 1
        {
            // Collect form (`target_depth` one more than the reply's nesting): the
            // whole reply is the single element, never unwrapped as the target.
            let Some(cell) = normalize_list_item(arena, tag, bits, expected_tag) else {
                record_invalid_argument(handle);
                return Some(Err(()));
            };
            clear_fault(handle);
            return Some(Ok(super::list_new_from(arena, &[cell])));
        }
        if expected_tag != super::TAG_LIST {
            let mut normalized = Vec::with_capacity(items.len());
            for &(item_tag, item_bits) in items {
                let Some(cell) = normalize_list_item(arena, item_tag, item_bits, expected_tag)
                else {
                    record_invalid_argument(handle);
                    return Some(Err(()));
                };
                normalized.push(cell);
            }
            clear_fault(handle);
            return Some(Ok(super::list_new_from(arena, &normalized)));
        }
        if items.is_empty() {
            clear_fault(handle);
            return Some(Ok(super::list_new_from(arena, &[])));
        }
        if items
            .iter()
            .all(|(item_tag, _)| *item_tag == super::TAG_LIST)
        {
            clear_fault(handle);
            return Some(Ok(
                duplicate_reply_value(arena, super::TAG_LIST, bits) as *mut super::List
            ));
        }
        let copied = duplicate_reply_value(arena, super::TAG_LIST, bits);
        clear_fault(handle);
        return Some(Ok(super::list_new_from(
            arena,
            &[(super::TAG_LIST, copied)],
        )));
    }
    if let Some(cell) = normalize_list_item(arena, tag, bits, expected_tag) {
        clear_fault(handle);
        return Some(Ok(super::list_new_from(arena, &[cell])));
    }
    record_invalid_argument(handle);
    Some(Err(()))
}

#[path = "sermo_bytes.rs"]
pub(crate) mod sermo_bytes;
use sermo_bytes::{
    drain_generator_bytes, drain_generator_packed_bytes, materialize_handler_packed_bytes,
    packed_from_strs, single_text_handler,
};

/// Materialize conversation `handle` as a `lista<b8>`.
///
/// Every element crosses as a `b8` pattern, the element carrier a byte
/// literal lowers to, so list equality compares a leaf reply against source
/// literals. A leaf fault is recorded on the slot and answers `fallback`
/// (null is the empty list); an unknown handle answers `fallback` and
/// records nothing.
pub(self) fn materialize_bytes_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
    binding: ServiceBinding,
) -> *mut super::List {
    // Allow string-returning single-turn handlers to keep `Conversation::bytes` UTF-8 conversion.
    let single_text = single_text_handler(handle);
    if let Some(drained) = drain_generator_bytes(arena, handle) {
        return drained.map_or(fallback, |bytes| byte_list(arena, &bytes));
    }
    if !single_text
        && let Some(result) = materialize_handler_list(arena, handle, super::TAG_BITS, 0)
    {
        return result.unwrap_or(fallback);
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let bytes = match slot(&mut table, handle) {
        Some(open) => record(open, |conversation| conversation.bytes_with(binding)).ok(),
        None => None,
    };
    let Some(bytes) = bytes else {
        return fallback;
    };
    byte_list(arena, &bytes)
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_bytes(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
) -> *mut super::List {
    materialize_bytes_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize conversation `handle` directly into a 1 B/byte [`PackedByteList`],
/// avoiding the 16 B/cell polymorphic list expansion.
///
/// A leaf fault is recorded on the slot and answers `fallback`; an unknown handle
/// answers `fallback` and records nothing.
pub(self) fn materialize_packed_bytes_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::packed_byte_list::PackedByteList,
    binding: ServiceBinding,
) -> *mut super::packed_byte_list::PackedByteList {
    let single_text = single_text_handler(handle);
    if let Some(drained) = drain_generator_packed_bytes(arena, handle) {
        return drained.unwrap_or(fallback);
    }
    if !single_text && let Some(result) = materialize_handler_packed_bytes(arena, handle) {
        return result.unwrap_or(fallback);
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return fallback;
    };
    if let Some(message) = &open.handler_error {
        open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, message));
        return fallback;
    }
    // Borrow cached Reply::Bytes/Str directly into the arena (no transient Vec<u8> clone).
    match open.conversation.materialize_with(binding) {
        Ok(Reply::Bytes(bytes)) => {
            open.fault = None;
            super::packed_byte_list::packed_new_from(arena, bytes)
        }
        Ok(Reply::Str(text)) => {
            open.fault = None;
            super::packed_byte_list::packed_new_from(arena, text.as_bytes())
        }
        Ok(Reply::Strs(parts)) => {
            open.fault = None;
            packed_from_strs(arena, parts)
        }
        Ok(_) => {
            open.fault = Some(Fault::closed(
                LeafErrorKind::InvalidArgument,
                &open.conversation.route,
            ));
            fallback
        }
        Err(fault) => {
            open.fault = Some(fault);
            fallback
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_packed_bytes(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::packed_byte_list::PackedByteList,
) -> *mut super::packed_byte_list::PackedByteList {
    materialize_packed_bytes_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize conversation `handle` as a `lista<textus>`.
///
/// A leaf fault is recorded on the slot and answers `fallback` (null is the
/// empty list); an unknown handle answers `fallback` and records nothing.
pub(self) fn materialize_strs_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
    binding: ServiceBinding,
) -> *mut super::List {
    if let Some(result) = materialize_handler_list(arena, handle, super::TAG_TEXT, 0) {
        return result.unwrap_or(fallback);
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let texts = match slot(&mut table, handle) {
        Some(open) => record(open, |conversation| conversation.strs_with(binding)).ok(),
        None => None,
    };
    let Some(texts) = texts else {
        return fallback;
    };
    super::list_new_from(
        arena,
        &texts
            .iter()
            .map(|text| {
                (
                    super::TAG_TEXT,
                    super::text_new(arena, text.as_bytes()) as i64,
                )
            })
            .collect::<Vec<(i32, i64)>>(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_strs(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
) -> *mut super::List {
    materialize_strs_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize a generator or single-turn conversation as a `lista<numerus>`, or use `fallback`.
///
/// A leaf fault is recorded on the slot; a reply with a non-integer item fails closed.
pub(self) fn materialize_ints_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
    binding: ServiceBinding,
) -> *mut super::List {
    if let Some(result) = materialize_handler_list(arena, handle, super::TAG_INT, 0) {
        return result.unwrap_or(fallback);
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let values = match slot(&mut table, handle) {
        Some(open) => record(open, |conversation| conversation.ints_with(binding)).ok(),
        None => None,
    };
    let Some(values) = values else {
        return fallback;
    };
    super::list_new_from(
        arena,
        &values
            .iter()
            .map(|value| (super::TAG_INT, *value))
            .collect::<Vec<_>>(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_ints(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
) -> *mut super::List {
    materialize_ints_with(arena, handle, fallback, full_or_active_binding())
}

/// Materialize a conversation (single-turn list/value or generator stream) as a `list<T>`
/// whose elements carry `expected_tag`, or return `fallback` on fault or tag mismatch.
///
/// `target_depth` is the target type's list nesting depth (0 when unknown): a
/// single-turn reply nested exactly one level shallower is the collect form
/// `list<R>`, so it is wrapped in one element rather than unwrapped as `R`.
pub(self) fn materialize_list_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
    expected_tag: i32,
    target_depth: i32,
    binding: ServiceBinding,
) -> *mut super::List {
    if let Some(result) = materialize_handler_list(arena, handle, expected_tag, target_depth) {
        return result.unwrap_or(fallback);
    }
    let reply = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match slot(&mut table, handle) {
            Some(open) => record(open, |conversation| conversation.reply_with(binding)).ok(),
            None => None,
        }
    };
    let Some(reply) = reply else {
        return fallback;
    };
    match reply {
        Reply::Unit => super::list_new_from(arena, &[]),
        Reply::Bytes(bytes) if expected_tag == super::TAG_BITS => byte_list(arena, &bytes),
        Reply::Strs(texts) if matches!(expected_tag, super::TAG_TEXT | super::TAG_CHAR) => {
            text_list(arena, &texts)
        }
        Reply::List(items) => {
            let depth = 1 + items.iter().map(reply_depth).max().unwrap_or(0);
            if target_depth > 0 && !items.is_empty() && depth == target_depth - 1 {
                // Collect form (`target_depth` one more than the reply's nesting):
                // build the reply as a list with each item's natural tag, then wrap
                // that list as the single outer element.
                let mut inner = Vec::with_capacity(items.len());
                for item in &items {
                    let Some((tag, bits)) = reply_element(arena, item) else {
                        continue;
                    };
                    let Some(cell) = normalize_list_item(arena, tag, bits, tag) else {
                        record_invalid_argument(handle);
                        return fallback;
                    };
                    inner.push(cell);
                }
                let inner = super::list_new_from(arena, &inner);
                let Some(cell) =
                    normalize_list_item(arena, super::TAG_LIST, inner as i64, expected_tag)
                else {
                    record_invalid_argument(handle);
                    return fallback;
                };
                return super::list_new_from(arena, &[cell]);
            }
            let mut normalized = Vec::with_capacity(items.len());
            for item in &items {
                let Some((tag, bits)) = reply_element(arena, item) else {
                    continue;
                };
                let Some(cell) = normalize_list_item(arena, tag, bits, expected_tag) else {
                    record_invalid_argument(handle);
                    return fallback;
                };
                normalized.push(cell);
            }
            super::list_new_from(arena, &normalized)
        }
        other => {
            let Some((tag, bits)) = reply_element(arena, &other) else {
                return super::list_new_from(arena, &[]);
            };
            let Some(cell) = normalize_list_item(arena, tag, bits, expected_tag) else {
                record_invalid_argument(handle);
                return fallback;
            };
            super::list_new_from(arena, &[cell])
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_conversation_materialize_list(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::List,
    expected_tag: i32,
    target_depth: i32,
) -> *mut super::List {
    materialize_list_with(
        arena,
        handle,
        fallback,
        expected_tag,
        target_depth,
        full_or_active_binding(),
    )
}

/// The tagged element one reply crosses as inside open data.
///
/// A `Unit` reply has no element (`None`): the runner's single-value
/// materialization answers `nihil` when the stream carried no item, and its
/// map materialization skips the entry. A `Nil` reply (SQL NULL) is a value,
/// not an absence: it crosses as the none optional, `TAG_OPT` over a null
/// payload, the shape every clif reader already answers as nihil.
fn reply_element(arena: *const super::Arena, reply: &Reply) -> Option<(i32, i64)> {
    // The replies cross as tagged bit patterns; the pointer and float bits
    // reinterpreted as `i64` are the payload contract.
    #[allow(clippy::cast_possible_wrap)]
    match reply {
        Reply::Unit => None,
        Reply::Nil => Some((super::TAG_OPT, 0)),
        Reply::Bool(value) => Some((super::TAG_BOOL, i64::from(*value))),
        Reply::Int(value) => Some((super::TAG_INT, *value)),
        Reply::Float(value) => Some((super::TAG_FLOAT, value.to_bits() as i64)),
        Reply::Str(text) => Some((
            super::TAG_TEXT,
            super::text_new(arena, text.as_bytes()) as i64,
        )),
        Reply::Bytes(bytes) => Some((super::TAG_LIST, byte_list(arena, bytes) as i64)),
        Reply::Strs(texts) => Some((super::TAG_LIST, text_list(arena, texts) as i64)),
        Reply::Map(fields) => Some((super::TAG_MAP, reply_map(arena, fields) as i64)),
        Reply::List(items) => Some((super::TAG_LIST, reply_list(arena, items) as i64)),
    }
}

/// Materialize a recursive reply list through the shared headered aggregate
/// descriptor before copying it into the runtime's native list representation.
fn reply_list(arena: *const super::Arena, items: &[Reply]) -> *mut super::List {
    let values = items
        .iter()
        .filter_map(|item| {
            let (tag, bits) = reply_element(arena, item)?;
            // List items are optional-boxed values in the runtime list ABI;
            // SQL NULL is already the none box and must not be boxed twice.
            let (tag, bits) = if (tag, bits) == (super::TAG_OPT, 0) {
                (tag, bits)
            } else {
                (
                    super::TAG_OPT,
                    arena.put(super::Present { tag, bits }) as i64,
                )
            };
            Some(FaberClifReplyValue { tag, bits })
        })
        .collect::<Vec<_>>();
    materialize_reply_aggregate(arena, &values)
}

/// Present a sequence of tagged values through the shared aggregate header
/// and copy it into the CLIF runtime's native list representation.
fn materialize_reply_aggregate(
    arena: *const super::Arena,
    values: &[FaberClifReplyValue],
) -> *mut super::List {
    let shape = FaberClifReplyAggregate {
        len: i64::try_from(values.len()).unwrap_or(i64::MAX),
        values: values.as_ptr(),
    };
    let items = reply_aggregate_values(&shape)
        .iter()
        .map(|value| (value.tag, value.bits))
        .collect::<Vec<_>>();
    super::list_new_from(arena, &items)
}

/// Read the contiguous values described by a shared aggregate header.
fn reply_aggregate_values(shape: &FaberClifReplyAggregate) -> &[FaberClifReplyValue] {
    let length = usize::try_from(shape.len).unwrap_or(0);
    if length == 0 {
        return &[];
    }
    assert!(!shape.values.is_null(), "nonempty aggregate has a payload");
    // SAFETY: the materializer constructs this descriptor from its live
    // value slice and consumes it before that slice is dropped.
    unsafe { std::slice::from_raw_parts(shape.values, length) }
}

fn byte_list(arena: *const super::Arena, bytes: &[u8]) -> *mut super::List {
    // Write directly into a single exact-sized ArenaBuf (no transient Vec copies).
    super::packed_byte_list::packed_to_list_handle(arena, bytes)
}

fn text_list(arena: *const super::Arena, texts: &[String]) -> *mut super::List {
    let values = texts
        .iter()
        .map(|text| FaberClifReplyValue {
            tag: super::TAG_TEXT,
            bits: super::text_new(arena, text.as_bytes()) as i64,
        })
        .collect::<Vec<_>>();
    materialize_reply_aggregate(arena, &values)
}

fn reply_map(arena: *const super::Arena, fields: &[(String, Reply)]) -> *mut super::Map {
    let fields = fields
        .iter()
        .filter_map(|(key, value)| {
            // Unit has no map entry; Nil is an explicit none-valued entry.
            let (tag, bits) = reply_element(arena, value)?;
            Some(FaberClifReplyField {
                key: FaberClifTextHandle {
                    ptr: super::text_new(arena, key.as_bytes()),
                },
                value: FaberClifReplyValue { tag, bits },
            })
        })
        .collect::<Vec<_>>();
    let len = i64::try_from(fields.len()).unwrap_or(i64::MAX);
    let shape = FaberClifReplyRecord {
        len,
        fields: fields.as_ptr(),
    };
    let fields = reply_record_fields(&shape);
    let map = super::__faber_clif_v1_map_new(arena, 0);
    for field in fields {
        // SAFETY: `map` is a live map this module just created.
        unsafe {
            super::__faber_clif_v1_map_set(
                arena,
                map,
                super::TAG_TEXT,
                field.key.ptr as i64,
                field.value.tag,
                field.value.bits,
            );
        }
    }
    map
}

/// Read the contiguous fields described by a shared record header.
fn reply_record_fields(shape: &FaberClifReplyRecord) -> &[FaberClifReplyField] {
    let length = usize::try_from(shape.len).unwrap_or(0);
    if length == 0 {
        return &[];
    }
    assert!(!shape.fields.is_null(), "nonempty record has a payload");
    // SAFETY: `reply_map` constructs this descriptor from its live field
    // slice and consumes it before that slice is dropped.
    unsafe { std::slice::from_raw_parts(shape.fields, length) }
}

/// Materialize conversation `handle` as a `valor` (open data).
///
/// The reply crosses as its tagged payload; a map reply (`solum:status`,
/// `processus:captura`, the `processus:lege` carrier) is the runtime map
/// boxed under the map tag, the shape the `valor ↦ tabula` unboxing reads. A
/// leaf fault is recorded on the slot and answers `fallback`; an unknown
/// handle answers `fallback` and records nothing. A `Nil` reply (SQL NULL)
/// crosses as the none valor regardless of the fallback — NULL is a value,
/// not a fault.
pub(self) fn materialize_valor_with(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::Present,
    binding: ServiceBinding,
) -> *mut super::Present {
    if let Some(drained) = drain_generator(arena, handle) {
        let Ok(items) = drained else {
            return fallback;
        };
        clear_fault(handle);
        return match items.first().copied() {
            None | Some((super::TAG_UNIT, _)) => std::ptr::null_mut(),
            Some((super::TAG_OPT, bits)) => {
                duplicate_reply_value(arena, super::TAG_OPT, bits) as *mut super::Present
            }
            Some((tag, bits)) => arena.put(super::Present {
                tag,
                bits: duplicate_reply_value(arena, tag, bits),
            }),
        };
    }
    let handler_reply = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(open) = slot(&mut table, handle) else {
            return fallback;
        };
        if let Some(message) = open.handler_error.clone() {
            open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, &message));
            return fallback;
        }
        if let Some((tag, bits)) = open.handler_reply {
            open.fault = None;
            Some((tag, bits))
        } else {
            None
        }
    };
    if let Some((tag, bits)) = handler_reply {
        return match tag {
            super::TAG_UNIT => std::ptr::null_mut(),
            super::TAG_OPT => {
                duplicate_reply_value(arena, super::TAG_OPT, bits) as *mut super::Present
            }
            _ => arena.put(super::Present {
                tag,
                bits: duplicate_reply_value(arena, tag, bits),
            }),
        };
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return fallback;
    };
    match record(open, |conversation| conversation.reply_with(binding)) {
        Ok(reply) => match reply_element(arena, &reply) {
            // The nihil element (SQL NULL) reads back as the none valor —
            // the null box, the value the runner's single-value
            // materialization answers. Boxing it would cross a present
            // wrapper around a none.
            Some((super::TAG_OPT, 0)) | None => std::ptr::null_mut(),
            Some((tag, bits)) => arena.put(super::Present { tag, bits }),
        },
        Err(_) => fallback,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_materialize_valor(
    arena: *const super::Arena,
    handle: i64,
    fallback: *mut super::Present,
) -> *mut super::Present {
    materialize_valor_with(arena, handle, fallback, full_or_active_binding())
}

/// A runtime map of `text -> text` entries, the fault record's carrier.
fn text_map(arena: *const super::Arena, entries: &[(&str, &str)]) -> *mut super::Map {
    let fields = entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), Reply::Str((*value).to_owned())))
        .collect::<Vec<_>>();
    reply_map(arena, &fields)
}

/// The recorded fault of conversation `handle` as the two-entry `kind`/`path`
/// record, boxed as open data — the crossing record every failable
/// materialization returns on its error channel.
///
/// Answers null when the slot recorded no fault or the handle is unknown.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_fault_record(
    arena: *const super::Arena,
    handle: i64,
) -> *mut super::Present {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(fault) = slot(&mut table, handle).and_then(|open| open.fault.clone()) else {
        return std::ptr::null_mut();
    };
    let map = text_map(
        arena,
        &[("kind", fault.kind_name()), ("path", fault.path())],
    );
    arena.put(super::Present {
        tag: super::TAG_MAP,
        bits: map as i64,
    })
}

/// The recorded fault of conversation `handle` as its message text
/// (`"<kind> <path>"`, or the kind alone when the path is empty) — the same
/// two facts the MIR runner's fault message joins.
///
/// Answers an empty text when the slot recorded no fault or the handle is
/// unknown.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_fault_message(
    arena: *const super::Arena,
    handle: i64,
) -> *const u8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let message = slot(&mut table, handle)
        .and_then(|open| {
            if open.inbound_terminal == Some(2) {
                return Some(
                    radix_runtime_contract::trap::text::SERMO_REPLY_CONVERSION_FAILED.to_owned(),
                );
            }
            open.handler_error
                .clone()
                .or_else(|| open.fault.as_ref().map(Fault::message))
        })
        .unwrap_or_default();
    super::text_new(arena, message.as_bytes())
}

/// Drain conversation `handle` as a raw unit reply. A successful call clears
/// any recorded fault; a leaf fault is recorded on the slot. An unknown handle
/// is a no-op and records nothing.
pub(self) fn drain_with(arena: *const super::Arena, handle: i64, binding: ServiceBinding) {
    if drain_generator(arena, handle).is_some() {
        return;
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return;
    };
    if let Some(message) = open.handler_error.clone() {
        open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, &message));
        return;
    }
    if open.handler_reply.is_some() {
        open.fault = None;
        return;
    }
    match open.conversation.unit_with(binding) {
        Ok(()) => open.fault = None,
        Err(fault) => open.fault = Some(fault),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_drain(arena: *const super::Arena, handle: i64) {
    drain_with(arena, handle, full_or_active_binding());
}

/// Timer drain for explicitly admitted, abandonable async jobs. The host must
/// use the standard clock service and drop the root arena after cancellation.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_async_timer_drain(arena: *const super::Arena, handle: i64) {
    let binding = full_or_active_binding();
    if super::async_timer::is_abandonable(arena) {
        let delay = {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot(&mut table, handle).and_then(|open| {
                if open.generator
                    || open.handler_reply.is_some()
                    || open.handler_error.is_some()
                    || open.conversation.served.is_some()
                {
                    return None;
                }
                match (
                    binding.normalize_route(open.conversation.route()).as_ref(),
                    open.conversation.opener_arguments(),
                ) {
                    ("tempus:dormiet", [Arg::Int(ms)]) if *ms >= 0 => Some(*ms),
                    _ => None,
                }
            })
        };
        if let Some(ms) = delay
            && super::async_timer::__faber_clif_v1_async_timer_suspend(arena, ms) == 1
        {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(open) = slot(&mut table, handle) {
                open.conversation.served = Some(Ok(Reply::Unit));
                open.fault = None;
            }
            return;
        }
    }
    drain_with(arena, handle, binding);
}

/// Whether conversation `handle` is in a failed state: 1 when its slot has a
/// recorded fault, or when the handle is unknown (fail closed), else 0.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_failed(_arena: *const super::Arena, handle: i64) -> i8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match slot(&mut table, handle) {
        Some(open)
            if open.fault.is_none()
                && open.handler_error.is_none()
                && !matches!(open.inbound_terminal, Some(1 | 2)) =>
        {
            0
        }
        _ => 1,
    }
}

/// Close conversation `handle` explicitly: 1 when this call closed it, 0 for an earlier close
/// or an unknown handle. Mirrors the MIR runner's `sermo_close`: a repeated close still clears
/// the close mailbox, and the first close retains the error the conversation ended with for the
/// close-failed and close-error exports. Closing neither serves nor drops the cached reply — an
/// unserved conversation is cancelled without being started, as the runner cancels a live
/// handler instead of running it to completion.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_close(_arena: *const super::Arena, handle: i64) -> i8 {
    let (producer, wire_stream) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(open) = slot(&mut table, handle) else {
            return 0;
        };
        open.close_error = None;
        if open.closed {
            return 0;
        }
        open.closed = true;
        let producer = open.producer.take().map(|(id, _, _, _)| id);
        let wire_stream = open.wire_stream.take();
        if let Some(message) = open.ending_error() {
            open.close_error = Some(message);
        }
        (producer, wire_stream)
    };
    if let Some(stream) = wire_stream {
        stream.close();
    }
    if let Some(producer) = producer {
        unsafe { super::producer::__faber_clif_v1_producer_finish(_arena, producer) };
    }
    1
}

/// Tombstone a one-shot conversation slot and immediately drop its cached reply and opener.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_release(_arena: *const super::Arena, handle: i64) {
    let (producer, wire_stream) = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(open) = slot(&mut table, handle) else {
            return;
        };
        let registered = open.registered.take();
        let slot_addr = std::ptr::from_mut(open) as usize;
        let released = open.release_payload();
        if let Some((generation, index)) = registered {
            table.tombstone(generation, index, slot_addr);
        }
        released
    };
    if let Some(stream) = wire_stream {
        stream.close();
    }
    if let Some(producer) = producer {
        unsafe { super::producer::__faber_clif_v1_producer_finish(_arena, producer) };
    }
}

/// Whether the close/resource mailbox of conversation `handle` holds an unconsumed message;
/// the test does not clear it. An unknown handle owns no mailbox of its own and answers 0,
/// unlike the fail-closed [`__faber_clif_v1_sermo_failed`], because the close family reports
/// this handle's mailbox rather than a reply state.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_close_failed(
    _arena: *const super::Arena,
    handle: i64,
) -> i8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    i8::from(slot(&mut table, handle).is_some_and(|open| open.close_error.is_some()))
}

/// Take the close/resource mailbox of conversation `handle` as its message text, clearing the
/// mailbox. No message, or an unknown handle, answers an allocated empty text; empty text alone
/// cannot distinguish an absent message from a stored empty one, so read the failed flag first.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_close_error(
    arena: *const super::Arena,
    handle: i64,
) -> *const u8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let message = slot(&mut table, handle)
        .and_then(|open| open.close_error.take())
        .unwrap_or_default();
    super::text_new(arena, message.as_bytes())
}

/// Enqueue one outbound frame on conversation `handle`: (handle, tag, bits) -> 1 while the
/// send half is open, 0 once a finish closed it or the handle is unknown (fail closed).
/// Duplicates the payload into the run arena so later mutations cannot alias the queued frame.
pub(self) fn send_with(
    arena: *const super::Arena,
    handle: i64,
    tag: i32,
    bits: i64,
    binding: ServiceBinding,
    hooks: Option<sermo_wire::WireStreamHooks>,
) -> i8 {
    let closed_or_missing = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match slot(&mut table, handle) {
            Some(open) => open.meus_closed,
            None => true,
        }
    };
    if closed_or_missing {
        return 0;
    }
    if let Some(status) = sermo_wire::wire_send(handle, tag, bits, binding, hooks) {
        return status;
    }
    let copied_bits = duplicate_reply_value(arena, tag, bits);
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(open) = slot(&mut table, handle) else {
        return 0;
    };
    if open.meus_closed {
        return 0;
    }
    open.outgoing.push_back((tag, copied_bits));
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_send(
    arena: *const super::Arena,
    handle: i64,
    tag: i32,
    bits: i64,
) -> i8 {
    let binding = full_or_active_binding();
    let hooks = full_or_active_wire_hooks(binding);
    send_with(arena, handle, tag, bits, binding, hooks)
}

/// Flush pending outbound frames of conversation `handle`, keeping it open:
/// (handle) -> 1 while the send half is open, 0 once a finish closed it or the handle is
/// unknown (fail closed). Outbound frames are queued eagerly by `__faber_clif_v1_sermo_send`,
/// so flushing an open half succeeds as an identity operation. The caller turns a 0 into the
/// shared closed-half flush failure, the runner's own flush error.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_flush(_arena: *const super::Arena, handle: i64) -> i8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    i8::from(slot(&mut table, handle).is_some_and(|open| !open.meus_closed))
}

/// Receive the next inbound frame payload: (handle) -> a tagged present payload, or null when
/// no further inbound frames remain. For `runtime:echo`, queued outbound frames follow the
/// opener reply in FIFO order. Faults are recorded on the slot and answer null, matching the
/// runtime's fail-closed conversation boundary.
pub(self) fn receive_with(
    arena: *const super::Arena,
    handle: i64,
    binding: ServiceBinding,
    hooks: Option<sermo_wire::WireStreamHooks>,
) -> *mut super::Present {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if slot(&mut table, handle).is_some_and(|open| open.inbound_terminal.is_some()) {
        return std::ptr::null_mut();
    }
    drop(table);
    if let Some(frame) = sermo_wire::wire_receive(arena, handle, binding, hooks) {
        return frame;
    }
    if let Some(frame) = generator_next(arena, handle) {
        return frame.map_or(std::ptr::null_mut(), |(tag, bits)| {
            present_for_receive(arena, tag, bits)
        });
    }
    let receive_item = {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(open) = slot(&mut table, handle) else {
            return std::ptr::null_mut();
        };
        if open.received {
            if is_echo_route(open.conversation.route()) {
                open.outgoing.pop_front()
            } else {
                return std::ptr::null_mut();
            }
        } else {
            open.received = true;
            if let Some(message) = open.handler_error.clone() {
                open.fault = Some(Fault::closed(LeafErrorKind::Unavailable, &message));
                return std::ptr::null_mut();
            }
            if let Some((tag, bits)) = open.handler_reply {
                open.fault = None;
                Some((tag, bits))
            } else {
                match record(open, |conversation| conversation.reply_with(binding)) {
                    Ok(reply) => {
                        if let Some((tag, bits)) = reply_element(arena, &reply) {
                            return arena.put(super::Present { tag, bits });
                        }
                        if is_echo_route(open.conversation.route()) {
                            open.outgoing.pop_front()
                        } else {
                            return std::ptr::null_mut();
                        }
                    }
                    Err(_) => return std::ptr::null_mut(),
                }
            }
        }
    };
    receive_item.map_or(std::ptr::null_mut(), |(tag, bits)| {
        present_for_receive(arena, tag, bits)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_receive(
    arena: *const super::Arena,
    handle: i64,
) -> *mut super::Present {
    let binding = full_or_active_binding();
    let hooks = full_or_active_wire_hooks(binding);
    receive_with(arena, handle, binding, hooks)
}

/// The raw route of conversation `handle` as a text handle; an unknown handle answers empty text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_route(
    arena: *const super::Arena,
    handle: i64,
) -> *const u8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let route = slot(&mut table, handle).map_or("", |open| open.conversation.route());
    super::text_new(arena, route.as_bytes())
}

/// The run-scoped handle rendered as the conversation's parent id; unknown handles answer empty.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_id(arena: *const super::Arena, handle: i64) -> *const u8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = if slot(&mut table, handle).is_some() {
        handle.checked_abs().unwrap_or(0).to_string()
    } else {
        String::new()
    };
    super::text_new(arena, id.as_bytes())
}

/// Finish a directional view. Positive handles close the outbound half; negative handles
/// cancel the inbound producer and discard unread frames. The terminal is shared by aliases.
pub(self) fn finish_with(
    arena: *const super::Arena,
    handle: i64,
    binding: ServiceBinding,
    hooks: Option<sermo_wire::WireStreamHooks>,
) -> i32 {
    if handle < 0
        && let Some(terminal) = sermo_wire::wire_cancel_inbound(handle, binding, hooks)
    {
        return terminal;
    }
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(open) = slot(&mut table, handle) {
        if handle >= 0 {
            open.meus_closed = true;
            drop(table);
            sermo_wire::wire_finish_send(handle, binding, hooks);
            return 0;
        }
        if let Some(terminal) = open.inbound_terminal {
            return terminal;
        }
        let producer = open.producer.take().map(|(id, _, _, _)| id);
        let wire_stream = open.wire_stream.take();
        // The runner starts a not-yet-consumed leaf on inbound finish. Generator
        // handlers are already installed but remain parked until consumption.
        if producer.is_none()
            && wire_stream.is_none()
            && !open.generator
            && open.handler_reply.is_none()
            && open.handler_error.is_none()
            && !open.closed
            && !open.received
        {
            drop(record(open, |conversation| {
                conversation.reply_with(binding)
            }));
        }
        let terminal = if producer.is_some() || wire_stream.is_some() {
            2
        } else if open.ending_error().is_some() {
            1
        } else {
            0
        };
        open.inbound_terminal = Some(terminal);
        open.received = true;
        open.generator_result = None;
        open.handler_reply = None;
        drop(table);
        if let Some(stream) = wire_stream {
            stream.close();
        }
        if let Some(producer) = producer {
            unsafe { super::producer::__faber_clif_v1_producer_finish(arena, producer) };
        }
        return terminal;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_finish(_arena: *const super::Arena, handle: i64) -> i32 {
    let binding = full_or_active_binding();
    let hooks = full_or_active_wire_hooks(binding);
    finish_with(_arena, handle, binding, hooks)
}

/// Fault bytes as a raw (pointer, length) pair.
///
/// The fault strings cross as raw bytes, not as the headered text handle the
/// string exports use: the byte count is written through `out_len` when the
/// caller wants one, and the pointer addresses the slot's own bytes.
fn raw(bytes: &[u8], out_len: Option<&mut i64>) -> *const u8 {
    let shape = FaberClifRawSlice {
        ptr: bytes.as_ptr(),
        len: i64::try_from(bytes.len()).unwrap_or(i64::MAX),
    };
    if let Some(out_len) = out_len {
        *out_len = shape.len;
    }
    shape.ptr
}

/// The recorded fault kind of conversation `handle`, as raw bytes.
///
/// The kind is the Norma `IoFault` variant name. A conversation with no
/// recorded fault, or an unknown handle, reports an empty slice: a non-null
/// pointer with length 0.
///
/// # Safety
///
/// When it is not null, `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_fault_kind(
    _arena: *const super::Arena,
    handle: i64,
    out_len: *mut i64,
) -> *const u8 {
    let out_len = unsafe { out_len.as_mut() };
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match slot(&mut table, handle).and_then(|open| open.fault.as_ref()) {
        Some(fault) => raw(fault.kind_name().as_bytes(), out_len),
        None => raw(&[], out_len),
    }
}

/// The recorded fault path of conversation `handle`, as raw bytes.
///
/// A conversation with no recorded fault, or an unknown handle, reports an
/// empty slice: a non-null pointer with length 0.
///
/// # Safety
///
/// When it is not null, `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_fault_path(
    _arena: *const super::Arena,
    handle: i64,
    out_len: *mut i64,
) -> *const u8 {
    let out_len = unsafe { out_len.as_mut() };
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match slot(&mut table, handle).and_then(|open| open.fault.as_ref()) {
        Some(fault) => raw(fault.path().as_bytes(), out_len),
        None => raw(&[], out_len),
    }
}

#[cfg(test)]
#[path = "sermo_test.rs"]
mod sermo_test;

/// Render a live conversation's route without serving it.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_sermo_text(arena: *const super::Arena, handle: i64) -> *const u8 {
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let route = slot(&mut table, handle).map_or("", |slot| slot.conversation.route());
    super::text_new(arena, format!("sermo({route})").as_bytes())
}

#[cfg(test)]
#[path = "sermo_integer_test.rs"]
mod integer_test;

#[cfg(test)]
#[path = "sermo_handler_test.rs"]
mod handler_test;

#[cfg(test)]
#[path = "sermo_child_test.rs"]
mod sermo_child_test;

#[cfg(test)]
#[path = "sermo_fallback_test.rs"]
mod sermo_fallback_test;

#[cfg(test)]
#[path = "sermo_stream_test.rs"]
mod sermo_stream_test;

#[cfg(test)]
#[path = "sermo_restricted_test.rs"]
mod sermo_restricted_test;
