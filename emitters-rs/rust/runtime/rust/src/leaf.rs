//! Default host dispatch for the shared native leaves.
//!
//! Product `faber build` binaries do not install a test shim. `sermo_open`
//! falls back here so generated Rust and `faber run` share `faber-leaf`.

use crate::frame::{FrameStatus, error_facts_valor};
use crate::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest, Valor};
use faber_leaf::{self as leaf, Arg, Reply};
use std::collections::BTreeMap;
use std::thread;

/// Serves the shared native leaves when no `HostDispatch` is installed.
#[derive(Clone, Copy, Debug)]
pub struct LeafDispatch;

impl HostDispatch for LeafDispatch {
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        if !leaf::is_route(&request.route) && !leaf::has_external_fallback(&request.route) {
            return Err(DispatchError::new(
                "host_unsupported_route",
                format!("unsupported leaf route `{}`", request.route),
            ));
        }
        let normalized_route = leaf::normalize_route(&request.route).into_owned();
        if leaf::db::is_route(&normalized_route) {
            let mut normalized_request = request;
            normalized_request.route = normalized_route;
            return start_database(&normalized_request, responses, cancellation);
        }
        if normalized_route == "tempus:dormiet" {
            return crate::timer::start(&opener_args(&request.opener), responses, cancellation);
        }
        if crate::leaf_wait::is_wait_route(&normalized_route) {
            return crate::leaf_wait::start(
                &normalized_route,
                &opener_args(&request.opener),
                responses,
                cancellation,
            );
        }
        // Runtime dispatch starts after releasing the conversation lock, so
        // responses may safely lock it. Keep ordinary leaf work on a worker:
        // several routes can block on I/O, and startup should remain
        // non-blocking. Pure clock reads use `frame.rs`'s inline path instead.
        thread::spawn(move || {
            if cancellation.is_cancelled() {
                let _ = responses.cancel();
                return;
            }
            let reply = if leaf::is_route(&normalized_route) {
                let args = opener_args(&request.opener);
                match leaf::serve(&normalized_route, &args) {
                    Some(result) => result,
                    None => {
                        let _ =
                            responses.error(format!("unsupported leaf route `{}`", request.route));
                        return;
                    }
                }
            } else if request.route.starts_with('@') {
                let args = match external_opener_args(&request.opener) {
                    Ok(args) => args,
                    Err(_) => {
                        let _ = responses.error_with_facts("InvalidArgument", &request.route);
                        return;
                    }
                };
                match leaf::serve_external_fallback(&request.route, &args) {
                    Some(result) => result,
                    None => {
                        let _ = responses.error_with_facts("Unavailable", &request.route);
                        return;
                    }
                }
            } else {
                let _ = responses.error(format!("unsupported leaf route `{}`", request.route));
                return;
            };
            match reply {
                Ok(reply) => {
                    let _ = send_reply(&responses, reply);
                }
                Err(error) => {
                    if error.kind() == faber_leaf::LeafErrorKind::Cancelled {
                        let _ = responses.cancel();
                    } else {
                        let _ =
                            responses.error_with_facts(error.kind().variant_name(), error.path());
                    }
                }
            }
        });
        Ok(())
    }
}

pub(crate) fn deliver_leaf_result(
    responses: &ResponseSender,
    cancellation: &Cancellation,
    result: Result<Reply, faber_leaf::LeafError>,
) -> bool {
    if cancellation.is_cancelled() {
        drop(responses.cancel());
        return false;
    }
    match result {
        Ok(reply) => {
            if send_reply(responses, reply).is_err() && cancellation.is_cancelled() {
                drop(responses.cancel());
                return false;
            }
            true
        }
        Err(error) => {
            if error.kind() == faber_leaf::LeafErrorKind::Cancelled {
                drop(responses.cancel());
                false
            } else {
                drop(responses.error_with_facts(error.kind().variant_name(), error.path()));
                true
            }
        }
    }
}

fn send_reply(responses: &ResponseSender, reply: Reply) -> Result<(), DispatchError> {
    // First rejection wins (the sender stays rejected after that), matching
    // the previous short-circuiting chain of `item(..).and_then(done)`.
    let mut failure = None;
    deliver_reply(reply, |status, data| {
        if failure.is_some() {
            return;
        }
        if let Err(error) = responses.send(status, data) {
            failure = Some(DispatchError::new("leaf_reply_failed", error.to_string()));
        }
    });
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Deliver one complete leaf reply through `send`, in order: zero or more
/// content frames, then the terminal. Shared by the spawned dispatch path
/// (which locks the sermo per frame through `ResponseSender::send`) and the
/// inline pure-read path (which pushes under the held sermo lock), so both
/// paths carry one reply encoding and cannot drift apart.
fn deliver_reply(reply: Reply, mut send: impl FnMut(FrameStatus, Valor)) {
    let terminal = FrameStatus::Done;
    match reply {
        Reply::Unit => send(terminal, Valor::Nihil),
        Reply::Nil => {
            send(FrameStatus::Item, Valor::Nihil);
            send(terminal, Valor::Nihil);
        }
        Reply::Bool(value) => {
            send(FrameStatus::Item, Valor::Bivalens(value));
            send(terminal, Valor::Nihil);
        }
        Reply::Int(value) => {
            send(FrameStatus::Item, Valor::Numerus(value));
            send(terminal, Valor::Nihil);
        }
        Reply::Float(value) => {
            send(FrameStatus::Item, Valor::Fractus(value));
            send(terminal, Valor::Nihil);
        }
        Reply::Str(value) => {
            send(FrameStatus::Item, Valor::Textus(value));
            send(terminal, Valor::Nihil);
        }
        Reply::Bytes(value) => {
            send(FrameStatus::Byte, Valor::Octeti(value));
            send(terminal, Valor::Nihil);
        }
        Reply::Strs(values) => {
            for value in values {
                send(FrameStatus::Item, Valor::Textus(value));
            }
            send(terminal, Valor::Nihil);
        }
        Reply::Map(fields) => {
            let mut map = BTreeMap::new();
            for (key, value) in fields {
                map.insert(key, reply_to_valor(value));
            }
            send(FrameStatus::Item, Valor::Tabula(map.into()));
            send(terminal, Valor::Nihil);
        }
        Reply::List(items) => {
            send(
                FrameStatus::Item,
                Valor::Lista(items.into_iter().map(reply_to_valor).collect()),
            );
            send(terminal, Valor::Nihil);
        }
    }
}

/// PERF: serve one pure leaf clock read (`tempus:nunc`, `tempus:monotonicum`,
/// `tempus:activum`) inline on the calling thread.
///
/// `frame.rs::start_runtime_response` calls this while holding the sermo
/// lock: every frame must be delivered through `ResponseSender::send_held` /
/// `send_held_or_drop`, which push under that held lock — the ordinary
/// `ResponseSender::send` re-enters the lock and would deadlock. The reply
/// encoding is the shared [`deliver_reply`] and the error terminal is the
/// shared fault-facts payload, so this path is behavior-identical to the
/// spawned thread in [`LeafDispatch::start`], which keeps every other leaf
/// route that needs blocking or side-effecting work. Sleep uses the shared
/// timer owner instead.
pub(crate) fn serve_pure_read_inline(
    request: &SermoRequest,
    cancellation: &Cancellation,
    mut send: impl FnMut(FrameStatus, Valor),
) {
    if cancellation.is_cancelled() {
        // Mirror the spawned path's pre-check: a cancelled start reports one
        // Cancel terminal, never a reply.
        send(FrameStatus::Cancel, Valor::Nihil);
        return;
    }
    let args = opener_args(&request.opener);
    match leaf::serve(&request.route, &args) {
        Some(Ok(reply)) => deliver_reply(reply, send),
        Some(Err(error)) if error.kind() == faber_leaf::LeafErrorKind::Cancelled => {
            send(FrameStatus::Cancel, Valor::Nihil);
        }
        Some(Err(error)) => {
            let (kind, path) = error.facts();
            send(FrameStatus::Error, error_facts_valor(kind, path));
        }
        // Unreachable for `is_pure_read` routes (each is in the clock leaf's
        // `ROUTES`), kept so the inline path cannot drift from the spawned
        // one's unsupported-route terminal.
        None => send(
            FrameStatus::Error,
            Valor::Textus(format!("unsupported leaf route `{}`", request.route)),
        ),
    }
}

fn reply_to_valor(reply: Reply) -> Valor {
    match reply {
        Reply::Unit => Valor::Nihil,
        Reply::Nil => Valor::Nihil,
        Reply::Bool(value) => Valor::Bivalens(value),
        Reply::Int(value) => Valor::Numerus(value),
        Reply::Float(value) => Valor::Fractus(value),
        Reply::Str(value) => Valor::Textus(value),
        Reply::Bytes(value) => Valor::Octeti(value),
        Reply::Strs(values) => Valor::Lista(values.into_iter().map(Valor::Textus).collect()),
        Reply::Map(fields) => Valor::Tabula(
            fields
                .into_iter()
                .map(|(key, value)| (key, reply_to_valor(value)))
                .collect::<BTreeMap<_, _>>()
                .into(),
        ),
        Reply::List(items) => Valor::Lista(items.into_iter().map(reply_to_valor).collect()),
    }
}

/// Convert a complete database fault to the canonical dynamic `valor` map.
/// Generated Rust uses this helper when a recoverable database call targets a
/// `valor`/`ignotum` alternate channel; ordinary leaf faults keep the legacy
/// kind/path fallback.
#[must_use]
pub fn database_fault_value(fault: &faber_leaf::db::DbFault) -> Valor {
    reply_to_valor(fault.to_reply())
}

fn start_database(
    request: &SermoRequest,
    responses: ResponseSender,
    cancellation: Cancellation,
) -> Result<(), DispatchError> {
    let route = request.route.clone();
    let callback_route = route.clone();
    let pre_cancelled = cancellation.is_cancelled();
    let callback_cancellation = cancellation;
    let known_handle = (route != "db:open" && route != "db:close")
        .then(|| db_handle_from_opener(&request.opener))
        .flatten();
    let cleanup_opener = request.opener.clone();
    let callback = Box::new(move |result: Result<Reply, faber_leaf::LeafError>| {
        if callback_cancellation.is_cancelled() {
            if let Ok(reply) = &result
                && let Some(lease) = db_resource_lease(&callback_route, reply, &cleanup_opener)
            {
                lease.cleanup.run_async();
            } else if callback_route == "db:open" {
                if let Ok(Reply::Int(handle)) = &result {
                    close_database_handle(*handle);
                }
            } else if let Some(handle) = known_handle {
                close_database_handle(handle);
            }
            let _ = responses.cancel();
            return;
        }
        match result {
            Ok(reply) => {
                if let Some(lease) = db_resource_lease(&callback_route, &reply, &cleanup_opener) {
                    let DbLease { kind, id, cleanup } = lease;
                    let installed = responses.set_resource_lease(kind, id, move || cleanup.run());
                    if installed.is_err() {
                        cleanup.run_async();
                        let _ = responses.cancel();
                        return;
                    }
                }
                let _ = send_reply(&responses, reply);
            }
            Err(error) => {
                if error.kind() == faber_leaf::LeafErrorKind::Cancelled {
                    let _ = responses.cancel();
                } else if let Some(fault) = error.database_fault() {
                    let _ = responses.send(FrameStatus::Error, reply_to_valor(fault.to_reply()));
                } else {
                    let _ = responses.error_with_facts(error.kind().variant_name(), error.path());
                }
            }
        }
    });
    if pre_cancelled {
        return faber_leaf::db::defer(callback, Err(faber_leaf::LeafError::cancelled("db")))
            .map_err(|error| DispatchError::new("db_cancel_failed", error.to_string()));
    }
    let args = match db_opener_args(&request.opener) {
        Ok(args) => args,
        Err(error) => {
            let fault = faber_leaf::db::DbFault::bind(&route, error);
            return faber_leaf::db::defer(callback, Err(faber_leaf::LeafError::database(fault)))
                .map_err(|error| DispatchError::new("db_argument_invalid", error.to_string()));
        }
    };
    faber_leaf::db::start(&request.route, args, callback)
        .map_err(|error| DispatchError::new("db_start_failed", error.to_string()))
}

#[derive(Clone, Copy)]
enum DbCleanup {
    Session(i64),
    Transaction(i64, i64),
    Prepared(i64, i64, i64),
}

struct DbLease {
    kind: &'static str,
    id: i64,
    cleanup: DbCleanup,
}

impl DbCleanup {
    fn args(&self) -> (&'static str, Vec<Arg>) {
        match self {
            Self::Session(handle) => ("db:close", vec![Arg::Int(*handle)]),
            Self::Transaction(connection, transaction) => (
                "db:tx_cleanup",
                vec![Arg::Int(*connection), Arg::Int(*transaction)],
            ),
            Self::Prepared(connection, owner, statement) => (
                "db:prepared_close",
                vec![
                    Arg::Int(*connection),
                    Arg::Int(*owner),
                    Arg::Int(*statement),
                ],
            ),
        }
    }

    fn connection(self) -> i64 {
        match self {
            Self::Session(handle) | Self::Transaction(handle, _) | Self::Prepared(handle, _, _) => {
                handle
            }
        }
    }

    fn run(self) -> Result<(), String> {
        let (route, args) = self.args();
        match faber_leaf::db::serve(route, &args) {
            Some(Ok(_)) => Ok(()),
            Some(Err(error)) if cleanup_refused(&error) => Ok(()),
            Some(Err(error)) => {
                close_database_handle(self.connection());
                Err(error.to_string())
            }
            None => {
                close_database_handle(self.connection());
                Err(format!("unsupported database cleanup route {route}"))
            }
        }
    }

    fn run_async(self) {
        let (route, args) = self.args();
        let connection = self.connection();
        let result = faber_leaf::db::start(
            route,
            args,
            Box::new(move |result| {
                if let Err(error) = result
                    && !cleanup_refused(&error)
                {
                    close_database_handle(connection);
                    crate::stdout::eprintln(format_args!(
                        "database cancellation cleanup failed: {error}"
                    ));
                }
            }),
        );
        if let Err(error) = result {
            close_database_handle(connection);
            crate::stdout::eprintln(format_args!(
                "database cancellation cleanup failed: {error}"
            ));
        }
    }
}

/// Whether a cleanup route failure means the resource is already gone: a
/// closed session answers nothing, and a cancelled session refuses work that
/// was queued before its cancellation. Neither is a cleanup failure.
fn cleanup_refused(error: &faber_leaf::LeafError) -> bool {
    error
        .database_fault()
        .is_some_and(|fault| fault.kind == "Closed")
        || error.kind() == faber_leaf::LeafErrorKind::Cancelled
}

fn db_resource_lease(route: &str, reply: &Reply, opener: &Valor) -> Option<DbLease> {
    let Reply::Int(identity) = reply else {
        return None;
    };
    match route {
        "db:open" => Some(DbLease {
            kind: "Connection",
            id: *identity,
            cleanup: DbCleanup::Session(*identity),
        }),
        "db:begin" => db_handle_from_opener(opener).map(|connection| DbLease {
            kind: "Transaction",
            id: *identity,
            cleanup: DbCleanup::Transaction(connection, *identity),
        }),
        "db:prepare" => {
            let values = match opener {
                Valor::Lista(values) => values,
                _ => return None,
            };
            let connection = match values.first() {
                Some(Valor::Numerus(value)) => *value,
                _ => return None,
            };
            let owner = match values.get(1) {
                Some(Valor::Numerus(value)) => *value,
                _ => return None,
            };
            Some(DbLease {
                kind: "PreparedWrite",
                id: *identity,
                cleanup: DbCleanup::Prepared(connection, owner, *identity),
            })
        }
        _ => None,
    }
}

fn db_handle_from_opener(opener: &Valor) -> Option<i64> {
    let Valor::Lista(values) = opener else {
        return None;
    };
    match values.first() {
        Some(Valor::Numerus(handle)) => Some(*handle),
        _ => None,
    }
}

fn close_database_handle(handle: i64) {
    if let Err(error) = faber_leaf::db::cancel(handle)
        && !error
            .database_fault()
            .is_some_and(|fault| fault.kind == "Closed")
    {
        crate::stdout::eprintln(format_args!(
            "database cancellation cleanup failed: {error}"
        ));
    }
}

/// DB route arguments are deliberately stricter than the legacy leaf adapter:
/// admission matches the session's bind surface exactly. The parameter list
/// stays a list (including `[1, 2]`) and an explicit octet carrier stays
/// bytes; no heuristic byte-list conversion or `filter_map` may erase a
/// parameter slot. Values no `db` route can bind (booleans, nested lists,
/// non-finite floats) are rejected here, where the caller learns one Bind
/// fault instead of a late rejection inside the session.
fn db_opener_args(opener: &Valor) -> Result<Vec<Arg>, String> {
    match opener {
        Valor::Lista(items) => items.iter().map(db_argument_to_arg).collect(),
        Valor::Nihil => Ok(Vec::new()),
        other => Ok(vec![db_value_to_arg(other)?]),
    }
}

/// Convert one argument slot. A list slot is the parameter list of a
/// statement; its elements are bound by the session one level deeper.
fn db_argument_to_arg(value: &Valor) -> Result<Arg, String> {
    match value {
        Valor::Lista(values) => values
            .iter()
            .map(db_value_to_arg)
            .collect::<Result<Vec<_>, _>>()
            .map(Arg::List),
        other => db_value_to_arg(other),
    }
}

fn db_value_to_arg(value: &Valor) -> Result<Arg, String> {
    match value {
        Valor::Nihil => Ok(Arg::Nil),
        Valor::Numerus(value) => Ok(Arg::Int(*value)),
        Valor::Fractus(value) if value.is_finite() => Ok(Arg::Float(*value)),
        Valor::Fractus(_) => Err("database parameters must be finite floats".to_owned()),
        Valor::Textus(value) => Ok(Arg::Str(value.clone())),
        Valor::Octeti(value) => Ok(Arg::Bytes(value.clone())),
        Valor::Tabula(fields) => db_tagged_blob(fields),
        _ => Err(
            "database parameters accept only null, integer, float, text, bytes, or a Blob tag"
                .to_owned(),
        ),
    }
}

fn db_tagged_blob(fields: &crate::Tabula) -> Result<Arg, String> {
    if fields.len() != 2
        || !matches!(fields.get("kind"), Some(Valor::Textus(kind)) if kind == "Blob")
    {
        return Err("database maps must be the exact Blob tag {kind, value}".to_owned());
    }
    let value = fields
        .get("value")
        .ok_or_else(|| "database Blob tag is missing value".to_owned())?;
    let bytes = match value {
        Valor::Octeti(bytes) => bytes.clone(),
        Valor::Lista(values) => values
            .iter()
            .map(|value| match value {
                Valor::Numerus(value) => u8::try_from(*value)
                    .map_err(|_| "database Blob byte is out of range".to_owned()),
                _ => Err("database Blob value must contain integer bytes".to_owned()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("database Blob value must be bytes or an integer list".to_owned()),
    };
    Ok(Arg::Bytes(bytes))
}

/// Losslessly convert a dynamic `Valor` opener for an external `@owner/pkg:*` route.
///
/// Unlike generic native-leaf openers, integer lists such as `[4, 8]` stay
/// `Arg::List` (never coerced to `Arg::Bytes`) and unsupported variants fail
/// instead of being silently dropped.
fn external_opener_args(opener: &Valor) -> Result<Vec<Arg>, &'static str> {
    match opener {
        Valor::Lista(items) => items.iter().map(external_valor_to_arg).collect(),
        Valor::Nihil => Ok(Vec::new()),
        other => Ok(vec![external_valor_to_arg(other)?]),
    }
}

fn external_valor_to_arg(value: &Valor) -> Result<Arg, &'static str> {
    match value {
        Valor::Nihil => Ok(Arg::Nil),
        Valor::Textus(text) => Ok(Arg::Str(text.clone())),
        Valor::Numerus(n) => Ok(Arg::Int(*n)),
        Valor::Fractus(value) => Ok(Arg::Float(*value)),
        Valor::Bivalens(value) => Ok(Arg::Bool(*value)),
        Valor::Octeti(bytes) => Ok(Arg::Bytes(bytes.clone())),
        Valor::Lista(items) => items
            .iter()
            .map(external_valor_to_arg)
            .collect::<Result<Vec<Arg>, _>>()
            .map(Arg::List),
        Valor::Tabula(map) => map
            .ordered_iter()
            .map(|(key, value)| external_valor_to_arg(value).map(|arg| (key.clone(), arg)))
            .collect::<Result<Vec<(String, Arg)>, _>>()
            .map(Arg::Map),
        _ => Err("unsupported external route argument value"),
    }
}

fn opener_args(opener: &Valor) -> Vec<Arg> {
    match opener {
        Valor::Lista(items) => items.iter().filter_map(valor_to_arg).collect(),
        Valor::Nihil => Vec::new(),
        other => valor_to_arg(other).into_iter().collect(),
    }
}

fn valor_to_arg(value: &Valor) -> Option<Arg> {
    match value {
        Valor::Nihil => Some(Arg::Nil),
        Valor::Textus(text) => Some(Arg::Str(text.clone())),
        Valor::Numerus(n) => Some(Arg::Int(*n)),
        Valor::Fractus(value) => Some(Arg::Float(*value)),
        Valor::Bivalens(value) => Some(Arg::Bool(*value)),
        Valor::Octeti(bytes) => Some(Arg::Bytes(bytes.clone())),
        Valor::Lista(items) if items.iter().all(|item| matches!(item, Valor::Textus(_))) => {
            Some(Arg::Strs(
                items
                    .iter()
                    .filter_map(|item| match item {
                        Valor::Textus(text) => Some(text.clone()),
                        _ => None,
                    })
                    .collect(),
            ))
        }
        // An `octeti` boxed into a `valor` is a list of numbers; a leaf slot
        // that reads bytes takes the list as its bytes. No leaf route reads a
        // list of integers, so a non-empty list of byte-sized numbers is bytes.
        Valor::Lista(items)
            if !items.is_empty()
                && items
                    .iter()
                    .all(|item| matches!(item, Valor::Numerus(n) if (0..=255).contains(n))) =>
        {
            Some(Arg::Bytes(
                items
                    .iter()
                    .filter_map(|item| match item {
                        Valor::Numerus(n) => u8::try_from(*n).ok(),
                        _ => None,
                    })
                    .collect(),
            ))
        }
        Valor::Lista(items) => items
            .iter()
            .map(valor_to_arg)
            .collect::<Option<Vec<Arg>>>()
            .map(Arg::List),
        Valor::Tabula(map) => Some(Arg::Map(
            map.ordered_iter()
                .filter_map(|(key, value)| valor_to_arg(value).map(|arg| (key.clone(), arg)))
                .collect(),
        )),
        _ => None,
    }
}

#[cfg(test)]
#[path = "leaf_test.rs"]
mod leaf_test;

#[cfg(test)]
#[path = "leaf_fallback_test.rs"]
mod leaf_fallback_test;

#[cfg(test)]
#[path = "db_leaf_test.rs"]
mod db_leaf_test;
