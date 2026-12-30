//! Adapt raw conversation routes between runner values and native effect leaves.
//!
//! `sermo.rs` owns frame routing, terminal delivery, and conversation resource leases; `host.rs`
//! decides whether a host exposes these routes or intercepts them with host-local behavior. This
//! module accepts an exact route name and dynamic opener [`Value`], converts leaf arguments,
//! dispatches synchronously through `faber-leaf`, and returns content values or error-terminal
//! data. No HIR, MIR arenas, or type side tables cross this boundary. `None` leaves the route
//! unanswered so the conversation router can fail closed; an empty successful vector means no
//! content, not an unserved route.
//!
//! Database routes use strict conversion before generic leaf dispatch to preserve SQL nulls and
//! lists. Generic conversion is intentionally narrower and can omit unsupported values or map
//! entries; it is not a lossless serialization of arbitrary runner values. Replies allocate new
//! runner containers rather than retaining leaf-owned data. Mutable opener cells must be readable
//! during conversion, and recursive containers are expected to be acyclic.
//!
//! Except for `processus:exi`, which calls [`Host::exit`], effects run directly in native leaves:
//! filesystem, console, process, time, entropy, network, machine, and database access can reach
//! real resources even with a buffering host. This adapter neither sandboxes nor rolls back those
//! effects. Leaf handles and execution state are shared independently of the host instance; this
//! file neither resets them nor installs cleanup leases for direct calls. Errors are returned as
//! values, not emitted as span-bearing diagnostics.

use super::{Host, MapKey, Value};
use faber_leaf::{self as leaf, Arg, Reply};
use handroll::FxHashMap;
use radix_lexer::Span;
use std::cell::RefCell;
use std::rc::Rc;

/// Dispatch a raw route on behalf of a host that has chosen to expose native leaves.
///
/// `opener` is a bare argument or an array of positional arguments. Generic routes also recognize
/// a nonempty whole-opener unsigned-byte array as one byte argument; database routes instead
/// preserve nested lists and reject unsupported values. The opener is borrowed, never mutated;
/// native-leaf arguments are copied into owned carriers before dispatch. `span` is currently
/// unused and does not become part of a returned failure. Unrecognized routes return `None`
/// without converting the opener or executing a leaf; a leaf dispatcher decline also stays `None`.
///
/// `Some(Ok(items))` supplies content items followed by the caller's `done` terminal. An empty
/// vector is success without content. A top-level string-list reply expands into separate
/// content items; other non-unit replies remain one value. The caller owns terminal delivery,
/// cancellation policy, and any resource cleanup: merely dropping a returned integer handle
/// does not close its native resource. This function does not reset shared leaf state.
///
/// The `host` is used only for `processus:exi`. Other routes do not call its direct I/O methods
/// or its `sermo_route` override, so calling this function directly bypasses any such overrides.
///
/// # Errors
///
/// `Some(Err(data))` supplies an `error` terminal's payload, not a [`crate::RunnerError`]. Most
/// leaf failures carry a `kind`/`path` map. Database argument-conversion failures become `Bind`
/// faults; leaf failures with database facts retain that structured fault record, while generic
/// failures still use `kind`/`path` even on a database route. A malformed `processus:exi` opener
/// returns a string. Effects may already have occurred before a leaf reports failure and are
/// not rolled back or retried.
///
/// # Panics
///
/// Borrowing an opener container panics if it has an outstanding mutable `RefCell` borrow.
/// `processus:exi` invokes the host's non-returning exit method, which may terminate the process
/// or unwind. Other native leaf panics are not caught here. Cyclic containers are not detected.
pub fn serve_route<H: Host + ?Sized>(
    host: &mut H,
    route: &str,
    opener: &Value,
    span: Span,
) -> Option<Result<Vec<Value>, Value>> {
    if matches!(route, "processus:exi" | "faber:exit") {
        return Some(exit_process(host, opener, span));
    }
    let normalized = leaf::normalize_route(route);
    // The generic adapter guesses bytes from integer lists and drops unsupported values.
    // Neither behavior is suitable for SQL parameters, so database routes must bypass it.
    if leaf::db::is_route(&normalized) {
        let args = match db_opener_args(opener) {
            Ok(args) => args,
            Err(error) => {
                let fault = leaf::db::DbFault::bind(&normalized, error);
                return Some(Err(reply_to_value(fault.to_reply()).unwrap_or(Value::Nil)));
            }
        };
        return Some(match leaf::db::serve(&normalized, &args) {
            Some(Ok(reply)) => Ok(reply_to_values(reply)),
            Some(Err(error)) => Err(leaf_error_value(&error)),
            None => return None,
        });
    }
    if leaf::is_route(&normalized) {
        let args = opener_leaf_args(opener);
        return Some(match leaf::serve(&normalized, &args) {
            Some(Ok(reply)) => Ok(reply_to_values(reply)),
            Some(Err(error)) => Err(leaf_error_value(&error)),
            None => return None,
        });
    }
    if leaf::has_external_fallback(route) {
        let Ok(args) = external_opener_args(opener) else {
            return Some(Err(fault_record_value("InvalidArgument", route)));
        };
        return Some(match leaf::serve_external_fallback(route, &args) {
            Some(Ok(reply)) => Ok(reply_to_values(reply)),
            Some(Err(error)) => Err(leaf_error_value(&error)),
            None => return None,
        });
    }
    None
}

/// Require one signed integer exit code and delegate termination to the selected host.
///
/// The integer is cast to `i32` without a range check, so wider values truncate. The only
/// returned result is an error string for a malformed opener; a valid request never returns.
fn exit_process<H: Host + ?Sized>(
    host: &mut H,
    opener: &Value,
    _span: Span,
) -> Result<Vec<Value>, Value> {
    let args = opener_args(opener);
    let [Value::Int(code)] = args.as_slice() else {
        return Err(Value::Str(
            "processus:exi code must be numerus".to_owned().into(),
        ));
    };
    #[allow(clippy::cast_possible_truncation)]
    host.exit(*code as i32);
}

/// Flatten only the outer array for host exit; every other value is one argument.
///
/// In particular, `Nil` and `Unit` are not empty argument lists on this path.
fn opener_args(opener: &Value) -> Vec<Value> {
    match opener {
        Value::Array(items) => items.borrow().clone(),
        other => vec![other.clone()],
    }
}

/// Build generic positional arguments, recognizing a whole unsigned-byte list first.
///
/// Bare `Nil` and `Unit` mean no arguments, but the same values inside an array become `Arg::Nil`.
/// Unsupported outer-array elements are omitted by `filter_map`, not rejected; an unsupported
/// bare value similarly yields no arguments. Signed whole-opener arrays stay positional, so a
/// multi-argument call such as a file write must wrap byte data as a nested array or `Octeti`,
/// alongside its path. An out-of-range whole-opener `UInt` array misses the byte shortcut and
/// loses its elements during scalar conversion, because `UInt` has no generic scalar carrier.
fn opener_leaf_args(opener: &Value) -> Vec<Arg> {
    if let Some(bytes) = unsigned_byte_list(opener) {
        return vec![Arg::Bytes(bytes)];
    }
    match opener {
        Value::Array(items) => items.borrow().iter().filter_map(value_to_arg).collect(),
        Value::Unit | Value::Nil => Vec::new(),
        other => value_to_arg(other).into_iter().collect(),
    }
}

/// Recognize a nonempty whole-opener array of unsigned integers in `0..=255` as one byte argument.
///
/// `UInt` has no scalar leaf form, so positional conversion would otherwise drop every byte.
/// Empty arrays remain empty positional lists, and out-of-range arrays do not take this shortcut.
fn unsigned_byte_list(opener: &Value) -> Option<Vec<u8>> {
    let Value::Array(items) = opener else {
        return None;
    };
    let all_unsigned = {
        let items = items.borrow();
        !items.is_empty() && items.iter().all(|item| matches!(item, Value::UInt(_)))
    };
    if all_unsigned {
        extract_bytes(opener)
    } else {
        None
    }
}

/// Convert one generic argument, returning `None` when it has no leaf representation.
///
/// Arrays prefer all-string lists, then byte-valued integer lists, then recursive lists. Thus an
/// empty nested array is `Arg::Strs([])`, and one unsupported child rejects a recursive list as
/// a whole. Top-level omission happens in `opener_leaf_args`, so that rejected list can itself
/// disappear from the positional arguments rather than failing the request here. Maps and ledgers
/// keep string-keyed entries whose values convert recursively via `value_to_arg`; ledger iteration
/// retains insertion order, while hash-map iteration has no ordering promise. No input cell is
/// mutated.
fn value_to_arg(value: &Value) -> Option<Arg> {
    match value {
        Value::Nil | Value::Unit => Some(Arg::Nil),
        Value::Str(text) => Some(Arg::Str(text.to_string())),
        Value::Int(n) => Some(Arg::Int(*n)),
        Value::Float(value) => Some(Arg::Float(*value)),
        Value::Bool(value) => Some(Arg::Bool(*value)),
        Value::Bytes(bytes) => Some(Arg::Bytes(bytes.to_vec())),
        Value::Array(items) => {
            let items = items.borrow();
            if items.iter().all(|item| matches!(item, Value::Str(_))) {
                Some(Arg::Strs(
                    items
                        .iter()
                        .filter_map(|item| match item {
                            Value::Str(text) => Some(text.to_string()),
                            _ => None,
                        })
                        .collect(),
                ))
            } else if let Some(bytes) = extract_bytes(value) {
                // Filesystem byte writes expect one byte argument, not a recursive integer list.
                // Only a fully valid byte list takes this path; other lists retain their shape.
                Some(Arg::Bytes(bytes))
            } else {
                items
                    .iter()
                    .map(value_to_arg)
                    .collect::<Option<Vec<Arg>>>()
                    .map(Arg::List)
            }
        }
        Value::Map(map) => {
            let mut fields = Vec::new();
            for (key, value) in map.borrow().iter() {
                let MapKey::Str(name) = key else {
                    continue;
                };
                let Some(arg) = value_to_arg(value) else {
                    continue;
                };
                fields.push((name.clone(), arg));
            }
            Some(Arg::Map(fields))
        }
        Value::Ledger(ledger) => {
            let mut fields = Vec::new();
            for (key, value) in ledger.borrow().iter() {
                let MapKey::Str(name) = key else {
                    continue;
                };
                let Some(arg) = value_to_arg(value) else {
                    continue;
                };
                fields.push((name.clone(), arg));
            }
            Some(Arg::Map(fields))
        }
        other => extract_bytes(other).map(Arg::Bytes),
    }
}

/// Copy explicit bytes or an array whose signed or unsigned integers all fit in `u8`.
///
/// An empty array succeeds with empty bytes. Negative, out-of-range, and non-integer elements
/// return `None`; there is no truncation. Callers decide whether an array should be interpreted
/// as bytes at all, since ordinary positional and SQL lists must not always take this path.
fn extract_bytes(value: &Value) -> Option<Vec<u8>> {
    match value {
        Value::Bytes(bytes) => Some(bytes.to_vec()),
        Value::Array(items) => items
            .borrow()
            .iter()
            .map(|item| match item {
                Value::UInt(v) => u8::try_from(*v).ok(),
                Value::Int(v) => u8::try_from(*v).ok(),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Convert a successful top-level reply to the conversation's content sequence.
///
/// `Unit` supplies no content, `Strs` expands left to right, and every other reply supplies one
/// value. In particular, SQL `Nil` is a content value rather than absence of content.
fn reply_to_values(reply: Reply) -> Vec<Value> {
    match reply {
        Reply::Unit => Vec::new(),
        // Only this top-level reply variant expands to several content items. A nested list
        // remains one content value, and terminal framing is left to the conversation router.
        Reply::Strs(values) => values
            .into_iter()
            .map(|value| Value::Str(value.into()))
            .collect(),
        other => reply_to_value(other).into_iter().collect(),
    }
}

/// Convert one reply recursively, using `None` only for `Unit`.
///
/// Nested string lists remain arrays, unlike the top-level expansion in `reply_to_values`.
/// Unit-valued map entries and list elements are omitted, whereas `Nil` is preserved. Containers
/// are fresh `Rc<RefCell<_>>` allocations; repeated map keys overwrite earlier entries and no
/// leaf field ordering is promised by the resulting hash map.
fn reply_to_value(reply: Reply) -> Option<Value> {
    match reply {
        Reply::Unit => None,
        Reply::Nil => Some(Value::Nil),
        Reply::Bool(value) => Some(Value::Bool(value)),
        Reply::Int(value) => Some(Value::Int(value)),
        Reply::Float(value) => Some(Value::Float(value)),
        Reply::Str(value) => Some(Value::Str(value.into())),
        Reply::Bytes(value) => Some(Value::Bytes(value.into())),
        Reply::Strs(values) => Some(Value::Array(Rc::new(RefCell::new(
            values
                .into_iter()
                .map(|value| Value::Str(value.into()))
                .collect(),
        )))),
        Reply::Map(fields) => {
            let mut map = FxHashMap::default();
            for (key, value) in fields {
                if let Some(item) = reply_to_value(value) {
                    map.insert(MapKey::Str(key), item);
                }
            }
            Some(Value::Map(Rc::new(RefCell::new(map))))
        }
        Reply::List(items) => Some(Value::Array(Rc::new(RefCell::new(
            items.into_iter().filter_map(reply_to_value).collect(),
        )))),
    }
}

/// Preserve a structured database fault, or produce the generic two-field I/O fault record.
///
/// Generic failures carry only `kind` and `path`: platform-specific `Display` prose is not part
/// of that crossing record. Database faults have their own richer wire, including optional
/// fields represented as `Nil`, and must not be reduced to the generic I/O shape.
fn leaf_error_value(error: &leaf::LeafError) -> Value {
    if let Some(fault) = error.database_fault() {
        return reply_to_value(fault.to_reply()).unwrap_or(Value::Nil);
    }
    fault_record_value(error.kind().variant_name(), error.path())
}

/// Flatten the outer SQL argument array without dropping any value on conversion failure.
///
/// Bare `Nil` supplies no arguments; use `[Nil]` to supply one SQL null. Unlike generic openers,
/// `Unit` is unsupported and numeric arrays are never guessed to be blobs. Conversion is complete
/// before dispatch, so an unsupported nested value prevents the database call rather than
/// changing its positional argument count.
fn db_opener_args(opener: &Value) -> Result<Vec<Arg>, &'static str> {
    match opener {
        Value::Array(items) => items.borrow().iter().map(db_value_to_arg).collect(),
        Value::Nil => Ok(Vec::new()),
        other => Ok(vec![db_value_to_arg(other)?]),
    }
}

/// Convert one SQL value, preserving recursive lists and explicit bytes.
///
/// Arrays remain lists even when every element fits in a byte. A map must be the exact `Blob`
/// tag accepted by `db_tagged_blob`; ledgers and other runner-specific values are refused.
/// Any unsupported nested value returns an explanation before the database leaf is invoked.
fn db_value_to_arg(value: &Value) -> Result<Arg, &'static str> {
    match value {
        Value::Nil => Ok(Arg::Nil),
        Value::Bool(value) => Ok(Arg::Bool(*value)),
        Value::Int(value) => Ok(Arg::Int(*value)),
        Value::Float(value) => Ok(Arg::Float(*value)),
        Value::Str(value) => Ok(Arg::Str(value.to_string())),
        Value::Bytes(value) => Ok(Arg::Bytes(value.to_vec())),
        Value::Array(values) => values
            .borrow()
            .iter()
            .map(db_value_to_arg)
            .collect::<Result<Vec<_>, _>>()
            .map(Arg::List),
        Value::Map(fields) => db_tagged_blob(fields),
        _ => Err("unsupported database argument value"),
    }
}

/// Decode exactly `{kind: "Blob", value: ...}` into one SQL byte argument.
///
/// `value` may be explicit bytes or a possibly empty array of signed/unsigned integers in
/// `0..=255`. Reject extra fields, missing fields, other tags, and invalid bytes rather than
/// silently pruning a map or truncating an integer. This is the explicit alternative to
/// guessing that every numeric SQL list is binary data.
fn db_tagged_blob(fields: &Rc<RefCell<FxHashMap<MapKey, Value>>>) -> Result<Arg, &'static str> {
    let fields = fields.borrow();
    if fields.len() != 2
        || !matches!(
            fields.get(&MapKey::Str("kind".to_owned())),
            Some(Value::Str(kind)) if kind == "Blob"
        )
    {
        return Err("database maps must be the exact Blob tag {kind, value}");
    }
    let value = fields
        .get(&MapKey::Str("value".to_owned()))
        .ok_or("database Blob tag is missing value")?;
    let bytes = match value {
        Value::Bytes(bytes) => bytes.to_vec(),
        Value::Array(values) => values
            .borrow()
            .iter()
            .map(|value| match value {
                Value::UInt(value) => {
                    u8::try_from(*value).map_err(|_| "database Blob byte is out of range")
                }
                Value::Int(value) => {
                    u8::try_from(*value).map_err(|_| "database Blob byte is out of range")
                }
                _ => Err("database Blob value must contain integer bytes"),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("database Blob value must be bytes or an integer list"),
    };
    Ok(Arg::Bytes(bytes))
}

/// Allocate the exact two-entry `kind`/`path` record for generic I/O failures.
///
/// Shared with runtime-failure propagation in `lib.rs`. `kind` is supplied as the Norma `IoFault`
/// variant name and is not validated here; `path` is empty when no path is available. Both are
/// stored as strings in a fresh map. Database faults use their own record instead.
pub fn fault_record_value(kind: &str, path: &str) -> Value {
    let mut map = FxHashMap::default();
    map.insert(
        MapKey::Str("kind".to_owned()),
        Value::Str(kind.to_owned().into()),
    );
    map.insert(
        MapKey::Str("path".to_owned()),
        Value::Str(path.to_owned().into()),
    );
    Value::Map(Rc::new(RefCell::new(map)))
}

/// Losslessly convert a runner opener for an external `@owner/pkg:*` route.
///
/// Arrays remain `Arg::List` even when every element fits in `u8` (never coerced to
/// `Arg::Bytes`), explicit `Value::Bytes` stay `Arg::Bytes`, and unsupported values
/// or non-string map keys return an error instead of being silently dropped.
fn external_opener_args(opener: &Value) -> Result<Vec<Arg>, &'static str> {
    match opener {
        Value::Array(items) => items.borrow().iter().map(external_value_to_arg).collect(),
        Value::Unit | Value::Nil => Ok(Vec::new()),
        other => Ok(vec![external_value_to_arg(other)?]),
    }
}

fn external_value_to_arg(value: &Value) -> Result<Arg, &'static str> {
    match value {
        Value::Nil => Ok(Arg::Nil),
        Value::Bool(value) => Ok(Arg::Bool(*value)),
        Value::Int(value) => Ok(Arg::Int(*value)),
        Value::Float(value) => Ok(Arg::Float(*value)),
        Value::Str(text) => Ok(Arg::Str(text.to_string())),
        Value::Bytes(bytes) => Ok(Arg::Bytes(bytes.to_vec())),
        Value::Array(items) => items
            .borrow()
            .iter()
            .map(external_value_to_arg)
            .collect::<Result<Vec<Arg>, _>>()
            .map(Arg::List),
        Value::Map(map) => {
            let mut fields = Vec::new();
            for (key, val) in map.borrow().iter() {
                let MapKey::Str(name) = key else {
                    return Err("external route map keys must be strings");
                };
                fields.push((name.clone(), external_value_to_arg(val)?));
            }
            Ok(Arg::Map(fields))
        }
        Value::Ledger(ledger) => {
            let mut fields = Vec::new();
            for (key, val) in ledger.borrow().iter() {
                let MapKey::Str(name) = key else {
                    return Err("external route ledger keys must be strings");
                };
                fields.push((name.clone(), external_value_to_arg(val)?));
            }
            Ok(Arg::Map(fields))
        }
        _ => Err("unsupported external route argument value"),
    }
}

#[cfg(test)]
#[path = "routes_test.rs"]
mod tests;

#[cfg(test)]
#[path = "routes_fallback_test.rs"]
mod fallback_tests;

#[cfg(test)]
#[path = "db_routes_test.rs"]
mod db_tests;
