//! Raw frame routes served by the runner's real hosts (`Host::sermo_route`).
//!
//! Shared leaves (`faber-leaf`) serve `solum:*`, `consolum:*`, `processus:*`
//! (except `processus:exi`), `tempus:*`, `aleator:*`, `caelum:*`, `http:*`,
//! `websocket:*`, `machina:*`, and `db:*` (SQLite). `processus:exi` stays on `Host::exit`.

use super::{Host, MapKey, Value};
use faber_leaf::{self as leaf, Arg, Reply};
use handroll::FxHashMap;
use radix_lexer::Span;
use std::cell::RefCell;
use std::rc::Rc;

/// Answer a raw route, or `None` when the route is not served here.
///
/// `Some(Ok(items))` carries the content items; `Some(Err(data))` is an
/// `error` terminal whose data is the leaf's failure record (`kind`/`path`).
pub fn serve_route<H: Host + ?Sized>(
    host: &mut H,
    route: &str,
    opener: &Value,
    span: Span,
) -> Option<Result<Vec<Value>, Value>> {
    if route == "processus:exi" {
        return Some(exit_process(host, opener, span));
    }
    if leaf::db::is_route(route) {
        let args = match db_opener_args(opener) {
            Ok(args) => args,
            Err(error) => {
                let fault = leaf::db::DbFault::bind(route, error);
                return Some(Err(reply_to_value(fault.to_reply()).unwrap_or(Value::Nil)));
            }
        };
        return Some(match leaf::db::serve(route, &args) {
            Some(Ok(reply)) => Ok(reply_to_values(reply)),
            Some(Err(error)) => Err(leaf_error_value(&error)),
            None => return None,
        });
    }
    if leaf::is_route(route) {
        let args = opener_leaf_args(opener);
        return Some(match leaf::serve(route, &args) {
            Some(Ok(reply)) => Ok(reply_to_values(reply)),
            Some(Err(error)) => Err(leaf_error_value(&error)),
            None => return None,
        });
    }
    None
}

fn exit_process<H: Host + ?Sized>(
    host: &mut H,
    opener: &Value,
    _span: Span,
) -> Result<Vec<Value>, Value> {
    let args = opener_args(opener);
    let [Value::Int(code)] = args.as_slice() else {
        return Err(Value::Str("processus:exi code must be numerus".to_owned()));
    };
    #[allow(clippy::cast_possible_truncation)]
    host.exit(*code as i32);
}

fn opener_args(opener: &Value) -> Vec<Value> {
    match opener {
        Value::Array(items) => items.borrow().clone(),
        other => vec![other.clone()],
    }
}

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

/// A whole-opener `lista<b8>`: a non-empty list of unsigned bit patterns
/// below 256.
///
/// WHY: it is one byte argument, not one positional argument per byte. `UInt`
/// has no scalar leaf form, so flattening it positionally drops every element
/// and the leaf reports `missing data`.
fn unsigned_byte_list(opener: &Value) -> Option<Vec<u8>> {
    let Value::Array(items) = opener else {
        return None;
    };
    let all_unsigned = {
        let items = items.borrow();
        !items.is_empty() && items.iter().all(|item| matches!(item, Value::UInt(_)))
    };
    if all_unsigned {
        octeti_bytes(opener)
    } else {
        None
    }
}

fn value_to_arg(value: &Value) -> Option<Arg> {
    match value {
        Value::Nil | Value::Unit => Some(Arg::Nil),
        Value::Str(text) => Some(Arg::Str(text.clone())),
        Value::Int(n) => Some(Arg::Int(*n)),
        Value::Float(value) => Some(Arg::Float(*value)),
        Value::Bool(value) => Some(Arg::Bool(*value)),
        Value::Octeti(bytes) => Some(Arg::Bytes(bytes.clone())),
        Value::Array(items) => {
            let items = items.borrow();
            if items.iter().all(|item| matches!(item, Value::Str(_))) {
                Some(Arg::Strs(
                    items
                        .iter()
                        .filter_map(|item| match item {
                            Value::Str(text) => Some(text.clone()),
                            _ => None,
                        })
                        .collect(),
                ))
            } else if let Some(bytes) = octeti_bytes(value) {
                // Byte list before the generic recursion: a nested list of
                // valid byte-valued integers is one `octeti` argument (the
                // base contract; `solum:funde` needs `Arg::Bytes`, not a
                // positional list of integers). A list that is not a valid
                // byte list keeps the generic list path below.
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
                let Value::Str(text) = value else {
                    continue;
                };
                fields.push((name.clone(), text.clone()));
            }
            Some(Arg::Map(fields))
        }
        Value::Ledger(ledger) => {
            let mut fields = Vec::new();
            for (key, value) in ledger.borrow().iter() {
                let MapKey::Str(name) = key else {
                    continue;
                };
                let Value::Str(text) = value else {
                    continue;
                };
                fields.push((name.clone(), text.clone()));
            }
            Some(Arg::Map(fields))
        }
        other => octeti_bytes(other).map(Arg::Bytes),
    }
}

/// The bytes of an `octeti` argument: the byte value itself, or the
/// `lista<b8>` array a bit-pattern list arrives as (every element one
/// unsigned pattern below 256).
fn octeti_bytes(value: &Value) -> Option<Vec<u8>> {
    match value {
        Value::Octeti(bytes) => Some(bytes.clone()),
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

fn reply_to_values(reply: Reply) -> Vec<Value> {
    match reply {
        Reply::Unit => Vec::new(),
        // `Strs` is the only terminal that expands to several content items;
        // every other reply maps to at most one value.
        Reply::Strs(values) => values.into_iter().map(Value::Str).collect(),
        other => reply_to_value(other).into_iter().collect(),
    }
}

fn reply_to_value(reply: Reply) -> Option<Value> {
    match reply {
        Reply::Unit => None,
        Reply::Nil => Some(Value::Nil),
        Reply::Bool(value) => Some(Value::Bool(value)),
        Reply::Int(value) => Some(Value::Int(value)),
        Reply::Float(value) => Some(Value::Float(value)),
        Reply::Str(value) => Some(Value::Str(value)),
        Reply::Bytes(value) => Some(Value::Octeti(value)),
        Reply::Strs(values) => Some(Value::Array(Rc::new(RefCell::new(
            values.into_iter().map(Value::Str).collect(),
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

/// The failure terminal's data: the leaf's `kind` and `path` facts, and
/// nothing else.
///
/// WHY: kind and path are the whole crossing record; the leaf's `Display`
/// text is platform prose and stays in the leaf's local frame.
fn leaf_error_value(error: &leaf::LeafError) -> Value {
    if let Some(fault) = error.database_fault() {
        return reply_to_value(fault.to_reply()).unwrap_or(Value::Nil);
    }
    fault_record_value(error.kind().variant_name(), error.path())
}

fn db_opener_args(opener: &Value) -> Result<Vec<Arg>, &'static str> {
    match opener {
        Value::Array(items) => items.borrow().iter().map(db_value_to_arg).collect(),
        Value::Nil => Ok(Vec::new()),
        other => Ok(vec![db_value_to_arg(other)?]),
    }
}

fn db_value_to_arg(value: &Value) -> Result<Arg, &'static str> {
    match value {
        Value::Nil => Ok(Arg::Nil),
        Value::Bool(value) => Ok(Arg::Bool(*value)),
        Value::Int(value) => Ok(Arg::Int(*value)),
        Value::Float(value) => Ok(Arg::Float(*value)),
        Value::Str(value) => Ok(Arg::Str(value.clone())),
        Value::Octeti(value) => Ok(Arg::Bytes(value.clone())),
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
        Value::Octeti(bytes) => bytes.clone(),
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

/// The two-entry `kind`/`path` failure record, shared by the leaf route and
/// `Runner::propagate_runtime_failure`.
///
/// `kind` is the Norma `IoFault` variant name; `path` may be empty when the
/// failure carries no path. No other entry is part of the record.
pub(crate) fn fault_record_value(kind: &str, path: &str) -> Value {
    let mut map = FxHashMap::default();
    map.insert(MapKey::Str("kind".to_owned()), Value::Str(kind.to_owned()));
    map.insert(MapKey::Str("path".to_owned()), Value::Str(path.to_owned()));
    Value::Map(Rc::new(RefCell::new(map)))
}

#[cfg(test)]
#[path = "routes_test.rs"]
mod tests;

#[cfg(test)]
#[path = "db_routes_test.rs"]
mod db_tests;
