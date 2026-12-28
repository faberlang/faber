//! Lossless value conversion between `faber_leaf::{Arg, Reply}` and
//! `faber_channel_wire::Value`.

use crate::value::{Arg, Reply};
use faber_channel_wire::Value;

/// Convert a native leaf [`Arg`] into a wire [`Value`] losslessly (including nested maps and floats).
pub(crate) fn arg_to_value(arg: &Arg) -> Value {
    match arg {
        Arg::Nil => Value::Nil,
        Arg::Bool(v) => Value::Bool(*v),
        Arg::Int(v) => Value::Int(*v),
        Arg::Float(v) => Value::Float(*v),
        Arg::Str(s) => Value::Str(s.clone()),
        Arg::Bytes(b) => Value::Bytes(b.clone()),
        Arg::Strs(items) => Value::List(items.iter().cloned().map(Value::Str).collect()),
        Arg::Map(rows) => Value::Map(
            rows.iter()
                .map(|(k, v)| (k.clone(), arg_to_value(v)))
                .collect(),
        ),
        Arg::List(items) => Value::List(items.iter().map(arg_to_value).collect()),
    }
}

/// Convert a wire [`Value`] into a native leaf [`Reply`] losslessly.
pub(crate) fn value_to_reply(val: Value) -> Reply {
    match val {
        Value::Nil => Reply::Nil,
        Value::Bool(v) => Reply::Bool(v),
        Value::Int(v) => Reply::Int(v),
        Value::Float(v) => Reply::Float(v),
        Value::Str(s) => Reply::Str(s),
        Value::Bytes(b) => Reply::Bytes(b),
        Value::List(items) => Reply::List(items.into_iter().map(value_to_reply).collect()),
        Value::Map(rows) => Reply::Map(
            rows.into_iter()
                .map(|(k, v)| (k, value_to_reply(v)))
                .collect(),
        ),
    }
}

/// Flatten a single `Arg::Strs` when every positional opener argument happened to be a string.
pub(crate) fn unpack_args(opener: &[Arg]) -> Vec<Arg> {
    if let [Arg::Strs(items)] = opener {
        return items.iter().cloned().map(Arg::Str).collect();
    }
    opener.to_vec()
}
