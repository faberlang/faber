//! Error type and validation helpers for the `FCH1` corpus mesh wire protocol.

use std::fmt;

/// Matches `faber_channel_wire::protocol::MAX_PAYLOAD_BYTES`.
pub const MAX_WIRE_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Matches `faber_channel_wire::protocol::MAX_ROUTE_BYTES`.
pub const MAX_ROUTE_BYTES: usize = 4096;

/// Validation or codec error on `FCH1` corpus mesh messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    UnsupportedVersion {
        expected: u32,
        actual: u32,
    },
    EmptyField(&'static str),
    InvalidWorkerId {
        value: String,
        reason: &'static str,
    },
    InvalidRoute {
        route: String,
        reason: &'static str,
    },
    PayloadTooLarge {
        field: &'static str,
        actual: usize,
        limit: usize,
    },
    InvalidShape(&'static str),
    MissingField {
        message: &'static str,
        field: &'static str,
    },
    UnexpectedType {
        field: &'static str,
        expected: &'static str,
    },
    InvalidEnum {
        field: &'static str,
        value: String,
    },
    IntegerOutOfRange {
        field: &'static str,
        value: i64,
    },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion { expected, actual } => {
                write!(f, "unsupported version {actual} (expected {expected})")
            }
            Self::EmptyField(field) => write!(f, "field `{field}` must not be empty"),
            Self::InvalidWorkerId { value, reason } => {
                write!(f, "invalid worker_id `{value}`: {reason}")
            }
            Self::InvalidRoute { route, reason } => write!(f, "invalid route `{route}`: {reason}"),
            Self::PayloadTooLarge {
                field,
                actual,
                limit,
            } => write!(f, "`{field}` exceeds limit ({actual} > {limit})"),
            Self::InvalidShape(msg) => write!(f, "invalid {msg} shape"),
            Self::MissingField { message, field } => write!(f, "missing `{field}` in {message}"),
            Self::UnexpectedType { field, expected } => write!(f, "`{field}` expected {expected}"),
            Self::InvalidEnum { field, value } => write!(f, "invalid `{value}` for `{field}`"),
            Self::IntegerOutOfRange { field, value } => {
                write!(f, "{value} out of range for `{field}`")
            }
        }
    }
}

impl std::error::Error for ProtocolError {}

pub(crate) fn unexpected(field: &'static str, expected: &'static str) -> ProtocolError {
    ProtocolError::UnexpectedType { field, expected }
}

pub(crate) fn out_of_range(field: &'static str, value: i64) -> ProtocolError {
    ProtocolError::IntegerOutOfRange { field, value }
}

pub(crate) fn non_empty(f: &'static str, v: &str) -> Result<(), ProtocolError> {
    if v.is_empty() {
        Err(ProtocolError::EmptyField(f))
    } else {
        Ok(())
    }
}

pub(crate) fn require_pos(f: &'static str, v: u64) -> Result<(), ProtocolError> {
    if v == 0 {
        Err(out_of_range(f, 0))
    } else {
        Ok(())
    }
}

pub(crate) fn check_len(field: &'static str, actual: usize) -> Result<(), ProtocolError> {
    if actual > MAX_WIRE_PAYLOAD_BYTES {
        Err(ProtocolError::PayloadTooLarge {
            field,
            actual,
            limit: MAX_WIRE_PAYLOAD_BYTES,
        })
    } else {
        Ok(())
    }
}
