//! Database failure facts and their ordered runtime wire representation.
//!
//! SQLite errors and owner/argument/admission refusals become `DbFault` values, then database
//! payloads inside `LeafError`. This module owns classification and encoding, not execution,
//! schema validation, or diagnostics. Missing optional facts encode as `Reply::Nil`, never as
//! omitted fields. Host text is supplemental; kind, operation, and structured context remain
//! separate. Callers may construct public fields directly, so field consistency is not enforced.
//! `crate::LeafError::database` retains this record without flattening it into generic I/O facts;
//! runtime adapters consume `to_reply` when forwarding database failures. Construction and
//! serialization have no provider effects and do not decide whether a transaction must roll back.

use crate::error::LeafError;
use crate::value::Reply;
use std::fmt;

/// Owned provider failure record used by database runtime bridges.
///
/// Constructors populate only facts available at the failure site. In particular, argument and
/// resource-lifetime faults have no SQLite result codes, and row/column facts describe admission
/// failures rather than every SQL failure. Public fields are not validated or normalized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbFault {
    /// Failure identity such as `Bind`, `Prepare`, `Busy`, `Closed`, `Transport`, or `Admission`.
    /// Provider classifications also include `Constraint`, `Open`, and the fallback `Execute`.
    /// This is not restricted to a Rust enum; direct construction can supply other strings.
    pub kind: String,
    /// Operation/route that failed; retained verbatim, normally a `db:*` name.
    pub operation: String,
    /// Database path when supplied by the caller; `None` means no source was recorded.
    pub source: Option<String>,
    /// Zero-based result row ordinal for a row-specific admission failure; otherwise `None`.
    pub row: Option<i64>,
    /// Offending column label, or `RETURNING` for returned-value admission; absent if unspecified.
    pub column: Option<String>,
    /// Required shape or value category when recorded; may be `None` even for admission failures
    /// constructed elsewhere. Constructors in this module set it for `admission`.
    pub expected: Option<String>,
    /// Observed shape or value category paired with `expected`; absent if unspecified.
    pub observed: Option<String>,
    /// Low eight bits of SQLite's result code; `None` if the error has no engine code.
    pub primary_code: Option<i64>,
    /// Complete SQLite result code, including extension bits; absent without an engine code.
    pub extended_code: Option<i64>,
    /// Supplemental human-readable provider/local text; `None` encodes a nil message.
    /// Empty text is preserved as a string and is distinct from absence; do not match host prose.
    pub message: Option<String>,
}

impl DbFault {
    /// Construct a `Bind` failure for invalid wire arguments or unsupported parameter shapes.
    ///
    /// Retains `operation` and `message` verbatim, sets no source/row/column/code facts, and
    /// performs no provider call. Callers also use it to refuse incompatible SQL result shapes.
    #[must_use]
    pub fn bind(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Bind", operation, Some(message.into()))
    }

    /// Initialize a category/operation/message record with every optional context fact absent.
    pub(crate) fn new(kind: &str, operation: &str, message: Option<String>) -> Self {
        Self {
            kind: kind.to_owned(),
            operation: operation.to_owned(),
            source: None,
            row: None,
            column: None,
            expected: None,
            observed: None,
            primary_code: None,
            extended_code: None,
            message,
        }
    }

    /// Classify a rusqlite failure, retaining text, optional source, and available engine codes.
    pub(crate) fn sqlite(operation: &str, source: Option<String>, error: &rusqlite::Error) -> Self {
        let mut fault = Self::new(sqlite_kind(error), operation, Some(error.to_string()));
        fault.source = source;
        if let Some(code) = error.sqlite_error() {
            let extended = i64::from(code.extended_code);
            fault.primary_code = Some(extended & 0xff);
            fault.extended_code = Some(extended);
        }
        fault
    }

    /// Force the `Prepare` category for compilation failures while retaining SQLite error facts.
    pub(crate) fn prepare(
        operation: &str,
        source: Option<String>,
        error: &rusqlite::Error,
    ) -> Self {
        let fault = Self::sqlite(operation, source, error);
        Self {
            kind: "Prepare".to_owned(),
            ..fault
        }
    }

    /// Describe a result-shape/value mismatch; row and column may be absent for whole-query checks.
    pub(crate) fn admission(
        operation: &str,
        row: Option<i64>,
        column: Option<String>,
        expected: &str,
        observed: &str,
        message: impl Into<String>,
    ) -> Self {
        let mut fault = Self::new("Admission", operation, Some(message.into()));
        fault.row = row;
        fault.column = column;
        fault.expected = Some(expected.to_owned());
        fault.observed = Some(observed.to_owned());
        fault
    }

    /// Refuse an operation because the owner mode or bounded command queue cannot accept it.
    pub(crate) fn busy(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Busy", operation, Some(message.into()))
    }

    /// Describe an unknown, ended, or wrong-owner resource without inventing SQLite codes.
    pub(crate) fn closed(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Closed", operation, Some(message.into()))
    }

    /// Describe thread/channel/allocation-identity exhaustion rather than SQL execution failure.
    pub(crate) fn transport(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Transport", operation, Some(message.into()))
    }

    /// Clone all facts into the ordered map consumed by database runtime bridges.
    ///
    /// Field order is `kind`, `operation`, `source`, `row`, `column`, `expected`, `observed`,
    /// `primary_code`, `extended_code`, `message`. All ten fields are present; absent optional
    /// values become `Reply::Nil`. No formatting or validation is applied to stored strings.
    #[must_use]
    pub fn to_reply(&self) -> Reply {
        Reply::Map(vec![
            ("kind".to_owned(), Reply::Str(self.kind.clone())),
            ("operation".to_owned(), Reply::Str(self.operation.clone())),
            ("source".to_owned(), optional_string(self.source.as_deref())),
            ("row".to_owned(), optional_int(self.row)),
            ("column".to_owned(), optional_string(self.column.as_deref())),
            (
                "expected".to_owned(),
                optional_string(self.expected.as_deref()),
            ),
            (
                "observed".to_owned(),
                optional_string(self.observed.as_deref()),
            ),
            ("primary_code".to_owned(), optional_int(self.primary_code)),
            ("extended_code".to_owned(), optional_int(self.extended_code)),
            (
                "message".to_owned(),
                optional_string(self.message.as_deref()),
            ),
        ])
    }
}

// Formatting is supplemental prose, not the structured wire: it omits row/column and code facts.
impl fmt::Display for DbFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} during {}", self.kind, self.operation)?;
        if let Some(source) = self.source.as_deref() {
            write!(formatter, " on {source}")?;
        }
        if let Some(message) = self.message.as_deref() {
            write!(formatter, ": {message}")?;
        }
        Ok(())
    }
}

impl std::error::Error for DbFault {}

/// Preserve the provider record in the generic leaf error container used by dispatch.
pub(crate) fn fault_error(fault: DbFault) -> LeafError {
    LeafError::database(fault)
}

/// Encode absence explicitly as nil while owning strings in the reply.
fn optional_string(value: Option<&str>) -> Reply {
    value.map_or(Reply::Nil, |value| Reply::Str(value.to_owned()))
}

/// Keep missing numeric facts distinct from a meaningful zero.
fn optional_int(value: Option<i64>) -> Reply {
    value.map_or(Reply::Nil, Reply::Int)
}

/// Prefer binding/preparation wrappers, then recognized SQLite codes; default to `Execute`.
///
/// This classification is intentionally independent of the route name. A caller that knows it
/// was compiling, rather than stepping, uses `DbFault::prepare` to override the category.
fn sqlite_kind(error: &rusqlite::Error) -> &'static str {
    match error {
        rusqlite::Error::InvalidParameterName(_) | rusqlite::Error::InvalidParameterCount(..) => {
            return "Bind";
        }
        rusqlite::Error::InvalidQuery | rusqlite::Error::MultipleStatement => return "Prepare",
        _ => {}
    }
    match error.sqlite_error_code() {
        Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked) => "Busy",
        Some(rusqlite::ErrorCode::ConstraintViolation) => "Constraint",
        Some(rusqlite::ErrorCode::CannotOpen) => "Open",
        _ => "Execute",
    }
}
