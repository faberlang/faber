//! SQLite fault identity and wire encoding.

use crate::error::LeafError;
use crate::value::Reply;
use std::fmt;

/// Structured SQLite failure facts.  `primary_code` is the low eight bits of
/// SQLite's result code; `extended_code` is the complete result code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbFault {
    pub kind: String,
    pub operation: String,
    pub source: Option<String>,
    pub row: Option<i64>,
    pub column: Option<String>,
    pub expected: Option<String>,
    pub observed: Option<String>,
    pub primary_code: Option<i64>,
    pub extended_code: Option<i64>,
    pub message: Option<String>,
}

impl DbFault {
    /// Construct a binding or argument failure before SQLite is called.
    #[must_use]
    pub fn bind(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Bind", operation, Some(message.into()))
    }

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

    pub(crate) fn busy(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Busy", operation, Some(message.into()))
    }

    pub(crate) fn closed(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Closed", operation, Some(message.into()))
    }

    pub(crate) fn transport(operation: &str, message: impl Into<String>) -> Self {
        Self::new("Transport", operation, Some(message.into()))
    }

    /// Return the ordered structured fault record crossing into Faber.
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

pub(crate) fn fault_error(fault: DbFault) -> LeafError {
    LeafError::database(fault)
}

fn optional_string(value: Option<&str>) -> Reply {
    value.map_or(Reply::Nil, |value| Reply::Str(value.to_owned()))
}

fn optional_int(value: Option<i64>) -> Reply {
    value.map_or(Reply::Nil, Reply::Int)
}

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
