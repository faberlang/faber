//! SQLite failure classification adapters over [`faber_leaf_core::db_fault::DbFault`].

pub use faber_leaf_core::db_fault::{DbFault, fault_error};

/// Classify a rusqlite failure, retaining text, optional source, and available engine codes.
pub(crate) fn sqlite_fault(
    operation: &str,
    source: Option<String>,
    error: &rusqlite::Error,
) -> DbFault {
    let mut fault = DbFault::new(sqlite_kind(error), operation, Some(error.to_string()));
    fault.source = source;
    if let Some(code) = error.sqlite_error() {
        let extended = i64::from(code.extended_code);
        fault.primary_code = Some(extended & 0xff);
        fault.extended_code = Some(extended);
    }
    fault
}

/// Force the `Prepare` category for compilation failures while retaining SQLite error facts.
pub(crate) fn prepare_fault(
    operation: &str,
    source: Option<String>,
    error: &rusqlite::Error,
) -> DbFault {
    let fault = sqlite_fault(operation, source, error);
    DbFault {
        kind: "Prepare".to_owned(),
        ..fault
    }
}

/// Prefer binding/preparation wrappers, then recognized SQLite codes; default to `Execute`.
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
