//! Building blocks for the canonical MIR S-expression format.
//!
//! Checking the envelope does not decode or validate MIR. Consumers must not treat
//! its payload as a validated program.

use handroll::sexp::{self, Sexp, SexpError};

/// Version of the MIR S-expression envelope understood by this crate.
pub const SCHEMA_VERSION: u64 = 1;

/// Failure to read the MIR envelope, before decoding its payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvelopeError {
    /// The input is not one complete S-expression.
    Syntax(SexpError),
    /// The top-level form or its schema header has the wrong shape.
    InvalidEnvelope,
    /// The schema header names a version this reader does not understand.
    UnsupportedSchema(u64),
}

impl std::fmt::Display for EnvelopeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Syntax(error) => write!(f, "{error}"),
            Self::InvalidEnvelope => f.write_str("invalid MIR S-expression envelope"),
            Self::UnsupportedSchema(version) => write!(f, "unsupported MIR schema {version}"),
        }
    }
}

impl std::error::Error for EnvelopeError {}

/// Read the schema-gated envelope and return its as-yet unvalidated fields.
///
/// The header must be the first field of `(mir (schema 1) ...)`. The caller
/// must still check every returned field, including duplicates and unknown tags.
///
/// # Errors
/// Returns an error for malformed syntax, a missing or malformed header, or an
/// unsupported schema version.
pub fn parse_envelope(text: &str) -> Result<Vec<Sexp>, EnvelopeError> {
    let Sexp::List(mut fields) = sexp::parse(text).map_err(EnvelopeError::Syntax)? else {
        return Err(EnvelopeError::InvalidEnvelope);
    };
    if fields.len() < 2 || fields[0] != Sexp::Symbol("mir".into()) {
        return Err(EnvelopeError::InvalidEnvelope);
    }
    match &fields[1] {
        Sexp::List(header) if header.len() == 2 && header[0] == Sexp::Symbol("schema".into()) => {
            match header[1] {
                Sexp::Uint(SCHEMA_VERSION) => {}
                Sexp::Uint(version) => return Err(EnvelopeError::UnsupportedSchema(version)),
                _ => return Err(EnvelopeError::InvalidEnvelope),
            }
        }
        _ => return Err(EnvelopeError::InvalidEnvelope),
    }
    fields.drain(..2);
    Ok(fields)
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;
