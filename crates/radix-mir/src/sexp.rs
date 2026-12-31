//! Building blocks for the canonical MIR S-expression format.
//!
//! Checking the envelope does not decode or validate MIR. Consumers must not treat
//! its payload as a validated program.

use radix_sexp::sexp::{self, Sexp, SexpError};

pub mod serde_codec;

/// Version of the MIR S-expression envelope understood by this crate.
pub const SCHEMA_VERSION: u64 = radix_mir_core::MIR_SEXP_SCHEMA_VERSION;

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
/// The header must be the first field of `(mir (schema 2) ...)`. The caller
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

/// A malformed set of named fields in a MIR S-expression form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldError {
    /// A field is not a nonempty list headed by a symbol.
    InvalidField { index: usize },
    /// The form contains a field not declared by its schema.
    UnknownField { name: String },
    /// A field occurs more than once.
    DuplicateField { name: String },
    /// A required field is absent.
    MissingField { name: String },
}

impl std::fmt::Display for FieldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidField { index } => write!(f, "invalid MIR field at index {index}"),
            Self::UnknownField { name } => write!(f, "unknown MIR field {name}"),
            Self::DuplicateField { name } => write!(f, "duplicate MIR field {name}"),
            Self::MissingField { name } => write!(f, "missing MIR field {name}"),
        }
    }
}

impl std::error::Error for FieldError {}

/// Match required named fields, rejecting unknown, duplicate, and malformed forms.
///
/// Returns each field's arguments in the order given by `required`, independent of
/// input order. This checks only field names and presence, not argument shapes or
/// MIR validity. `required` must contain distinct names.
///
/// # Errors
/// Returns a structured error for a malformed, unknown, duplicate, or missing field.
pub fn required_fields<'a>(
    fields: &'a [Sexp],
    required: &[&str],
) -> Result<Vec<&'a [Sexp]>, FieldError> {
    let mut matched = vec![None; required.len()];
    for (index, field) in fields.iter().enumerate() {
        let Sexp::List(parts) = field else {
            return Err(FieldError::InvalidField { index });
        };
        let Some(Sexp::Symbol(name)) = parts.first() else {
            return Err(FieldError::InvalidField { index });
        };
        let Some(position) = required.iter().position(|expected| *expected == name) else {
            return Err(FieldError::UnknownField { name: name.clone() });
        };
        if matched[position].replace(&parts[1..]).is_some() {
            return Err(FieldError::DuplicateField { name: name.clone() });
        }
    }
    matched
        .into_iter()
        .zip(required)
        .map(|(value, name)| {
            value.ok_or_else(|| FieldError::MissingField {
                name: (*name).to_owned(),
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;
