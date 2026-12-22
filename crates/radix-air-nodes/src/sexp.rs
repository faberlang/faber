//! Building blocks for the canonical AIR S-expression format.
//!
//! Checking the envelope does not decode or validate AIR. Consumers must not
//! treat its payload as a validated program. The [`types`] submodule owns the
//! schema-1 `(types …)` body; [`expr`] owns scalar, aggregate, call, and tensor
//! expression payloads; [`origins`] owns the provenance table and companion
//! links; [`functions`] owns signatures, bindings, and nested control flow;
//! [`document`] composes those sections into the validated encode → parse →
//! decode → validate path. This module also owns the schema-1 gate,
//! named-section matching, and canonical document assembly.
//!
//! Follows the MIR envelope precedent in `radix-mir::sexp`: head + `(schema N)`
//! first, then fail-closed named fields via [`required_fields`].

use radix_sexp::sexp::{self, Sexp, SexpError};

#[path = "sexp_document.rs"]
pub mod document;
#[path = "sexp_expr.rs"]
pub mod expr;
#[path = "sexp_functions.rs"]
pub mod functions;
#[path = "sexp_origins.rs"]
pub mod origins;
#[path = "sexp_types.rs"]
pub mod types;

pub use document::{
    AirDocument, DocumentCodecError, air_expr_variant_inventory, air_expr_variant_name,
    collect_expr_variant_names, decode_document, decode_document_validated, diagnose_envelope,
    document_from_program, encode_document, round_trip_document, validate_document,
};
pub use expr::{ExprCodecError, decode_expr, encode_expr};
pub use functions::{
    FunctionCodecError, decode_functions, encode_functions, validate_function_scopes,
};
pub use origins::{
    AirOriginEntry, OriginCodecError, OriginTableBuilder, collect_origins, decode_companions,
    decode_origins, encode_companions, encode_origins, validate_companions, validate_origins,
};
pub use types::{
    AirType, FloatEndpoint, MaterializedTypes, TypeCodecError, TypeElement, decode_types,
    encode_types, materialize_types, project_types, project_types_with_names,
};

/// Version of the AIR S-expression envelope understood by this crate.
pub const SCHEMA_VERSION: u64 = 1;

/// Schema-1 top-level section heads in **canonical emit order**.
///
/// Decoders accept these heads in any order of distinct names; encoders always
/// write this order (see [`assemble_document`]).
pub const DOCUMENT_SECTIONS: [&str; 4] = ["types", "origins", "functions", "companions"];

/// Failure to read the AIR envelope, before decoding its payload.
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
            Self::InvalidEnvelope => f.write_str("invalid AIR S-expression envelope"),
            Self::UnsupportedSchema(version) => write!(f, "unsupported AIR schema {version}"),
        }
    }
}

impl std::error::Error for EnvelopeError {}

/// Read the schema-gated envelope and return its as-yet unvalidated fields.
///
/// The header must be the first field of `(air (schema 1) ...)`. The caller
/// must still check every returned field, including duplicates and unknown tags
/// (typically via [`required_fields`] with [`DOCUMENT_SECTIONS`]).
///
/// # Errors
/// Returns an error for malformed syntax, a missing or malformed header, or an
/// unsupported schema version.
pub fn parse_envelope(text: &str) -> Result<Vec<Sexp>, EnvelopeError> {
    let Sexp::List(mut fields) = sexp::parse(text).map_err(EnvelopeError::Syntax)? else {
        return Err(EnvelopeError::InvalidEnvelope);
    };
    if fields.len() < 2 || fields[0] != Sexp::Symbol("air".into()) {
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

/// A malformed set of named fields in an AIR S-expression form.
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
            Self::InvalidField { index } => write!(f, "invalid AIR field at index {index}"),
            Self::UnknownField { name } => write!(f, "unknown AIR field {name}"),
            Self::DuplicateField { name } => write!(f, "duplicate AIR field {name}"),
            Self::MissingField { name } => write!(f, "missing AIR field {name}"),
        }
    }
}

impl std::error::Error for FieldError {}

/// Match required named fields, rejecting unknown, duplicate, and malformed forms.
///
/// Returns each field's arguments in the order given by `required`, independent of
/// input order. This checks only field names and presence, not argument shapes or
/// AIR validity. `required` must contain distinct names.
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

/// Parse schema-1 document sections into [`DOCUMENT_SECTIONS`] order.
///
/// Envelope success plus section matching still does not decode section bodies
/// or validate AIR.
///
/// # Errors
/// Returns [`EnvelopeError`] for syntax/schema failures, or [`FieldError`] for
/// unknown, duplicate, missing, or malformed section heads.
pub fn parse_document_sections(text: &str) -> Result<Vec<Vec<Sexp>>, DocumentError> {
    let fields = parse_envelope(text).map_err(DocumentError::Envelope)?;
    let matched = required_fields(&fields, &DOCUMENT_SECTIONS).map_err(DocumentError::Field)?;
    Ok(matched.into_iter().map(<[Sexp]>::to_vec).collect())
}

/// Failure while reading a complete schema-1 AIR document's sections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocumentError {
    /// Schema or syntax gate failed.
    Envelope(EnvelopeError),
    /// Named-section matching failed.
    Field(FieldError),
}

impl std::fmt::Display for DocumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Envelope(error) => write!(f, "{error}"),
            Self::Field(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for DocumentError {}

/// Build a schema-1 `(air …)` document with sections in canonical emit order.
///
/// `section_bodies[i]` is the payload *inside* [`DOCUMENT_SECTIONS`]`[i]` (after
/// the section head). Bodies are opaque here — later codecs own their shape.
pub fn assemble_document(section_bodies: [&[Sexp]; 4]) -> Sexp {
    let mut fields = Vec::with_capacity(2 + DOCUMENT_SECTIONS.len());
    fields.push(Sexp::Symbol("air".into()));
    fields.push(Sexp::List(vec![
        Sexp::Symbol("schema".into()),
        Sexp::Uint(SCHEMA_VERSION),
    ]));
    for (name, body) in DOCUMENT_SECTIONS.iter().zip(section_bodies.iter()) {
        let mut section = Vec::with_capacity(1 + body.len());
        section.push(Sexp::Symbol((*name).into()));
        section.extend_from_slice(body);
        fields.push(Sexp::List(section));
    }
    Sexp::List(fields)
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;
