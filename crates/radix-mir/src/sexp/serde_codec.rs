//! Lossless S-expression encoding of MIR node trees through their serde model.
//!
//! MIR node types already derive `Serialize`/`Deserialize`; this module maps that
//! model onto [`handroll::sexp::Sexp`] without a JSON detour, so floats keep their
//! exact bits and output ordering is deterministic. Struct fields print as named
//! `(field value)` pairs sorted by name; maps print as sorted `(key value)` pairs;
//! enum variants carry an explicit `newtype`, `tuple`, or `struct` content tag.

use super::{EnvelopeError, FieldError, parse_envelope, required_fields};
use handroll::sexp::Sexp;
use serde::de::{self, DeserializeOwned};
use serde::ser;

mod deserialize;
mod serialize;
use deserialize::Deserializer;
use serialize::Serializer;

// Serde variant indices let this codec keep its wire vocabulary separate from
// the historical labels shared by the other serializers.
const VARIANT_NAMES: &[(&str, u32, &str)] = &[
    ("MirParamMode", 1, "Ref"),
    ("MirParamMode", 2, "MutRef"),
    ("MirParamMode", 3, "Move"),
    ("MirConstant", 8, "Bytes"),
    ("MirIntrinsic", 11, "ChannelOpen"),
    ("MirIntrinsic", 12, "ChannelSetOpener"),
    ("MirIntrinsic", 13, "Channel"),
    ("MirIntrinsic", 16, "Suspend"),
    ("MirIntrinsic", 23, "ThreadReduce"),
    ("MirIntrinsic", 28, "TensorEdgePolicy"),
    ("MirVectorOp", 10, "Create"),
    (stringify!(MirSermoOp), 0, "SendView"),
    (stringify!(MirSermoOp), 1, "ReceiveView"),
    ("MirDiagnosticKind", 0, "Print"),
    ("MirDiagnosticKind", 1, "Debug"),
    ("MirDiagnosticKind", 2, "Warn"),
    ("MirDiagnosticKind", 3, "Write"),
    ("PredicateValue", 0, "Int"),
    ("PredicateValue", 1, "String"),
    ("PredicateValue", 2, "Bool"),
    ("PredicateValue", 3, "Instant"),
    ("PredicateValue", 4, "Float"),
];

fn wire_variant<'a>(name: &str, index: u32, variant: &'a str) -> &'a str {
    VARIANT_NAMES
        .iter()
        .find_map(|&(ty, i, wire)| (ty == name && i == index).then_some(wire))
        .unwrap_or(variant)
}

/// Failure to encode or decode the MIR S-expression payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError {
    /// What the codec expected or refused.
    pub message: String,
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CodecError {}

impl ser::Error for CodecError {
    fn custom<T: std::fmt::Display>(error: T) -> Self {
        Self {
            message: error.to_string(),
        }
    }
}

impl de::Error for CodecError {
    fn custom<T: std::fmt::Display>(error: T) -> Self {
        Self {
            message: error.to_string(),
        }
    }
}

/// Encode any serializable MIR value into an S-expression tree.
///
/// # Errors
/// Returns [`CodecError`] when the serde model uses a form this codec cannot carry
/// (for example a map with duplicate or non-orderable keys is still carried, but a
/// custom serializer failure is reported).
pub fn to_sexp<T: serde::Serialize + ?Sized>(value: &T) -> Result<Sexp, CodecError> {
    value.serialize(Serializer)
}

/// Decode a MIR value from an S-expression tree produced by [`to_sexp`].
///
/// # Errors
/// Returns [`CodecError`] for a wrong node kind, arity, tag, or atom range.
pub fn from_sexp<T: DeserializeOwned>(value: Sexp) -> Result<T, CodecError> {
    T::deserialize(Deserializer {
        value,
        type_count: None,
    })
}

/// Encode a complete MIR document as `(mir (schema 2) (program ...))`.
///
/// # Errors
/// Returns [`CodecError`] when the program's serde model cannot be carried.
pub fn encode_document(program: &crate::MirProgram) -> Result<String, CodecError> {
    let program = to_sexp(program)?;
    Ok(Sexp::List(vec![
        Sexp::Symbol("mir".into()),
        Sexp::List(vec![
            Sexp::Symbol("schema".into()),
            Sexp::Uint(super::SCHEMA_VERSION),
        ]),
        Sexp::List(vec![Sexp::Symbol("program".into()), program]),
    ])
    .to_string_pretty())
}

/// Read a MIR document produced by [`encode_document`] and return its program.
///
/// This checks the envelope, field set, and node shapes only; the caller still
/// validates the returned program against its companion type and layout tables.
///
/// # Errors
/// Returns [`DocumentError`] for a bad envelope, field set, or node shape.
pub fn decode_document(text: &str) -> Result<crate::MirProgram, DocumentError> {
    let fields = parse_envelope(text).map_err(DocumentError::Envelope)?;
    let mut program = required_fields(&fields, &["program"]).map_err(DocumentError::Fields)?;
    let values = program.remove(0);
    let [value] = values else {
        return Err(DocumentError::ProgramArity(values.len()));
    };
    from_sexp(value.clone()).map_err(DocumentError::Codec)
}

/// Why a MIR document could not be read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocumentError {
    /// The envelope or schema header is malformed.
    Envelope(EnvelopeError),
    /// The top-level fields are malformed, duplicated, unknown, or missing.
    Fields(FieldError),
    /// `(program ...)` does not carry exactly one payload node.
    ProgramArity(usize),
    /// The program payload is not a well-shaped MIR node tree.
    Codec(CodecError),
}

impl std::fmt::Display for DocumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Envelope(error) => write!(f, "{error}"),
            Self::Fields(error) => write!(f, "{error}"),
            Self::ProgramArity(arity) => write!(f, "program field carries {arity} payloads"),
            Self::Codec(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for DocumentError {}

/// Why a decoded MIR document did not become a validation proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedDocumentError {
    /// The document or its program payload is malformed.
    Document(DocumentError),
    /// The decoded program failed structural MIR validation.
    Validation(Vec<crate::MirValidationError>),
}

impl std::fmt::Display for ValidatedDocumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Document(error) => write!(f, "{error}"),
            Self::Validation(errors) => {
                let first = errors.first().map_or("none", |error| error.issue.as_str());
                write!(f, "{} MIR validation error(s); first {first}", errors.len())
            }
        }
    }
}

impl std::error::Error for ValidatedDocumentError {}

impl From<DocumentError> for ValidatedDocumentError {
    fn from(error: DocumentError) -> Self {
        Self::Document(error)
    }
}

/// Decode a MIR document and validate it against `context` before returning a proof token.
///
/// The document carries the program only; the caller supplies the companion type,
/// layout, interner, and metadata that the program's IDs refer to.
///
/// # Errors
/// Returns a malformed-document error before validation, or the accumulated
/// structural MIR errors when the decoded program does not validate.
///
/// # Panics
/// Has the panic conditions of [`crate::ValidatedMir::new`].
pub fn decode_validated<'a>(
    text: &str,
    context: crate::MirValidationContext<'a>,
) -> Result<crate::ValidatedMir<'a>, ValidatedDocumentError> {
    let fields = parse_envelope(text).map_err(DocumentError::Envelope)?;
    let mut program = required_fields(&fields, &["program"]).map_err(DocumentError::Fields)?;
    let values = program.remove(0);
    let [value] = values else {
        return Err(DocumentError::ProgramArity(values.len()).into());
    };
    let program = serde::Deserialize::deserialize(Deserializer {
        value: value.clone(),
        type_count: Some(context.types.type_count()),
    })
    .map_err(DocumentError::Codec)?;
    crate::ValidatedMir::new(program, context).map_err(ValidatedDocumentError::Validation)
}

#[cfg(test)]
#[path = "serde_codec_test.rs"]
mod tests;
