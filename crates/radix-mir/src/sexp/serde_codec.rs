//! Lossless S-expression encoding of MIR node trees through their serde model.
//!
//! MIR node types already derive `Serialize`/`Deserialize`; this module maps that
//! model onto [`radix_sexp::sexp::Sexp`] without a JSON detour, so floats keep their
//! exact bits and output ordering is deterministic. Struct fields print as named
//! `(field value)` pairs sorted by name; maps print as sorted `(key value)` pairs;
//! enum variants carry an explicit `newtype`, `tuple`, or `struct` content tag.

use super::{EnvelopeError, FieldError, parse_envelope, required_fields};
use radix_sexp::sexp::Sexp;
use serde::de::{self, DeserializeOwned};
use serde::ser;

mod arena_document;
pub use arena_document::{
    ARENA_SCHEMA_VERSION, ArenaDocument, ArenaDocumentRef, decode_arena_validated,
    decode_self_contained, encode_arena_document,
};
mod bounds_check;
mod context;
mod deserialize;
mod metadata;
mod serialize;
use deserialize::{Deserializer, ReferenceBounds};
use serialize::Serializer;

// Integer atoms reached through `deserialize_any` keep the wire's signedness
// distinction, while typed integer atoms accept either spelling of one value.
// Track the atoms themselves, as child-index paths from the key root, because a
// composite key can mix both kinds. Structs and typed atom aliases are
// tracked at any depth so their wire forms do not change a key's fingerprint.
#[derive(Default)]
pub(super) struct KeyTracking {
    dynamic_integers: std::cell::RefCell<std::collections::BTreeSet<Vec<usize>>>,
    structs: std::cell::RefCell<std::collections::BTreeSet<Vec<usize>>>,
    maps: std::cell::RefCell<std::collections::BTreeSet<Vec<usize>>>,
    atoms: std::cell::RefCell<std::collections::BTreeMap<Vec<usize>, KeyFingerprint>>,
    unit_variants: std::cell::RefCell<std::collections::BTreeSet<Vec<usize>>>,
}

impl KeyTracking {
    pub(super) fn record_dynamic_integer(&self, path: &[usize]) {
        self.dynamic_integers.borrow_mut().insert(path.to_vec());
    }

    pub(super) fn record_struct(&self, path: &[usize]) {
        self.structs.borrow_mut().insert(path.to_vec());
    }

    pub(super) fn record_map(&self, path: &[usize]) {
        self.maps.borrow_mut().insert(path.to_vec());
    }

    fn record_atom(&self, path: &[usize], value: KeyFingerprint) {
        self.atoms.borrow_mut().insert(path.to_vec(), value);
    }

    pub(super) fn record_unit_variant(&self, path: &[usize]) {
        self.unit_variants.borrow_mut().insert(path.to_vec());
    }

    fn is_dynamic_integer(&self, path: &[usize]) -> bool {
        self.dynamic_integers.borrow().contains(path)
    }

    fn is_struct(&self, path: &[usize]) -> bool {
        self.structs.borrow().contains(path)
    }
}

fn child_path(path: &[usize], index: usize) -> Vec<usize> {
    let mut next = Vec::with_capacity(path.len() + 1);
    next.extend_from_slice(path);
    next.push(index);
    next
}

// Fingerprints catch identical wire keys and common decoded atom aliases, and
// sort struct field lists at every depth. They cannot model arbitrary custom
// Deserialize/Eq implementations, so they are not a general decoded-key
// uniqueness proof.
#[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
enum KeyFingerprint {
    List(Vec<Self>),
    Symbol(String),
    String(String),
    Integer(i128),
    Unsigned(u64),
    Float(u64),
    Bool(bool),
    ShortBool(bool),
    Nil,
    UnitStruct,
}

impl KeyFingerprint {
    // Serialized keys carry no decode context, so no atom is dynamic.
    fn wire_key(value: &Sexp) -> Self {
        Self::new(value, None, &[], false)
    }

    fn map_key(value: &Sexp, tracking: &KeyTracking, prefix: &[usize]) -> Self {
        let mut entries = match Self::new(value, Some(tracking), prefix, true) {
            Self::List(entries) => entries,
            other => return other,
        };
        entries.sort();
        Self::List(entries)
    }

    fn struct_key(value: &Sexp, tracking: &KeyTracking, prefix: &[usize], variant: bool) -> Self {
        if variant {
            if let Some((name, tag, fields)) = Self::variant_struct_parts(value) {
                return Self::List(vec![
                    Self::new(name, Some(tracking), &child_path(prefix, 0), true),
                    Self::List(vec![
                        Self::new(
                            tag,
                            Some(tracking),
                            &child_path(&child_path(prefix, 1), 0),
                            true,
                        ),
                        Self::sorted_fields(
                            fields,
                            tracking,
                            &child_path(&child_path(prefix, 1), 1),
                        ),
                    ]),
                ]);
            }
        } else if let Sexp::List(fields) = value {
            return Self::sorted_fields(fields, tracking, prefix);
        }
        Self::new(value, Some(tracking), prefix, true)
    }

    // `(Variant (struct ((name value) ...)))`: the variant name, content tag, and fields.
    fn variant_struct_parts(value: &Sexp) -> Option<(&Sexp, &Sexp, &[Sexp])> {
        let Sexp::List(outer) = value else {
            return None;
        };
        let [name, Sexp::List(tagged)] = outer.as_slice() else {
            return None;
        };
        let [tag, Sexp::List(fields)] = tagged.as_slice() else {
            return None;
        };
        Some((name, tag, fields))
    }

    fn sorted_fields(fields: &[Sexp], tracking: &KeyTracking, prefix: &[usize]) -> Self {
        let mut entries = fields
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let path = child_path(prefix, index);
                (
                    Self::field_name(field),
                    Self::new(field, Some(tracking), &path, true),
                )
            })
            .collect::<Vec<_>>();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Self::List(entries.into_iter().map(|(_, entry)| entry).collect())
    }

    fn field_name(field: &Sexp) -> String {
        match field {
            Sexp::List(parts) => match parts.first() {
                Some(Sexp::Symbol(name)) => name.clone(),
                _ => String::new(),
            },
            _ => String::new(),
        }
    }

    // `tracking` is absent outside decoding, where no atom is normalized.
    fn new(value: &Sexp, tracking: Option<&KeyTracking>, path: &[usize], decoding: bool) -> Self {
        if let Some(atom) = tracking.and_then(|tracking| tracking.atoms.borrow().get(path).cloned())
        {
            return atom;
        }
        if tracking.is_some_and(|tracking| tracking.unit_variants.borrow().contains(path)) {
            if let Sexp::List(items) = value {
                if let Some(name) = items.first() {
                    return Self::new(name, tracking, &child_path(path, 0), decoding);
                }
            }
        }
        match value {
            Sexp::List(items) => {
                let mut entries = items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| {
                        (
                            Self::field_name(item),
                            Self::new(item, tracking, &child_path(path, index), decoding),
                        )
                    })
                    .collect::<Vec<_>>();
                if tracking.is_some_and(|tracking| tracking.is_struct(path)) {
                    entries.sort_by(|a, b| a.0.cmp(&b.0));
                } else if tracking.is_some_and(|tracking| tracking.maps.borrow().contains(path)) {
                    entries.sort_by(|a, b| a.1.cmp(&b.1));
                }
                Self::List(entries.into_iter().map(|(_, entry)| entry).collect())
            }
            Sexp::Symbol(value) if decoding => Self::String(value.clone()),
            Sexp::Symbol(value) => Self::Symbol(value.clone()),
            Sexp::Str(value) => Self::String(value.clone()),
            Sexp::Int(value) => Self::Integer(*value),
            Sexp::Uint(value) => match tracking {
                Some(tracking) if tracking.is_dynamic_integer(path) => Self::Unsigned(*value),
                Some(_) => Self::Integer(i128::from(*value)),
                None => Self::Unsigned(*value),
            },
            Sexp::Float(value) => Self::Float(value.to_bits()),
            Sexp::Bool(value) => Self::Bool(*value),
            Sexp::ShortBool(value) if decoding => Self::Bool(*value),
            Sexp::ShortBool(value) => Self::ShortBool(*value),
            Sexp::Nil => Self::Nil,
        }
    }
}

// Serde variant indices let this codec keep its wire vocabulary separate from
// the historical labels shared by the other serializers.
const VARIANT_NAMES: &[(&str, u32, &str)] = &[
    ("MirParamMode", 1, "Ref"),
    ("MirParamMode", 2, "MutRef"),
    ("MirParamMode", 3, "Move"),
    ("MirConstant", 8, "Bytes"),
    ("MirIntrinsic", 10, "ChannelOpen"),
    ("MirIntrinsic", 11, "ChannelSetOpener"),
    ("MirIntrinsic", 12, "Channel"),
    ("MirIntrinsic", 14, "Suspend"),
    ("MirIntrinsic", 21, "ThreadReduce"),
    ("MirIntrinsic", 26, "TensorEdgePolicy"),
    ("MirVectorOp", 10, "Create"),
    (stringify!(MirSermoOp), 0, "SendView"),
    (stringify!(MirSermoOp), 1, "ReceiveView"),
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
/// Returns [`CodecError`] when the serde model uses a form this codec cannot carry,
/// including maps with duplicate wire keys.
pub fn to_sexp<T: serde::Serialize + ?Sized>(value: &T) -> Result<Sexp, CodecError> {
    value.serialize(Serializer)
}

/// Decode a MIR value from an S-expression tree produced by [`to_sexp`].
///
/// # Errors
/// Returns [`CodecError`] for a wrong node kind, arity, tag, atom range, or
/// repeated wire keys and recognized equivalent atom spellings.
pub fn from_sexp<T: DeserializeOwned>(value: Sexp) -> Result<T, CodecError> {
    T::deserialize(Deserializer {
        value,
        bounds: None,
        dynamic_integer: None,
        root_struct: None,
        path: Vec::new(),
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
/// layout, interner, and metadata that the program's IDs refer to. Program type,
/// index and layout IDs are bounded before validation; type and index cycles
/// are rejected before validation; symbol IDs are bounded
/// when the context supplies an interner. Schema, signature, and closure metadata
/// are also checked for out-of-range references. Bounds do not prove arena identity.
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
    decode_validated_inner(text, context, false)
}

fn decode_validated_inner<'a>(
    text: &str,
    context: crate::MirValidationContext<'a>,
    require_symbols: bool,
) -> Result<crate::ValidatedMir<'a>, ValidatedDocumentError> {
    let fields = parse_envelope(text).map_err(DocumentError::Envelope)?;
    let mut program = required_fields(&fields, &["program"]).map_err(DocumentError::Fields)?;
    let values = program.remove(0);
    let [value] = values else {
        return Err(DocumentError::ProgramArity(values.len()).into());
    };
    let bounds = ReferenceBounds {
        type_count: context.types.type_count(),
        index_count: context.types.index_count(),
        layout_count: context.layouts.layout_count(),
        symbol_count: context
            .interner
            .as_interner()
            .map(|interner| interner.strings().len())
            .or(require_symbols.then_some(0)),
    };
    let program = serde::Deserialize::deserialize(Deserializer {
        value: value.clone(),
        dynamic_integer: None,
        root_struct: None,
        bounds: Some(bounds),
        path: Vec::new(),
    })
    .map_err(DocumentError::Codec)?;
    context::check_arena(context.types.as_table(), bounds).map_err(DocumentError::Codec)?;
    validate_decoded_program_after_arena_check(program, context, bounds)
}

fn validate_decoded_program_after_arena_check<'a>(
    program: crate::MirProgram,
    context: crate::MirValidationContext<'a>,
    bounds: ReferenceBounds,
) -> Result<crate::ValidatedMir<'a>, ValidatedDocumentError> {
    context::check_metadata(&context, bounds).map_err(DocumentError::Codec)?;
    if let Some(id) = context.layouts.invalid_type_reference(bounds.type_count) {
        return Err(DocumentError::Codec(CodecError {
            message: format!(
                "layout references type ID {} out of range (type count {})",
                id.0, bounds.type_count
            ),
        })
        .into());
    }
    crate::ValidatedMir::new(program, context).map_err(ValidatedDocumentError::Validation)
}

#[cfg(test)]
#[path = "serde_codec/integrity_test.rs"]
mod integrity_test;

#[cfg(test)]
#[path = "serde_codec_test.rs"]
mod tests;
