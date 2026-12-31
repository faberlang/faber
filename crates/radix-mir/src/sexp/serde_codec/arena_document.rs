//! Schema 5 transports type, symbol and layout arenas alongside the program.

use super::{CodecError, DocumentError, ValidatedDocumentError, from_sexp, to_sexp};
use radix_sexp::sexp::Sexp;

/// Schema of MIR documents that embed the validation arenas.
pub const ARENA_SCHEMA_VERSION: u64 = radix_mir_core::MIR_ARENA_SCHEMA_VERSION;

/// Borrowed schema-5 MIR document snapshot suitable for direct binary serde encoding
/// (such as `postcard`) without going through an S-expression intermediate representation.
#[derive(serde::Serialize)]
pub struct ArenaDocumentRef<'a> {
    schema_version: u64,
    program: &'a crate::MirProgram,
    types: radix_types::TypeTableSnapshot,
    layouts: crate::layout::MirLayoutSnapshot,
    metadata: super::metadata::Metadata,
    symbols: Option<&'a [String]>,
}

impl<'a> ArenaDocumentRef<'a> {
    /// Capture a validated program and its arenas/metadata for direct serde encoding.
    pub fn capture(
        program: &'a crate::MirProgram,
        context: &'a crate::MirValidationContext<'_>,
    ) -> Self {
        Self {
            schema_version: ARENA_SCHEMA_VERSION,
            program,
            types: context.types.snapshot(),
            layouts: context.layouts.snapshot(),
            metadata: super::metadata::Metadata::capture(context),
            symbols: context.interner.as_interner().map(|i| i.strings()),
        }
    }
}

/// Owned schema-5 MIR document snapshot suitable for direct binary serde decoding
/// (such as `postcard`) followed by full structural validation.
#[derive(serde::Deserialize)]
pub struct ArenaDocument {
    schema_version: u64,
    program: crate::MirProgram,
    types: radix_types::TypeTableSnapshot,
    layouts: crate::layout::MirLayoutSnapshot,
    metadata: super::metadata::Metadata,
    symbols: Option<Vec<String>>,
}

impl ArenaDocument {
    /// Validate arenas, symbols, metadata, reference bounds, and MIR structure,
    /// returning a self-contained [`crate::ValidatedMir`].
    ///
    /// # Errors
    /// Returns an error for unsupported schema version, duplicate symbols, malformed
    /// arenas/metadata, out-of-range references, or invalid MIR.
    ///
    /// # Panics
    /// Has the panic conditions of [`crate::ValidatedMir::new`].
    pub fn into_validated_mir(
        self,
    ) -> Result<crate::ValidatedMir<'static>, ValidatedDocumentError> {
        if self.schema_version != ARENA_SCHEMA_VERSION {
            return Err(
                DocumentError::Envelope(super::super::EnvelopeError::UnsupportedSchema(
                    self.schema_version,
                ))
                .into(),
            );
        }
        if let Some(strings) = &self.symbols {
            let unique: std::collections::HashSet<_> = strings.iter().collect();
            if unique.len() != strings.len() {
                return Err(DocumentError::Codec(CodecError {
                    message: "duplicate symbol string".into(),
                })
                .into());
            }
        }
        let mut types = radix_types::TypeTable::from_snapshot(self.types)
            .map_err(|message| DocumentError::Codec(CodecError { message }))?;
        let bounds = super::ReferenceBounds {
            type_count: types.type_count(),
            index_count: types.index_count(),
            layout_count: 0,
            symbol_count: self.symbols.as_ref().map(Vec::len).or(Some(0)),
        };
        super::context::check_arena(&types, bounds).map_err(DocumentError::Codec)?;
        let restored_layouts = crate::MirLayoutTable::from_snapshot(&types, self.layouts)
            .map_err(|message| DocumentError::Codec(CodecError { message }))?;
        let bounds = super::ReferenceBounds {
            layout_count: restored_layouts.layout_count(),
            ..bounds
        };
        self.metadata.validate().map_err(DocumentError::Codec)?;
        self.metadata.restore_types(&mut types);
        let mut context = crate::MirValidationContext::new_owned(types, restored_layouts);
        self.metadata.apply(&mut context);
        context.interner = match self.symbols {
            Some(strings) => crate::MirInterner::Owned(std::sync::Arc::new(
                radix_lexer::Interner::from_strings(strings),
            )),
            None => crate::MirInterner::Absent,
        };
        super::bounds_check::check_bounds(&self.program, bounds).map_err(DocumentError::Codec)?;
        super::validate_decoded_program_after_arena_check(self.program, context, bounds)
    }
}

/// Encode a program with its arenas and validation metadata.
///
/// # Errors
/// Returns an error if a value cannot be encoded.
pub fn encode_arena_document(
    program: &crate::MirProgram,
    context: &crate::MirValidationContext<'_>,
) -> Result<String, CodecError> {
    Ok(Sexp::List(vec![
        Sexp::Symbol("mir".into()),
        Sexp::List(vec![
            Sexp::Symbol("schema".into()),
            Sexp::Uint(ARENA_SCHEMA_VERSION),
        ]),
        Sexp::List(vec![Sexp::Symbol("program".into()), to_sexp(program)?]),
        Sexp::List(vec![
            Sexp::Symbol("types".into()),
            to_sexp(&context.types.snapshot())?,
        ]),
        Sexp::List(vec![
            Sexp::Symbol("layouts".into()),
            to_sexp(&context.layouts.snapshot())?,
        ]),
        Sexp::List(vec![
            Sexp::Symbol("metadata".into()),
            to_sexp(&super::metadata::Metadata::capture(context))?,
        ]),
        Sexp::List(vec![
            Sexp::Symbol("symbols".into()),
            to_sexp(&context.interner.as_interner().map(|i| i.to_string_table()))?,
        ]),
    ])
    .to_string_pretty())
}

/// Restore the serialized arenas and validate the program with supplied metadata.
/// The supplied metadata must have been built against exactly the serialized
/// arenas and carry the same validation metadata as the document; mismatches
/// are rejected before MIR validation.
///
/// # Errors
/// Returns an error for malformed data, incompatible arenas, or invalid MIR.
///
/// # Panics
/// Has the panic conditions of [`super::decode_validated`].
pub fn decode_arena_validated<'a>(
    text: &str,
    context: crate::MirValidationContext<'a>,
) -> Result<crate::ValidatedMir<'a>, ValidatedDocumentError> {
    decode_document(text, Some(context))
}

/// Decode a schema 5 document using only its embedded arenas and metadata.
///
/// # Errors
/// Returns an error for malformed data or invalid MIR.
///
/// # Panics
/// Has the panic conditions of [`super::decode_validated`].
pub fn decode_self_contained(
    text: &str,
) -> Result<crate::ValidatedMir<'static>, ValidatedDocumentError> {
    decode_document(text, None)
}

fn decode_document<'a>(
    text: &str,
    supplied: Option<crate::MirValidationContext<'a>>,
) -> Result<crate::ValidatedMir<'a>, ValidatedDocumentError> {
    let value = radix_sexp::sexp::parse(text)
        .map_err(super::super::EnvelopeError::Syntax)
        .map_err(DocumentError::Envelope)?;
    let Sexp::List(mut fields) = value else {
        return Err(DocumentError::Envelope(super::super::EnvelopeError::InvalidEnvelope).into());
    };
    if fields.len() < 2 || fields[0] != Sexp::Symbol("mir".into()) {
        return Err(DocumentError::Envelope(super::super::EnvelopeError::InvalidEnvelope).into());
    }
    match &fields[1] {
        Sexp::List(header) if header.len() == 2 && header[0] == Sexp::Symbol("schema".into()) => {
            match header[1] {
                Sexp::Uint(ARENA_SCHEMA_VERSION) => {}
                Sexp::Uint(version) => {
                    return Err(DocumentError::Envelope(
                        super::super::EnvelopeError::UnsupportedSchema(version),
                    )
                    .into());
                }
                _ => {
                    return Err(DocumentError::Envelope(
                        super::super::EnvelopeError::InvalidEnvelope,
                    )
                    .into());
                }
            }
        }
        _ => {
            return Err(
                DocumentError::Envelope(super::super::EnvelopeError::InvalidEnvelope).into(),
            );
        }
    }
    fields.drain(..2);
    let values = super::required_fields(
        &fields,
        &["program", "types", "layouts", "metadata", "symbols"],
    )
    .map_err(DocumentError::Fields)?;
    let program = values[0];
    let types = values[1];
    let layouts = values[2];
    let metadata = values[3];
    let symbols = values[4];
    let [program] = program else {
        return Err(DocumentError::ProgramArity(program.len()).into());
    };
    fn one<'a>(items: &'a [Sexp], name: &str) -> Result<&'a Sexp, DocumentError> {
        match items {
            [value] => Ok(value),
            _ => Err(DocumentError::Codec(CodecError {
                message: format!("{name} field carries {} payloads", items.len()),
            })),
        }
    }
    let snapshot: radix_types::TypeTableSnapshot =
        from_sexp(one(types, "types")?.clone()).map_err(DocumentError::Codec)?;
    let layouts: crate::layout::MirLayoutSnapshot =
        from_sexp(one(layouts, "layouts")?.clone()).map_err(DocumentError::Codec)?;
    let symbols: Option<Vec<String>> =
        from_sexp(one(symbols, "symbols")?.clone()).map_err(DocumentError::Codec)?;
    if let Some(strings) = &symbols {
        let unique: std::collections::HashSet<_> = strings.iter().collect();
        if unique.len() != strings.len() {
            return Err(DocumentError::Codec(CodecError {
                message: "duplicate symbol string".into(),
            })
            .into());
        }
    }
    if supplied.as_ref().is_some_and(|context| {
        snapshot != context.types.snapshot()
            || symbols.as_deref() != context.interner.as_interner().map(|i| i.strings())
    }) {
        return Err(DocumentError::Codec(CodecError {
            message: "incompatible context arenas".into(),
        })
        .into());
    }
    // Validate the serialized arena, but retain the matching supplied table:
    // snapshots omit typechecking metadata that consumers still need.
    let mut types = radix_types::TypeTable::from_snapshot(snapshot)
        .map_err(|message| DocumentError::Codec(CodecError { message }))?;
    // Cycles must be rejected before layout derivation traverses the arena.
    let self_contained = supplied.is_none();
    let bounds = super::ReferenceBounds {
        type_count: types.type_count(),
        index_count: types.index_count(),
        layout_count: 0,
        symbol_count: symbols
            .as_ref()
            .map(Vec::len)
            .or(self_contained.then_some(0)),
    };
    super::context::check_arena(&types, bounds).map_err(DocumentError::Codec)?;
    let restored_layouts = crate::MirLayoutTable::from_snapshot(&types, layouts)
        .map_err(|message| DocumentError::Codec(CodecError { message }))?;
    let bounds = super::ReferenceBounds {
        layout_count: restored_layouts.layout_count(),
        ..bounds
    };
    let mut metadata: super::metadata::Metadata =
        serde::Deserialize::deserialize(super::Deserializer {
            value: one(metadata, "metadata")?.clone(),
            bounds: Some(bounds),
            dynamic_integer: None,
            root_struct: None,
            path: Vec::new(),
        })
        .map_err(DocumentError::Codec)?;
    metadata.validate().map_err(DocumentError::Codec)?;
    let mut context = if let Some(context) = supplied {
        if restored_layouts != context.layouts {
            return Err(DocumentError::Codec(CodecError {
                message: "incompatible context layouts".into(),
            })
            .into());
        }
        metadata.canonicalize_sets();
        if to_sexp(&metadata).map_err(DocumentError::Codec)?
            != to_sexp(&super::metadata::Metadata::capture(&context))
                .map_err(DocumentError::Codec)?
        {
            return Err(DocumentError::Codec(CodecError {
                message: "incompatible context metadata".into(),
            })
            .into());
        }
        context
    } else {
        metadata.restore_types(&mut types);
        let mut context = crate::MirValidationContext::new_owned(types, restored_layouts);
        metadata.apply(&mut context);
        context
    };
    context.interner = match symbols {
        Some(strings) => crate::MirInterner::Owned(std::sync::Arc::new(
            radix_lexer::Interner::from_strings(strings),
        )),
        None => crate::MirInterner::Absent,
    };
    let program = serde::Deserialize::deserialize(super::Deserializer {
        value: program.clone(),
        dynamic_integer: None,
        root_struct: None,
        bounds: Some(bounds),
        path: Vec::new(),
    })
    .map_err(DocumentError::Codec)?;
    super::validate_decoded_program_after_arena_check(program, context, bounds)
}

#[cfg(test)]
#[path = "arena_document_test.rs"]
mod tests;
