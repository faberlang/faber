//! Schema 3 transports the type and symbol arenas alongside the program.

use super::{
    CodecError, DocumentError, ValidatedDocumentError, decode_validated, from_sexp, to_sexp,
};
use handroll::sexp::Sexp;

/// Encode a program and the arenas that interpret its IDs. Other validation
/// metadata remains the caller's responsibility.
///
/// # Errors
/// Returns an error if a value cannot be encoded.
pub fn encode_arena_document(
    program: &crate::MirProgram,
    context: &crate::MirValidationContext<'_>,
) -> Result<String, CodecError> {
    Ok(Sexp::List(vec![
        Sexp::Symbol("mir".into()),
        Sexp::List(vec![Sexp::Symbol("schema".into()), Sexp::Uint(3)]),
        Sexp::List(vec![Sexp::Symbol("program".into()), to_sexp(program)?]),
        Sexp::List(vec![
            Sexp::Symbol("types".into()),
            to_sexp(&context.types.snapshot())?,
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
/// arenas; mismatches are rejected before any IDs are interpreted.
///
/// # Errors
/// Returns an error for malformed data, incompatible arenas, or invalid MIR.
///
/// # Panics
/// Has the panic conditions of [`decode_validated`].
pub fn decode_arena_validated<'a>(
    text: &str,
    mut context: crate::MirValidationContext<'a>,
) -> Result<crate::ValidatedMir<'a>, ValidatedDocumentError> {
    let value = handroll::sexp::parse(text)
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
                Sexp::Uint(3) => {}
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
    let values = super::required_fields(&fields, &["program", "types", "symbols"])
        .map_err(DocumentError::Fields)?;
    let program = values[0];
    let types = values[1];
    let symbols = values[2];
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
    if snapshot != context.types.snapshot()
        || symbols.as_deref() != context.interner.as_interner().map(|i| i.strings())
    {
        return Err(DocumentError::Codec(CodecError {
            message: "incompatible context arenas".into(),
        })
        .into());
    }
    // Validate the serialized arena, but retain the matching supplied table:
    // snapshots omit typechecking metadata that consumers still need.
    radix_types::TypeTable::from_snapshot(snapshot)
        .map_err(|message| DocumentError::Codec(CodecError { message }))?;
    context.interner = match symbols {
        Some(strings) => crate::MirInterner::Owned(std::sync::Arc::new(
            radix_lexer::Interner::from_strings(strings),
        )),
        None => crate::MirInterner::Absent,
    };
    let legacy = Sexp::List(vec![
        Sexp::Symbol("mir".into()),
        Sexp::List(vec![
            Sexp::Symbol("schema".into()),
            Sexp::Uint(super::super::SCHEMA_VERSION),
        ]),
        Sexp::List(vec![Sexp::Symbol("program".into()), program.clone()]),
    ])
    .to_string_pretty();
    decode_validated(&legacy, context)
}

#[cfg(test)]
#[path = "arena_document_test.rs"]
mod tests;
