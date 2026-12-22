//! `textus ↦ lista<b16|b32>` and `lista<b16|b32> ↦ textus`: UTF-16 and UTF-32
//! text, the 16- and 32-bit companions of the byte (`octeti`) UTF-8 pair.
//!
//! The encodes cannot fail (`encode_utf16`; one scalar per `u32`). The decodes
//! are failable: UTF-16 on an unpaired surrogate, UTF-32 on a value that is
//! not a Unicode scalar; both route through the same recovery posture as the
//! UTF-8 decode.

use super::scalar::{TextDecoder, generate_text_decode_to_text};
use super::{CodegenError, ExprEmitter, HirExpression, Primitive, Type, TypeId};
use radix_types::BitsWidth;

/// The list-of-bits width of `ty` when it is a `list<b16>` or `list<b32>`.
fn wide_bits_list(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Option<BitsWidth> {
    let Type::Array(element) = emitter.types.get(emitter.types.peel_access_marker(ty).1) else {
        return None;
    };
    match emitter
        .types
        .get(emitter.types.peel_access_marker(*element).1)
    {
        Type::Bits(width @ (BitsWidth::B16 | BitsWidth::B32)) => Some(*width),
        _ => None,
    }
}

fn is_text(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> bool {
    matches!(
        emitter.types.get(emitter.types.peel_access_marker(ty).1),
        Type::Primitive(Primitive::String)
    )
}

/// Emit the conversion when it is a 16- or 32-bit text pair; `Ok(false)` leaves
/// every other pair to the caller.
pub(super) fn try_generate_bits_text_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let Some(source_id) = source.ty else {
        return Ok(false);
    };
    if let (Some(width), true) = (
        wide_bits_list(emitter, source_id),
        is_text(emitter, target_id),
    ) {
        let (decoder, message) = if width == BitsWidth::B16 {
            (TextDecoder::Utf16, "bits list to text conversion failed")
        } else {
            (TextDecoder::Utf32, "bits list to text conversion failed")
        };
        generate_text_decode_to_text(emitter, source, decoder, message, recovery)?;
        return Ok(true);
    }
    if let (true, Some(width)) = (
        is_text(emitter, source_id),
        wide_bits_list(emitter, target_id),
    ) {
        emitter.expr(source)?;
        if width == BitsWidth::B16 {
            emitter
                .writer
                .write(".encode_utf16().collect::<Vec<u16>>()");
        } else {
            emitter
                .writer
                .write(".chars().map(u32::from).collect::<Vec<u32>>()");
        }
        return Ok(true);
    }
    Ok(false)
}
