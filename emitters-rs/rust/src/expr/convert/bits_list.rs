//! Endian byte regrouping between fixed-width lists and primitive byte buffers.
//!
//! A list at one element width is a byte string seen through that width. The
//! conversion preserves patterns rather than casting numeric magnitudes. It
//! rejects incomplete target elements through the shared conversion recovery
//! path; encoding into bytes is infallible.

use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, ResultAbort, Symbol, Type, TypeId,
    begin_handled_conversion_match, conversion_propagates, endian_hint,
    write_result_conversion_outcome_at,
};
use radix_codegen_shared::hints::EndianHint;
use radix_types::NumericWidth;

/// The failure message of a byte total that is not a whole number of target
/// elements; identical to the runner's.
const BITS_LIST_LENGTH_MISMATCH_MSG: &str = "bits list length mismatch";

/// The Rust carrier spelling and byte width of a list element, or `None` for
/// an element with no fixed byte layout on this target (half floats, `inf`).
fn element_layout(emitter: &ExprEmitter<'_, '_>, element: TypeId) -> Option<(&'static str, usize)> {
    let element = crate::float_cell::bare_view(emitter.types, element);
    match element {
        Type::Bits(width) => Some((
            crate::types::bits_carrier_rust(*width),
            (width.bits() / 8) as usize,
        )),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::I8 => Some(("i8", 1)),
            NumericWidth::U8 => Some(("u8", 1)),
            NumericWidth::I16 => Some(("i16", 2)),
            NumericWidth::U16 => Some(("u16", 2)),
            NumericWidth::I32 => Some(("i32", 4)),
            NumericWidth::U32 => Some(("u32", 4)),
            NumericWidth::I64 => Some(("i64", 8)),
            NumericWidth::U64 => Some(("u64", 8)),
            _ => None,
        },
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(("f32", 4)),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(("f64", 8)),
        _ => None,
    }
}

/// Emit a hinted width change between bits lists or primitive `octeti` and a
/// fixed-width list. `Ok(false)` leaves other conversions to the caller.
pub(super) fn try_generate_bits_list_width_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let Some(source_id) = source.ty else {
        return Ok(false);
    };
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Ok(false);
    };
    // Keep the authored container shape: `bare_view` collapses `lista<b8>`
    // into the primitive even though the runner uses distinct carriers.
    let source_type = emitter
        .types
        .get(emitter.types.peel_access_marker(source_id).1);
    let target_type = emitter
        .types
        .get(emitter.types.peel_access_marker(target_id).1);
    let primitive_pair = matches!(
        (source_type, target_type),
        (Type::Primitive(Primitive::Bytes), Type::Array(_))
            | (Type::Array(_), Type::Primitive(Primitive::Bytes))
    );
    if !primitive_pair
        && radix_codegen_shared::list_width_change(emitter.types, source_id, target_id).is_none()
    {
        return Ok(false);
    }
    let layout = |ty: &Type| match ty {
        Type::Array(element) => element_layout(emitter, *element),
        Type::Primitive(Primitive::Bytes) => Some(("u8", 1)),
        _ => None,
    };
    let (Some((from_rust, from_bytes)), Some((to_rust, to_bytes))) =
        (layout(source_type), layout(target_type))
    else {
        return Ok(false);
    };
    // Same-width bridges retain their existing copy/reinterpretation routes.
    if from_bytes == to_bytes {
        return Ok(false);
    }
    let (to_bytes_fn, from_bytes_fn) = match hint {
        EndianHint::Be => ("to_be_bytes", "from_be_bytes"),
        EndianHint::Le => ("to_le_bytes", "from_le_bytes"),
    };
    // Every source element contributes `from_bytes`; the total is whole in
    // target elements for every list length exactly when `to_bytes` divides it.
    let infallible = from_bytes % to_bytes == 0;
    if !infallible {
        super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    }

    // An infallible encode has no failure to route, so it opens no handled match.
    let mark = (!infallible).then(|| begin_handled_conversion_match(emitter, recovery));
    // WHY: a postfix `.unwrap_or` / `.map_err` needs the block parenthesized;
    // the plain trap form takes it as a call argument and parens only warn.
    let postfix = recovery.is_some()
        || emitter.policy.handled_result_label.is_some()
        || conversion_propagates(emitter, recovery);
    let parens = !infallible && postfix;
    // The slice annotation pins unsuffixed byte literals, including empty
    // buffers, before resolving each element's byte-encoding method.
    emitter.writer.write(&format!(
        "{}let bits_src: &[{from_rust}] = &(",
        if parens { "({ " } else { "{ " }
    ));
    emitter.expr(source)?;
    emitter
        .writer
        .write("); let mut bits_bytes: Vec<u8> = Vec::new(); ");
    emitter.writer.write("for element in bits_src.iter() { ");
    emitter.writer.write(&format!(
        "bits_bytes.extend_from_slice(&element.{to_bytes_fn}()); "
    ));
    emitter.writer.write("} ");
    let decode = format!(
        "bits_bytes.chunks_exact({to_bytes}).map(|chunk| {{ \
         let mut cell = [0u8; {to_bytes}]; cell.copy_from_slice(chunk); \
         {to_rust}::{from_bytes_fn}(cell) }}).collect::<Vec<{to_rust}>>()"
    );
    if infallible {
        emitter.writer.write(&decode);
        emitter.writer.write(" }");
        return Ok(true);
    }
    emitter
        .writer
        .write(&format!("if bits_bytes.len() % {to_bytes} == 0 {{ Ok("));
    emitter.writer.write(&decode);
    emitter.writer.write(&format!(
        ") }} else {{ Err(\"{BITS_LIST_LENGTH_MISMATCH_MSG}\") }} }}{}",
        if parens { ")" } else { "" }
    ));
    let Some(mark) = mark else {
        return Ok(true);
    };
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        BITS_LIST_LENGTH_MISMATCH_MSG,
        ResultAbort::OkStatic,
    )?;
    Ok(true)
}

#[cfg(test)]
#[path = "bits_list_test.rs"]
mod tests;
