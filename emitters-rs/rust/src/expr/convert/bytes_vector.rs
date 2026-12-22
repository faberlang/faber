//! `octeti ↦ vector<E, W> via le|be` and its inverse
//! `vector<E, W> ↦ lista<b8, magnitudo N> via le|be`: the register-lane
//! forms of the byte reinterpretation, beside the tensor pair.
//!
//! The bytes decode once, lane by lane, through the element's
//! `from_le_bytes` / `from_be_bytes` (a pure bit copy, no numeric
//! conversion), and the encode walks the lanes' `to_*_bytes` into the
//! bounded byte store. The byte count must equal `W * width` exactly —
//! the vector's literal width makes the compare a constant; a mismatch is
//! the recoverable failure, never a truncation or a pad.

use super::bytes_tensor::{element_layout, endian_lane_decode, endian_lane_encode};
use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, ResultAbort, Symbol, Type,
    begin_handled_conversion_match, endian_hint, write_result_conversion_outcome_at,
};
use crate::figura::i64s_from_literal_index;
use radix_types::{IndexId, TypeTable};

/// The failure message of a source whose byte count is not `lanes * width`.
const BYTES_VECTOR_LENGTH_MISMATCH_MSG: &str =
    radix_runtime_contract::trap::text::BYTES_VECTOR_LENGTH_MISMATCH;

/// Whether `source_ty ↦ target_ty` is the bytes-to-vector pair this module
/// owns.
pub(super) fn is_bytes_vector_pair(source_ty: &Type, target_ty: &Type) -> bool {
    matches!(
        source_ty,
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
    ) && matches!(target_ty, Type::Vector(_, _))
}

/// Whether `source_ty ↦ target_ty` is the vector-to-bounded-byte-list pair
/// this module owns (the inverse encode into the byte store).
pub(super) fn is_vector_b8_list_pair(
    source_ty: &Type,
    target_capacity: IndexId,
    types: &TypeTable,
) -> bool {
    matches!(source_ty, Type::Vector(_, _))
        && i64s_from_literal_index(target_capacity, types).is_some()
}

/// Emit the decode of an bytes source into the vector's lanes.
pub(super) fn generate_bytes_vector_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_ty: &Type,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Type::Vector(elem, width) = target_ty else {
        return Err(unsupported("rust_list_b8_to_vector_target_not_vector"));
    };
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(unsupported("rust_list_b8_to_vector_endian_hint_missing"));
    };
    let elem_ty = crate::float_cell::bare_view(emitter.types, *elem);
    let Some((elem_rust, width_bytes)) = element_layout(elem_ty) else {
        return Err(not_yet("rust_list_b8_to_vector_element_unsupported"));
    };
    let Some(lanes) = crate::vector_width::literal_vector_width(*width, emitter.types) else {
        return Err(not_yet("rust_list_b8_to_vector_runtime_extent_unsupported"));
    };
    let byte_count = u64::from(lanes) * width_bytes as u64;

    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("({ let octeti_src: &[u8] = &(");
    emitter.expr(source)?;
    emitter.writer.write("); ");
    emitter.writer.write(&format!(
        "if octeti_src.len() % {width_bytes} != 0 {{ Err({:?}) }} else if octeti_src.len() == ",
        radix_runtime_contract::trap::text::BITS_LIST_LENGTH_MISMATCH
    ));
    emitter.writer.write(&byte_count.to_string());
    let chunk =
        format!("octeti_src[lane * {width_bytes}..(lane + 1) * {width_bytes}].try_into().unwrap()");
    emitter.writer.write(&format!(
        " {{ Ok(std::array::from_fn(|lane| {})) }} else {{ Err(\"",
        endian_lane_decode(elem_ty, elem_rust, hint, &chunk),
    ));
    emitter.writer.write(BYTES_VECTOR_LENGTH_MISMATCH_MSG);
    emitter.writer.write("\") } })");
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        BYTES_VECTOR_LENGTH_MISMATCH_MSG,
        ResultAbort::OkStatic,
    )
}

/// Emit the encode of the vector's lanes into the bounded byte store.
pub(super) fn generate_vector_b8_list_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_capacity: IndexId,
    params: &[Symbol],
) -> Result<(), CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| crate::float_cell::bare_view(emitter.types, ty));
    let Some(Type::Vector(elem, width)) = source_ty.as_ref() else {
        return Err(unsupported("rust_vector_to_list_b8_source_not_vector"));
    };
    let elem_ty = crate::float_cell::bare_view(emitter.types, *elem);
    let Some((_, width_bytes)) = element_layout(elem_ty) else {
        return Err(not_yet("rust_vector_to_list_b8_element_unsupported"));
    };
    let Some(lanes) = crate::vector_width::literal_vector_width(*width, emitter.types) else {
        return Err(not_yet("rust_vector_to_list_b8_runtime_extent_unsupported"));
    };
    let Some(capacity) = i64s_from_literal_index(target_capacity, emitter.types)
        .and_then(|dims| dims.first().copied())
    else {
        return Err(not_yet("rust_vector_to_list_b8_runtime_extent_unsupported"));
    };
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(unsupported("rust_vector_to_list_b8_endian_hint_missing"));
    };
    if capacity != i64::from(lanes) * width_bytes as i64 {
        return Err(unsupported("rust_vector_to_list_b8_capacity_mismatch"));
    }

    let lane_bytes = endian_lane_encode(elem_ty, hint, "lane");
    emitter.writer.write("({ let octeti_lanes = &(");
    emitter.expr(source)?;
    emitter.writer.write(&format!(
        "); let mut octeti_out: Vec<u8> = Vec::with_capacity({capacity}); \
         for lane in octeti_lanes.iter() {{ \
         octeti_out.extend_from_slice(&{lane_bytes}); }} \
         faber::trap::ok(faber::OctetiN::<{capacity}>::new(&octeti_out), \
         faber::Trap::Capacity) }})"
    ));
    Ok(())
}

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &'static str) -> CodegenError {
    CodegenError::not_yet(
        "octeti vector conversio is not lowered for the rust target",
        vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
    )
}

fn unsupported(issue: &'static str) -> CodegenError {
    CodegenError {
        message: "octeti vector conversio is not lowered for the rust target".to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
    }
}
