//! `octeti ↦ tensor<E, [shape]> via le|be`: the bulk typed reinterpretation,
//! and its inverse `tensor<E, [shape]> ↦ octeti via le|be`.
//!
//! The byte buffer is decoded once, chunk by chunk, with the element's
//! `from_le_bytes` / `from_be_bytes` (a pure bit copy, no numeric conversion),
//! then handed to `Tensor::structa` with the target shape. The byte count
//! must equal `product(shape) * width` exactly; a mismatch is the recoverable
//! `octeti tensor length mismatch` failure, never a truncation or a pad.
//!
//! A literal shape bakes the byte count into the emitted compare. A shape with
//! run-time extents (`[2, size n]`) renders each dim as an in-scope read, and
//! the compare multiplies them at run time; a negative or overflowing extent
//! is the same mismatch, as in the runner.

use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, ResultAbort, Symbol, Type, TypeId,
    begin_handled_conversion_match, endian_hint, endian_width_rust_type,
    write_result_conversion_outcome_at,
};
use crate::figura::format_figura;
use crate::list_tensor_conversion::{
    ListToTensorShape, resolve_list_to_tensor_shape, shape_reads_in_scope_bindings,
};
use crate::types::type_to_rust;
use radix_codegen_shared::hints::EndianHint;
use radix_types::{IndexExpr, IndexId, NumericWidth, RuntimeExtentId};

/// The failure message of a source whose length is not `product(shape) * width`.
pub(super) const BYTES_TENSOR_LENGTH_MISMATCH_MSG: &str =
    radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH;

/// The Rust element type and byte width of a supported byte-layout element:
/// the fixed-width integers, `f32`/`f64`, the half floats (an `f32` carrier
/// holding the half value exactly, decoded and encoded through
/// [`half_codec`]) and the byte-aligned raw-bits widths `b8`..`b64`.
pub(super) fn element_layout(ty: &Type) -> Option<(&'static str, usize)> {
    match ty {
        Type::SizedNumeric(prim, width) => match (prim, width) {
            (Primitive::Int, NumericWidth::I8) => Some(("i8", 1)),
            (Primitive::Int, NumericWidth::U8) => Some(("u8", 1)),
            (Primitive::Int, NumericWidth::I16) => Some(("i16", 2)),
            (Primitive::Int, NumericWidth::U16) => Some(("u16", 2)),
            (Primitive::Int, NumericWidth::I32) => Some(("i32", 4)),
            (Primitive::Int, NumericWidth::U32) => Some(("u32", 4)),
            (Primitive::Int, NumericWidth::I64) => Some(("i64", 8)),
            (Primitive::Int, NumericWidth::U64) => Some(("u64", 8)),
            (Primitive::Float, NumericWidth::F16 | NumericWidth::BF16) => Some(("f32", 2)),
            (Primitive::Float, NumericWidth::F32) => Some(("f32", 4)),
            (Primitive::Float, NumericWidth::F64) => Some(("f64", 8)),
            _ => None,
        },
        Type::Bits(radix_types::BitsWidth::B8) => Some(("u8", 1)),
        Type::Bits(radix_types::BitsWidth::B16) => Some(("u16", 2)),
        Type::Bits(radix_types::BitsWidth::B32) => Some(("u32", 4)),
        Type::Bits(radix_types::BitsWidth::B64) => Some(("u64", 8)),
        _ => None,
    }
}

/// The runtime bit-pattern pair of a half-float element: `(decode, encode)`,
/// the `faber::float` functions between a `u16` pattern and the `f32`
/// carrier. They are inverses for every pattern, so a lane's bytes survive a
/// decode/encode round trip exactly (signed zeros, infinities, signaling and
/// quiet NaN payloads included); a numeric half conversion would not.
pub(super) fn half_codec(ty: &Type) -> Option<(&'static str, &'static str)> {
    match ty {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => {
            Some(("f16_bits_to_f32", "f32_to_f16_bits"))
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => {
            Some(("bf16_bits_to_f32", "f32_to_bf16_bits"))
        }
        _ => None,
    }
}

/// The Rust type an endian width decodes into, `None` for a width without a
/// byte row here (the halves are admitted through [`half_codec`]).
pub(super) fn endian_lane_decode(
    ty: &Type,
    rust_ty: &'static str,
    hint: EndianHint,
    chunk: &str,
) -> String {
    let from = match hint {
        EndianHint::Be => "from_be_bytes",
        EndianHint::Le => "from_le_bytes",
    };
    match half_codec(ty) {
        Some((bits_to_value, _)) => {
            format!("faber::float::{bits_to_value}(u16::{from}({chunk}))")
        }
        None => format!("{rust_ty}::{from}({chunk})"),
    }
}

/// The Rust expression encoding one lane of `ty` into its bytes in the
/// hinted order.
pub(super) fn endian_lane_encode(ty: &Type, hint: EndianHint, lane: &str) -> String {
    let to = match hint {
        EndianHint::Be => "to_be_bytes",
        EndianHint::Le => "to_le_bytes",
    };
    match half_codec(ty) {
        Some((_, value_to_bits)) => format!("faber::float::{value_to_bits}(*{lane}).{to}()"),
        None => format!("{lane}.{to}()"),
    }
}

/// Whether `source_ty ↦ target_ty` is the bytes-to-tensor pair this arm owns.
pub(super) fn is_bytes_tensor_pair(source_ty: &Type, target_ty: &Type) -> bool {
    matches!(
        source_ty,
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
    ) && matches!(target_ty, Type::Tensor(_, _))
}

/// The target shape of an `octeti ↦ tensor` conversion.
enum TargetShape {
    /// Every dim is a literal: the byte count is known at emit time.
    Literal(Vec<i64>),
    /// Some dim is a run-time extent whose value is an in-scope read.
    Runtime(IndexId),
}

/// Emit the decode of an bytes source into a tensor of the target shape.
pub(super) fn generate_bytes_tensor_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    target_ty: &Type,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Type::Tensor(elem, _) = target_ty else {
        return Err(unsupported("list_b8_to_tensor_target_not_tensor"));
    };
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(unsupported("rust_list_b8_to_tensor_endian_hint_missing"));
    };
    let elem_ty = crate::float_cell::bare_view(emitter.types, *elem);
    // A non-native packed element decodes whole 32-bit words: the byte count
    // is `4 * packed_tensor_word_count` and each word takes the hinted byte
    // order into the bit-packed carrier.
    if let Some((bits, carrier)) = crate::types::packed_tensor_element_width(*elem, emitter.types) {
        return generate_bytes_packed_tensor_conversion(
            emitter, source, target_id, bits, carrier, params, recovery,
        );
    }
    let Some((elem_rust, width)) = element_layout(elem_ty) else {
        return Err(not_yet("rust_list_b8_to_tensor_element_unsupported"));
    };
    let shape = match resolve_list_to_tensor_shape(target_id, emitter.types) {
        Some(ListToTensorShape::Literal(dims)) => TargetShape::Literal(dims),
        Some(ListToTensorShape::Symbolic { shape, .. })
            if shape_reads_in_scope_bindings(shape, emitter.types)
                || shape_reads_function_size_bindings(emitter, shape) =>
        {
            TargetShape::Runtime(shape)
        }
        _ => {
            return Err(not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported"));
        }
    };
    let width_i64 =
        i64::try_from(width).map_err(|_| not_yet("rust_list_b8_to_tensor_element_unsupported"))?;
    let tensor_elem = type_to_rust(emitter.codegen, *elem, emitter.types);

    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("({ let octeti_src: &[u8] = &(");
    emitter.expr(source)?;
    emitter.writer.write("); ");
    match &shape {
        TargetShape::Literal(dims) => {
            let count: i64 = dims.iter().product();
            emitter.writer.write("if octeti_src.len() == ");
            emitter.writer.write(&(count * width_i64).to_string());
            emitter.writer.write(" ");
        }
        TargetShape::Runtime(shape) => {
            emitter.writer.write("let octeti_shape: &[i64] = ");
            write_runtime_shape(emitter, *shape, source)?;
            emitter.writer.write("; if octeti_shape.iter().try_fold(");
            emitter.writer.write(&width.to_string());
            emitter.writer.write(
                "usize, |acc, dim| usize::try_from(*dim).ok().and_then(|dim| acc.checked_mul(dim)))",
            );
            emitter.writer.write(" == Some(octeti_src.len()) ");
        }
    }
    emitter.writer.write("{ faber::Tensor::<");
    emitter.writer.write(&tensor_elem);
    emitter.writer.write(">::structa(octeti_src.chunks_exact(");
    emitter.writer.write(&width.to_string());
    emitter.writer.write(&format!(
        ").map(|c| {}).collect::<Vec<",
        endian_lane_decode(elem_ty, elem_rust, hint, "c.try_into().unwrap()")
    ));
    emitter.writer.write(elem_rust);
    emitter.writer.write(">>(), ");
    match &shape {
        TargetShape::Literal(dims) => {
            emitter.writer.write("&[");
            for (index, dim) in dims.iter().enumerate() {
                if index > 0 {
                    emitter.writer.write(", ");
                }
                emitter.writer.write(&dim.to_string());
            }
            emitter.writer.write("]");
        }
        TargetShape::Runtime(_) => emitter.writer.write("octeti_shape"),
    }
    emitter.writer.write(&format!(
        ") }} else {{ Err(\"{BYTES_TENSOR_LENGTH_MISMATCH_MSG}\") }} }})"
    ));
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        BYTES_TENSOR_LENGTH_MISMATCH_MSG,
        ResultAbort::OkStatic,
    )
}

/// Whether every dim of a declared shape renders from the runtime witness of
/// a generic size parameter (`fn decode<size N>(tensor<f32, [N]> proto, ..)`
/// reads `N` back from `proto.magnitudines()[0]`). Shape analysis records the
/// witness per generic size ordinal; without one, a `size` parameter has no
/// Rust value at the use site and the conversion stays declined by name.
fn shape_reads_function_size_bindings(emitter: &ExprEmitter<'_, '_>, shape: IndexId) -> bool {
    match emitter.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .all(|dim| dim_reads_function_size_bindings(emitter, *dim)),
        _ => dim_reads_function_size_bindings(emitter, shape),
    }
}

fn dim_reads_function_size_bindings(emitter: &ExprEmitter<'_, '_>, dim: IndexId) -> bool {
    match emitter.types.get_index(dim) {
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(
            RuntimeExtentId::ScalarBinding(_)
            | RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. },
        ) => true,
        IndexExpr::Param(symbol) => function_size_witness(emitter, *symbol).is_some(),
        IndexExpr::Affine { base, .. }
        | IndexExpr::Divide {
            numerator: base, ..
        } => dim_reads_function_size_bindings(emitter, *base),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            dim_reads_function_size_bindings(emitter, *lhs)
                && dim_reads_function_size_bindings(emitter, *rhs)
        }
        _ => false,
    }
}

/// The runtime witness shape analysis recorded for a generic size parameter
/// of the function being emitted, if any.
fn function_size_witness(emitter: &ExprEmitter<'_, '_>, symbol: Symbol) -> Option<IndexId> {
    let (function, _) = emitter.codegen.current_shape_function()?;
    let ordinal = emitter
        .codegen
        .function_size_parameter_ordinal(function, symbol)?;
    emitter
        .codegen
        .shape_function_size_binding(function, ordinal)
}

/// Render a declared shape with run-time extents as an `&[i64]` operand: each
/// dim is an ordinary in-scope read, the same witness rendering `structa` uses
/// for a `lista ↦ tensor` target. A generic size parameter renders through its
/// recorded tensor-axis witness instead of the (erased) const-generic name.
/// Affine and floor-division dims go through the shared wide writer, which
/// evaluates the whole tree in i128 and narrows once at the final extent.
fn write_runtime_shape(
    emitter: &mut ExprEmitter<'_, '_>,
    shape: IndexId,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    let dims = match emitter.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![shape],
    };
    emitter.writer.write("&[");
    for (axis, dim) in dims.iter().enumerate() {
        if axis > 0 {
            emitter.writer.write(", ");
        }
        crate::expr::call::write_shape_dimension_i64_with(
            emitter,
            *dim,
            source,
            None,
            Some(write_size_witness_leaf),
        )?;
    }
    emitter.writer.write("]");
    Ok(())
}

/// Leaf override for the shared shape writer: a generic size parameter with a
/// recorded witness reads back from its tensor axis; every other leaf falls
/// through to the shared rendering.
fn write_size_witness_leaf(
    emitter: &mut ExprEmitter<'_, '_>,
    dim: IndexId,
    _source: &HirExpression,
) -> Result<bool, CodegenError> {
    let IndexExpr::Param(symbol) = emitter.types.get_index(dim) else {
        return Ok(false);
    };
    let Some(witness) = function_size_witness(emitter, *symbol) else {
        return Ok(false);
    };
    write_size_witness_i64(emitter, witness)?;
    Ok(true)
}

/// Render one recorded size-parameter witness as an `i64` axis read.
fn write_size_witness_i64(
    emitter: &mut ExprEmitter<'_, '_>,
    witness: IndexId,
) -> Result<(), CodegenError> {
    let IndexExpr::Runtime(source) = emitter.types.get_index(witness) else {
        return Err(not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported"));
    };
    let source = source.clone();
    let Some((_, params)) = emitter.codegen.current_shape_function() else {
        return Err(not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported"));
    };
    match &source {
        RuntimeExtentId::FunctionParameterAxis { parameter, axis } => {
            let param = params
                .get(*parameter as usize)
                .ok_or_else(|| not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported"))?;
            emitter
                .writer
                .write(emitter.codegen.resolve_def(param.def_id));
            emitter
                .writer
                .write(&format!(".magnitudines()[{axis}] as i64"));
            Ok(())
        }
        RuntimeExtentId::FunctionParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => {
            let param = params
                .get(*parameter as usize)
                .ok_or_else(|| not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported"))?;
            emitter
                .writer
                .write(emitter.codegen.resolve_def(param.def_id));
            for field in fields {
                emitter.writer.write(".");
                let field = emitter.codegen.rust_field_ident(*field);
                emitter.writer.write(&field);
            }
            emitter
                .writer
                .write(&format!(".magnitudines()[{axis}] as i64"));
            Ok(())
        }
        _ => Err(not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported")),
    }
}

/// Emit `list<b8> ↦ tensor<uK|iK, [shape]> via le|be`: the byte stream is
/// whole row-padded 32-bit words (`4 * packed_tensor_word_count`), each word
/// decoded in the hinted byte order into the bit-packed carrier.
fn generate_bytes_packed_tensor_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    bits: u8,
    carrier: &'static str,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(unsupported("rust_list_b8_to_tensor_endian_hint_missing"));
    };
    let be = matches!(hint, EndianHint::Be);
    let shape = match resolve_list_to_tensor_shape(target_id, emitter.types) {
        Some(ListToTensorShape::Literal(dims)) => TargetShape::Literal(dims),
        Some(ListToTensorShape::Symbolic { shape, .. })
            if shape_reads_in_scope_bindings(shape, emitter.types)
                || shape_reads_function_size_bindings(emitter, shape) =>
        {
            TargetShape::Runtime(shape)
        }
        _ => {
            return Err(not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported"));
        }
    };
    let signed = carrier.starts_with('i');
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("({ let octeti_src: &[u8] = &(");
    emitter.expr(source)?;
    emitter.writer.write("); ");
    match &shape {
        TargetShape::Literal(dims) => {
            let u64_dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            let words = radix_types::packed_tensor_word_count(&u64_dims, bits)
                .ok_or_else(|| not_yet("rust_list_b8_to_tensor_element_unsupported"))?;
            emitter.writer.write("if octeti_src.len() == ");
            emitter.writer.write(&(words * 4).to_string());
            emitter.writer.write(" ");
        }
        TargetShape::Runtime(_) => {
            emitter.writer.write("let octeti_shape: &[i64] = ");
            write_runtime_shape(emitter, shape_shape_id(&shape)?, source)?;
            emitter.writer.write(&format!(
                "; if octeti_shape.split_last().and_then(|(&inner, outer)| \
                 usize::try_from(inner).ok().and_then(|inner| inner.checked_mul({bits})) \
                 .map(|packed_bits| packed_bits.div_ceil(32)) \
                 .and_then(|row_words| outer.iter().try_fold(row_words, |acc, &dim| \
                 usize::try_from(dim).ok().and_then(|dim| acc.checked_mul(dim))))) \
                 .is_some_and(|words| words.checked_mul(4) == Some(octeti_src.len()))"
            ));
            emitter.writer.write(" ");
        }
    }
    emitter.writer.write(&format!(
        "{{ faber::TensorPacked::from_b8_bytes(octeti_src, {bits}_u8, {signed}, "
    ));
    match &shape {
        TargetShape::Literal(dims) => {
            emitter.writer.write("&[");
            for (index, dim) in dims.iter().enumerate() {
                if index > 0 {
                    emitter.writer.write(", ");
                }
                emitter.writer.write(&dim.to_string());
            }
            emitter.writer.write("]");
        }
        TargetShape::Runtime(_) => emitter.writer.write("octeti_shape"),
    }
    emitter.writer.write(&format!(", {be}) }} else {{ Err("));
    emitter
        .writer
        .write(&format!("{BYTES_TENSOR_LENGTH_MISMATCH_MSG:?}"));
    emitter.writer.write(") } })");
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        BYTES_TENSOR_LENGTH_MISMATCH_MSG,
        ResultAbort::OkStatic,
    )
}

/// The shape index of a resolved list-to-tensor shape (packed byte route).
fn shape_shape_id(shape: &TargetShape) -> Result<IndexId, CodegenError> {
    match shape {
        TargetShape::Runtime(shape) => Ok(*shape),
        _ => Err(not_yet("rust_list_b8_to_tensor_runtime_extent_unsupported")),
    }
}

/// Whether `source_ty` is the tensor source of the `tensor ↦ octeti` pair.
pub(super) fn is_tensor_bytes_source(source_ty: &Type) -> bool {
    matches!(source_ty, Type::Tensor(_, _))
}

/// Emit the infallible byte encode of a tensor: row-major flatten, then each
/// element's `to_le_bytes` / `to_be_bytes` (pure bit copy). One-byte elements
/// need no endian hint because their single byte is invariant under byte order.
pub(super) fn generate_tensor_bytes_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    params: &[Symbol],
) -> Result<(), CodegenError> {
    let Type::Tensor(elem, _) = source_ty else {
        return Err(unsupported("tensor_to_list_b8_source_not_tensor"));
    };
    let elem_ty = crate::float_cell::bare_view(emitter.types, *elem);
    // A non-native packed tensor exports its row-padded words in the hinted
    // per-word byte order.
    if crate::types::packed_tensor_element_width(*elem, emitter.types).is_some() {
        let Some(hint) = endian_hint(emitter.codegen, params) else {
            return Err(unsupported("rust_tensor_to_list_b8_endian_hint_missing"));
        };
        let be = matches!(hint, EndianHint::Be);
        super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
        let mark = begin_handled_conversion_match(emitter, None);
        emitter.expr(source)?;
        emitter.writer.write(&format!(".to_b8_bytes({be})"));
        write_result_conversion_outcome_at(
            emitter,
            mark,
            None,
            crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
            ResultAbort::OkStatic,
        )?;
        return Ok(());
    }
    let Some((_, width)) = element_layout(elem_ty) else {
        return Err(not_yet("rust_tensor_to_list_b8_element_unsupported"));
    };
    let Some(hint) =
        endian_hint(emitter.codegen, params).or_else(|| (width == 1).then_some(EndianHint::Le))
    else {
        return Err(unsupported("rust_tensor_to_list_b8_endian_hint_missing"));
    };
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
    let mark = begin_handled_conversion_match(emitter, None);
    emitter.expr(source)?;
    emitter.writer.write(".planata().map(|elements| { ");
    emitter
        .writer
        .write("let mut octeti_out: Vec<u8> = Vec::new(); ");
    emitter.writer.write("for element in &elements { ");
    emitter.writer.write(&format!(
        "octeti_out.extend_from_slice(&{}); ",
        endian_lane_encode(elem_ty, hint, "element")
    ));
    emitter.writer.write("} octeti_out })");
    write_result_conversion_outcome_at(
        emitter,
        mark,
        None,
        crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
        ResultAbort::OkStatic,
    )
}

/// Emit the fixed-width encode of a sized numeric scalar: pin the source to
/// its Rust element type, `to_le_bytes` / `to_be_bytes` it, and carry the
/// bytes into `octeti<N>`. The length is the element width by construction,
/// so the row is infallible and takes no recovery or `?` plumbing.
pub(super) fn generate_scalar_bytes_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    capacity: IndexId,
    params: &[Symbol],
) -> Result<(), CodegenError> {
    let Type::SizedNumeric(_, width) = source_ty else {
        return Err(not_yet("rust_scalar_octeti_element_unsupported"));
    };
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Err(unsupported("rust_scalar_octeti_endian_hint_missing"));
    };
    // The caller passes the bare view of the source type. An 8-bit width has
    // no byte order (checker ruling B6), so only the endian-capable widths
    // reach the encode.
    let Some((elem_rust, _)) = element_layout(source_ty).filter(|(rust_ty, _)| {
        endian_width_rust_type(*width).is_some()
            || half_codec(source_ty).is_some_and(|_| *rust_ty == "f32")
    }) else {
        return Err(not_yet("rust_scalar_octeti_element_unsupported"));
    };
    let capacity = format_figura(capacity, emitter.types, emitter.codegen.interner());
    emitter.writer.write("{ let octeti_scalar: ");
    emitter.writer.write(elem_rust);
    emitter.writer.write(" = ");
    emitter.expr(source)?;
    emitter.writer.write("; faber::OctetiN::<");
    emitter.writer.write(&capacity);
    emitter.writer.write(">::new(&");
    emitter
        .writer
        .write(&endian_lane_encode(source_ty, hint, "octeti_scalar"));
    emitter
        .writer
        .write(").expect(\"scalar to bounded list<b8> conversion failed\") }");
    Ok(())
}

/// Emit the ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`: the
/// already-evaluated receiver takes `to_le_bytes` / `to_be_bytes` of the source
/// through one `extend_from_slice`, with no intermediate list. A method call
/// evaluates its receiver before its arguments, so the sink still comes first.
/// Returns `false` (emitting nothing) for any other item shape.
pub(in crate::expr) fn generate_scalar_bytes_sink(
    emitter: &mut ExprEmitter<'_, '_>,
    sink: &HirExpression,
    item: &HirExpression,
) -> Result<bool, CodegenError> {
    let Some(item_ty) = item.ty else {
        return Ok(false);
    };
    if !matches!(
        crate::type_shape::type_from_id(item_ty, emitter.types),
        Type::BoundedBytes { .. }
    ) {
        return Ok(false);
    }
    let radix_hir::HirExpressionKind::Conversion {
        source,
        params,
        recovery,
        implicit,
        ..
    } = &item.kind
    else {
        return Ok(false);
    };
    if recovery.is_some() || implicit.is_some() {
        return Ok(false);
    }
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let source_ty = crate::type_shape::type_from_id(
        emitter.types.peel_access_marker(source_ty).1,
        emitter.types,
    );
    let Type::SizedNumeric(_, width) = source_ty else {
        return Ok(false);
    };
    let Some(hint) = endian_hint(emitter.codegen, params) else {
        return Ok(false);
    };
    let Some((elem_rust, _)) =
        element_layout(&source_ty).filter(|_| endian_width_rust_type(width).is_some())
    else {
        return Ok(false);
    };
    let to = match hint {
        EndianHint::Be => "to_be_bytes",
        EndianHint::Le => "to_le_bytes",
    };
    emitter.writer.write("{ ");
    emitter.generate_narrowed_use_mut(sink)?;
    emitter
        .writer
        .write(".extend_from_slice(&{ let octeti_scalar: ");
    emitter.writer.write(elem_rust);
    emitter.writer.write(" = ");
    emitter.expr(source)?;
    emitter.writer.write("; octeti_scalar.");
    emitter.writer.write(to);
    emitter.writer.write("() }); }");
    Ok(true)
}

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &'static str) -> CodegenError {
    CodegenError::not_yet(
        format!("list<b8> conversio is not emitted: {issue}"),
        vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
    )
}

fn unsupported(issue: &'static str) -> CodegenError {
    CodegenError {
        message: format!("list<b8> conversio is not emitted: {issue}"),
        args: vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
    }
}

#[cfg(test)]
#[path = "bytes_tensor_test.rs"]
mod tests;
