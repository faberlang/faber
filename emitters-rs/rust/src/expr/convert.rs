//! Explicit `↦` conversion expression emission for the Rust backend.
//!
//! Faber's conversion surface is more policy-heavy than a plain Rust `as`.
//! Text-to-number conversions use Rust parsing, text/number-to-bool conversions
//! encode Faber truthiness, collection/text byte bridges use UTF-8/ASCII helpers,
//! and only the remaining low-level primitive cases fall back to Rust casts.
//! Inline `⊥` default is emitted at the conversion site so lowering and
//! typechecking can stay responsible for deciding whether recovery exists.
//!
//! ERROR POLICY
//! ============
//! - Parse conversions without inline `⊥` default emit `.unwrap()` and
//!   therefore keep parse failure loud in generated Rust.
//! - Parse conversions with `⊥` default emit `.unwrap_or(recovery)`.
//! - Narrowing conversions (`textus`/`octeti` → `ascii`, `octeti` → `textus`)
//!   use `expect` or `unwrap_or` matching the `⊥` default contract.
//! - Bare `↦` without inline `⊥` propagates when the active emission context
//!   permits `?` (`⇥`-declaring functions, `fac { }` bodies, and closures that
//!   declare their own `⇥`). Entrypoints, infallible functions, and closures
//!   without `⇥` keep abort semantics (`unwrap` / `expect`).
//! - v1 propagation payloads stringify into the active `textus` alternate-exit
//!   channel; richer typed conversion errors are follow-on work.
//! - Ambiguous byte reinterpretation pairs (`numerus`/`fractus`/`bivalens` ↔
//!   `octeti`) are rejected at typecheck; this module never sees them.
//! - Cross-collection pairs without a dedicated arm or an explicit typecheck
//!   rejection are also blocked upstream; `↦` owns normal-expectation collection
//!   bridges, while stdlib verbs own alternatives and async holdouts.
//! - Tensor element-width `↦` walks buffers via `Tensor::convert_elements`;
//!   reshape, slice, broadcast construction, and scalar extraction stay on
//!   `forma` / `sectio` / `crea` / `accipe`.
//! - Scalar `valor ↦ T` (except `instans` and `octeti`, shipped separately)
//!   calls `faber::FromValor::from_valor`; `valor ↦ instans` stays on
//!   `Instans::try_from_valor`; `valor ↦ octeti` accepts opaque bytes or a
//!   checked numeric byte list.
//!   Aggregate `valor ↦ lista|tabula|genus` and boxing `T ↦ valor` lower
//!   through `valor_conversio.rs`.
//! - `valor ∷ T` is rejected at typecheck (category error); this module never
//!   emits verte extraction for `valor`. Holdouts (`valor ↦ cursor|promissum|regex`,
//!   `cursor|promissum ↦ valor`) are also blocked upstream.
//! - The final `as` branch serves only primitive pairs typecheck still accepts
//!   after numeric/bool, text/byte, collection, tensor, and value arms — not a
//!   general escape hatch.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Long emitters stay single-scan by design.
#![allow(clippy::match_same_arms, clippy::too_many_lines)]
use super::super::figura::format_figura;
use super::super::type_shape::type_from_id;
use super::super::types::type_to_rust;
use super::conversion_outcome::{
    FailureCarrier, ResultAbort, begin_handled_conversion_match, conversion_aborts,
    conversion_propagates, write_closed_result_conversion_outcome, write_handled_match_suffix,
    write_option_conversion_outcome, write_parse_conversion_outcome, write_recovery_fallback,
    write_recovery_value, write_recovery_value_as, write_result_conversion_outcome_at,
};
use super::exact_int::helper;
use super::instant_precision::runtime_instant_precision;
use super::literal::{apply_regex_flags, write_owned_text_suffix, write_rust_string_literal};
use super::trap_wrap::{ReceiverMark, wrap_ok, wrap_some};
use super::value_conversion::{
    generate_from_value_extract, try_emit_dynamic_collection_element_conversion,
    try_emit_into_value_conversion, try_emit_value_aggregate_conversion,
};
use super::{
    CodegenError, ExprEmitter, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral,
    HirRefKind, Primitive, RustCodegen, Symbol, Type, TypeId, generate_ascription_expr,
    generate_vector_literal_expr,
};
use crate::float_cell::effective_width;
use crate::list_tensor_conversion::{
    LIST_TO_TENSOR_STRUCTURE_COUNT_MSG, ListToTensorShape, analyze_flat_list_literal,
    analyze_rank_one_list_literal, analyze_rectangular_list_literal, resolve_list_to_tensor_shape,
};
use crate::scratch::Scratch;
use radix_codegen_shared::conversio_arm::{conversio_arm_begin, conversio_arm_mark_fallback};
use radix_codegen_shared::runtime_api::{
    DEC_F64, DEC_FMT, DEC_PARSE, DEC_ROUND, DEC_TRY_PARSE, DEC_TRY_STORE,
};
use radix_types::NumericWidth;
use radix_types::numeric_width::checked_integer_conversio;

mod aggregate;
mod bits_list;
mod bits_text;
mod bytes_tensor;
pub(in crate::expr) use bytes_tensor::generate_scalar_bytes_sink;
mod bytes_vector;
mod character;
mod json;
mod pages;
mod route;
mod scalar;
mod value_instant;
mod words;

pub(in crate::expr) use aggregate::generate_matrix_literal_expr;
use aggregate::{try_emit_collection_conversion, try_emit_tensor_conversion};
use json::try_emit_json_conversion;
pub(crate) use route::{generate_conversion_route_expr, write_variant_path};
use scalar::{
    endian_hint, endian_scalar_codec, endian_width_rust_type, generate_ascii_format_pack_expr,
    generate_bytes_endian_number_expr, generate_parse_expr, generate_radix_parse_expr,
    generate_range_bound_conversion, generate_range_materialize_list,
    generate_range_materialize_tensor, generate_regex_conversion_expr,
    generate_stream_materialize_conversion, generate_text_bool_expr, generate_try_from_receiver,
    generate_utf8_decode_to_text, is_stream_type, radix_hint,
};
use value_instant::{try_emit_instant_conversion, try_emit_value_scalar_conversion};

/// The `hex`/`bin`/`oct` radix hint of a conversion, for the `inf` text rows.
pub(super) fn radix_hint_of(emitter: &ExprEmitter<'_, '_>, params: &[Symbol]) -> Option<u32> {
    radix_hint(emitter.codegen, params)
}

/// The rounding a float or decimal takes into an integer (`via floor|ceil|
/// half_even|trunc`, need ea7cfde1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Rounding {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

impl Rounding {
    /// The `f64` method that applies the rounding.
    pub(super) fn float_method(self) -> &'static str {
        match self {
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::HalfEven => "round_ties_even",
            Self::Trunc => "trunc",
        }
    }

    /// The `faber::dec` rounding helper name suffix; half-even is the bare `round`.
    fn dec_suffix(self) -> &'static str {
        match self {
            Self::Floor => "_floor",
            Self::Ceil => "_ceil",
            Self::HalfEven => "",
            Self::Trunc => "_trunc",
        }
    }
}

/// The rounding hint of a conversion, when its `via` names one.
pub(super) fn rounding_hint_of(
    emitter: &ExprEmitter<'_, '_>,
    params: &[Symbol],
) -> Option<Rounding> {
    params
        .iter()
        .find_map(|param| match emitter.codegen.resolve_symbol(*param) {
            "floor" => Some(Rounding::Floor),
            "ceil" => Some(Rounding::Ceil),
            "half_even" => Some(Rounding::HalfEven),
            "trunc" => Some(Rounding::Trunc),
            _ => None,
        })
}

/// The spelling of the decimal-to-integer rounding helper for `rounding`.
pub(super) fn dec_round_helper(rounding: Option<Rounding>) -> Result<String, CodegenError> {
    Ok(format!(
        "{}{}",
        helper(&DEC_ROUND)?,
        rounding.map_or("", Rounding::dec_suffix)
    ))
}

/// The `be`/`le` endian hint of a conversion, for the `inf` bytes rows.
pub(super) fn endian_hint_of(
    emitter: &ExprEmitter<'_, '_>,
    params: &[Symbol],
) -> Option<radix_codegen_shared::hints::EndianHint> {
    endian_hint(emitter.codegen, params)
}

pub(crate) fn generate_conversion_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let HirConversionTarget::Type(target_id) = target;
    if let Some((policy, width, lo, hi, hi_inclusive)) =
        crate::float_cell::ranged_float_cell(emitter.types, *target_id)
    {
        return generate_ranged_float_conversion(
            emitter,
            source,
            *target_id,
            policy,
            width,
            (lo, hi, hi_inclusive),
            params,
            recovery,
            result_ty,
        );
    }
    if let Some(width) = crate::float_cell::trapping_float_cell(emitter.types, *target_id) {
        return generate_trapping_float_conversion(
            emitter, source, *target_id, width, params, recovery, result_ty,
        );
    }
    if let Some(width) = crate::float_cell::saturating_float_cell(emitter.types, *target_id) {
        return generate_saturating_float_conversion(
            emitter, source, *target_id, width, params, recovery, result_ty,
        );
    }
    generate_conversion_routes(emitter, source, target, params, recovery, result_ty)
}

/// `place ↞ src` over an equal-lane register: store one element cast per lane into the
/// place, the emit the retired `↤` bridge ran. Other families, a right-associated chain,
/// a `via` policy or a `⊥` default fail closed on this backend.
pub(super) fn generate_shaped_conversion_assign(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    assignment: &radix_hir::HirShapedConversionAssign,
) -> Result<(), CodegenError> {
    let unsupported =
        || radix_codegen_shared::shaped_conversion_target_unsupported_named("HirRust");
    let Some((source_ty, target_ty)) = assignment.source.ty.zip(expr.ty) else {
        return Err(unsupported());
    };
    let types = emitter.types;
    let (Type::Vector(_, _), Type::Vector(to, to_width)) = (
        crate::float_cell::bare_view(types, source_ty),
        crate::float_cell::bare_view(types, target_ty),
    ) else {
        return Err(unsupported());
    };
    if assignment.recovery.is_some()
        || !assignment.params.is_empty()
        || matches!(
            assignment.source.kind,
            HirExpressionKind::ConversionAssign { .. }
                | HirExpressionKind::ShapedConversionAssign(_)
        )
    {
        return Err(unsupported());
    }
    super::ops::write_assignment_place(emitter, &assignment.target)?;
    emitter.writer.write(" = ");
    generate_vector_element_conversion(emitter, &assignment.source, *to, *to_width)
}

/// Preserve the native tensor-width emitter and the per-lane register cast on the
/// authored shaped arrow. Other families, and a `via` policy or `⊥` default on a
/// register, fail closed on this backend.
pub(super) fn generate_shaped_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    cast: &radix_hir::HirShapedConversion,
) -> Result<(), CodegenError> {
    let unsupported =
        || radix_codegen_shared::shaped_conversion_target_unsupported_named("HirRust");
    let Some((source_ty, target_ty)) = cast.source.ty.zip(expr.ty) else {
        return Err(unsupported());
    };
    let types = emitter.types;
    let source = crate::float_cell::bare_view(types, source_ty);
    let target = crate::float_cell::bare_view(types, target_ty);
    let (Type::Tensor(from, _), Type::Tensor(to, _)) = (source, target) else {
        return match (source, target) {
            // `vector<T, [N]> ↠ U` keeps the lane count: one element cast per lane into the
            // Rust array carrier, the emit the retired `↦ vector<U, [N]>` bridge ran.
            (Type::Vector(_, _), Type::Vector(to, to_width)) => {
                if cast.recovery.is_some() || !cast.params.is_empty() {
                    return Err(unsupported());
                }
                generate_vector_element_conversion(emitter, &cast.source, *to, *to_width)
            }
            _ => Err(unsupported()),
        };
    };
    if cast.recovery.is_some() {
        return Err(unsupported());
    }
    let from_width = radix_types::numeric_width::numerus_integer_width(types, *from);
    let to_width = radix_types::numeric_width::numerus_integer_width(types, *to);
    let native_float = |id| {
        matches!(
            crate::float_cell::bare_view(types, id),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        )
    };
    if native_float(*from)
        && let Some(width) = to_width
        && let Some(rounding) = rounding_hint_of(emitter, &cast.params)
        && !width.is_non_native_int()
        && !width.is_wide_int()
        && !width.is_unbounded()
    {
        let src = type_to_rust(emitter.codegen, *from, types);
        let dst = type_to_rust(emitter.codegen, *to, types);
        let method = rounding.float_method();
        let mark = begin_handled_conversion_match(emitter, None);
        emitter.expr(&cast.source)?;
        emitter.writer.write(&format!(
            ".try_convert_elements(|v: {src}| {{ let n = (v as f64).{method}(); if n.is_finite() {{ {dst}::try_from(n as i128).map_err(|_| String::from(\"float outside integer range\")) }} else {{ Err(String::from(\"float outside integer range\")) }} }})"
        ));
        return write_result_conversion_outcome_at(
            emitter,
            mark,
            None,
            radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
            // `try_convert_elements` fails with an owned `String`.
            ResultAbort::Ok,
        );
    }
    let fits_old_emitter = match (from_width, to_width) {
        (Some(from), Some(to)) => {
            !from.is_wide_int()
                && !to.is_wide_int()
                && !from.is_unbounded()
                && !to.is_unbounded()
                && (!to.is_non_native_int() || from.is_non_native_int())
        }
        (Some(from), None) => !from.is_wide_int() && !from.is_unbounded() && native_float(*to),
        (None, None) => native_float(*from) && native_float(*to),
        (None, Some(_)) => false,
    };
    if cast.params.is_empty()
        && fits_old_emitter
        && try_emit_tensor_conversion(emitter, &cast.source, source, target_ty, target)?
    {
        Ok(())
    } else {
        Err(unsupported())
    }
}

/// `↦ trapping|saturating<W, lo…hi>` (or `‥`): convert to the bare float of the
/// cell's width, then apply the range/NaN check (for `trapping`) or NaN trap
/// plus IEEE-preserving clamp (for `saturating`). Inline, so no helper joins
/// the prelude.
#[allow(clippy::too_many_arguments)]
fn generate_ranged_float_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    policy: radix_types::FloatPolicy,
    width: NumericWidth,
    (lo, hi, hi_inclusive): (u64, u64, bool),
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let ty = width.rust_type();
    let cell = emitter.codegen.scratch(Scratch::Cell);
    let lo_expr = crate::float_cell::float_bits_expr(width, lo);
    let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
    let tail = format!("{:?}", format!(" does not fit in `{display}`"));
    emitter.writer.write(&format!("{{ let {cell}: {ty} = ("));
    generate_conversion_routes(
        emitter,
        source,
        &HirConversionTarget::Type(target),
        params,
        recovery,
        result_ty,
    )?;
    emitter.writer.write(&format!(") as {ty}; "));
    match policy {
        radix_types::FloatPolicy::Trapping => {
            let hi_expr = crate::float_cell::float_bits_expr(width, hi);
            let hi_op = if hi_inclusive { "<=" } else { "<" };
            emitter.writer.write(&format!(
                "if {cell} >= {lo_expr} && {cell} {hi_op} {hi_expr} {{ {cell} }} else {{ "
            ));
            write_ranged_float_conversion_failure(emitter, &cell, ty, &tail, target, recovery)?;
            emitter.writer.write(" } }");
        }
        radix_types::FloatPolicy::Saturating => {
            let hi_clamp =
                crate::float_cell::ranged_float_clamp_upper_expr(width, hi, hi_inclusive);
            emitter.writer.write(&format!("if {cell}.is_nan() {{ "));
            write_ranged_float_conversion_failure(emitter, &cell, ty, &tail, target, recovery)?;
            emitter.writer.write(&format!(
                " }} else if {cell} < {lo_expr} {{ {lo_expr} }} else if {cell} > {hi_clamp} {{ {hi_clamp} }} else {{ {cell} }} }}"
            ));
        }
    }
    Ok(())
}

/// `↦ saturating<f32|f64>`: convert to the bare float of the cell's width, then
/// trap on NaN and clamp to the finite endpoints. Inline, so no helper joins the
/// prelude.
fn generate_saturating_float_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    width: NumericWidth,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let ty = width.rust_type();
    let cell = emitter.codegen.scratch(Scratch::Cell);
    let display = format!("saturating<{}>", width.faber_spelling("float"));
    let tail = format!("{:?}", format!(" does not fit in `{display}`"));
    let (lo_expr, hi_expr) = crate::float_cell::unranged_saturating_bounds(width);
    emitter.writer.write(&format!("{{ let {cell}: {ty} = ("));
    generate_conversion_routes(
        emitter,
        source,
        &HirConversionTarget::Type(target),
        params,
        recovery,
        result_ty,
    )?;
    emitter.writer.write(&format!(") as {ty}; "));
    emitter.writer.write(&format!("if {cell}.is_nan() {{ "));
    write_ranged_float_conversion_failure(emitter, &cell, ty, &tail, target, recovery)?;
    emitter.writer.write(&format!(
        " }} else if {cell} < {lo_expr} {{ {lo_expr} }} else if {cell} > {hi_expr} {{ {hi_expr} }} else {{ {cell} }} }}"
    ));
    Ok(())
}

/// Emit the failure branch of an explicit ranged-float conversion: authored `⊥`
/// recovery, handled/propagated `String` error channel, or exit-70 float-store trap.
fn write_ranged_float_conversion_failure(
    emitter: &mut ExprEmitter<'_, '_>,
    cell: &str,
    ty: &str,
    tail: &str,
    target: TypeId,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        return write_recovery_value_as(emitter, recovery, Some(target));
    }
    let routes_string =
        crate::types::throw_payload_stringifies(emitter.codegen.current_err_ty(), emitter.types);
    if routes_string && let Some(label) = emitter.policy.handled_result_label {
        emitter.writer.write(&format!(
            "break '{label} Err(format!(\"{{}}{{}}\", {cell}, {tail}))"
        ));
        return Ok(());
    }
    if routes_string && conversion_propagates(emitter, recovery) {
        emitter.writer.write(&format!(
            "Err::<{ty}, String>(format!(\"{{}}{{}}\", {cell}, {tail}))?"
        ));
        return Ok(());
    }
    emitter.writer.write(&format!(
        "{}format_args!(\"{{}}{{}}\", {cell}, {tail}))",
        super::trap_form::fail_open()
    ));
    Ok(())
}

/// `↦ trapping<W>`: the conversion to the bare float of the cell's width,
/// checked once on its result (N7e D1, D3). A non-finite result takes the
/// authored `⊥` recovery, else panics with `integer overflow`. Inline, so no
/// helper joins the prelude.
fn generate_trapping_float_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    width: radix_types::NumericWidth,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let ty = width.rust_type();
    let cell = emitter.codegen.scratch(Scratch::Cell);
    emitter.writer.write(&format!("{{ let {cell}: {ty} = "));
    generate_conversion_routes(
        emitter,
        source,
        &HirConversionTarget::Type(target),
        params,
        recovery,
        result_ty,
    )?;
    emitter
        .writer
        .write(&format!("; if {cell}.is_finite() {{ {cell} }} else {{ "));
    if let Some(recovery) = recovery {
        write_recovery_value_as(emitter, recovery, Some(target))?;
    } else {
        emitter.writer.write(&super::trap_form::fail_open());
        emitter.writer.write("\"integer overflow\")");
    }
    emitter.writer.write(" } }");
    Ok(())
}

/// The conversion routes of `↦`, by target; a float cell reads as its bare
/// float here, and the `trapping` check wraps the result.
fn generate_conversion_routes(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let HirConversionTarget::Type(target_id) = target
        && (words::try_generate_words_conversion(emitter, source, *target_id, params, recovery)?
            || pages::try_generate_pages_conversion(emitter, source, *target_id, params, recovery)?)
    {
        return Ok(());
    }
    if let HirConversionTarget::Type(target_id) = target
        && let Type::SizedNumeric(
            Primitive::Float,
            width @ (NumericWidth::F16 | NumericWidth::BF16),
        ) = crate::float_cell::bare_view(emitter.types, *target_id)
    {
        let source_ty = source
            .ty
            .map(|source_id| crate::float_cell::bare_view(emitter.types, source_id));
        let already_rounded = matches!(
            source_ty,
            Some(Type::SizedNumeric(Primitive::Float, source_width)) if *source_width == *width
        );
        // Raw-bit conversions already decode the exact half representation;
        // recoding them would canonicalize payloads and is not a value cast.
        let raw_bits = matches!(source_ty, Some(Type::Bits(_)));
        if !already_rounded && !raw_bits {
            let (decode, encode) = if *width == NumericWidth::F16 {
                (
                    &radix_codegen_shared::runtime_api::FLOAT_F16_BITS_TO_F32,
                    &radix_codegen_shared::runtime_api::FLOAT_F32_TO_F16_BITS,
                )
            } else {
                (
                    &radix_codegen_shared::runtime_api::FLOAT_BF16_BITS_TO_F32,
                    &radix_codegen_shared::runtime_api::FLOAT_F32_TO_BF16_BITS,
                )
            };
            let decode = helper(decode)?;
            let encode = helper(encode)?;
            emitter.writer.write(&decode);
            emitter.writer.write("(");
            emitter.writer.write(&encode);
            emitter.writer.write("((");
            generate_conversion_routes_unrounded(
                emitter, source, target, params, recovery, result_ty,
            )?;
            // Some routes (notably decimal → float) produce f64. The Rust half
            // carrier is f32, so narrow before encoding the destination format.
            emitter.writer.write(") as f32))");
            return Ok(());
        }
    }

    generate_conversion_routes_unrounded(emitter, source, target, params, recovery, result_ty)
}

/// Emit the ordinary conversion expression before applying any half-width
/// storage rounding at the wrapper above.
fn generate_conversion_routes_unrounded(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    // Emit-arm detection probe: records which arm handles this conversion for
    // the conversion coverage matrix. Inert outside the measurement path.
    let HirConversionTarget::Type(target_id) = target;
    let _arm_frame = conversio_arm_begin(source.ty, Some(*target_id));

    // The source type is advisory but important: text conversions get parsing
    // and truthiness semantics, while other primitive conversions are emitted
    // as formatting or casts only after the typechecker has accepted them.
    let target_resolved = crate::float_cell::bare_view(emitter.types, *target_id);
    let bounded_byte = source.ty.and_then(|ty| {
        let (marker, payload) = emitter.types.peel_access_marker(ty);
        matches!(emitter.types.get(payload), Type::BoundedBytes { .. }).then_some((marker, payload))
    });
    let byte_view_source =
        bounded_byte.is_some_and(|(marker, _)| marker == Some(radix_types::AccessMarker::Ref));
    let fixed_list_view = super::source_expr_ty(emitter, source).and_then(|ty| {
        let (marker, payload) = emitter.types.peel_access_marker(ty);
        (marker == Some(radix_types::AccessMarker::Ref)
            && matches!(emitter.types.get(payload), Type::BoundedArray { .. }))
        .then_some(payload)
    });
    let source_ty = source.ty.map(|ty| {
        let ty = fixed_list_view
            .or(bounded_byte.map(|(_, payload)| payload))
            .unwrap_or_else(|| emitter.types.peel_access_marker(ty).1);
        crate::float_cell::bare_view(emitter.types, ty)
    });

    if let Some(recovery) = recovery
        && generate_optional_source_default(emitter, source, *target_id, recovery)?
    {
        return Ok(());
    }

    if let Some(source_resolved) = source_ty
        && try_generate_record_genus_conversion(
            emitter,
            source,
            source_resolved,
            *target_id,
            target_resolved,
        )?
    {
        return Ok(());
    }

    // Width-changing bits lists and primitive byte buffers preserve patterns
    // through a byte stream, never through per-element numeric casts.
    if bits_list::try_generate_bits_list_width_conversion(
        emitter, source, *target_id, params, recovery,
    )? {
        return Ok(());
    }
    if let Some(source_resolved) = source_ty
        && try_numeric_list_conversion(
            emitter,
            source,
            source_resolved,
            *target_id,
            target_resolved,
            recovery,
        )?
    {
        return Ok(());
    }
    radix_codegen_shared::reject_list_width_decode(
        emitter.types,
        source.ty,
        *target_id,
        endian_hint(emitter.codegen, params).is_some(),
        "HirRust",
    )?;
    // `lista<b16> ↦ string` (UTF-16 decode), `lista<b32> ↦ string` (UTF-32) and
    // the encodes have no Rust arm: the stringify and empty-vector fallbacks are
    // wrong programs. The 8-bit pair is the `octeti` (en `bytes`) conversion and
    // keeps its UTF-8 emission.
    if bits_text::try_generate_bits_text_conversion(emitter, source, *target_id, recovery)? {
        return Ok(());
    }
    if !source.ty.is_some_and(|source_ty| {
        radix_codegen_shared::is_byte_text_conversion(emitter.types, source_ty, *target_id)
    }) {
        radix_codegen_shared::reject_list_text_conversion(
            emitter.types,
            source.ty,
            *target_id,
            "HirRust",
        )?;
    }

    if generate_bits_conversion(emitter, source, source_ty, target_resolved)? {
        return Ok(());
    }

    if super::big_integer_int::try_generate_conversion(
        emitter, source, *target_id, params, recovery,
    )? {
        return Ok(());
    }

    if generate_exact_root_conversion(emitter, source, *target_id, recovery)? {
        return Ok(());
    }

    if let (HirExpressionKind::Array(elements), Type::Vector(elem, width)) =
        (&source.kind, target_resolved)
    {
        return generate_vector_literal_expr(emitter, elements, *elem, *width);
    }

    if let Type::Matrix(elem, shape) = target_resolved
        && aggregate::generate_matrix_literal_expr(emitter, source, *elem, *shape)?
    {
        return Ok(());
    }

    if let (Some(Type::Range(source_bound, _)), target_resolved) =
        (source_ty.as_ref(), target_resolved)
    {
        match target_resolved {
            Type::Array(_) => return generate_range_materialize_list(emitter, source),
            Type::Tensor(_, _) => return generate_range_materialize_tensor(emitter, source),
            Type::Range(target_bound, _) => {
                return generate_range_bound_conversion(
                    emitter,
                    source,
                    *source_bound,
                    *target_id,
                    *target_bound,
                    recovery,
                );
            }
            _ => {}
        }
    }

    // WHY: `sermo ↦ T` materialization dispatches on `T`, not on the route.
    // The typechecker has already validated the target is in the supported
    // set. Codegen wraps the source expression in a mutable let-binding so
    // the drain loop can borrow it mutably regardless of whether the source
    // was an rvalue expression (e.g. `ad '...'`) or a named binding.
    if let Some(source_resolved) = source_ty
        && is_stream_type(emitter.codegen, source_resolved)
    {
        return generate_stream_materialize_conversion(
            emitter,
            source,
            source_resolved,
            *target_id,
            target_resolved,
            recovery,
        );
    }

    // Loop binders and scalar text indexes use Rust `char`; a bounded-text
    // storage slot with the same HIR type instead uses a runtime wrapper.
    if matches!(target_resolved, Type::Primitive(Primitive::String))
        && super::is_scalar_char_carrier(emitter, source)
    {
        super::generate_postfix_receiver(emitter, source)?;
        emitter.writer.write(".to_string()");
        return Ok(());
    }

    // D10.6: `littera` text rows and the `code` hint.
    if let Some(source_resolved) = source_ty
        && character::try_emit_character_conversion(
            emitter,
            source,
            source_resolved,
            *target_id,
            target_resolved,
            params,
            recovery,
        )?
    {
        return Ok(());
    }

    match (source_ty, target_resolved) {
        // decimal-widths D5: text → decimal parses decimal text at the
        // width's fixed scale (round-half-even carrier conversion), not a
        // plain `.parse::<i64>()`.
        (
            Some(Type::Primitive(Primitive::String)),
            Type::SizedNumeric(Primitive::Int, target_width),
        ) if target_width.is_decimal() => {
            generate_decimal_parse_expr(emitter, source, *target_width, recovery)
        }
        // D11.7: an explicit `↦ d64` from a decimal stores: the exact value
        // rounds half-even to scale 8; out of range fails (`⊥` recovers).
        (
            Some(Type::SizedNumeric(Primitive::Int, source_width)),
            Type::SizedNumeric(Primitive::Int, target_width),
        ) if source_width.is_decimal() && target_width.is_decimal() => {
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter
                .writer
                .write(&format!("{}(", helper(&DEC_TRY_STORE)?));
            super::decimal::write_dec(emitter, source)?;
            emitter.writer.write(")");
            write_option_conversion_outcome(
                emitter,
                mark,
                recovery,
                "text to integer conversion out of range",
            )
        }
        // D2.6: a decimal renders in its shortest form.
        (
            Some(Type::SizedNumeric(Primitive::Int, source_width)),
            Type::Primitive(Primitive::String),
        ) if source_width.is_decimal() => {
            emitter.writer.write(&format!("{}(", helper(&DEC_FMT)?));
            super::decimal::write_dec(emitter, source)?;
            emitter.writer.write(")");
            Ok(())
        }
        // decimal-widths D5: decimal → integer rounds half-even to the
        // integer carrier, then range-checks the target width.
        (
            Some(Type::SizedNumeric(Primitive::Int, source_width)),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _),
        ) if source_width.is_decimal() && is_number_target(target_resolved) => {
            let target_text = type_to_rust(emitter.codegen, *target_id, emitter.types);
            let rounding = rounding_hint_of(emitter, params);
            emit_decimal_to_integer(emitter, source, &target_text, recovery, rounding)
        }
        // decimal-widths D5: integer → decimal multiplies by the width's
        // scale (checked carrier fit).
        (
            Some(
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. },
            ),
            Type::SizedNumeric(Primitive::Int, target_width),
        ) if target_width.is_decimal() => {
            let carrier = radix_codegen_shared::decimal::decimal_carrier_rust_type(*target_width)
                .ok_or_else(|| CodegenError {
                message: "decimal conversion requires a decimal carrier".to_owned(),
                args: Vec::new(),
            })?;
            let scale = radix_codegen_shared::decimal::decimal_scale_factor(*target_width)
                .ok_or_else(|| CodegenError {
                    message: "decimal conversion requires a decimal scale".to_owned(),
                    args: Vec::new(),
                })?;
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emit_integer_to_decimal(emitter, source, carrier, scale)?;
            emitter.writer.write(".ok()");
            write_option_conversion_outcome(
                emitter,
                mark,
                recovery,
                "text to integer conversion out of range",
            )?;
            Ok(())
        }
        // D11.7: decimal → float divides the exact carrier by its scale
        // (`carrier as f64 / 10^k`, one rounding).
        (
            Some(Type::SizedNumeric(Primitive::Int, source_width)),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _),
        ) if source_width.is_decimal() => {
            emitter.writer.write(&format!("{}(", helper(&DEC_F64)?));
            super::decimal::write_dec(emitter, source)?;
            emitter.writer.write(")");
            Ok(())
        }
        // decimal-widths D5: float → decimal uses the string round-trip
        // through the width's fixed-scale carrier parse.
        (
            Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)),
            Type::SizedNumeric(Primitive::Int, target_width),
        ) if target_width.is_decimal() => {
            generate_decimal_parse_expr(emitter, source, *target_width, recovery)
        }
        (
            Some(
                Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. },
            ),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _),
        ) => {
            let width = effective_width(emitter.types, *target_id);
            let text = width.map_or("i64", crate::types::numeric_carrier_rust_type);
            let exact_range = width
                .and_then(|width| width.is_non_native_int().then_some(width))
                .and_then(|width| width.integer_range());
            let widen_to = parse_result_widening_type(
                emitter.codegen,
                emitter.types,
                *target_id,
                text,
                result_ty,
            );
            if widen_to.is_some() {
                emitter.writer.write("(");
            }
            if let Some(radix) = radix_hint(emitter.codegen, params) {
                generate_radix_parse_expr(
                    emitter,
                    source,
                    radix,
                    *target_id,
                    recovery,
                    text,
                    exact_range,
                )?;
            } else {
                generate_parse_expr(emitter, source, text, *target_id, recovery, exact_range)?;
            }
            if let Some(widen) = widen_to {
                emitter.writer.write(") as ");
                emitter.writer.write(&widen);
            }
            Ok(())
        }
        (
            Some(Type::Primitive(Primitive::String)),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _),
        ) => {
            let width = effective_width(emitter.types, *target_id)
                .map_or("f64", radix_types::NumericWidth::rust_type);
            generate_parse_expr(emitter, source, width, *target_id, recovery, None)
        }
        (Some(Type::Primitive(Primitive::String)), Type::Primitive(Primitive::Bool)) => {
            generate_text_bool_expr(emitter, source, recovery)
        }
        (
            Some(
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _),
            ),
            Type::BoundedAscii { capacity },
        ) if radix_hint(emitter.codegen, params).is_some() => {
            generate_ascii_format_pack_expr(emitter, source, *capacity, result_ty, params, recovery)
        }
        (
            Some(Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )),
            Type::Primitive(Primitive::String),
        ) => {
            // ER-19 / F1: `length()` already emits ` as i64`. A postfix
            // `.to_string()` binds tighter than `as`, so the receiver must
            // be parenthesized: `(<expr> as i64).to_string()`.
            // Authority is `generate_postfix_receiver` (HIR-shape / rust_as
            // method names), not a second unconditional wrap.
            super::generate_postfix_receiver(emitter, source)?;
            write_owned_text_suffix(emitter.writer);
            Ok(())
        }
        (Some(_), Type::Primitive(Primitive::String))
            if source
                .ty
                .is_some_and(|ty| emitter.types.ascii_payload_widens_to_textus(ty)) =>
        {
            emitter.expr(source)?;
            emitter.writer.write(".to_textus()");
            Ok(())
        }
        // D7: bounded ASCII copies its initialized prefix into the unbounded
        // carrier before any text conversion is applied.
        (Some(Type::BoundedAscii { .. }), Type::Primitive(Primitive::Ascii)) => {
            emitter.expr(source)?;
            emitter.writer.write(".to_ascii()");
            Ok(())
        }
        (Some(Type::BoundedAscii { .. }), Type::Primitive(Primitive::String)) => {
            emitter.expr(source)?;
            emitter.writer.write(".to_ascii().to_textus()");
            Ok(())
        }
        // D7: bounded text copies its initialized scalar prefix into the
        // unbounded carrier before any text operation is applied.
        (Some(Type::BoundedString { .. }), Type::Primitive(Primitive::String)) => {
            emitter.expr(source)?;
            emitter.writer.write(".to_textus()");
            Ok(())
        }
        // D7: the host carrier performs the scalar-count check and returns its
        // recoverable overflow, which this helper maps to `⇥` / propagation.
        (Some(Type::Primitive(Primitive::String)), Type::BoundedString { capacity }) => {
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            let prefix = format!("faber::TextusN::<{capacity}>::try_from_textus(&");
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            generate_try_from_receiver(
                emitter,
                source,
                &prefix,
                "text to bounded text conversion failed",
                recovery,
            )
        }
        // need 2fc3aac7: a length range is a plain `Vec<T>`, so a list built
        // from it is a copy.
        (Some(Type::RangedArray { .. }), Type::Array(_)) => {
            emitter.expr(source)?;
            emitter.writer.write(".clone()");
            Ok(())
        }
        // A list or bounded list becomes a length range when its length is in
        // the destination range; otherwise the conversion fails on `⊥`/`⇥`.
        (
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }),
            Type::RangedArray { min, max, .. },
        ) => {
            let max = max.map_or_else(|| "None".to_owned(), |max| format!("Some({max})"));
            generate_bounded_bridge_conversion(
                emitter,
                source,
                "faber::lista_range::checked(&(",
                &format!("), {min}, {max}"),
                "list to ranged list conversion failed",
                false,
                recovery,
            )
        }
        // Bounded carriers with different element representations cannot be copied.
        (
            Some(Type::BoundedArray { element: from, capacity: source_capacity }),
            Type::Array(element) | Type::BoundedArray { element, .. },
        ) if same_width_bits_reinterpretation(
            &type_from_id(*from, emitter.types),
            &type_from_id(*element, emitter.types),
        ) => {
            let from = type_from_id(*from, emitter.types);
            let to = type_from_id(*element, emitter.types);
            let element = type_to_rust(emitter.codegen, *element, emitter.types);
            let per_element = match to {
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
                    format!("{element}::from_bits(*pattern)")
                }
                _ if matches!(from, Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)) => {
                    "pattern.to_bits()".to_owned()
                }
                _ => format!("*pattern as {element}"),
            };
            let bounded = if let Type::BoundedArray { capacity, .. } = target_resolved {
                if !capacity_fits(*source_capacity, *capacity, emitter.types) {
                    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
                }
                let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
                let mark = begin_handled_conversion_match(emitter, recovery);
                emitter.writer.write(&format!("faber::ListaN::<{element}, {capacity}>::try_from_lista(&("));
                Some(mark)
            } else {
                None
            };
            emitter.writer.write("(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(").iter().map(|pattern| {per_element}).collect::<Vec<{element}>>()"));
            if let Some(mark) = bounded {
                // `write_closed_result_conversion_outcome` closes the
                // `try_from_lista(` call itself, like the unbounded-source arm
                // below; only the `&(` grouping closes here.
                emitter.writer.write(")");
                write_closed_result_conversion_outcome(emitter, mark, recovery, radix_runtime_contract::trap::text::LIST_TO_BOUNDED_FAILED, ResultAbort::Ok)
            } else {
                Ok(())
            }
        }
        // D7: bounded list copies its initialized prefix into `Vec<T>`; the
        // reverse direction is fail-closed on `len > N`.
        (Some(Type::BoundedArray { .. }), Type::Array(_)) => {
            if let HirExpressionKind::Array(_) = &source.kind {
                // A list literal painted through the D7 bridge already emits
                // as `Vec<T>`; the carrier method only exists on `ListaN`.
                emitter.expr_as_type(source, *target_id)?;
                return Ok(());
            }
            emitter.expr(source)?;
            emitter.writer.write(if fixed_list_view.is_some() { ".to_vec()" } else { ".to_lista()" });
            Ok(())
        }
        // Numeric lists convert each element before applying the bounded bridge.
        (
            Some(Type::Array(from)),
            Type::Array(element) | Type::BoundedArray { element, .. },
        ) if matches!(type_from_id(*element, emitter.types), Type::SizedNumeric(Primitive::Int, NumericWidth::Inf))
            && matches!(type_from_id(*from, emitter.types), Type::Primitive(Primitive::Float | Primitive::Int) | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)) =>
        {
            let from_float = matches!(type_from_id(*from, emitter.types), Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _));
            if from_float || matches!(target_resolved, Type::BoundedArray { .. }) {
                super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            }
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("(");
            emitter.expr(source)?;
            if from_float {
                emitter.writer.write(").iter().map(|value| faber::Magnus::from_f64(*value as f64).ok()).collect::<Option<Vec<faber::Magnus>>>()");
            } else {
                emitter.writer.write(").iter().map(|value| Some(faber::Magnus::from_i128(*value as i128))).collect::<Option<Vec<faber::Magnus>>>()");
            }
            if let Type::BoundedArray { capacity, .. } = target_resolved {
                let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
                emitter.writer.write(&format!(".and_then(|values| faber::ListaN::<faber::Magnus, {capacity}>::try_from_lista(&values).ok())"));
            }
            write_option_conversion_outcome(emitter, mark, recovery, "list to bounded list conversion failed")
        }
        // Same-width bits↔numeric bounded targets (need 1349eb6454): each
        // element's pattern is re-read as the target element — `as` between
        // same-width integers keeps the pattern, and the IEEE pairs move
        // through `to_bits`/`from_bits` — while the shared bridge still
        // enforces the bound fail-closed, matching the runner's bounded
        // reinterpretation. A `list<b8>` source arrives as the byte
        // primitive, so its elements read as `b8` here.
        (
            Some(source_list @ (Type::Array(_) | Type::Primitive(Primitive::Bytes))),
            Type::BoundedArray { element, capacity },
        ) if {
            let from = match source_list {
                Type::Array(element) => type_from_id(*element, emitter.types),
                _ => Type::Bits(radix_types::BitsWidth::B8),
            };
            same_width_bits_reinterpretation(&from, &type_from_id(*element, emitter.types))
        } =>
        {
            let from = match source_list {
                Type::Array(element) => type_from_id(*element, emitter.types),
                _ => Type::Bits(radix_types::BitsWidth::B8),
            };
            let to = type_from_id(*element, emitter.types);
            let element = type_to_rust(emitter.codegen, *element, emitter.types);
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            // A float target reads the integer pattern directly; an `f64`
            // source writes its IEEE pattern into the bits carrier; the
            // integer pairs keep the pattern through `as`.
            let per_element = match to {
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
                    format!("{element}::from_bits(*pattern)")
                }
                _ if matches!(
                    from,
                    Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
                        | Type::Primitive(Primitive::Float)
                ) =>
                {
                    "pattern.to_bits()".to_owned()
                }
                _ => format!("*pattern as {element}"),
            };
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter
                .writer
                .write(&format!("faber::ListaN::<{element}, {capacity}>::try_from_lista(&("));
            emitter.expr(source)?;
            // `iter` keeps the source binding available for later statements
            // and the collected `Vec` is an owned temporary the bridge copies
            // from, like the bounded resize arm below.
            emitter.writer.write(".iter()");
            emitter.writer.write(&format!(
                ".map(|pattern| {per_element}).collect::<Vec<{element}>>())"
            ));
            write_closed_result_conversion_outcome(
                emitter,
                mark,
                recovery,
                radix_runtime_contract::trap::text::LIST_TO_BOUNDED_FAILED,
                ResultAbort::Ok,
            )
        }
        (
            Some(
                Type::Array(_)
                | Type::RangedArray { .. }
                // `list<b8>` reads as the byte primitive (need 6a13d711); its
                // equal-carrier bounded targets (`b8`/`u8` elements) keep the
                // same `try_from_lista` bridge as the `Vec<u8>` lists.
                | Type::Primitive(Primitive::Bytes),
            ),
            Type::BoundedArray { element, capacity },
        ) => {
            let element = *element;
            let capacity = *capacity;
            let element = type_to_rust(emitter.codegen, element, emitter.types);
            let capacity = format_figura(capacity, emitter.types, emitter.codegen.interner());
            let prefix = format!("faber::ListaN::<{element}, {capacity}>::try_from_lista(&");
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            generate_try_from_receiver(
                emitter,
                source,
                &prefix,
                "list to bounded list conversion failed",
                recovery,
            )
        }
        // D7 bounded↔bounded resizes and carrier crossings compose the two
        // settled bridges: bounded → unbounded copies the initialized prefix,
        // unbounded → bounded re-enforces the target bound fail-closed.
        (
            Some(Type::BoundedArray { element: from, capacity: source_capacity }),
            Type::BoundedArray { element, capacity },
        ) if emitter.types.equals(*from, *element) && {
            // Identity-width resizes keep the plain-copy identity arm; only a
            // real bound change composes the round-trip bridge.
            let target_cap = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            let source_cap = source
                .ty
                .and_then(|ty| match type_from_id(ty, emitter.types) {
                    Type::BoundedArray { capacity, .. } => Some(format_figura(
                        capacity,
                        emitter.types,
                        emitter.codegen.interner(),
                    )),
                    _ => None,
                });
            source_cap.is_none_or(|cap| cap != target_cap)
        } =>
        {
            let infallible = capacity_fits(*source_capacity, *capacity, emitter.types);
            let element = type_to_rust(emitter.codegen, *element, emitter.types);
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            generate_bounded_bridge_conversion(
                emitter,
                source,
                &format!("faber::ListaN::<{element}, {capacity}>::try_from_lista(&("),
                if fixed_list_view.is_some() { ")" } else { ").to_lista()" },
                "list to bounded list conversion failed",
                infallible,
                recovery,
            )
        }
        (Some(Type::BoundedArray { capacity: source_capacity, .. }), Type::BoundedBytes { capacity }) => {
            let infallible = capacity_fits(*source_capacity, *capacity, emitter.types);
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            generate_bounded_bridge_conversion(
                emitter,
                source,
                &format!("faber::OctetiN::<{capacity}>::try_from_octeti(&("),
                if fixed_list_view.is_some() { ")" } else { ").to_lista()" },
                "bounded list to bounded list<b8> conversion failed",
                infallible,
                recovery,
            )
        }
        (Some(Type::BoundedArray { .. }), Type::BoundedString { capacity }) => {
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            generate_bounded_bridge_conversion(
                emitter,
                source,
                // The operand is the materialized `Vec`, which prints through
                // `Debug` as the list literal (`[1, 2]`).
                &format!("faber::TextusN::<{capacity}>::try_from_textus(&format!(\"{{:?}}\", ("),
                if fixed_list_view.is_some() { ")[..])" } else { ").to_lista())" },
                "bounded list to bounded text conversion failed",
                false,
                recovery,
            )
        }
        (Some(Type::BoundedAscii { capacity: source_capacity }), Type::BoundedAscii { capacity })
            if {
                let target_cap =
                    format_figura(*capacity, emitter.types, emitter.codegen.interner());
                let source_cap = source
                    .ty
                    .and_then(|ty| match type_from_id(ty, emitter.types) {
                        Type::BoundedAscii { capacity } => Some(format_figura(
                            capacity,
                            emitter.types,
                            emitter.codegen.interner(),
                        )),
                        _ => None,
                    });
                source_cap.is_none_or(|cap| cap != target_cap)
            } =>
        {
            let infallible = capacity_fits(*source_capacity, *capacity, emitter.types);
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            generate_bounded_bridge_conversion(
                emitter,
                source,
                &format!("faber::AsciiN::<{capacity}>::try_from_ascii(&("),
                ").to_ascii()",
                "bounded ascii resize conversion failed",
                infallible,
                recovery,
            )
        }
        // D7: bounded bytes copies its initialized prefix into `Vec<u8>`; the
        // reverse direction is fail-closed on `len > N`.
        (Some(Type::BoundedBytes { .. }), Type::Primitive(Primitive::Bytes)) => {
            emitter.expr(source)?;
            emitter.writer.write(if byte_view_source {
                ".to_vec()"
            } else {
                ".to_octeti()"
            });
            Ok(())
        }
        (Some(Type::Primitive(Primitive::Bytes)), Type::BoundedBytes { capacity }) => {
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            let prefix = format!("faber::OctetiN::<{capacity}>::try_from_octeti(&");
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            generate_try_from_receiver(
                emitter,
                source,
                &prefix,
                radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED,
                recovery,
            )
        }
        // D7: the host carrier performs the len <= N check and returns its
        // recoverable overflow, which this helper maps to `⇥` / propagation.
        (Some(Type::Primitive(Primitive::Ascii)), Type::BoundedAscii { capacity }) => {
            let capacity = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            let prefix = format!("faber::AsciiN::<{capacity}>::try_from_ascii(&");
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            generate_try_from_receiver(
                emitter,
                source,
                &prefix,
                "ascii to bounded ascii conversion failed",
                recovery,
            )
        }
        (Some(Type::Primitive(Primitive::String)), Type::Primitive(Primitive::Ascii)) => {
            generate_try_from_receiver(
                emitter,
                source,
                "faber::Ascii::try_from_textus(&",
                "text to ascii conversion failed",
                recovery,
            )
        }
        (
            Some(Type::Primitive(Primitive::String | Primitive::Ascii)),
            Type::Primitive(Primitive::Regex),
        ) => generate_regex_conversion_expr(emitter, source, recovery),
        // WHY: UTF-8 encoding must not consume a source place that may be
        // used again. A no-argument format call emits a fresh owned String,
        // so that particular temporary can transfer its allocation.
        // Pairs with `octeti ↦ textus` below; see DEFER-029.
        (Some(Type::Primitive(Primitive::String)), Type::Primitive(Primitive::Bytes)) => {
            emitter.expr(source)?;
            if matches!(&source.kind, HirExpressionKind::FormatCall(_, args) if args.is_empty()) {
                emitter.writer.write(".into_bytes()");
            } else {
                emitter.writer.write(".as_bytes().to_vec()");
            }
            Ok(())
        }
        // WHY: `ascii ↦ octeti` is ASCII encode. ASCII is a strict subset of
        // UTF-8, so the wrapped `String`'s bytes are the byte representation.
        (Some(Type::Primitive(Primitive::Ascii)), Type::Primitive(Primitive::Bytes)) => {
            emitter.expr(source)?;
            emitter.writer.write(".to_textus().into_bytes()");
            Ok(())
        }
        // WHY: `octeti ↦ textus` is UTF-8 decode, which can fail on invalid
        // byte sequences. Borrows the source so the bytes value is not consumed.
        (Some(Type::Primitive(Primitive::Bytes)), Type::Primitive(Primitive::String)) => {
            generate_utf8_decode_to_text(
                emitter,
                source,
                radix_runtime_contract::trap::text::BYTES_TO_TEXT_FAILED,
                recovery,
            )
        }
        // WHY: `octeti ↦ ascii` narrows bytes to ASCII, failing on any byte ≽ 128
        // independent of UTF-8 validity. Uses `Ascii::try_from_bytes` so the
        // validity check is ASCII-direct, not conflated with UTF-8.
        (Some(Type::Primitive(Primitive::Bytes)), Type::Primitive(Primitive::Ascii)) => {
            generate_try_from_receiver(
                emitter,
                source,
                "faber::Ascii::try_from_bytes(&",
                radix_runtime_contract::trap::text::BYTES_TO_ASCII_FAILED,
                recovery,
            )
        }
        // WHY: `octeti ↦ W via be|le` is a fixed-width endian
        // unpack. be/le stay hex-slot hints; they must not become
        // from_str_radix bases or host-endian from_ne_bytes.
        (
            Some(Type::Primitive(Primitive::Bytes)),
            Type::SizedNumeric(Primitive::Int | Primitive::Float, width),
        ) if endian_hint(emitter.codegen, params).is_some()
            && endian_scalar_codec(*width) =>
        {
            generate_bytes_endian_number_expr(emitter, source, *width, false, params, recovery)
        }
        // WHY: `octeti<N> ↦ W via be|le` reads the bounded carrier's
        // initialized prefix through `to_octeti()` before the same
        // fixed-width endian unpack.
        (
            Some(Type::BoundedBytes { .. }),
            Type::SizedNumeric(Primitive::Int | Primitive::Float, width),
        ) if endian_hint(emitter.codegen, params).is_some()
            && endian_scalar_codec(*width) =>
        {
            generate_bytes_endian_number_expr(emitter, source, *width, !byte_view_source, params, recovery)
        }
        // WHY: `list<b32> ↦ tensor<uK|iK, [shape]>` builds the bit-packed
        // carrier from whole row-padded 32-bit words; the word count must
        // match the shape exactly.
        (Some(Type::Array(word_elem)), target_resolved @ Type::Tensor(packed_elem, _))
            if is_words_list_to_packed_tensor_pair(word_elem, packed_elem, emitter.types) =>
        {
            generate_words_packed_tensor_conversion(
                emitter,
                source,
                *target_id,
                target_resolved,
                recovery,
            )
        }
        // WHY: `tensor<uK|iK, …> ↦ list<b32>` is the infallible word view of
        // the packed carrier (row-padded, trailing padding bits zero).
        (Some(Type::Tensor(packed_elem, _)), Type::Array(word_elem))
            if is_packed_tensor_to_words_list_pair(packed_elem, word_elem, emitter.types) =>
        {
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, None)?;
            let mark = begin_handled_conversion_match(emitter, None);
            emitter.expr(source)?;
            emitter.writer.write(".to_words()");
            write_result_conversion_outcome_at(
                emitter,
                mark,
                None,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
                ResultAbort::OkStatic,
            )
        }
        // WHY: `octeti ↦ tensor<E, [shape]> via be|le` is the bulk typed
        // reinterpretation of the bytes (chunked `from_*_bytes`), not a list
        // conversion; the byte count must match the shape exactly.
        (Some(source_resolved), target_resolved)
            if bytes_tensor::is_bytes_tensor_pair(source_resolved, target_resolved) =>
        {
            bytes_tensor::generate_bytes_tensor_conversion(
                emitter,
                source,
                *target_id,
                target_resolved,
                params,
                recovery,
            )
        }
        // WHY: `octeti ↦ vector<E, W> via be|le` is the register-lane form of
        // the same reinterpretation: one lane chunk per `from_*_bytes`, the
        // byte count matching the vector's literal width exactly.
        (Some(source_resolved), target_resolved)
            if bytes_vector::is_bytes_vector_pair(source_resolved, target_resolved) =>
        {
            bytes_vector::generate_bytes_vector_conversion(
                emitter,
                source,
                target_resolved,
                params,
                recovery,
            )
        }
        // WHY: `vector<E, W> ↦ octeti<N> via be|le` is the inverse encode:
        // each lane's `to_*_bytes` extends the bounded byte store, whose
        // capacity is `W * width` by the checked conversion.
        (Some(source_resolved @ Type::Vector(..)), Type::BoundedBytes { capacity })
            if bytes_vector::is_vector_b8_list_pair(source_resolved, *capacity, emitter.types) =>
        {
            bytes_vector::generate_vector_b8_list_conversion(emitter, source, *capacity, params)
        }
        // WHY: `tensor<E, [shape]> ↦ octeti via be|le` is the infallible
        // inverse of the arm above: flatten row-major, `to_*_bytes` per element.
        (Some(source_resolved), Type::Primitive(Primitive::Bytes))
            if bytes_tensor::is_tensor_bytes_source(source_resolved) =>
        {
            bytes_tensor::generate_tensor_bytes_conversion(emitter, source, source_resolved, params)
        }
        // WHY: `W ↦ octeti<N> via be|le` for a sized numeric scalar is the
        // fixed-width write inverse of `octeti ↦ W`: `to_le_bytes` /
        // `to_be_bytes` into the bounded byte carrier. `N` is the element
        // width, so the row is infallible and takes no recovery plumbing.
        (
            Some(source_resolved @ Type::SizedNumeric(Primitive::Int | Primitive::Float, _)),
            Type::BoundedBytes { capacity },
        ) => bytes_tensor::generate_scalar_bytes_conversion(
            emitter,
            source,
            source_resolved,
            *capacity,
            params,
        ),
        // WHY: `octeti ↦ lista<numerus<u8>>` is a representation change. Both
        // lower to `Vec<u8>`; copy the buffer once instead of boxing through
        // value or walking bytes as list elements.
        (Some(Type::Primitive(Primitive::Bytes)), Type::Array(elem))
            if is_number_u8_type(emitter.types.get(*elem)) =>
        {
            emitter.expr(source)?;
            emitter.writer.write(".to_vec()");
            Ok(())
        }
        // The bounded byte carrier has a distinct representation; copy only
        // its initialized prefix and leave the source available for reuse.
        (Some(Type::BoundedBytes { .. }), Type::Array(elem))
            if is_number_u8_type(emitter.types.get(*elem)) =>
        {
            emitter.expr(source)?;
            emitter.writer.write(if byte_view_source {
                ".to_vec()"
            } else {
                ".to_octeti()"
            });
            Ok(())
        }
        // WHY: `lista<numerus<u8>> ↦ octeti` is representation-identical, but
        // plain Faber values are reusable by-value reads (D-8). Preserve a
        // local/parameter source when the conversion is followed by another
        // read; explicit `own`/`copy` sources remain transfers.
        (Some(Type::Array(elem)), Type::Primitive(Primitive::Bytes))
            if is_number_u8_type(emitter.types.get(*elem)) =>
        {
            emitter.expr(source)?;
            if conversion_source_needs_clone(emitter, source) {
                emitter.writer.write(".clone()");
            }
            Ok(())
        }
        (Some(Type::Primitive(Primitive::Int)), Type::Primitive(Primitive::Float)) => {
            super::ops::generate_parenthesized_as_cast(emitter, source, "f64")
        }
        (
            Some(
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _),
            ),
            Type::Primitive(Primitive::Bool),
        ) => generate_number_bool_expr(emitter, source, recovery),
        // D1.11 / D11.8: `fractus ↦ int<W>` truncates toward zero and is a check —
        // NaN, ±Inf, or a truncation outside `W` fails (`⊥` recovers); never saturates.
        (
            Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)),
            tgt,
        ) if (is_number_target(tgt) || matches!(tgt, Type::Primitive(Primitive::Signed)))
            && radix_types::numeric_width::numerus_integer_width(emitter.types, *target_id)
                .is_some() =>
        {
            let width =
                radix_types::numeric_width::numerus_integer_width(emitter.types, *target_id);
            let rounding = rounding_hint_of(emitter, params);
            generate_checked_float_conversion(emitter, source, width, recovery, rounding)
        }
        // integer targets without a checked integer width (decimal targets took
        // the earlier arm) keep the plain cast.
        (
            Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)),
            tgt,
        ) if is_number_target(tgt) => {
            let target_text = type_to_rust(emitter.codegen, *target_id, emitter.types);
            super::ops::generate_parenthesized_as_cast(emitter, source, &target_text)
        }
        // WHY: `fractus ↦ bivalens` parallels `numerus ↦ bivalens` (non-zero truthiness).
        (
            Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)),
            Type::Primitive(Primitive::Bool),
        ) => {
            emitter.expr(source)?;
            emitter.writer.write(" != 0.0");
            Ok(())
        }
        // WHY: `bivalens ↦ numerus` — `bool as i64` is valid Rust (0/1). No `⊥` default arm.
        (Some(Type::Primitive(Primitive::Bool)), tgt) if is_number_target(tgt) => {
            let target_text = type_to_rust(emitter.codegen, *target_id, emitter.types);
            super::ops::generate_parenthesized_as_cast(emitter, source, &target_text)
        }
        // WHY: `bivalens ↦ fractus` — `bool as f64` is invalid in Rust; use 1.0/0.0.
        (
            Some(Type::Primitive(Primitive::Bool)),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _),
        ) => {
            let float_ty = type_to_rust(emitter.codegen, *target_id, emitter.types);
            emitter.writer.write("if ");
            emitter.expr(source)?;
            emitter.writer.write(" { 1.0 as ");
            emitter.writer.write(&float_ty);
            emitter.writer.write(" } else { 0.0 as ");
            emitter.writer.write(&float_ty);
            emitter.writer.write(" }");
            Ok(())
        }
        // WHY: `ascii ↦ bivalens` parallels `textus ↦ bivalens` (non-empty truthiness).
        (Some(Type::Primitive(Primitive::Ascii)), Type::Primitive(Primitive::Bool)) => {
            generate_text_bool_expr(emitter, source, recovery)
        }
        // WHY: `instans ↦ textus` honors the precision contract on emit — UTC `Z`
        // with no fabricated sub-precision digits (`faber::Instans::to_rfc3339`).
        (
            Some(Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)),
            Type::Primitive(Primitive::String),
        ) => {
            emitter.expr(source)?;
            emitter.writer.write(".to_rfc3339()");
            Ok(())
        }
        (Some(source_resolved), target_resolved) => {
            if try_emit_tensor_conversion(
                emitter,
                source,
                source_resolved,
                *target_id,
                target_resolved,
            )? {
                return Ok(());
            }
            if try_emit_dynamic_collection_element_conversion(
                emitter,
                source,
                source_resolved,
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            if try_emit_collection_conversion(
                emitter,
                source,
                source_resolved,
                *target_id,
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            if try_emit_instant_conversion(
                emitter,
                source,
                source_resolved,
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            if try_emit_json_conversion(
                emitter,
                source,
                source_resolved,
                *target_id,
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            if try_emit_value_scalar_conversion(
                emitter,
                source,
                source_resolved,
                *target_id,
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            if try_emit_value_aggregate_conversion(
                emitter,
                source,
                source_resolved,
                *target_id,
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            if matches!(source_resolved, Type::Primitive(Primitive::Value))
                && matches!(target_resolved, Type::Param(_))
            {
                let target_text = type_to_rust(emitter.codegen, *target_id, emitter.types);
                generate_from_value_extract(
                    emitter,
                    source,
                    &target_text,
                    "value conversion failed",
                    recovery,
                    None,
                )?;
                return Ok(());
            }
            if matches!(target_resolved, Type::Primitive(Primitive::Value))
                && try_emit_into_value_conversion(emitter, source, source_resolved, recovery)?
            {
                return Ok(());
            }
            generate_unspecialized_conversion_target(
                emitter,
                source,
                *target_id,
                target_resolved,
                params,
                recovery,
            )
        }
        (None, target_resolved) => {
            if try_emit_instant_conversion(
                emitter,
                source,
                source_ty.unwrap_or(&Type::Error),
                target_resolved,
                recovery,
            )? {
                return Ok(());
            }
            generate_unspecialized_conversion_target(
                emitter,
                source,
                *target_id,
                target_resolved,
                params,
                recovery,
            )
        }
    }
}

/// Emit a record↔genus conversion as field-by-field construction.
///
/// Typechecking admits this pair only when both sides carry exactly the same
/// field symbols and types, so the conversion is a plain reconstruction: the
/// source is evaluated once, every field is read by name, and a record target
/// writes its fields in sorted-label order with a written-order marker. Returns
/// `false` for every other type pair.
fn try_generate_record_genus_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_resolved: &Type,
    target_id: TypeId,
    target_resolved: &Type,
) -> Result<bool, CodegenError> {
    let struct_def = match (source_resolved, target_resolved) {
        (Type::Record(_), Type::Struct(def)) | (Type::Struct(def), Type::Record(_)) => *def,
        _ => return Ok(false),
    };
    let target_text = type_to_rust(emitter.codegen, target_id, emitter.types);
    // A path or field source stays a place: read and clone each field, never
    // move the whole binding. Any other source is evaluated once into a block
    // temporary and its fields are cloned from there.
    let bare = matches!(
        source.kind,
        HirExpressionKind::Path(_) | HirExpressionKind::Field(..)
    );
    let source_local = emitter.codegen.scratch(Scratch::RecordConversionSource);
    if !bare {
        emitter.writer.write(&format!("{{ let {source_local} = "));
        emitter.expr(source)?;
        emitter.writer.writeln(";");
    }
    emitter.writer.write(&target_text);
    emitter.writer.writeln(" {");
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    let mut result = Ok(());
    emitter.writer.indented(|writer| {
        let mut nested = ExprEmitter::new(codegen, types, writer, policy);
        let write_field = |nested: &mut ExprEmitter<'_, '_>,
                           name: radix_lexer::Symbol|
         -> Result<(), CodegenError> {
            let field = codegen.rust_field_ident(name);
            nested.writer.write(&field);
            nested.writer.write(": ");
            if bare {
                nested.writer.write("(");
                nested.expr(source)?;
                nested.writer.write(")");
            } else {
                nested.writer.write(&source_local);
            }
            nested.writer.write(".");
            nested.writer.write(&field);
            nested.writer.writeln(".clone(),");
            Ok(())
        };
        if let Type::Record(fields) = target_resolved {
            let mut ordered = fields.iter().collect::<Vec<_>>();
            ordered.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
            let order_field = crate::record_display::order_field(codegen, fields);
            crate::record_display::write_order_value(
                nested.writer,
                &order_field,
                ordered
                    .iter()
                    .map(|(name, _)| codegen.resolve_symbol(**name)),
            );
            for (name, _) in ordered {
                if result.is_err() {
                    return;
                }
                result = write_field(&mut nested, *name);
            }
        } else {
            for info in codegen.struct_instance_fields(struct_def) {
                if result.is_err() {
                    return;
                }
                result = write_field(&mut nested, info.name);
            }
        }
    });
    result?;
    emitter.writer.write("}");
    if !bare {
        emitter.writer.write(" }");
    }
    Ok(true)
}

fn generate_try_from_integer_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_text: &str,
    target_width: NumericWidth,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    // A non-native target width checks its exact K-bit range on the native
    // register carrier: `TryFrom<u8>` alone would hold the carrier's own
    // wider range.
    let message = format!(
        "integer conversion value is outside {} range",
        target_width.faber_marker()
    );
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    if let Some((lo, hi)) = target_width
        .is_non_native_int()
        .then(|| target_width.integer_range())
        .flatten()
    {
        emitter.writer.write(target_text);
        emitter.writer.write("::try_from(");
        emitter.expr(source)?;
        emitter.writer.write(&format!(
            ").ok().filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
        ));
        write_option_conversion_outcome(emitter, mark, recovery, &message)?;
    } else {
        emitter.writer.write(target_text);
        emitter.writer.write("::try_from(");
        emitter.expr(source)?;
        emitter.writer.write(")");
        write_result_conversion_outcome_at(emitter, mark, recovery, &message, ResultAbort::Ok)?;
    }
    Ok(())
}

/// Fallback `↦` lowering when no dedicated primitive/collection/tensor arm matched.
fn generate_unspecialized_conversion_target(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    target_resolved: &Type,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    // Emit-arm detection probe: the unspecialized fallback handled this
    // conversion (the ◐ tier the conversion coverage matrix surfaces).
    conversio_arm_mark_fallback();
    match target_resolved {
        Type::Primitive(Primitive::String) => {
            // Scribe verb selection: lists format through Debug (`{:?}`),
            // Display-capable scalars through `{}`.
            // A bounded `lista<T, magnitudo N>` carrier has no `Display`; its elements
            // are the list literal, exactly as a printed `lista` shows.
            let bounded_list = source.ty.is_some_and(|ty| {
                matches!(
                    type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types),
                    Type::BoundedArray { .. } | Type::RangedArray { .. }
                )
            });
            let verb = if bounded_list {
                "{:?}"
            } else {
                super::format::rust_scribe_format_for(emitter.codegen, source, emitter.types)
            };
            emitter.writer.write("format!(\"");
            emitter.writer.write(verb);
            emitter.writer.write("\", ");
            if bounded_list {
                emitter.writer.write("&(");
            }
            emitter.generate_narrowed_owned(source)?;
            if bounded_list {
                emitter.writer.write(")[..]");
            }
            emitter.writer.write(")");
            Ok(())
        }
        // Ruling 24: `↦` into `wrapping<W>` reduces the exact source mod 2^W and
        // into `saturating<W>` clamps to the range; it never fails, so any
        // recovery is unreachable and ignored.
        Type::ModularWord(width) | Type::SaturatingWord(width) => {
            let target_text = type_to_rust(emitter.codegen, target, emitter.types);
            let saturate = matches!(target_resolved, Type::SaturatingWord(_));
            let rounding = rounding_hint_of(emitter, params);
            emit_word_conversion(emitter, source, &target_text, *width, saturate, rounding)
        }
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            let rounding = rounding_hint_of(emitter, params);
            emit_ranged_conversion(
                emitter,
                source,
                *policy,
                *width,
                (*lo, *hi),
                rounding,
                recovery,
            )
        }
        // D11.1: into or out of `saturatus<W>` range-checks like `modulus` —
        // a conversion never clamps or truncates; lossless pairs use `From`.
        _ if let Some((source_width, target_width)) = source.ty.and_then(|source_ty| {
            radix_types::numeric_width::saturating_integer_conversio(
                emitter.types,
                source_ty,
                target,
            )
        }) =>
        {
            let target_text = type_to_rust(emitter.codegen, target, emitter.types);
            if NumericWidth::is_checked_integer_conversio(source_width, target_width) {
                generate_try_from_integer_conversion(
                    emitter,
                    source,
                    &target_text,
                    target_width,
                    recovery,
                )
            } else if source_width.integer_range().is_some()
                && target_width.integer_range().is_some()
                && crate::types::numeric_carrier_rust_type(source_width)
                    != crate::types::numeric_carrier_rust_type(target_width)
            {
                super::ops::generate_parenthesized_as_cast(emitter, source, &target_text)
            } else {
                emitter.writer.write(&target_text);
                emitter.writer.write("::from(");
                emitter.expr(source)?;
                emitter.writer.write(")");
                Ok(())
            }
        }
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            let target_text = type_to_rust(emitter.codegen, target, emitter.types);
            if let Some((source_width, target_width)) = source
                .ty
                .and_then(|source_ty| checked_conversion_widths(emitter.types, source_ty, target))
            {
                if ranged_source_proven_to_fit(source, emitter.types, target_width) {
                    super::ops::generate_parenthesized_as_cast(emitter, source, &target_text)?;
                    return Ok(());
                }
                return generate_checked_integer_conversion(
                    emitter,
                    |emitter| super::ops::generate_cast_operand(emitter, source),
                    source_width,
                    target_width,
                    recovery,
                );
            }
            if source.ty.is_some_and(|source_ty| {
                is_numeric_type(crate::float_cell::bare_view(emitter.types, source_ty))
            }) {
                super::ops::generate_parenthesized_as_cast(emitter, source, &target_text)?;
                return Ok(());
            }
            generate_parse_expr(emitter, source, &target_text, target, recovery, None)
        }
        Type::Array(_) | Type::Primitive(Primitive::Bytes) => {
            if let HirExpressionKind::Path(def_id) = &source.kind
                && super::narrowed_option_storage_for(emitter.codegen, emitter.types, *def_id)
            {
                return emitter.expr_as_type(source, target);
            }
            generate_ascription_expr(emitter, source.id, source, target, None)
        }
        Type::Vector(elem, width) => {
            generate_vector_element_conversion(emitter, source, *elem, *width)
        }
        // Unpainted sources converting into `valor` box through the value
        // target-typed path; the raw-cast fallback would emit a non-primitive
        // `as faber::Valor` (E0605).
        Type::Primitive(Primitive::Value) => emitter.expr_as_type(source, target),
        // Same-carrier bounded conversions are identity expressions. Keep
        // bounded targets out of the raw-cast fallback even when a future
        // typechecker path admits an already-bounded source value.
        Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. } => emitter.expr(source),
        _ => {
            let target_text = type_to_rust(emitter.codegen, target, emitter.types);
            super::ops::generate_parenthesized_as_cast(emitter, source, &target_text)
        }
    }
}

/// One lane of a register conversion, by the scalar `↦` rules for the element
/// pair: an integer pair whose target range does not hold every source value
/// magnitude-checks through `TryFrom` (D1.11), and a lossless numeric pair
/// (a widening integer pair, a float into a float, an integer into a float)
/// takes the cast. A policy cell, a wide, decimal or unbounded carrier, a
/// nonnumeric element, or a float into an integer (the scalar rule needs a
/// `via` rounding word this register path refuses) has no lane lowering and
/// fails closed — never a wrapping `as`.
#[derive(Clone, Copy)]
enum LaneConversion {
    PlainCast,
    CheckedInteger {
        from: NumericWidth,
        to: NumericWidth,
    },
}

impl LaneConversion {
    /// `None` for a pair the scalar `↦` routes through a cell, a rounding word,
    /// a codec or a carrier a register lane cannot reproduce.
    fn classify(types: &radix_types::TypeTable, from: TypeId, to: TypeId) -> Option<Self> {
        /// A bare or sized `numerus`/`fractus` element, never a policy cell:
        /// `type_from_id` reads a float cell as its bare float, so the raw type
        /// decides.
        fn plain(ty: TypeId, types: &radix_types::TypeTable) -> Option<Type> {
            let view = type_from_id(ty, types);
            match view {
                Type::Primitive(
                    Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
                )
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {}
                _ => return None,
            }
            let mut raw = ty;
            while let Type::Alias(_, inner) = types.get(raw) {
                raw = *inner;
            }
            matches!(types.get(raw), Type::Primitive(..) | Type::SizedNumeric(..)).then_some(view)
        }
        fn integer(ty: &Type) -> Option<NumericWidth> {
            match ty {
                Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
                Type::Primitive(Primitive::Unsigned) => Some(NumericWidth::U64),
                Type::SizedNumeric(Primitive::Int, width)
                    if width.is_fixed_int() && !width.is_wide_int() =>
                {
                    Some(*width)
                }
                _ => None,
            }
        }
        let (from_ty, to_ty) = (plain(from, types)?, plain(to, types)?);
        if let Some((from, to)) = checked_conversion_widths(types, from, to) {
            return Some(Self::CheckedInteger { from, to });
        }
        // A float source narrows into an integer only under a `via` rounding word.
        let float_into_integer = !matches!(
            from_ty,
            Type::SizedNumeric(Primitive::Int, _) | Type::Primitive(Primitive::Int)
        ) && integer(&to_ty).is_some();
        (!float_into_integer).then_some(Self::PlainCast)
    }
}

/// `src ↦ vector<E, W>` over an equal-lane numeric source: one element cast
/// per lane into the Rust array carrier, each by the scalar `↦` rules for the
/// element pair ([`LaneConversion`]). The bridge keeps the lane count —
/// a `vector` source of the same literal width, or a bounded list whose
/// literal capacity is the width — and converts each lane at the store; the
/// raw-cast fallback would emit a non-primitive `as [E; W]` (E0605).
fn generate_vector_element_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem: TypeId,
    width: radix_types::IndexId,
) -> Result<(), CodegenError> {
    fn unsupported(issue: &'static str) -> CodegenError {
        CodegenError {
            message: "vector conversio is not lowered for the rust target".to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
        }
    }

    /// A valid feature this crate has not implemented yet.
    fn not_yet(issue: &'static str) -> CodegenError {
        CodegenError::not_yet(
            "vector conversio is not lowered for the rust target",
            vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
        )
    }

    // One spelling for every element pair without a lane lowering.
    const ELEMENT_UNSUPPORTED: &str = "rust_vector_conversio_element_unsupported";
    let target_elem = crate::float_cell::bare_view(emitter.types, elem);
    // A bare `numerus` lane keeps the `i64` carrier it is classified under
    // (`LaneConversion::integer`) and spelled with by `type_to_rust`.
    let target_layout = bytes_tensor::element_layout(target_elem)
        .or_else(|| matches!(target_elem, Type::Primitive(Primitive::Int)).then_some(("i64", 8)));
    let Some((elem_rust, _)) = target_layout else {
        return Err(not_yet(ELEMENT_UNSUPPORTED));
    };
    let Some(lanes) = crate::vector_width::literal_vector_width(width, emitter.types) else {
        return Err(not_yet("rust_vector_conversio_runtime_extent_unsupported"));
    };
    let source_ty = source
        .ty
        .map(|ty| crate::float_cell::bare_view(emitter.types, ty));
    // The lane reader follows the source carrier: a Rust array indexes, the
    // bounded list reads through its initialized slice.
    let (source_lanes, source_elem, source_elem_rust, reader) = match source_ty {
        Some(Type::Vector(src_elem, src_width)) => (
            crate::vector_width::literal_vector_width(*src_width, emitter.types),
            Some(*src_elem),
            type_to_rust(emitter.codegen, *src_elem, emitter.types),
            "lanes_src[{}]".to_owned(),
        ),
        Some(Type::BoundedArray {
            element, capacity, ..
        }) => (
            crate::figura::i64s_from_literal_index(*capacity, emitter.types)
                .and_then(|dims| dims.first().copied())
                .and_then(|count| u8::try_from(count).ok()),
            Some(*element),
            type_to_rust(emitter.codegen, *element, emitter.types),
            "lanes_src.as_slice()[{}]".to_owned(),
        ),
        _ => (None, None, String::new(), String::new()),
    };
    if source_lanes != Some(lanes) {
        return Err(unsupported("rust_vector_conversio_lane_count_mismatch"));
    }
    let Some(source_elem) = source_elem else {
        return Err(unsupported(ELEMENT_UNSUPPORTED));
    };
    let conversion = LaneConversion::classify(emitter.types, source_elem, elem)
        .ok_or_else(|| unsupported(ELEMENT_UNSUPPORTED))?;
    emitter.writer.write("{ let lanes_src = &(");
    emitter.expr(source)?;
    emitter.writer.write("); [");
    for lane in 0..u16::from(lanes) {
        if lane > 0 {
            emitter.writer.write(", ");
        }
        let read = reader.replace("{}", &lane.to_string());
        let read_lane = |emitter: &mut ExprEmitter<'_, '_>| {
            emitter.writer.write(&read);
            Ok(())
        };
        match conversion {
            // The cast is the lane's store: same-carrier lanes read through bare.
            LaneConversion::PlainCast => {
                emitter.writer.write(&read);
                if source_elem_rust != elem_rust {
                    emitter.writer.write(&format!(" as {elem_rust}"));
                }
            }
            LaneConversion::CheckedInteger { from, to } => {
                generate_checked_integer_conversion(emitter, read_lane, from, to, None)?
            }
        }
    }
    emitter.writer.write("] }");
    Ok(())
}

/// `(a op b) ↦ T` over a computed integer root: the conversion consumes the
/// exact value, not the root narrowed to its range-rule type. An explicit `↦`
/// into a trapping integer type is a checked narrowing of the exact `i128`
/// (`⊥` recovers); float and text targets read the exact value directly.
fn generate_exact_root_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    if !super::exact_int::is_exact_computation(emitter, source) {
        return Ok(false);
    }
    match crate::float_cell::bare_view(emitter.types, target) {
        Type::Primitive(Primitive::String) => {
            emitter.writer.write("(");
            super::exact_int::write_exact(emitter, source, false)?;
            emitter.writer.write(")");
            write_owned_text_suffix(emitter.writer);
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            let float = effective_width(emitter.types, target)
                .map_or("f64", radix_types::NumericWidth::rust_type);
            emitter.writer.write("((");
            super::exact_int::write_exact(emitter, source, false)?;
            emitter.writer.write(&format!(") as {float})"));
        }
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
            if radix_types::numeric_width::numerus_integer_width(emitter.types, target)
                .is_some() =>
        {
            let width = radix_types::numeric_width::numerus_integer_width(emitter.types, target);
            let carrier = width.map_or("i64", crate::types::numeric_carrier_rust_type);
            // A non-native width filters its exact K-bit range after the
            // carrier's own check; the recovered failure keeps the same
            // ladder as the Result route.
            let exact_filter = width
                .filter(|width| width.is_non_native_int())
                .and_then(|width| width.integer_range())
                .map(|(lo, hi)| {
                    format!(
                        ".ok().filter(|__v| (*__v as i128) >= {lo}_i128 \
                         && (*__v as i128) <= {hi}_i128)"
                    )
                })
                .unwrap_or_default();
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            let target_is_u128 =
                width.is_some_and(|w| w.is_unsigned_int() && w.int_bit_width() == Some(128));
            if width.is_some_and(|w| {
                !w.is_over_128_int()
                    && (w.is_signed_int()
                        || w.int_bit_width().is_some_and(|bits| bits <= 64)
                        || (w.is_unsigned_int() && w.int_bit_width() == Some(128)))
            }) && super::exact_int::needs_magnus_tree(emitter, source)
            {
                emitter.writer.write("( ");
                let source_width = super::exact_int::integer_width(source, emitter.types)
                    .ok_or_else(|| CodegenError {
                        message: "wide conversion source has no integer width".to_owned(),
                        args: Vec::new(),
                    })?;
                if let Some(limbs) =
                    super::exact_int::fixed_tree_limbs(emitter, source, source_width)?
                {
                    super::exact_int::write_fixed_tree(emitter, source, source_width, limbs)?;
                } else {
                    return Err(super::exact_int::wide_precision_error(source_width));
                }
                if target_is_u128 {
                    emitter.writer.write(").to_u128()");
                } else {
                    emitter.writer.write(&format!(
                        ").to_i128().and_then(|__v| <{carrier} as TryFrom<i128>>::try_from(__v).ok())"
                    ));
                }
                if let Some((lo, hi)) = width
                    .filter(|w| w.is_non_native_int())
                    .and_then(|w| w.integer_range())
                {
                    emitter.writer.write(&format!(
                        ".filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
                    ));
                }
                write_option_conversion_outcome(
                    emitter,
                    mark,
                    recovery,
                    &format!(
                        "integer conversion value is outside {} range",
                        width.map_or(
                            std::borrow::Cow::Borrowed("i64"),
                            NumericWidth::faber_marker
                        )
                    ),
                )?;
                return Ok(true);
            }
            emitter
                .writer
                .write(&format!("<{carrier} as TryFrom<i128>>::try_from("));
            super::exact_int::write_exact(emitter, source, false)?;
            if exact_filter.is_empty() {
                emitter.writer.write(")");
            } else {
                emitter.writer.write(")");
                emitter.writer.write(&exact_filter);
                write_option_conversion_outcome(
                    emitter,
                    mark,
                    recovery,
                    &format!(
                        "integer conversion value is outside {} range",
                        width.map_or(
                            std::borrow::Cow::Borrowed("i64"),
                            NumericWidth::faber_marker
                        )
                    ),
                )?;
                return Ok(true);
            }
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                &format!(
                    "integer conversion value is outside {} range",
                    width.map_or(
                        std::borrow::Cow::Borrowed("i64"),
                        NumericWidth::faber_marker
                    )
                ),
                ResultAbort::Ok,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// D1.11: an integer `↦` whose target range does not hold every source value
/// is magnitude-checked through `TryFrom` — out of range aborts, or yields the
/// `⇥` recovery — never a wrapping `as` cast. The source type is pinned in the
/// `TryFrom<S>` qualification so an untyped literal source cannot re-infer.
/// `operand` writes the value converted: the authored expression, or one lane
/// of a register read, which keeps the same check.
fn generate_checked_integer_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
    source_width: NumericWidth,
    target_width: NumericWidth,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    // A non-native target width checks its exact K-bit range after the
    // carrier's own TryFrom: the native carrier's range is wider than the
    // width's.
    if let Some((lo, hi)) = target_width
        .is_non_native_int()
        .then(|| target_width.integer_range())
        .flatten()
    {
        let target_text = crate::types::numeric_carrier_rust_type(target_width);
        super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
        let mark = begin_handled_conversion_match(emitter, recovery);
        emitter.writer.write("<");
        emitter.writer.write(target_text);
        emitter.writer.write(" as TryFrom<");
        emitter
            .writer
            .write(crate::types::numeric_carrier_rust_type(source_width));
        emitter.writer.write(">>::try_from(");
        operand(emitter)?;
        emitter.writer.write(&format!(
            ").ok().filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
        ));
        write_option_conversion_outcome(
            emitter,
            mark,
            recovery,
            &format!(
                "integer conversion value is outside {} range",
                target_width.faber_marker()
            ),
        )?;
        return Ok(());
    }
    let target_text = crate::types::numeric_carrier_rust_type(target_width);
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("<");
    emitter.writer.write(target_text);
    emitter.writer.write(" as TryFrom<");
    emitter
        .writer
        .write(crate::types::numeric_carrier_rust_type(source_width));
    emitter.writer.write(">>::try_from(");
    operand(emitter)?;
    emitter.writer.write(")");
    // A native-width narrowing names the shared conversion failure, so the
    // uncaught trap carries the contract's exit class and text (the same
    // `integer conversion out of range` the clif route raises). The
    // non-native arm above keeps its width-specific text.
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        &radix_runtime_contract::trap::text::conversion_out_of_range("integer", "integer"),
        ResultAbort::Ok,
    )
}

/// The width of a `wrapping` word source (plain or ranged).
fn modular_word_width(types: &radix_types::TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match type_from_id(ty, types) {
        Type::ModularWord(width) => Some(width),
        Type::RangedInt {
            policy: radix_types::IntPolicy::Wrapping,
            width,
            ..
        } => Some(width),
        Type::Alias(_, inner) => modular_word_width(types, inner),
        _ => None,
    }
}

/// The `(source, target)` widths of an integer `↦` that must magnitude-check
/// its value. A `wrapping` word reads as its already-reduced exact value, so
/// leaving it for a trapping integer narrows like any other integer (D1.11,
/// ruling 24): it traps, or takes the `⊥` recovery, never wraps again.
fn checked_conversion_widths(
    types: &radix_types::TypeTable,
    source_ty: TypeId,
    target: TypeId,
) -> Option<(NumericWidth, NumericWidth)> {
    checked_integer_conversio(types, source_ty, target)
        .or_else(|| {
            let from = modular_word_width(types, source_ty)?;
            let to = radix_types::numeric_width::numerus_integer_width(types, target)?;
            (!to.is_unbounded() && NumericWidth::is_checked_integer_conversio(from, to))
                .then_some((from, to))
        })
        .or_else(|| {
            // Ranged cells keep their integer carrier on reads, for every store
            // policy. The shared trapping classifier intentionally excludes the
            // wrapping and saturating forms, so recover their carrier width here
            // while preserving the same magnitude check as other integer sources.
            let (_, from, _, _) = types.ranged_int_parts(source_ty)?;
            let to = radix_types::numeric_width::numerus_integer_width(types, target)?;
            NumericWidth::is_checked_integer_conversio(from, to).then_some((from, to))
        })
}

/// Whether an explicit conversion from a ranged integer source can use a
/// plain cast because the exact source proof fits the target carrier. The
/// root expression's range-rule type is only an eligibility marker: its
/// interval and intermediate values come from `exact_int_range::prove`.
fn ranged_source_proven_to_fit(
    source: &HirExpression,
    types: &radix_types::TypeTable,
    target_width: NumericWidth,
) -> bool {
    if source
        .ty
        .is_none_or(|source_ty| types.ranged_int_parts(source_ty).is_none())
    {
        return false;
    }
    let Some((target_lo, target_hi)) = target_width.integer_range() else {
        return false;
    };
    super::exact_int_range::prove(source, types).is_some_and(|proof| {
        proof.intermediates_in_interval
            && proof.interval.lo >= target_lo
            && proof.interval.hi <= target_hi
    })
}

/// D1.11 / D11.8: `fractus ↦ int<W>`. The fraction truncates toward zero; NaN,
/// ±Inf, or a truncation outside `W` fails — `⊥` recovers, else it aborts with
/// the runner's text. `f64 as i128` is exact for every in-range value and
/// saturates far outside every integer width, so `TryFrom<i128>` decides. A
/// non-native width filters its exact K-bit range on the native register
/// carrier after the carrier's own check.
fn generate_checked_float_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: Option<NumericWidth>,
    recovery: Option<&HirExpression>,
    rounding: Option<Rounding>,
) -> Result<(), CodegenError> {
    let method = rounding.map_or("trunc", Rounding::float_method);
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    let float = emitter.codegen.scratch(Scratch::Float);
    // The carrier's own check, then the exact K-bit filter for a non-native
    // width (an empty filter for widths `TryFrom<i128>` already decides).
    let (carrier_text, exact_filter) = match width {
        Some(width) => {
            let carrier = crate::types::numeric_carrier_rust_type(width);
            let filter = width
                .is_non_native_int()
                .then(|| width.integer_range())
                .flatten()
                .map(|(lo, hi)| {
                    format!(
                        ".filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
                    )
                })
                .unwrap_or_default();
            (carrier, filter)
        }
        None => ("i64", String::new()),
    };
    emitter.writer.write(&format!("({{ let {float} = ("));
    emitter.expr(source)?;
    emitter.writer.write(&format!(
        ") as f64; if {float}.is_finite() {{ <{carrier_text} as TryFrom<i128>>::try_from({float}.{method}() as i128).ok(){exact_filter} }} else {{ None }} }})"
    ));
    write_option_conversion_outcome(
        emitter,
        mark,
        recovery,
        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
    )
}

/// A bounded source fits a target whose statically known capacity is no smaller.
fn capacity_fits(
    source: radix_types::IndexId,
    target: radix_types::IndexId,
    types: &radix_types::TypeTable,
) -> bool {
    match (
        radix_types::evaluate_index_dimension(source, types),
        radix_types::evaluate_index_dimension(target, types),
    ) {
        (Ok(Some(source)), Ok(Some(target))) => source <= target,
        _ => false,
    }
}

/// Bounded↔bounded bridge: `prefix (source) suffix` closes with the same
/// fail-closed outcome ladder as the direct `try_from_*` receivers, where
/// `suffix` ends with the `)` that balances `prefix`'s open call.
fn generate_bounded_bridge_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    prefix: &str,
    source_suffix: &str,
    failure_message: &str,
    infallible: bool,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if !infallible {
        super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    }
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write(prefix);
    emitter.expr(source)?;
    emitter.writer.write(source_suffix);
    write_closed_result_conversion_outcome(
        emitter,
        mark,
        recovery,
        failure_message,
        ResultAbort::Ok,
    )
}

/// Convert numeric list elements atomically before checking the destination capacity.
fn try_numeric_list_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target_id: TypeId,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let from = match source_ty {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => *element,
        _ => return Ok(false),
    };
    let to = match target_ty {
        Type::Array(element) | Type::BoundedArray { element, .. } => *element,
        _ => return Ok(false),
    };
    let from_ty = type_from_id(from, emitter.types);
    let to_ty = type_from_id(to, emitter.types);
    let native_numeric = |ty: &Type| {
        matches!(
            ty,
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(
                    Primitive::Int,
                    NumericWidth::I8
                        | NumericWidth::I16
                        | NumericWidth::I32
                        | NumericWidth::I64
                        | NumericWidth::U8
                        | NumericWidth::U16
                        | NumericWidth::U32
                        | NumericWidth::U64
                )
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        )
    };
    if emitter.types.equals(from, to) || !native_numeric(&from_ty) || !native_numeric(&to_ty) {
        return Ok(false);
    }
    let from_rust = type_to_rust(emitter.codegen, from, emitter.types);
    let to_rust = type_to_rust(emitter.codegen, to, emitter.types);
    let native = |name: &str| {
        matches!(
            name,
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "f32" | "f64"
        )
    };
    if !native(&from_rust) || !native(&to_rust) {
        return Ok(false);
    }
    let from_float = from_rust.starts_with('f');
    let to_float = to_rust.starts_with('f');
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("(");
    emitter.expr(source)?;
    emitter.writer.write(").iter().map(|__item| ");
    if to_float {
        emitter.writer.write(&format!("Some(*__item as {to_rust})"));
    } else if from_float {
        emitter.writer.write(&format!("{{ let __value = *__item as f64; if __value.is_finite() {{ {to_rust}::try_from(__value.trunc() as i128).ok() }} else {{ None }} }}"));
    } else {
        emitter
            .writer
            .write(&format!("{to_rust}::try_from(*__item).ok()"));
    }
    emitter.writer.write(").collect::<Option<Vec<_>>>()");
    if matches!(target_ty, Type::BoundedArray { .. }) {
        let carrier = type_to_rust(emitter.codegen, target_id, emitter.types);
        emitter.writer.write(&format!(
            ".and_then(|__values| <{carrier}>::try_from_vec(__values).ok())"
        ));
    }
    // A failing element keeps the runner's shared identity: an unbounded target raises
    // the `valor ↦ lista` failure, and CLIF folds an element failure into the bounded-list
    // words whenever the target has a capacity.
    let failure_message = if matches!(target_ty, Type::BoundedArray { .. }) {
        "list to bounded list conversion failed"
    } else {
        "value to list conversion failed"
    };
    write_option_conversion_outcome(emitter, mark, recovery, failure_message)?;
    Ok(true)
}

fn is_number_target(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
    )
}

/// The runner's cell view of a list element: pattern width in bits and cell
/// kind (0 bits, 1 unsigned integer, 2 signed integer, 3 IEEE float). A
/// `list<b8>` source arrives as the byte primitive, so it reads as `b8`; a
/// `u64` cell and a narrower float have no readable pattern cell here, like
/// the runner's planner.
fn bounded_reinterpret_cell(ty: &Type, target: bool) -> Option<(u32, u8)> {
    let int = |bits: u32, signed: bool| Some((bits, if signed { 2u8 } else { 1u8 }));
    Some(match ty {
        Type::Bits(width) => (width.bits(), 0),
        Type::Primitive(Primitive::Bytes) => (8, 0),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::I8 => int(8, true)?,
            NumericWidth::U8 => int(8, false)?,
            NumericWidth::I16 => int(16, true)?,
            NumericWidth::U16 => int(16, false)?,
            NumericWidth::I32 => int(32, true)?,
            NumericWidth::U32 => int(32, false)?,
            NumericWidth::I64 => int(64, true)?,
            // A `u64` cell is a target-only pattern (its upper half does not
            // fit the signed carrier a source cell reads through).
            NumericWidth::U64 if target => int(64, false)?,
            _ => return None,
        },
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) if target => (32, 3),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => (64, 3),
        Type::Primitive(Primitive::Float) => (64, 3),
        _ => return None,
    })
}

/// Whether a bounded-list target reinterprets a list source element by
/// element at the same width with one side raw bits — `list<b8> ↦
/// list<i8, size N>`, `list<b32> ↦ list<f32, size N>` and their reverses.
/// The bits/unsigned retag pairs keep the plain `try_from_lista` copy,
/// like the runner's planner.
fn same_width_bits_reinterpretation(from: &Type, to: &Type) -> bool {
    let (Some((from_bits, from_kind)), Some((to_bits, to_kind))) = (
        bounded_reinterpret_cell(from, false),
        bounded_reinterpret_cell(to, true),
    ) else {
        return false;
    };
    from_bits == to_bits && matches!((from_kind, to_kind), (0, 2 | 3) | (2 | 3, 0))
}

/// Emit `textus|fractus ↦ numerus<d>` as a decimal-text parse at the width's
/// fixed scale. `⊥` default routes through the fallible
/// `faber::dec::try_parse`; absent recovery the parse failure aborts via the
/// `faber::dec::parse` panic, so a typed handled channel refuses by source
/// family (text is a parse, float a conversion).
fn generate_decimal_parse_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: radix_types::NumericWidth,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if decimal_parse_source_is_float(emitter, source) {
        super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    } else {
        super::conversion_outcome::refuse_unsupported_handled_parse(emitter, recovery)?;
    }
    let carrier =
        radix_codegen_shared::decimal::decimal_carrier_rust_type(width).ok_or_else(|| {
            CodegenError {
                message: "decimal parse requires a decimal carrier".to_owned(),
                args: Vec::new(),
            }
        })?;
    let scale_digits = width.decimal_scale().ok_or_else(|| CodegenError {
        message: "decimal parse requires a decimal scale".to_owned(),
        args: Vec::new(),
    })?;
    if let Some(rec) = recovery {
        // `⊥` recovers every failure (malformed text, mantissa or exponent
        // overflow, a carrier outside the width) through the fallible parse.
        emitter
            .writer
            .write(&format!("{}(&", helper(&DEC_TRY_PARSE)?));
        emit_decimal_parse_source(emitter, source)?;
        emitter.writer.write(", ");
        emitter.writer.write(&scale_digits.to_string());
        emitter.writer.write(").ok().and_then(|carrier| ");
        emitter.writer.write(carrier);
        emitter
            .writer
            .write("::try_from(carrier).ok()).unwrap_or_else(|| ");
        write_recovery_value(emitter, rec)?;
        emitter.writer.write(")");
    } else {
        emit_decimal_parse_call(emitter, source, carrier, scale_digits)?;
    }
    Ok(())
}

/// Whether a decimal parse source is a float (stringified first) rather than
/// the decimal text itself.
fn decimal_parse_source_is_float(emitter: &ExprEmitter<'_, '_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        matches!(
            crate::float_cell::bare_view(emitter.types, ty),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    })
}

/// Emit the decimal text a parse reads: a float source is stringified first
/// (`format!`), matching the runner's string round-trip; a text source is
/// already the decimal text.
fn emit_decimal_parse_source(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    if decimal_parse_source_is_float(emitter, source) {
        emitter.writer.write("format!(\"{}\", (");
        emitter.expr(source)?;
        emitter.writer.write("))");
    } else {
        emitter.writer.write("(");
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write(")");
    }
    Ok(())
}

/// Emit `carrier::try_from(faber::dec::parse(<source>, <scale_digits>))`
/// with the standard out-of-range expect (the panicking, no-`⊥` form).
fn emit_decimal_parse_call(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    carrier: &str,
    scale_digits: u32,
) -> Result<(), CodegenError> {
    let mark = ReceiverMark::here(emitter.writer);
    emitter.writer.write(carrier);
    emitter
        .writer
        .write(&format!("::try_from({}(&", helper(&DEC_PARSE)?));
    emit_decimal_parse_source(emitter, source)?;
    emitter.writer.write(", ");
    emitter.writer.write(&scale_digits.to_string());
    emitter.writer.write("))");
    wrap_ok(
        emitter.writer,
        mark,
        "text to integer conversion out of range",
    );
    Ok(())
}

/// Emit `numerus<d> ↦ numerus<i|u>`: round the exact value half-even to an
/// integer, then narrow to the target carrier with a checked `try_from`.
fn emit_decimal_to_integer(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_text: &str,
    recovery: Option<&HirExpression>,
    rounding: Option<Rounding>,
) -> Result<(), CodegenError> {
    let round = dec_round_helper(rounding)?;
    // Refuse before the outcome ladder: a typed handled channel without `⊥`
    // recovery cannot carry the failable decimal→integer failure, so the site
    // refuses even though the abort branch below could emit a trap form.
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    if !conversion_aborts(emitter, recovery) {
        let mark = begin_handled_conversion_match(emitter, recovery);
        emitter.writer.write(&format!("{round}("));
        super::decimal::write_dec(emitter, source)?;
        emitter
            .writer
            .write(&format!(").and_then(|v| {target_text}::try_from(v).ok())"));
        return write_option_conversion_outcome(
            emitter,
            mark,
            recovery,
            "decimal to integer conversion out of range",
        );
    }
    let mark = ReceiverMark::here(emitter.writer);
    emitter.writer.write(target_text);
    emitter.writer.write("::try_from(");
    let round_mark = ReceiverMark::here(emitter.writer);
    emitter.writer.write(&format!("{round}("));
    super::decimal::write_dec(emitter, source)?;
    emitter.writer.write(")");
    wrap_some(
        emitter.writer,
        round_mark,
        "decimal to integer conversion out of range",
    );
    emitter.writer.write(")");
    wrap_ok(
        emitter.writer,
        mark,
        "decimal to integer conversion out of range",
    );
    Ok(())
}

/// Ruling 24 word conversion: the exact integer value of `source` (a decimal
/// rounds half-even first) reduced mod 2^W (`as`) or clamped to the range.
fn emit_word_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_text: &str,
    target_width: NumericWidth,
    saturate: bool,
    rounding: Option<Rounding>,
) -> Result<(), CodegenError> {
    // A non-native word applies its policy at the width's own K-bit bounds
    // before the native register carrier narrows: the carrier's MIN/MAX would
    // wrap or clamp at the carrier's wider range.
    if let Some((lo, hi)) = target_width
        .is_non_native_int()
        .then(|| target_width.integer_range())
        .flatten()
    {
        if saturate {
            emitter.writer.write("(((");
            write_word_source_i128(emitter, source, rounding)?;
            emitter
                .writer
                .write(&format!(").clamp({lo}_i128, {hi}_i128)) as {target_text})"));
        } else {
            let span = hi - lo + 1;
            if target_width.is_unsigned_int() {
                emitter.writer.write("((");
                write_word_source_i128(emitter, source, rounding)?;
                emitter
                    .writer
                    .write(&format!(").rem_euclid({span}_i128)) as {target_text})"));
            } else {
                // Two's-complement reduction around the width's own bottom:
                // `((lo + ((v) - lo).rem_euclid(span)) as ty)`.
                emitter.writer.write(&format!("((({lo}_i128 + ((("));
                write_word_source_i128(emitter, source, rounding)?;
                emitter.writer.write(&format!(
                    ") - {lo}_i128).rem_euclid({span}_i128))) as {target_text})"
                ));
            }
        }
        return Ok(());
    }
    if saturate
        && target_width.is_unsigned_int()
        && !super::decimal::is_decimal(emitter, source)
        && rounding
            .filter(|_| is_float_source(emitter, source))
            .is_none()
        && super::exact_int::needs_magnus_tree(emitter, source)
        && let Some(source_width) = super::exact_int::integer_width(source, emitter.types)
        && let Some(bits) = target_width.int_bit_width()
        && bits <= 128
        && let Some(limbs) = super::exact_int::fixed_tree_limbs(emitter, source, source_width)?
    {
        let max = if bits == 128 {
            "u128::MAX".to_owned()
        } else {
            format!("{}_u128", (1_u128 << bits) - 1)
        };
        emitter.writer.write("(");
        super::exact_int::write_fixed_tree(emitter, source, source_width, limbs)?;
        emitter
            .writer
            .write(&format!(".clamp_u128({max}) as {target_text})"));
        return Ok(());
    }
    emitter.writer.write(if saturate { "(((" } else { "(" });
    write_word_source_i128(emitter, source, rounding)?;
    if saturate {
        emitter.writer.write(&format!(
            ").clamp(i128::from({target_text}::MIN), i128::from({target_text}::MAX))) as {target_text})"
        ));
    } else {
        emitter.writer.write(&format!(" as {target_text})"));
    }
    Ok(())
}

/// `↦ policy<W, lo‥hi>` (need d5d00916): the exact integer value of `source`
/// reduced into the range (`wrapping`), clamped to it (`saturating`), or
/// checked against it (`trapping`, the narrowing into the width and then the
/// range, recoverable with `⊥`).
fn emit_ranged_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    policy: radix_types::IntPolicy,
    width: NumericWidth,
    (lo, hi): (i128, i128),
    rounding: Option<Rounding>,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    // The range arithmetic runs in `i128` and narrows once onto the native
    // register carrier; the trap text keeps the width's own spelling.
    let ty = crate::types::numeric_carrier_rust_type(width);
    let inf_source = super::big_integer_int::is_inf_expr(emitter, source);
    if inf_source && policy != radix_types::IntPolicy::Trapping {
        let policy = if policy == radix_types::IntPolicy::Wrapping {
            super::big_integer_int::Policy::Wrapping
        } else {
            super::big_integer_int::Policy::Saturating
        };
        return super::big_integer_int::generate_into_ranged_word(
            emitter,
            source,
            policy,
            width,
            (lo, hi),
        );
    }
    match policy {
        radix_types::IntPolicy::Wrapping => {
            emitter.writer.write(&format!("({lo}_i128 + (("));
            write_word_source_i128(emitter, source, rounding)?;
            emitter.writer.write(&format!(
                ") - {lo}_i128).rem_euclid({}_i128)) as {ty}",
                hi - lo + 1
            ));
            Ok(())
        }
        radix_types::IntPolicy::Saturating => {
            emitter.writer.write("((");
            write_word_source_i128(emitter, source, rounding)?;
            emitter
                .writer
                .write(&format!(").clamp({lo}_i128, {hi}_i128) as {ty})"));
            Ok(())
        }
        radix_types::IntPolicy::Trapping => {
            if !super::exact_int::is_integer_value(source, emitter.types) {
                return Err(CodegenError {
                    message: "a conversion into a trapping ranged cell takes an integer source on the Rust target"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            if inf_source {
                super::big_integer_int::write_narrow(emitter, source, width)?;
                emitter.writer.write(&format!(
                    ".filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
                ));
            } else {
                emitter.writer.write(&format!("{ty}::try_from("));
                write_word_source_i128(emitter, source, rounding)?;
                emitter.writer.write(&format!(
                    ").ok().filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
                ));
            }
            write_option_conversion_outcome(
                emitter,
                mark,
                recovery,
                &format!(
                    "integer conversion value is outside {} range",
                    width.faber_marker()
                ),
            )?;
            Ok(())
        }
    }
}

/// The exact `i128` value a word conversion reduces, clamps or checks: a
/// decimal rounds half-even first, a float source takes the `via` rounding.
fn write_word_source_i128(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    rounding: Option<Rounding>,
) -> Result<(), CodegenError> {
    let decimal = super::decimal::is_decimal(emitter, source);
    if decimal {
        let round_mark = ReceiverMark::here(emitter.writer);
        emitter
            .writer
            .write(&format!("{}(", dec_round_helper(rounding)?));
        super::decimal::write_dec(emitter, source)?;
        emitter.writer.write(")");
        wrap_some(
            emitter.writer,
            round_mark,
            "decimal to integer conversion out of range",
        );
    } else if let Some(rounding) = rounding.filter(|_| is_float_source(emitter, source)) {
        emitter.writer.write("((");
        emitter.expr(source)?;
        emitter
            .writer
            .write(&format!(") as f64).{}() as i128", rounding.float_method()));
    } else {
        super::ops::generate_parenthesized_as_cast(emitter, source, "i128")?;
    }
    Ok(())
}

fn is_float_source(emitter: &ExprEmitter<'_, '_>, source: &HirExpression) -> bool {
    matches!(
        source
            .ty
            .map(|ty| crate::float_cell::bare_view(emitter.types, ty)),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    )
}

/// Emit `numerus<i|u> ↦ numerus<d>`: checked `value × 10^k` into the carrier.
///
/// WHY: writes the raw `Result` from `try_from`. The caller either matches it
/// (`⊥` recovery) or wraps it in `faber::trap::ok`, which returns the bare
/// carrier and so cannot feed an `Ok(v)` pattern.
fn emit_integer_to_decimal(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    carrier: &str,
    scale: i128,
) -> Result<(), CodegenError> {
    emitter.writer.write(carrier);
    emitter.writer.write("::try_from(");
    super::ops::generate_parenthesized_as_cast(emitter, source, "i128")?;
    emitter.writer.write(" * ");
    emitter.writer.write(&scale.to_string());
    emitter.writer.write("i128)");
    Ok(())
}

/// `opt ↦ T ⊥ d` over a `T ∪ none` source: the value when present, else the
/// authored default. The conversion to the payload's own type is the identity,
/// so only the unwrap-with-default remains; formatting or parsing the Rust
/// `Option` itself is not a conversion (E0277).
fn generate_optional_source_default(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    recovery: &HirExpression,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let Some(payload) = crate::type_shape::optional_value_type(source_ty, emitter.types) else {
        return Ok(false);
    };
    if type_from_id(payload, emitter.types) != type_from_id(target, emitter.types)
        || super::narrowed_use_requires_option_unwrap(emitter, source)
    {
        return Ok(false);
    }
    emitter.writer.write("match ");
    emitter.expr(source)?;
    // Conversions never consume their source: a local read clones the Option.
    if matches!(source.kind, HirExpressionKind::Path(_)) {
        emitter.writer.write(".clone()");
    }
    emitter
        .writer
        .write(" { Some(conv_some) => conv_some, None => ");
    write_recovery_value_as(emitter, recovery, Some(target))?;
    emitter.writer.write(" }");
    Ok(true)
}

fn is_number_u8_type(ty: &Type) -> bool {
    matches!(ty, Type::SizedNumeric(Primitive::Int, NumericWidth::U8))
}

pub(super) fn conversion_source_needs_clone(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> bool {
    let HirExpressionKind::Path(def_id) = source.kind else {
        return false;
    };
    let Some(source_ty) = emitter.codegen.binding_type(def_id) else {
        return false;
    };
    !emitter.types.is_exclusive_value(source_ty)
}

fn is_numeric_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::ModularWord(_)
            | Type::RangedInt { .. }
    )
}

/// Emit numeric truthiness for `numerus ↦ bivalens`.
fn generate_number_bool_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if let Some(fb) = recovery {
        emitter.writer.write("if ");
        emitter.expr(source)?;
        emitter.writer.write(" == 0 { ");
        write_recovery_value_as(emitter, fb, None)?;
        emitter.writer.write(" } else { true }");
    } else {
        emitter.expr(source)?;
        emitter.writer.write(" != 0");
    }
    Ok(())
}

pub(super) fn generate_ref_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    kind: HirRefKind,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    match kind {
        HirRefKind::Shared => emitter.writer.write("&"),
        HirRefKind::Mutable => emitter.writer.write("&mut "),
    }
    emitter.expr(expr)
}

pub(super) fn generate_deref_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("*");
    emitter.expr(expr)
}

/// The bit count of a Rust integer carrier spelling (`u8`, `i32`, ...).
fn rust_int_bits(spelling: &str) -> Option<u32> {
    match spelling {
        "u8" | "i8" => Some(8),
        "u16" | "i16" => Some(16),
        "u32" | "i32" => Some(32),
        "u64" | "i64" => Some(64),
        "u128" | "i128" => Some(128),
        _ => None,
    }
}

/// Raw-bits `bN` conversions (need 6a13d711): a same-width reinterpretation
/// between `bN` and an integer or float of the same width. The cast is the
/// reinterpretation (`as` between same-width integers keeps the pattern; the
/// float arms use `to_bits`/`from_bits`). Anything else touching a `bN` is a
/// named refusal, never a silent numeric conversion.
fn generate_bits_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: Option<&Type>,
    target: &Type,
) -> Result<bool, CodegenError> {
    let refusal = |from: &str, to: &str| {
        CodegenError::not_yet(
            format!(
                "the conversion `{from}` to `{to}` involving a raw-bits type is not supported \
             on the HirRust target yet"
            ),
            vec![
                radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "bits_conversion_unsupported_on_target",
                ),
                radix_diagnostics::DiagnosticArg::new("from", from),
                radix_diagnostics::DiagnosticArg::new("to", to),
                radix_diagnostics::DiagnosticArg::new("target", "HirRust"),
            ],
        )
    };
    let spell = |ty: &Type| -> String {
        match ty {
            Type::Bits(width) => width.faber_marker().into_owned(),
            other => format!("{other:?}"),
        }
    };
    let Some(source_ty) = source_ty else {
        return Ok(false);
    };
    // The non-bits side as a Rust carrier spelling, if it is a plain number.
    let other_spelling = |ty: &Type| -> Option<&'static str> {
        match ty {
            Type::SizedNumeric(Primitive::Int, NumericWidth::D64) => {
                Some(crate::types::numeric_carrier_rust_type(NumericWidth::D64))
            }
            Type::SizedNumeric(Primitive::Int | Primitive::Float, width)
                if !width.is_decimal() && !width.is_unbounded() =>
            {
                Some(width.rust_type())
            }
            Type::Primitive(Primitive::Float) => Some("f64"),
            _ => None,
        }
    };
    match (source_ty, target) {
        (Type::Bits(from), Type::Bits(to)) if from == to => {
            emitter.expr(source)?;
            Ok(true)
        }
        (Type::Bits(width), other) | (other, Type::Bits(width)) => {
            let n = width.bits();
            let int_target = |spelling: &str| rust_int_bits(spelling) == Some(n);
            let bits_carrier = crate::types::bits_carrier_rust(*width);
            let into_bits = matches!(target, Type::Bits(_));
            // A zero-extending `bN ↦ uM` (`M ≥ N`) is the exact widening cast
            // of the unsigned carriers. `bN ↦ int` is exact only below 64
            // bits: from width 64 up the pattern may exceed `i64::MAX`, and
            // the checked failure path is not emitted here yet, so the Rust
            // target refuses that row by name rather than wrap silently.
            if !into_bits && matches!(other, Type::Primitive(Primitive::Int)) && n >= 64 {
                return Err(refusal(&spell(source_ty), &spell(target)));
            }
            // A policy word rides its full-width integer carrier, so the
            // same-width bit pattern is an exact cast (`wrapping<uN> ↦ bN`,
            // like the clif planner admits); a wider or narrower pattern and
            // the reverse direction keep the refusal.
            let word_carrier = match (into_bits, other) {
                (true, Type::ModularWord(word) | Type::SaturatingWord(word))
                    if rust_int_bits(word.rust_type()) == Some(n) =>
                {
                    Some(word.rust_type())
                }
                _ => None,
            };
            let carrier = match word_carrier {
                Some(spelling) => spelling,
                None => {
                    let Some(carrier) = other_spelling(other) else {
                        return Err(refusal(&spell(source_ty), &spell(target)));
                    };
                    carrier
                }
            };
            if int_target(carrier) {
                emitter.writer.write("((");
                emitter.expr(source)?;
                emitter.writer.write(") as ");
                emitter
                    .writer
                    .write(if into_bits { bits_carrier } else { carrier });
                emitter.writer.write(")");
                return Ok(true);
            }
            // WHY: the Rust target has no std half-float carrier, so a `f16` or
            // `bf16` value is an `f32` holding the half value exactly and the
            // pattern conversions call the runtime decode and encode helpers.
            if n == 16 && matches!(carrier, "f16" | "bf16") {
                let item = match (carrier, into_bits) {
                    ("f16", false) => &radix_codegen_shared::runtime_api::FLOAT_F16_BITS_TO_F32,
                    ("bf16", false) => &radix_codegen_shared::runtime_api::FLOAT_BF16_BITS_TO_F32,
                    ("f16", true) => &radix_codegen_shared::runtime_api::FLOAT_F32_TO_F16_BITS,
                    _ => &radix_codegen_shared::runtime_api::FLOAT_F32_TO_BF16_BITS,
                };
                let helper = super::exact_int::helper(item)?;
                emitter.writer.write(&helper);
                emitter.writer.write("(");
                emitter.expr(source)?;
                emitter.writer.write(")");
                return Ok(true);
            }
            let float_pair = matches!((n, carrier), (32, "f32") | (64, "f64"));
            if float_pair && into_bits {
                emitter.writer.write("(");
                emitter.expr(source)?;
                emitter.writer.write(").to_bits()");
                return Ok(true);
            }
            if float_pair {
                emitter.writer.write(carrier);
                emitter.writer.write("::from_bits(");
                emitter.expr(source)?;
                emitter.writer.write(")");
                return Ok(true);
            }
            Err(refusal(&spell(source_ty), &spell(target)))
        }
        _ => Ok(false),
    }
}

#[cfg(test)]
#[path = "bits_emit_test.rs"]
mod bits_emit_test;

/// Whether `source_elem` is `b32` and `packed_elem` is a non-native packed
/// integer: the `list<b32> ↦ tensor<uK|iK, [shape]>` pair.
fn is_words_list_to_packed_tensor_pair(
    source_elem: &TypeId,
    packed_elem: &TypeId,
    types: &radix_types::TypeTable,
) -> bool {
    matches!(
        types.get(*source_elem),
        Type::Bits(radix_types::BitsWidth::B32)
    ) && crate::types::packed_tensor_element_width(*packed_elem, types).is_some()
}

/// Whether `packed_elem` is a non-native packed integer and `word_elem` is
/// `b32`: the `tensor<uK|iK, …> ↦ list<b32>` pair.
fn is_packed_tensor_to_words_list_pair(
    packed_elem: &TypeId,
    word_elem: &TypeId,
    types: &radix_types::TypeTable,
) -> bool {
    is_words_list_to_packed_tensor_pair(word_elem, packed_elem, types)
}

/// Emit `list<b32> ↦ tensor<uK|iK, [shape]>`: the word stream is the whole
/// row-padded layout (`packed_tensor_word_count`); a mismatching length is
/// the recoverable failure, never a truncation or a pad.
fn generate_words_packed_tensor_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    target_resolved: &Type,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let Type::Tensor(packed_elem, _) = target_resolved else {
        return Ok(());
    };
    let Some((bits, carrier)) =
        crate::types::packed_tensor_element_width(*packed_elem, emitter.types)
    else {
        return Ok(());
    };
    let literal_dims = match crate::list_tensor_conversion::resolve_list_to_tensor_shape(
        target_id,
        emitter.types,
    ) {
        Some(crate::list_tensor_conversion::ListToTensorShape::Literal(dims)) => dims,
        _ => {
            return Err(CodegenError::not_yet(
                "list<b32> conversio is not emitted: rust_list_b32_to_tensor_runtime_extent_unsupported"
                    .to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_list_b32_to_tensor_runtime_extent_unsupported",
                )],
            ));
        }
    };
    let signed = carrier.starts_with('i');
    let u64_dims: Vec<u64> = literal_dims.iter().map(|&dim| dim as u64).collect();
    let words = radix_types::packed_tensor_word_count(&u64_dims, bits).ok_or_else(|| {
        CodegenError::not_yet(
            "list<b32> conversio is not emitted: rust_list_b32_to_tensor_word_count_overflow"
                .to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_list_b32_to_tensor_word_count_overflow",
            )],
        )
    })?;
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("{ let __words_src = &(");
    emitter.expr(source)?;
    emitter.writer.write(&format!(
        "); if __words_src.len() == {words} {{ faber::TensorPacked::from_words(__words_src.clone(), {bits}_u8, {signed}, &["
    ));
    for (index, dim) in literal_dims.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(&dim.to_string());
    }
    emitter.writer.write(&format!(
        "]) }} else {{ Err({PACKED_WORDS_MISMATCH_MSG:?}) }} }}"
    ));
    write_result_conversion_outcome_at(
        emitter,
        mark,
        recovery,
        PACKED_WORDS_MISMATCH_MSG,
        ResultAbort::OkStatic,
    )
}

/// Widening target Rust type when a text-to-integer parse targets a narrower
/// integer width than the surrounding HIR expression type (e.g. `raw ↦ u32` in
/// a `signed` / `i64` binding or return).
fn parse_result_widening_type(
    codegen: &RustCodegen<'_>,
    types: &radix_types::TypeTable,
    target_id: TypeId,
    target_rust: &str,
    result_ty: Option<TypeId>,
) -> Option<String> {
    let result_id = result_ty?;
    if types.equals(target_id, result_id) || !types.is_assignable(target_id, result_id) {
        return None;
    }
    if !matches!(
        type_from_id(types.peel_access_marker(result_id).1, types),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _)
    ) {
        return None;
    }
    let target_w = effective_width(types, target_id);
    let result_w = effective_width(types, result_id);
    if target_w.is_some_and(|w| w.is_decimal() || w.is_unbounded() || w.is_over_128_int())
        || result_w.is_some_and(|w| w.is_decimal() || w.is_unbounded() || w.is_over_128_int())
    {
        return None;
    }
    let result_rust = type_to_rust(codegen, result_id, types);
    (result_rust != target_rust).then_some(result_rust)
}

/// The failure text of a words list whose length is not the shape's padded
/// word count.
const PACKED_WORDS_MISMATCH_MSG: &str =
    radix_runtime_contract::trap::text::PACKED_WORDS_LENGTH_MISMATCH;
