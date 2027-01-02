//! Expression emission for the Python HIR floor.

use crate::PythonCodegen;
use crate::error::{not_yet, unsupported};
use crate::intrinsic::{FloatWidth, canonical_id, float_width, intrinsic_id, write_float_operand};
use crate::stmt::{block_is_expr_only, generate_block};
use crate::types::{is_fractus, is_numerus, type_to_python};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind,
    HirForMode, HirItemKind, HirLiteral, HirModule, HirNonNullKind, HirStatementKind, HirUnOp,
    visit::{HirVisitor, walk_expr},
};
use radix_intrinsics::IntrinsicId;
use radix_types::{NumericWidth, Type};

/// Emit one expression in value position.
///
/// # Errors
///
/// Returns [`CodegenError`] when the expression is outside the frozen floor.
pub fn generate_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A promise starts at its call: the call becomes an eagerly stepped task
    // unless the enclosing `await` consumes the coroutine in place.
    if matches!(
        expr.kind,
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
    ) && expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            Type::Promise(_) | Type::PromiseFailable(..)
        )
    }) && codegen.awaited_call() != Some(expr.id)
    {
        writer.write("_faber_asyncio.ensure_future(");
        codegen.set_awaited_call(Some(expr.id));
        let result = generate_expr(codegen, expr, writer);
        codegen.set_awaited_call(None);
        result?;
        writer.write(")");
        return Ok(());
    }
    write_value(codegen, expr, writer)
}

/// Dispatch by construct family without changing guarded-arm precedence.
fn write_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::PointConstruct { .. } | HirExpressionKind::SpaceSpecialize { .. } => {
            Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirPython,
            ))
        }
        HirExpressionKind::Path(..)
        | HirExpressionKind::Literal(..)
        | HirExpressionKind::Binary(..)
        | HirExpressionKind::Unary(..) => write_scalar_value(codegen, expr, writer),
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..) => {
            write_call_value(codegen, expr, writer)
        }
        HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Assign(..) => write_access_value(codegen, expr, writer),
        HirExpressionKind::Tuple(..)
        | HirExpressionKind::Array(..)
        | HirExpressionKind::Struct(..)
        | HirExpressionKind::Ascribe { .. }
        | HirExpressionKind::Empty
        | HirExpressionKind::Ref(..)
        | HirExpressionKind::Deref(..) => write_aggregate_value(codegen, expr, writer),
        HirExpressionKind::Throw(..)
        | HirExpressionKind::Assert(..)
        | HirExpressionKind::Panic(..) => write_effect_value(codegen, expr, writer),
        HirExpressionKind::If { .. }
        | HirExpressionKind::Block(..)
        | HirExpressionKind::Handled { .. }
        | HirExpressionKind::CallDefault { .. }
        | HirExpressionKind::Trap(..)
        | HirExpressionKind::For { .. }
        | HirExpressionKind::Gradient { .. }
        | HirExpressionKind::Match { .. } => write_control_value(codegen, expr, writer),
        HirExpressionKind::OptionalChain(..) | HirExpressionKind::NonNull(..) => {
            write_optional_value(codegen, expr, writer)
        }
        HirExpressionKind::ConversionAssign { .. }
        | HirExpressionKind::Marked { .. }
        | HirExpressionKind::Widen { .. }
        | HirExpressionKind::Conversion { .. }
        | HirExpressionKind::TypeCheck { .. }
        | HirExpressionKind::Format { .. } => write_conversion_value(codegen, expr, writer),
        HirExpressionKind::Range { .. } | HirExpressionKind::FormatCall(..) => {
            write_range_text_value(codegen, expr, writer)
        }
        HirExpressionKind::ReadLine
        | HirExpressionKind::Closure(..)
        | HirExpressionKind::ReturnAwait(..)
        | HirExpressionKind::Await(..)
        | HirExpressionKind::Yield(..) => write_async_value(codegen, expr, writer),
        HirExpressionKind::Comptime(..)
        | HirExpressionKind::PolicyDispatch { .. }
        | HirExpressionKind::PolicyTest { .. }
        | HirExpressionKind::Embed(..)
        | HirExpressionKind::LegacySuspend(..)
        | HirExpressionKind::Route { .. }
        | HirExpressionKind::Reduction { .. }
        | HirExpressionKind::CarriedReduction { .. }
        | HirExpressionKind::CarriedReduce { .. }
        | HirExpressionKind::Scan { .. }
        | HirExpressionKind::Sort { .. }
        | HirExpressionKind::SortKeys { .. }
        | HirExpressionKind::ForLockstep { .. }
        | HirExpressionKind::ForFields { .. }
        | HirExpressionKind::MapFields { .. }
        | HirExpressionKind::ForRange { .. }
        | HirExpressionKind::CopyInto { .. }
        | HirExpressionKind::SinkInto { .. }
        | HirExpressionKind::ShapedConversion(_)
        | HirExpressionKind::ShapedConversionAssign(_)
        | HirExpressionKind::ShapedCompare(_)
        | HirExpressionKind::Error => write_remaining_value(codegen, expr, writer),
    }
}

fn write_scalar_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) if codegen.is_receiver_struct(*def_id) => {
            // Inside a method the struct's own path is the receiver.
            writer.write("self");
        }
        HirExpressionKind::Path(def_id) => {
            writer.write(codegen.resolve_def(*def_id)?);
        }
        HirExpressionKind::Literal(literal) => {
            // decimal-widths D5: a decimal-typed literal emits the scaled
            // carrier constant (`int`).
            if let Some((text, width)) = decimal_literal_payload(expr, codegen) {
                write_decimal_literal_python(codegen, text, width, writer)?;
            } else if let HirLiteral::Int(value) = literal
                && let Some(width) = decimal_expr_width(expr, codegen)
                && let Some(scale) = radix_codegen_shared::decimal::decimal_scale_factor(width)
            {
                writer.write(&format!("({value} * {scale})"));
            } else if let HirLiteral::JsonValue(value) = literal
                && is_map_expr(codegen, expr)
            {
                write_json_map_literal(codegen, value, writer)?;
            } else if expr.ty.is_some_and(|ty| crate::arith::is_f32(codegen, ty))
                && let HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } = literal
            {
                #[allow(clippy::cast_possible_truncation)]
                let rounded = f64::from(*value as f32);
                write_float_literal(rounded, writer);
            } else {
                write_literal(codegen, literal, writer)?;
            }
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            write_binary(codegen, expr, *op, lhs, rhs, writer)?;
        }
        HirExpressionKind::Unary(op, inner) => {
            if crate::pages::write_not(codegen, *op, inner, writer)? {
                return Ok(());
            }
            if crate::bits::write_not(codegen, *op, inner, writer)? {
                return Ok(());
            }
            if let Some(class) = crate::arith::classify_unary(codegen, expr, *op, inner) {
                return crate::arith::write_int_unary(codegen, class, *op, inner, writer);
            }
            if crate::register::write_unary(codegen, *op, inner, writer)? {
                return Ok(());
            }
            // `-xs` negates each element (lift.rs).
            if crate::lift::write_unary(codegen, *op, inner, expr.ty, writer)? {
                return Ok(());
            }
            if *op == HirUnOp::Neg && decimal_expr_width(inner, codegen).is_some() {
                // D11.7: negation is exact; the store rounds.
                writer.write("_faber_dec_store(_faber_dec_neg(");
                write_dec(codegen, inner, writer)?;
                writer.write("), \"\", \"\")");
                return Ok(());
            }
            match op {
                HirUnOp::Neg => writer.write("-"),
                HirUnOp::Not => writer.write("not "),
                HirUnOp::BitNot => return Err(not_yet("bitnot", "bitwise complement")),
            }
            generate_expr(codegen, inner, writer)?;
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_call_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        // E3 lane inventory: unsupported-with-diagnostic. Python exceptions
        // are untyped here, so no declaration-owned enum conversion carrier
        // exists on this lane.
        HirExpressionKind::Call(callee, _, args, conversion) => {
            if conversion.is_some() {
                return Err(not_yet(
                    "error_conversion",
                    "declared enum error conversion propagation",
                ));
            }
            if let HirExpressionKind::OptionalChain(
                object,
                radix_hir::HirOptionalChainKind::Member(name),
            ) = &callee.kind
            {
                write_optional_method_call(codegen, expr.id, object, *name, args, writer)?;
            } else {
                let callee_def = match &callee.kind {
                    HirExpressionKind::Path(def_id) => Some(*def_id),
                    _ => None,
                };
                let pairs = edge_policy_keywords(codegen, expr, callee_def)?;
                let size_fallbacks = crate::size_binding::call_size_fallback_keywords(
                    codegen, expr, callee, callee_def, args,
                )?;
                write_call_expr_with_keywords(
                    codegen,
                    expr.id,
                    args,
                    &size_fallbacks,
                    &pairs,
                    writer,
                    |codegen, writer| generate_expr(codegen, callee, writer),
                )?;
            }
        }
        HirExpressionKind::MethodCall(recv, name, _, args, conversion)
            if is_norma_tensor_construct(codegen, recv, *name) =>
        {
            if conversion.is_some() {
                return Err(not_yet(
                    "error_conversion",
                    "declared enum error conversion propagation",
                ));
            }
            let expected_size = norma_tensor_construct_size(codegen, expr)?;
            write_call_expr_with_trailing_keyword(
                codegen,
                expr.id,
                args,
                "expected_size",
                expected_size,
                writer,
                |codegen, writer| {
                    generate_expr(codegen, recv, writer)?;
                    writer.write(".construct");
                    Ok(())
                },
            )?;
        }
        // A call through a name bound by a target-native import prints
        // verbatim: the foreign API is the target's own, never a Faber
        // intrinsic that shares its spelling (`m.sqrt`).
        HirExpressionKind::MethodCall(recv, name, _, args, _)
            if is_target_rooted(codegen, recv) =>
        {
            generate_expr(codegen, recv, writer)?;
            writer.write(".");
            writer.write(codegen.resolve_symbol(*name));
            writer.write("(");
            write_args(codegen, args, &[], writer)?;
            writer.write(")");
        }
        HirExpressionKind::MethodCall(recv, name, type_args, args, conversion) => {
            if conversion.is_some() {
                return Err(not_yet(
                    "error_conversion",
                    "declared enum error conversion propagation",
                ));
            }
            if crate::console::is_namespace(codegen, recv) {
                let op = crate::console::operation(codegen, recv, *name)
                    .ok_or_else(crate::console::unsupported)?;
                return write_call_expr(codegen, expr.id, args, writer, |codegen, writer| {
                    generate_expr(codegen, recv, writer)?;
                    writer.write(".");
                    writer.write(op.attr_name());
                    Ok(())
                });
            }
            if crate::tensor::write_math_function(
                codegen,
                expr,
                recv,
                codegen.resolve_symbol(*name),
                args,
                writer,
            )? {
                return Ok(());
            }
            if is_tensor_receiver(codegen, recv)
                && is_tensor_carrier_method(codegen.resolve_symbol(*name))
                // A rank-one tensor rides a Python list: these are list lowerings.
                && !(matches!(
                    intrinsic_id(codegen.resolve_symbol(*name)),
                    Some(
                        IntrinsicId::Norm
                            | IntrinsicId::Create
                            | IntrinsicId::Sum
                            | IntrinsicId::Set
                            | IntrinsicId::Get
                    )
                ) && is_rank_one_tensor(codegen, recv))
            {
                generate_expr(codegen, recv, writer)?;
                writer.write(".");
                // The checked read `get` and checked store `set` fail through
                // the error channel, so a `⊥` default recovers the read; the
                // bare subscript traps instead.
                match canonical_id(codegen.resolve_symbol(*name)) {
                    Some(IntrinsicId::Get) => writer.write("get"),
                    Some(IntrinsicId::Set) => writer.write("set"),
                    Some(IntrinsicId::Shape) => writer.write("shape_list"),
                    Some(IntrinsicId::Fill) => writer.write("reple_bound"),
                    _ => writer.write(&codegen.resolve_ident(*name)),
                }
                writer.write("(");
                if codegen.resolve_symbol(*name)
                    == radix_codegen_shared::runtime_api::TENSOR_LIMES.name
                {
                    let [policy_ty] = type_args.as_slice() else {
                        return Err(not_yet(
                            "tensor_edge_policy",
                            "tensor edge resolution without one policy type argument",
                        ));
                    };
                    if !write_edge_policy_value(codegen, *policy_ty, writer)? {
                        return Err(not_yet(
                            "tensor_edge_policy",
                            "tensor edge resolution policy that is not a built-in marker, a nominal class, or a generic parameter",
                        ));
                    }
                } else {
                    write_tensor_method_args(codegen, recv, expr.ty, *name, args, writer)?;
                }
                writer.write(")");
                return Ok(());
            }
            write_method_value(codegen, expr, recv, *name, type_args, args, writer)?;
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

/// Keep the invocation and its arguments inside the optional receiver guard.
/// Emitting an optional member first would instead call `None` when absent.
fn write_optional_method_call(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    object: &HirExpression,
    name: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let temp = format!("__o{}", id.0);
    writer.write("(");
    write_call_expr(codegen, id, args, writer, |codegen, writer| {
        writer.write(&temp);
        writer.write(".");
        writer.write(&codegen.resolve_ident(name));
        Ok(())
    })?;
    writer.write(&format!(" if ({temp} := "));
    generate_expr(codegen, object, writer)?;
    writer.write(") is not None else None)");
    Ok(())
}

fn write_method_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    recv: &HirExpression,
    name: radix_lexer::Symbol,
    type_args: &[radix_types::TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // need 65f5bb07: the failable `at` read (la `apud`) on a list or
    // text raises `FaberError`; any other receiver kind is refused
    // by name instead of printing a call to a member no builtin
    // defines.
    match (crate::at_read::classify(codegen, name, recv), args) {
        (Some(crate::at_read::AtRead::Sequence), [index]) => {
            return crate::at_read::write(codegen, recv, &index.expr, writer);
        }
        (Some(crate::at_read::AtRead::Map), [index]) => {
            return crate::at_read::write_map(codegen, recv, &index.expr, writer);
        }
        (Some(_), _) => {
            return Err(not_yet(
                "at_failable_read",
                "the failable `at` read (la `apud`) has no Python lowering on this receiver",
            ));
        }
        (None, _) => {}
    }
    let extremum = canonical_id(codegen.resolve_symbol(name));
    if matches!(extremum, Some(IntrinsicId::Maximum | IntrinsicId::Minimum))
        && crate::lift::has_list_shape(codegen, recv.ty)
        && args
            .first()
            .is_some_and(|arg| crate::lift::has_list_shape(codegen, arg.expr.ty))
    {
        let label = if extremum == Some(IntrinsicId::Maximum) {
            "⊔"
        } else {
            "⊓"
        };
        return Err(crate::lift::not_yet(label));
    }
    // `flatten` on a rank-one tensor (the list carrier) is already flat: the
    // cells themselves. Only the rank the carrier admits reaches this row.
    if args.is_empty()
        && canonical_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Flatten)
        && crate::scan::rank_one_tensor_element(codegen, recv.ty).is_some()
    {
        return generate_expr(codegen, recv, writer);
    }
    // A built-in scalar math function lowers through `_faber_math`:
    // a domain miss is NaN, `ln(0)`/`log10(0)` is `-inf`, and an
    // overflow is `+inf`, as the runner's libm yields.
    if args.is_empty()
        && let Some(function) =
            crate::math::classify(codegen, recv.ty, codegen.resolve_symbol(name))
    {
        let f32 = expr.ty.is_some_and(|ty| crate::arith::is_f32(codegen, ty));
        crate::math::write(codegen, function, recv, f32, writer)?;
        return Ok(());
    }
    if let [x] = args
        && (radix_codegen_shared::unsupported::scalar_atan2(
            codegen.types,
            recv.ty,
            codegen.resolve_symbol(name),
        ) || radix_codegen_shared::unsupported::scalar_hypot(
            codegen.types,
            recv.ty,
            codegen.resolve_symbol(name),
        ))
    {
        let f32 = expr.ty.is_some_and(|ty| crate::arith::is_f32(codegen, ty));
        return crate::math::write_binary_float(
            codegen,
            recv,
            &x.expr,
            codegen.resolve_symbol(name),
            f32,
            writer,
        );
    }
    if canonical_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Fma)
        && args.len() == 2
        && recv.ty.is_some_and(|ty| {
            matches!(
                crate::arith::peel_type(codegen, ty),
                Type::Primitive(radix_types::Primitive::Float)
                    | Type::SizedNumeric(radix_types::Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
                    | Type::Tensor(..)
                    | Type::Vector(..)
                    | Type::Matrix(..)
            )
        })
    {
        return Err(CodegenError::not_yet(
            "Python target does not guarantee fused multiply-add for `fma`",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "python_fma_unsupported",
            )],
        ));
    }
    if matches!(
        canonical_id(codegen.resolve_symbol(name)),
        Some(IntrinsicId::Gelu | IntrinsicId::Silu)
    ) && args.is_empty()
        && recv.ty.is_some_and(|ty| {
            matches!(
                crate::arith::peel_type(codegen, ty),
                Type::Primitive(radix_types::Primitive::Float)
                    | Type::SizedNumeric(radix_types::Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
            )
        })
    {
        return Err(not_yet("scalar activation", codegen.resolve_symbol(name)));
    }
    // A math method spelled with arguments has no lowering.
    if let Some(function) = radix_codegen_shared::unsupported::scalar_math(
        codegen.types,
        recv.ty,
        codegen.resolve_symbol(name),
    ) {
        return Err(radix_codegen_shared::unsupported::scalar_math_function(
            function,
            radix_codegen_shared::unsupported::Target::HirPython,
        ));
    }
    // Receiver-typed: a regex, a match or the `textus` escaper; never
    // a text method that shares a Latin name (`divide`, `muta`).
    if let Some(op) = crate::regex::classify(codegen, codegen.resolve_symbol(name), recv, args) {
        return crate::regex::write(codegen, op, recv, args, writer);
    }
    if let Some(kind) =
        crate::arith::classify_sum(codegen, codegen.resolve_symbol(name), recv, args)
    {
        return crate::arith::write_sum(codegen, kind, recv, writer);
    }
    let method_name = codegen.resolve_symbol(name);
    if matches!(
        method_name,
        "divisa"
            | "divida"
            | "modulata"
            | "modula"
            | "power"
            | "sinistrata"
            | "sinistra"
            | "dextrata"
            | "dextra"
    ) && recv.ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Float)
                | Type::SizedNumeric(
                    radix_types::Primitive::Int | radix_types::Primitive::Float,
                    _
                )
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::SaturatingWord(_)
                | Type::ModularWord(_)
        )
    })
        // Ruling 28: a float `potentia` is IEEE `pow` (`_faber_fpow`),
        // infallible arithmetic with no error channel, so the refusal does
        // not apply to it. Decimal power has its own exact lowering.
        && !(method_name == "power"
            && (decimal_expr_width(recv, codegen).is_some()
                || recv.ty.is_some_and(|ty| {
                    matches!(
                        crate::arith::peel_type(codegen, ty),
                        Type::Primitive(radix_types::Primitive::Float)
                            | Type::SizedNumeric(radix_types::Primitive::Float, _)
                    )
                })))
    {
        return Err(CodegenError::not_yet(
            format!(
                "Python failable scalar arithmetic method `{method_name}` has no error-channel lowering"
            ),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "python_failable_scalar_arith_unsupported",
            )],
        ));
    }
    if let Some(narrow) = crate::arith::classify_float_pow(codegen, expr, method_name, args) {
        return crate::arith::write_float_pow(codegen, narrow, recv, args, writer);
    }
    if let Some(kind) =
        crate::arith::classify_method(codegen, expr, codegen.resolve_symbol(name), recv, args)
    {
        return crate::arith::write_int_method(codegen, kind, recv, args, writer);
    }
    if crate::register::write_method(codegen, recv, codegen.resolve_symbol(name), args, writer)? {
        return Ok(());
    }
    if let Some(intr) =
        crate::intrinsic::classify(codegen, codegen.resolve_symbol(name), recv, args)
    {
        if !type_args.is_empty()
            && matches!(
                intr,
                crate::intrinsic::Intr::Sorted
                    | crate::intrinsic::Intr::SortInPlaceBy
                    | crate::intrinsic::Intr::SortedBy
            )
        {
            return Err(not_yet(
                "list_sort_policy",
                "list sort direction policy is not supported on the Python target yet",
            ));
        }
        return crate::intrinsic::write(codegen, intr, expr.id.0, expr.ty, recv, args, writer);
    }
    write_remaining_method_value(codegen, expr, recv, name, type_args, args, writer)
}

fn write_remaining_method_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    recv: &HirExpression,
    name: radix_lexer::Symbol,
    type_args: &[radix_types::TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if decimal_expr_width(recv, codegen).is_some()
        && let [arg] = args
        && !arg.spread
        && let Some(extremum @ (IntrinsicId::Minimum | IntrinsicId::Maximum)) =
            canonical_id(codegen.resolve_symbol(name))
    {
        writer.write("_faber_dec_store(");
        write_decimal_extremum(codegen, recv, &arg.expr, extremum, writer)?;
        writer.write(", \"expression result\", \"\")");
        return Ok(());
    }
    if decimal_expr_width(recv, codegen).is_some()
        && canonical_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Power)
        && let [arg] = args
        && !arg.spread
    {
        writer.write("_faber_dec_store(_faber_dec_pow(");
        write_dec(codegen, recv, writer)?;
        writer.write(", ");
        if decimal_expr_width(&arg.expr, codegen).is_some() {
            writer.write("_faber_dec_round(");
            write_dec(codegen, &arg.expr, writer)?;
            writer.write(")");
        } else {
            generate_expr(codegen, &arg.expr, writer)?;
        }
        writer.write("), \"expression result\", \"\")");
        return Ok(());
    }
    // Decimal sign uses the scale-8 carrier, not an unscaled integer. Both
    // methods read the receiver through `write_dec`, so an unstored
    // computation keeps its exact `(carrier, scale)` pair: only the abs store
    // rounds, and the receiver is evaluated once.
    if decimal_expr_width(recv, codegen).is_some() && args.is_empty() {
        match canonical_id(codegen.resolve_symbol(name)) {
            Some(IntrinsicId::Abs) => {
                writer.write("_faber_dec_store((lambda t: _faber_dec_neg(t) if t[0] < 0 else t)(");
                write_dec(codegen, recv, writer)?;
                writer.write("), \"expression result\", \"\")");
                return Ok(());
            }
            Some(IntrinsicId::Sign) => {
                writer.write("(lambda t: ((t[0] > 0) - (t[0] < 0)) * 100000000)(");
                write_dec(codegen, recv, writer)?;
                writer.write(")");
                return Ok(());
            }
            Some(IntrinsicId::Sqrt) => {
                writer.write("_faber_dec_store(_faber_dec_sqrt(");
                write_dec(codegen, recv, writer)?;
                writer.write("), \"expression result\", \"\")");
                return Ok(());
            }
            _ => {}
        }
    }
    // Remaining decimal methods retain their named refusal.
    if decimal_expr_width(recv, codegen).is_some()
        && matches!(
            canonical_id(codegen.resolve_symbol(name)),
            Some(
                IntrinsicId::Abs
                    | IntrinsicId::Sign
                    | IntrinsicId::Power
                    | IntrinsicId::Minimum
                    | IntrinsicId::Maximum
            )
        )
    {
        return Err(CodegenError::not_yet(
            format!(
                "Python decimal method `{}` has no lowering",
                codegen.resolve_symbol(name)
            ),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "python_decimal_method_unsupported",
            )],
        ));
    }
    if args.len() == 1
        && !args[0].spread
        && intrinsic_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Get)
        && (is_list_expr(codegen, recv) || is_text_expr(codegen, recv))
    {
        // `list.get(i)` is optional: the element, or `None` when out of range.
        let id = expr.id.0;
        writer.write(&format!("(__g{id}[__i{id}] if len(__g{id} := "));
        generate_expr(codegen, recv, writer)?;
        writer.write(&format!(") > (__i{id} := "));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(") >= 0 else None)");
        return Ok(());
    }
    if args.is_empty()
        && intrinsic_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Sort)
        && is_list_expr(codegen, recv)
    {
        if !type_args.is_empty() {
            return Err(not_yet(
                "list_sort_policy",
                "list sort direction policy is not supported on the Python target yet",
            ));
        }
        // In-place ascending sort.
        generate_expr(codegen, recv, writer)?;
        writer.write(".sort()");
        return Ok(());
    }
    // A method the leaf does not lower on a builtin receiver would
    // print a call to a member the Python builtin does not define and
    // die at run time; only user-declared receivers keep the call.
    // The ordering contract's `compare` on a generic parameter has no Python
    // method; `_faber_compare` dispatches a conforming class's own method and
    // supplies the conforming builtins (value order, float totalOrder, tuples).
    if args.len() == 1
        && !args[0].spread
        && codegen.resolve_symbol(name) == "compare"
        && recv.ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(crate::arith::peel(codegen, ty)),
                Type::Param(_) | Type::Applied(..)
            )
        })
    {
        writer.write("_faber_compare(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    if recv_is_builtin(codegen, recv) {
        return Err(not_yet(
            "intrinsic_method",
            format!(
                "`{}` has no Python lowering on this receiver",
                codegen.resolve_symbol(name)
            ),
        ));
    }
    let callee = edge_policy_method(codegen.types, &codegen.edge_policy_methods, recv, name);
    let pairs = edge_policy_keywords(codegen, expr, callee)?;
    write_call_expr_with_edge_policies(
        codegen,
        expr.id,
        args,
        &pairs,
        writer,
        |codegen, writer| {
            generate_expr(codegen, recv, writer)?;
            writer.write(".");
            writer.write(&codegen.resolve_ident(name));
            Ok(())
        },
    )?;
    Ok(())
}

fn write_access_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Field(recv, name) if is_target_rooted(codegen, recv) => {
            generate_expr(codegen, recv, writer)?;
            writer.write(".");
            writer.write(codegen.resolve_symbol(*name));
        }
        // The message of a `textus` or `ignotum` error value is the value itself.
        HirExpressionKind::Field(recv, name)
            if codegen.resolve_symbol(*name) == "nuntius"
                && recv.ty.is_some_and(|ty| {
                    matches!(
                        codegen.types.get(crate::arith::peel(codegen, ty)),
                        Type::Primitive(
                            radix_types::Primitive::String | radix_types::Primitive::Unknown
                        )
                    )
                }) =>
        {
            generate_expr(codegen, recv, writer)?;
        }
        HirExpressionKind::Field(recv, name) if crate::console::is_namespace(codegen, recv) => {
            let op = crate::console::operation(codegen, recv, *name)
                .ok_or_else(crate::console::unsupported)?;
            generate_expr(codegen, recv, writer)?;
            writer.write(".");
            writer.write(op.attr_name());
        }
        HirExpressionKind::Field(recv, name) => {
            if let Some(Type::Vector(..)) = recv.ty.map(|ty| crate::arith::peel_type(codegen, ty))
                && let field = codegen.resolve_symbol(*name)
                && (1..=4).contains(&field.len())
                && let Some(lanes) = field
                    .chars()
                    .map(|ch| "xyzw".find(ch))
                    .collect::<Option<Vec<_>>>()
            {
                // Evaluate even a repeated projection's receiver just once.
                if lanes.len() == 1 {
                    writer.write("(");
                    generate_expr(codegen, recv, writer)?;
                    writer.write(&format!(")[{}]", lanes[0]));
                } else {
                    let values = lanes
                        .iter()
                        .map(|i| format!("v[{i}]"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    writer.write(&format!("(lambda v: [{values}])("));
                    generate_expr(codegen, recv, writer)?;
                    writer.write(")");
                }
                return Ok(());
            }
            if let HirExpressionKind::Path(def_id) = &recv.kind
                && codegen.static_fields.contains(&(*def_id, *name))
            {
                writer.write(codegen.resolve_def(*def_id)?);
                writer.write(".");
                writer.write(&codegen.resolve_ident(*name));
                return Ok(());
            }
            generate_expr(codegen, recv, writer)?;
            writer.write(".");
            writer.write(&codegen.resolve_ident(*name));
        }
        HirExpressionKind::Index(recv, index) => {
            write_index_value(codegen, expr, recv, index, writer)?;
        }
        HirExpressionKind::Assign(target, value) => {
            if let HirExpressionKind::Index(recv, index) = &target.kind
                && recv.ty.is_some_and(|ty| {
                    matches!(crate::arith::peel_type(codegen, ty), Type::Tensor(..))
                })
            {
                if is_rank_one_tensor(codegen, recv) {
                    // A rank-one tensor rides a Python list: its store helper
                    // raises the read's trap, never the error channel.
                    writer.write("_faber_tensor_list_store(");
                    generate_expr(codegen, recv, writer)?;
                    writer.write(", ");
                    generate_expr(codegen, index, writer)?;
                    writer.write(", ");
                    write_tensor_store_value(codegen, recv, value, writer)?;
                    writer.write(")");
                } else {
                    generate_expr(codegen, recv, writer)?;
                    writer.write(".ponde(_faber_indices(");
                    write_index(codegen, recv, index, writer)?;
                    writer.write("), ");
                    write_tensor_store_value(codegen, recv, value, writer)?;
                    writer.write(")");
                }
            } else if let HirExpressionKind::Index(recv, index) = &target.kind
                && recv.ty.is_some_and(|ty| {
                    matches!(crate::arith::peel_type(codegen, ty), Type::Matrix(..))
                })
            {
                writer.write("_faber_matrix_store(");
                generate_expr(codegen, recv, writer)?;
                writer.write(", ");
                generate_expr(codegen, index, writer)?;
                writer.write(", ");
                write_value_or_vector_copy(codegen, target.ty, value, writer)?;
                writer.write(")");
            } else if let HirExpressionKind::Index(recv, index) = &target.kind
                && is_list_store_target(codegen, recv)
            {
                writer.write("_faber_list_set(");
                generate_expr(codegen, recv, writer)?;
                writer.write(", ");
                write_index(codegen, recv, index, writer)?;
                writer.write(", ");
                write_value_or_vector_copy(codegen, target.ty, value, writer)?;
                writer.write(")");
            } else {
                write_place(codegen, target, writer)?;
                writer.write(" = ");
                write_value_or_vector_copy(codegen, target.ty, value, writer)?;
            }
            // A `mut` parameter rebind reaches the caller through its box.
            write_mut_rebind(codegen, target, writer)?;
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_value_or_vector_copy(
    codegen: &PythonCodegen<'_>,
    target_ty: Option<radix_types::TypeId>,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let is_vector = target_ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            radix_types::Type::Vector(..)
        )
    });
    let is_matrix = target_ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            radix_types::Type::Matrix(..)
        )
    });
    if is_matrix {
        writer.write("_faber_matrix_copy(");
    } else if is_vector {
        writer.write("list(");
    }
    generate_expr(codegen, value, writer)?;
    if is_vector || is_matrix {
        writer.write(")");
    }
    Ok(())
}

pub(crate) fn is_list_store_target(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    recv.ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Vector(..)
                | Type::BoundedBytes { .. }
        )
    })
}

pub(crate) fn is_tensor_receiver(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    recv.ty
        .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Tensor(..)))
}

fn write_tensor_method_args(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    result: Option<radix_types::TypeId>,
    name: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let expanded = canonical_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Expanded);
    let is_store = canonical_id(codegen.resolve_symbol(name)) == Some(IntrinsicId::Set)
        || codegen.resolve_symbol(name) == "pondeChecked";
    let element = recv
        .ty
        .and_then(|ty| match crate::arith::peel_type(codegen, ty) {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        });
    for (index, arg) in args.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        if arg.spread {
            writer.write("*");
        }
        if let Some(name) = arg.name {
            writer.write(&codegen.resolve_ident(name));
            writer.write("=");
        }
        if expanded
            && let HirExpressionKind::Array(items) = &arg.expr.kind
            && write_expanded_shape(codegen, result, items, writer)?
        {
        } else if is_store
            && index == 1
            && let Some((source, target, _)) = crate::store::as_implicit_store(codegen, &arg.expr)
            && !crate::store::is_rounding_value(codegen, source)
            && element == Some(target)
        {
            generate_expr(codegen, source, writer)?;
        } else {
            generate_expr(codegen, &arg.expr, writer)?;
        }
    }
    Ok(())
}

/// An `expanded` shape argument's `_` holes take their axis from the analyzed
/// call result shape; every authored expression is emitted once, in order.
/// Returns `Ok(false)` for an argument this row does not handle, leaving the
/// ordinary array emitter's refusal in place.
fn write_expanded_shape(
    codegen: &PythonCodegen<'_>,
    result: Option<radix_types::TypeId>,
    items: &[radix_hir::HirArrayElement],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if items
        .iter()
        .any(|item| matches!(item, radix_hir::HirArrayElement::Spread(_)))
    {
        return Ok(false);
    }
    if !items
        .iter()
        .any(|item| matches!(item, radix_hir::HirArrayElement::Infer(_)))
    {
        return Ok(false);
    }
    let axes = result
        .map(|ty| crate::arith::peel(codegen, ty))
        .and_then(|ty| match codegen.types.get(ty) {
            radix_types::Type::Tensor(_, shape) => match codegen.types.get_index(*shape) {
                radix_types::IndexExpr::Tuple(axes) => Some(axes.clone()),
                radix_types::IndexExpr::Literal(_) => Some(vec![*shape]),
                _ => None,
            },
            _ => None,
        });
    let Some(axes) = axes else {
        return Err(unsupported(
            "shape_inference_hole",
            "the semantic shape binding was not resolved",
        ));
    };
    writer.write("[");
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        match item {
            radix_hir::HirArrayElement::Expr(inner) => generate_expr(codegen, inner, writer)?,
            radix_hir::HirArrayElement::Infer(_) => {
                let Some(axis) = axes.get(index) else {
                    return Err(unsupported(
                        "shape_inference_hole",
                        "the semantic shape binding was not resolved",
                    ));
                };
                crate::tensor::write_dimension(codegen, *axis, writer, 0)?;
            }
            radix_hir::HirArrayElement::Spread(_) => return Ok(false),
        }
    }
    writer.write("]");
    Ok(true)
}

/// The stored value, unwrapping the implicit `store` conversion a tensor
/// element store applies to its element type.
fn write_tensor_store_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((source, target, _)) = crate::store::as_implicit_store(codegen, value)
        && !crate::store::is_rounding_value(codegen, source)
        && recv.ty.is_some_and(|ty| {
            matches!(crate::arith::peel_type(codegen, ty), Type::Tensor(element, _) if *element == target)
        })
    {
        generate_expr(codegen, source, writer)?;
    } else {
        generate_expr(codegen, value, writer)?;
    }
    Ok(())
}

pub(crate) const EDGE_POLICY_BUNDLE: &str = "__faber_edge_policies";

/// Emit the Python runtime policy for one resolved tensor edge policy type.
///
/// A built-in marker carries its kind; a nominal policy class is wrapped in the
/// runtime bundle of its checked callbacks; a generic policy parameter is the
/// argument the enclosing generic function forwards under its own name.
fn write_edge_policy_value(
    codegen: &PythonCodegen<'_>,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match codegen.types.get(ty) {
        Type::TensorEdgePolicy(policy) => {
            let kind = match policy {
                radix_types::BuiltinTensorEdgePolicy::Clamp => "clamp",
                radix_types::BuiltinTensorEdgePolicy::Reflect => "reflect",
                radix_types::BuiltinTensorEdgePolicy::Wrap => "wrap",
            };
            writer.write(&format!("{{\"kind\": \"{kind}\"}}"));
            Ok(true)
        }
        Type::Struct(_) | Type::Applied(_, _) | Type::Alias(_, _) => {
            let Some(def) = nominal_class(codegen, ty)? else {
                return Ok(false);
            };
            writer.write("_faber_edge_policy(");
            writer.write(codegen.resolve_def(def)?);
            writer.write(")");
            Ok(true)
        }
        Type::Param(name) => {
            if let Some(word) = radix_types::parse_explicit_policy(codegen.resolve_symbol(*name)) {
                return write_edge_policy_word(codegen, word, writer);
            }
            writer.write(EDGE_POLICY_BUNDLE);
            writer.write("[\"");
            writer.write(codegen.resolve_symbol(*name));
            writer.write("\"]()");
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn write_edge_policy_word(
    codegen: &PythonCodegen<'_>,
    word: &str,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let builtin = radix_types::BuiltinTensorEdgePolicy::from_latin(word);
    let kind = match builtin {
        Some(radix_types::BuiltinTensorEdgePolicy::Clamp) => Some("clamp"),
        Some(radix_types::BuiltinTensorEdgePolicy::Wrap) => Some("wrap"),
        Some(radix_types::BuiltinTensorEdgePolicy::Reflect) => Some("reflect"),
        None => match word {
            "clamp" => Some("clamp"),
            "wrap" => Some("wrap"),
            "reflect" => Some("reflect"),
            _ => None,
        },
    };
    if let Some(kind) = kind {
        writer.write(&format!("{{\"kind\": \"{kind}\"}}"));
    } else if let Some(item) = codegen.hir.items.iter().find(|item| matches!(&item.kind, HirItemKind::Struct(s) if codegen.resolve_symbol(s.name) == word)) {
        writer.write("_faber_edge_policy(");
        writer.write(codegen.resolve_def(item.def_id)?);
        writer.write(")");
    } else {
        writer.write(EDGE_POLICY_BUNDLE);
        writer.write("[\"");
        writer.write(word);
        writer.write("\"]()");
    }
    Ok(true)
}

/// The class a nominal policy type names, through an applied or aliased base.
fn nominal_class(
    codegen: &PythonCodegen<'_>,
    ty: radix_types::TypeId,
) -> Result<Option<DefId>, CodegenError> {
    match codegen.types.get(ty) {
        Type::Struct(def) => Ok(Some(*def)),
        Type::Applied(base, _) => nominal_class(codegen, *base),
        Type::Alias(_, inner) | Type::Ref(_, inner) => nominal_class(codegen, *inner),
        _ => Ok(None),
    }
}

fn edge_policy_method(
    types: &radix_types::TypeTable,
    methods: &handroll::FxHashMap<(DefId, radix_lexer::Symbol), DefId>,
    receiver: &HirExpression,
    name: radix_lexer::Symbol,
) -> Option<DefId> {
    let mut ty = receiver.ty?;
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => ty = *inner,
            Type::Struct(def) => return methods.get(&(*def, name)).copied(),
            _ => return None,
        }
    }
}

pub(crate) fn edge_policy_methods(
    hir: &HirModule,
) -> handroll::FxHashMap<(DefId, radix_lexer::Symbol), DefId> {
    hir.items
        .iter()
        .flat_map(|item| {
            let methods = match &item.kind {
                HirItemKind::Struct(s) => s.methods.as_slice(),
                _ => &[],
            };
            methods
                .iter()
                .map(move |m| ((item.def_id, m.func.name), m.def_id))
        })
        .collect()
}

pub(crate) fn bridge_bindings(
    hir: &HirModule,
    interner: &radix_lexer::Interner,
    modules: &std::collections::BTreeMap<String, String>,
) -> handroll::FxHashSet<DefId> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) => {
                let path = interner.resolve(import.path);
                let local_bridge = !modules.contains_key(path)
                    && match path {
                        "norma:json" | "norma:crypto" => true,
                        "norma:tensor" => !import.selective,
                        _ => false,
                    };
                (import.target.is_some() || local_bridge)
                    .then(|| import.items.iter().map(|item| item.def_id))
            }
            _ => None,
        })
        .flatten()
        .collect()
}

pub(crate) fn bridge_call(expr: &HirExpression, bridges: &handroll::FxHashSet<DefId>) -> bool {
    let target = match &expr.kind {
        HirExpressionKind::MethodCall(recv, ..) => recv.as_ref(),
        HirExpressionKind::Call(callee, ..) => callee.as_ref(),
        _ => return false,
    };
    matches!(target.kind, HirExpressionKind::Path(id) if bridges.contains(&id))
}

/// Find the type parameters that reach tensor edge calls, including through
/// recursive and mutually recursive generic calls. Unknown external callees are
/// conservative; their policy values remain lazy until an edge actually uses one.
pub(crate) fn collect_edge_policy_params(
    hir: &HirModule,
    types: &radix_types::TypeTable,
    interner: &radix_lexer::Interner,
    bridges: &handroll::FxHashSet<DefId>,
) -> handroll::FxHashMap<DefId, handroll::FxHashSet<radix_lexer::Symbol>> {
    use handroll::{FxHashMap, FxHashSet};
    let methods = edge_policy_methods(hir);
    let mut functions = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => functions.push((item.def_id, func.as_ref())),
            HirItemKind::Struct(s) => {
                functions.extend(s.methods.iter().map(|m| (m.def_id, &m.func)));
            }
            _ => {}
        }
    }
    let mut needed: FxHashMap<DefId, FxHashSet<radix_lexer::Symbol>> = functions
        .iter()
        .map(|(id, _)| (*id, FxHashSet::default()))
        .collect();
    loop {
        let previous = needed.clone();
        for (id, func) in &functions {
            struct Finder<'a> {
                types: &'a radix_types::TypeTable,
                bridges: &'a FxHashSet<DefId>,
                interner: &'a radix_lexer::Interner,
                previous: &'a FxHashMap<DefId, FxHashSet<radix_lexer::Symbol>>,
                methods: &'a FxHashMap<(DefId, radix_lexer::Symbol), DefId>,
                found: FxHashSet<radix_lexer::Symbol>,
            }
            impl HirVisitor for Finder<'_> {
                fn visit_expr(&mut self, expr: &HirExpression) {
                    if let HirExpressionKind::MethodCall(recv, name, args, _, _) = &expr.kind
                        && self.interner.resolve(*name)
                            == radix_codegen_shared::runtime_api::TENSOR_LIMES.name
                        && recv.ty.is_some_and(|mut ty| {
                            while let Type::Alias(_, inner) | Type::Ref(_, inner) =
                                self.types.get(ty)
                            {
                                ty = *inner;
                            }
                            matches!(self.types.get(ty), Type::Tensor(..))
                        })
                        && let [ty] = args.as_slice()
                        && let Type::Param(name) = self.types.get(*ty)
                    {
                        if let Some(word) =
                            radix_types::parse_explicit_policy(self.interner.resolve(*name))
                            && let Some(symbol) = self.interner.lookup(word)
                        {
                            self.found.insert(symbol);
                        }
                    }
                    let callee = match &expr.kind {
                        HirExpressionKind::Call(callee, ..) => match callee.kind {
                            HirExpressionKind::Path(id) => Some(id),
                            _ => None,
                        },
                        HirExpressionKind::MethodCall(recv, name, ..) => {
                            edge_policy_method(self.types, self.methods, recv, *name)
                        }
                        _ => {
                            walk_expr(self, expr);
                            return;
                        }
                    };
                    if !bridge_call(expr, self.bridges)
                        && let Some(row) = radix_types::find_resolved_generic_call(
                            &self.types.resolved_generic_calls,
                            callee,
                            expr.id,
                        )
                    {
                        let required = row.callee.or(callee).and_then(|id| self.previous.get(&id));
                        for binding in &row.bindings {
                            if required.is_some_and(|set| !set.contains(&binding.name)) {
                                continue;
                            }
                            if let radix_types::GenericWitness::Policy(
                                radix_types::GenericPolicyArg::Param(name),
                            ) = binding.witness
                            {
                                self.found.insert(name);
                            }
                        }
                    }
                    walk_expr(self, expr);
                }
            }
            let mut finder = Finder {
                types,
                bridges,
                interner,
                previous: &previous,
                methods: &methods,
                found: FxHashSet::default(),
            };
            if let Some(body) = &func.body {
                finder.visit_block(body);
            }
            let entries = needed.entry(*id).or_default();
            entries.extend(finder.found.into_iter().filter(|name| {
                func.type_params
                    .iter()
                    .any(|p| p.name == *name && p.kind == radix_syntax::GenericParamKind::Policy)
            }));
        }
        if needed == previous {
            break;
        }
    }
    needed
}

/// The keyword bundle a checked generic call passes for the policy parameters
/// its callee forwards, so a `limes<P>` body receives the caller's concrete
/// policy without a runtime type.
fn edge_policy_keywords(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    callee: Option<DefId>,
) -> Result<Vec<String>, CodegenError> {
    if bridge_call(expr, &codegen.bridge_bindings) {
        return Ok(Vec::new());
    }
    let Some(row) = radix_types::find_resolved_generic_call(
        &codegen.types.resolved_generic_calls,
        callee,
        expr.id,
    ) else {
        return Ok(Vec::new());
    };
    let mut pairs = Vec::new();
    let needed = row
        .callee
        .or(callee)
        .and_then(|id| codegen.edge_policy_params.get(&id));
    for binding in &row.bindings {
        if needed.is_some_and(|params| !params.contains(&binding.name)) {
            continue;
        }
        let radix_types::GenericWitness::Policy(policy) = binding.witness else {
            continue;
        };
        let mut value = CodeWriter::new();
        let word = match policy {
            radix_types::GenericPolicyArg::Policy(name)
            | radix_types::GenericPolicyArg::Param(name) => codegen.resolve_symbol(name),
            _ => continue,
        };
        if write_edge_policy_word(codegen, word, &mut value)? {
            pairs.push(format!(
                "\"{}\": lambda: {}",
                codegen.resolve_symbol(binding.name),
                value.finish()
            ));
        }
    }
    Ok(pairs)
}

fn write_edge_policy_keywords(pairs: &[String], has_args: bool, writer: &mut CodeWriter) {
    if pairs.is_empty() {
        return;
    }
    if has_args {
        writer.write(", ");
    }
    writer.write("**{");
    writer.write(&pairs.join(", "));
    writer.write("}");
}

fn is_tensor_carrier_method(name: &str) -> bool {
    // Compiler-internal checked-store spellings have no canonical key.
    if matches!(name, "accipeChecked" | "pondeChecked" | "writeValues") {
        return true;
    }
    let id = match name {
        "slice" => Some(IntrinsicId::Slice),
        other => canonical_id(other),
    };
    matches!(
        id,
        Some(
            IntrinsicId::Get
                | IntrinsicId::Create
                | IntrinsicId::Reshape
                | IntrinsicId::Length
                | IntrinsicId::Shape
                | IntrinsicId::Norm
                | IntrinsicId::Flatten
                | IntrinsicId::Set
                | IntrinsicId::Fill
                | IntrinsicId::Rank
                | IntrinsicId::Build
                | IntrinsicId::Expanded
                | IntrinsicId::Slice
                | IntrinsicId::Shift
                | IntrinsicId::Edge
                | IntrinsicId::Materialize
                | IntrinsicId::Added
                | IntrinsicId::Subtracted
                | IntrinsicId::Multiplied
                | IntrinsicId::Maximum
                | IntrinsicId::Minimum
                | IntrinsicId::Max
                | IntrinsicId::Min
                | IntrinsicId::Sum
                | IntrinsicId::Mean
                | IntrinsicId::Matmul
                | IntrinsicId::Gather
                | IntrinsicId::Transpose
                | IntrinsicId::Softmax
                | IntrinsicId::Relu
        )
    )
}

/// Emit an assignment target as a place. An index target keeps the bare
/// subscript, which reads and writes both a list and a tabula; tensor stores
/// are routed to their own helpers before this point.
pub(crate) fn write_place(
    codegen: &PythonCodegen<'_>,
    target: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &target.kind {
        HirExpressionKind::Index(recv, index) => {
            generate_expr(codegen, recv, writer)?;
            if is_rank_one_tensor(codegen, recv) {
                writer.write("[_faber_tensor_list_coordinate(");
                generate_expr(codegen, index, writer)?;
                writer.write(")]");
            } else {
                writer.write("[");
                write_index(codegen, recv, index, writer)?;
                writer.write("]");
            }
        }
        _ => generate_expr(codegen, target, writer)?,
    }
    Ok(())
}

fn write_index_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    recv: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if crate::pages::write_index(codegen, recv, index, writer)? {
        return Ok(());
    }
    if is_tensor_slice_index(codegen, recv, index) {
        // A tensor range bracket (`t[[i, 0 ‥ 8]]`, `t[[i, 1 ‥ 8 step 2]]`) is
        // the carrier's multi-axis slice: a fresh copy over the kept axes, so
        // the base tensor's row-major address composes through the ranges.
        writer.write("_faber_tensor_slice(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", [");
        write_tensor_slice_specs(codegen, index, writer)?;
        writer.write("])");
    } else if let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind,
        ..
    } = &index.kind
    {
        // The byte window `bytes[lo‥hi]`: a fresh list, in bounds or a trap.
        // A text window traps with the text wording and bounds.
        let text = recv.ty.is_some_and(|ty| {
            matches!(
                crate::arith::peel_type(codegen, ty),
                Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
                    | Type::BoundedAscii { .. }
                    | Type::BoundedString { .. }
            )
        });
        writer.write("_faber_window(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, start, writer)?;
        writer.write(", ");
        generate_expr(codegen, end, writer)?;
        writer.write(if *kind == radix_hir::HirRangeKind::Inclusive {
            ", True"
        } else {
            ", False"
        });
        writer.write(if text { ", 1, True)" } else { ")" });
    } else if let HirExpressionKind::Range {
        start,
        end,
        step: Some(step),
        kind,
        ..
    } = &index.kind
        && recv.ty.is_some_and(|ty| {
            matches!(
                crate::arith::peel_type(codegen, ty),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Primitive(
                        radix_types::Primitive::String | radix_types::Primitive::Ascii
                    )
            )
        })
    {
        // The stepped window `xs[lo‥hi step n]`: the same fresh copy of
        // the range, striding by the written step; a non-positive step
        // is a trap, never a trim. A text window names its own bounds
        // and step wordings.
        let text = recv.ty.is_some_and(|ty| {
            matches!(
                crate::arith::peel_type(codegen, ty),
                Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
                    | Type::BoundedAscii { .. }
                    | Type::BoundedString { .. }
            )
        });
        writer.write("_faber_window(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, start, writer)?;
        writer.write(", ");
        generate_expr(codegen, end, writer)?;
        writer.write(if *kind == radix_hir::HirRangeKind::Inclusive {
            ", True, "
        } else {
            ", False, "
        });
        generate_expr(codegen, step, writer)?;
        writer.write(if text { ", True)" } else { ", False)" });
    } else if is_rank_one_tensor(codegen, recv) {
        writer.write("_faber_tensor_list_read(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, index, writer)?;
        writer.write(")");
    } else if recv
        .ty
        .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Tensor(..)))
    {
        generate_expr(codegen, recv, writer)?;
        writer.write(".accipe(_faber_indices(");
        write_index(codegen, recv, index, writer)?;
        writer.write("))");
    } else if recv
        .ty
        .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Matrix(..)))
    {
        writer.write("_faber_matrix_at(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, index, writer)?;
        writer.write(")");
    } else if is_map_expr(codegen, recv) {
        // The runner's bare map subscript yields the value, or traps
        // with `map missing key`; an optional result reads through
        // `dict.get`, which is the runner's ignored-miss path.
        if expr
            .ty
            .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Option(_)))
        {
            generate_expr(codegen, recv, writer)?;
            writer.write(".get(");
            generate_expr(codegen, index, writer)?;
            writer.write(")");
        } else {
            writer.write("_faber_map_read(");
            generate_expr(codegen, recv, writer)?;
            writer.write(", ");
            generate_expr(codegen, index, writer)?;
            writer.write(")");
        }
    } else {
        // A scalar read of a list or text checks its bounds like the
        // runner: `array index out of bounds` / `text index out of
        // bounds`, a trap no `cape` catches. Other carriers keep the
        // plain subscript.
        let peel = recv.ty.map(|ty| crate::arith::peel_type(codegen, ty));
        match peel {
            Some(
                Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Vector(..)
                | Type::BoundedBytes { .. },
            ) => {
                if index_needs_guard(codegen, recv, index) {
                    writer.write("_faber_list_geti(");
                    generate_expr(codegen, recv, writer)?;
                    writer.write(", ");
                    generate_expr(codegen, index, writer)?;
                    writer.write(")");
                } else {
                    writer.write("_faber_list_at(");
                    generate_expr(codegen, recv, writer)?;
                    writer.write(", ");
                    generate_expr(codegen, index, writer)?;
                    writer.write(")");
                }
            }
            Some(
                Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
                | Type::BoundedAscii { .. }
                | Type::BoundedString { .. },
            ) => {
                if index_needs_guard(codegen, recv, index) {
                    writer.write("_faber_text_geti(");
                    generate_expr(codegen, recv, writer)?;
                    writer.write(", ");
                    generate_expr(codegen, index, writer)?;
                    writer.write(")");
                } else {
                    writer.write("_faber_text_at(");
                    generate_expr(codegen, recv, writer)?;
                    writer.write(", ");
                    generate_expr(codegen, index, writer)?;
                    writer.write(")");
                }
            }
            _ => {
                generate_expr(codegen, recv, writer)?;
                writer.write("[");
                write_index(codegen, recv, index, writer)?;
                writer.write("]");
            }
        }
    }
    Ok(())
}

fn write_aggregate_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Tuple(elems, _) => {
            writer.write("(");
            for (idx, elem) in elems.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                generate_expr(codegen, elem, writer)?;
            }
            if elems.len() == 1 {
                writer.write(",");
            }
            writer.write(")");
        }
        HirExpressionKind::Array(elems) => {
            writer.write("[");
            for (idx, elem) in elems.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                match elem {
                    HirArrayElement::Expr(inner) => generate_expr(codegen, inner, writer)?,
                    HirArrayElement::Spread(inner) => {
                        writer.write("*");
                        generate_expr(codegen, inner, writer)?;
                    }
                    HirArrayElement::Infer(_) => {
                        return Err(unsupported(
                            "shape_inference_hole",
                            "the semantic shape binding was not resolved",
                        ));
                    }
                }
            }
            writer.write("]");
        }
        HirExpressionKind::Struct(def_id, fields) => {
            writer.write(codegen.resolve_def(*def_id)?);
            writer.write("(");
            for (idx, (name, value)) in fields.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(&codegen.resolve_ident(*name));
                writer.write("=");
                generate_expr(codegen, value, writer)?;
            }
            writer.write(")");
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            if let Some(entries) = entries {
                return write_struct_construction(codegen, expr, *target, entries, writer);
            }
            generate_expr(codegen, source, writer)?;
        }
        HirExpressionKind::Ref(_, inner) | HirExpressionKind::Deref(inner) => {
            generate_expr(codegen, inner, writer)?;
        }
        HirExpressionKind::Empty => {
            if let Some(ty) = expr.ty {
                // An empty `lista` is `[]`, an empty `tabula` is `{}`, an
                // empty `copia` is `set()`; only an option's empty value is
                // `None`. A rank-one tensor rides a Python list; every other
                // rank is an empty shared tensor carrier with its store policy.
                if let Type::Tensor(element, shape) =
                    codegen.types.get(crate::arith::peel(codegen, ty))
                {
                    let mut empty_writer = CodeWriter::new();
                    match crate::tensor::write_empty(codegen, *element, *shape, &mut empty_writer) {
                        Ok(()) => writer.write(&empty_writer.finish()),
                        Err(err) => {
                            if is_rank_one_tensor(codegen, expr) {
                                writer.write("_FaberTensor.empty()");
                            } else {
                                return Err(err);
                            }
                        }
                    }
                } else if is_list_expr(codegen, expr) {
                    writer.write("[]");
                } else if let Some(empty) = empty_collection_python(codegen, ty) {
                    writer.write(empty);
                } else {
                    type_to_python(codegen, ty)?;
                    writer.write("None");
                }
            }
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_effect_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Throw(value) => {
            writer.write("raise FaberError(");
            generate_expr(codegen, value, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Assert(cond, message) => {
            // A failed `adfirma` is an abort, classified by the runner contract.
            writer.write("if not (");
            generate_expr(codegen, cond, writer)?;
            writer.writeln("):");
            writer.write("    __faber_abort_reason = ");
            match message {
                Some(message) => generate_expr(codegen, message, writer)?,
                None => writer.write("\"assertion failed\""),
            }
            writer.writeln("");
            writer.writeln("    raise FaberTrap(__faber_abort_reason, _faber_abort_class(__faber_abort_reason), True)");
        }
        HirExpressionKind::Panic(message) => {
            writer.write("__faber_abort_reason = ");
            generate_expr(codegen, message, writer)?;
            writer.writeln("");
            writer.writeln("raise FaberTrap(__faber_abort_reason, _faber_abort_class(__faber_abort_reason), True)");
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_control_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            if is_tensor_type(codegen, cond.ty) && is_tensor_type(codegen, expr.ty) {
                if then_catch.is_some() {
                    return Err(not_yet("si_cape", "si with an attached cape"));
                }
                write_tensor_select(
                    codegen,
                    cond,
                    then_block,
                    else_block.as_ref(),
                    expr.ty,
                    writer,
                )?;
                return Ok(());
            }
            let result_element =
                expr.ty
                    .and_then(|ty| match crate::arith::peel_type(codegen, ty) {
                        Type::Vector(element, _) | Type::Matrix(element, _) => Some(*element),
                        _ => None,
                    });
            if crate::register::write_select(
                codegen,
                cond,
                then_block.expr.as_deref(),
                else_block.as_ref().and_then(|block| block.expr.as_deref()),
                result_element,
                writer,
            )? {
                return Ok(());
            }
            if crate::lift::has_list_shape(codegen, cond.ty) {
                return Err(crate::lift::not_yet("✓ ✗"));
            }
            if then_catch.is_some() {
                return Err(not_yet("si_cape", "si with an attached cape"));
            }
            write_si_expr(codegen, cond, then_block, else_block.as_ref(), writer)?;
        }
        HirExpressionKind::Block(block) => {
            if block_is_expr_only(block) {
                if let Some(tail) = block.expr.as_deref() {
                    generate_expr(codegen, tail, writer)?;
                } else {
                    writer.write("None");
                }
            } else if let (Some(tail), [statement]) =
                (block.expr.as_deref(), block.statements.as_slice())
                && let HirStatementKind::Local(local) = &statement.kind
                && !local.mutable
                && !local.is_await
                && !local.runtime_provided
                && local.await_store.is_none()
                && let Some(init) = local.init.as_ref()
                && matches!(local.size, radix_hir::HirLocalSize::None)
            {
                writer.write("(lambda ");
                writer.write(codegen.resolve_def(local.def_id)?);
                writer.write(": ");
                generate_expr(codegen, tail, writer)?;
                writer.write(")(");
                generate_expr(codegen, init, writer)?;
                writer.write(")");
            } else {
                return Err(not_yet(
                    "block_value",
                    "statement-bearing block in value position",
                ));
            }
        }
        HirExpressionKind::Handled { .. } => {
            return Err(not_yet(
                "handled_value",
                "try/except is statement-position only in the floor",
            ));
        }
        // UT: the capture boundary has no Python-tier emission; fail closed
        // rather than emitting a wrong-shaped try/except.
        HirExpressionKind::CallDefault { body, default, .. } => {
            // `call ⊥ default`: the default runs only when the call fails
            // through its `⇥` channel; traps are not `FaberError` and pass.
            let ([], Some(call)) = (body.statements.as_slice(), body.expr.as_deref()) else {
                return Err(not_yet(
                    "trap_expression",
                    "call default over a statement-bearing body",
                ));
            };
            writer.write("_faber_or(lambda: ");
            generate_expr(codegen, call, writer)?;
            writer.write(", lambda: ");
            generate_expr(codegen, default, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Trap(_) => {
            return Err(not_yet(
                "trap_expression",
                "capta trap expressions have no Python emission",
            ));
        }
        HirExpressionKind::For { .. } => {
            return Err(not_yet(
                "loop_value",
                "loops are statement-position only in the floor",
            ));
        }
        HirExpressionKind::Gradient { .. } => return Err(not_yet("gradient", "AD gradient")),
        HirExpressionKind::Match { .. } => {
            return Err(not_yet("discerne", "pattern dispatch"));
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_optional_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        // `a?.m`, `a?[i]`, `a?(args)`: `None` when the base is `None`, else the
        // access on the base, which is read once through a walrus temporary.
        HirExpressionKind::OptionalChain(base, kind) => {
            let temp = format!("__o{}", expr.id.0);
            writer.write("(");
            match kind {
                radix_hir::HirOptionalChainKind::Member(name) => {
                    writer.write(&temp);
                    writer.write(".");
                    writer.write(&codegen.resolve_ident(*name));
                }
                // An optional index reads `none` for a key or position that is
                // not there, as the runner does.
                radix_hir::HirOptionalChainKind::Index(index) => {
                    writer.write("_faber_opt_index(");
                    writer.write(&temp);
                    writer.write(", ");
                    generate_expr(codegen, index, writer)?;
                    writer.write(")");
                }
                radix_hir::HirOptionalChainKind::Call(args) => {
                    writer.write(&temp);
                    writer.write("(");
                    write_args(codegen, args, &[], writer)?;
                    writer.write(")");
                }
            }
            writer.write(&format!(" if ({temp} := "));
            generate_expr(codegen, base, writer)?;
            writer.write(") is not None else None)");
        }
        // `x!.m`, `x![i]`, `x!(args)`: the access on the asserted payload.
        HirExpressionKind::NonNull(object, kind) => {
            writer.write("_faber_nonnull(");
            generate_expr(codegen, object, writer)?;
            writer.write(")");
            match kind {
                HirNonNullKind::Value => {}
                HirNonNullKind::Member(name) => {
                    writer.write(".");
                    writer.write(&codegen.resolve_ident(*name));
                }
                HirNonNullKind::Index(index) => {
                    writer.write("[");
                    generate_expr(codegen, index, writer)?;
                    writer.write("]");
                }
                HirNonNullKind::Call(args) => {
                    writer.write("(");
                    write_args(codegen, args, &[], writer)?;
                    writer.write(")");
                }
            }
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

/// Whether the module carries an authored conversion with no `⊥` default: the
/// shape `write_conversion_value` wraps in `_faber_conv_trap` outside an error
/// context. The import block is written before the bodies it serves, so the
/// helper's availability is decided by this pre-pass; it over-approximates the
/// emission (the error context is only known during generation), and an
/// unused import of the helper is harmless.
pub(crate) fn module_needs_conv_trap(hir: &HirModule) -> bool {
    struct Finder {
        found: bool,
    }
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(
                &expr.kind,
                HirExpressionKind::Conversion { recovery: None, .. }
            ) {
                self.found = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut visitor = Finder { found: false };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => visitor.visit_function(func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    visitor.visit_function(&method.func);
                }
            }
            HirItemKind::Constant(constant) => visitor.visit_expr(&constant.value),
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        visitor.visit_block(entry);
    }
    visitor.found
}

fn write_conversion_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::ConversionAssign { target, .. } => {
            // `↤` is a store-directed conversion: Python spells it as the
            // assignment statement `place = conversion(source)` (or the void
            // rank-one tensor bracket store), which a value-returning
            // `lambda:` cannot carry, so it stays unwrapped like the other
            // stores instead of taking `_faber_conv_trap`.
            if crate::convert::generate_conversio_assign(codegen, expr, writer)? {
                // A `mut` parameter rebind reaches the caller through its box.
                write_mut_rebind(codegen, target, writer)?;
                return Ok(());
            }
            return Err(not_yet("conversio_assign", "conversion assignment"));
        }
        HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: inner,
        } => {
            // `b ← copy c`: deep duplicate, printed like a `copy` bind.
            writer.write(crate::decl::DEEP_COPY);
            writer.write("(");
            generate_expr(codegen, inner, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Marked { marker, .. } => {
            return Err(not_yet(
                "marked",
                format!("value-side `{marker:?}` marker (only `copy` on an assignment)"),
            ));
        }
        // inf-wn: Python's `int` is unbounded, so widening a bounded integer
        // into `inf` is the identity.
        HirExpressionKind::Widen { operand, .. } => generate_expr(codegen, operand, writer)?,
        HirExpressionKind::Conversion { recovery, .. } => {
            if let Some((source, site)) = crate::store::as_decimal_store(codegen, expr) {
                return crate::store::generate_decimal_store(codegen, source, site, writer);
            }
            if let Some((source, target, site)) = crate::store::as_implicit_store(codegen, expr) {
                return crate::store::generate_implicit_store(
                    codegen, source, target, site, expr, writer,
                );
            }
            if crate::store::generate_optional_extremum_store(codegen, expr, writer)? {
                return Ok(());
            }
            // Outside the error context a conversion without a `⊥` default has
            // no recovery: a `FaberError` escaping it must raise the conversion
            // trap class, not leak past every clause. Implicit and decimal
            // stores above stay program-logic traps and are never wrapped;
            // infallible rows and direct trap helpers skip the lambda wrapper.
            if recovery.is_none()
                && !codegen.err_context()
                && crate::convert::needs_conv_trap_wrapper(codegen, expr)
            {
                let mut scratch = CodeWriter::new();
                if !crate::convert::generate_conversio(codegen, expr, &mut scratch)? {
                    return Err(not_yet("conversio", conversio_detail(codegen, expr)));
                }
                let rendered = scratch.finish();
                let rendered = rendered.trim_end();
                // A `lambda:` cannot carry an `await` or a `yield`, and a
                // `mut` argument call binds its writeback box with a walrus
                // that a lambda would scope to itself, so those sources keep
                // the bare conversion: a wrapper there would not compile, or
                // would silently drop the writeback, instead of trapping.
                if !rendered.contains("await")
                    && !rendered.contains("yield")
                    && !rendered.contains("__faber_mb")
                {
                    writer.write("_faber_conv_trap(lambda: ");
                    writer.write(rendered);
                    writer.write(")");
                } else {
                    writer.write(rendered);
                }
                return Ok(());
            }
            if crate::convert::generate_conversio(codegen, expr, writer)? {
                return Ok(());
            }
            return Err(not_yet("conversio", conversio_detail(codegen, expr)));
        }
        HirExpressionKind::TypeCheck {
            positive,
            expr: scrutinee,
            ty,
            ..
        } => write_type_check(codegen, *positive, scrutinee, *ty, writer)?,
        HirExpressionKind::Format { value, .. } => {
            crate::format_value::generate_format_expr(codegen, expr, value, writer)?;
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_range_text_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            ..
        } => {
            // An interval value is the runner's carrier
            // `(start, end, inclusive[, step[, ascending_only]])`; the bound
            // type fixes the endpoints. A step-less explicit literal keeps the
            // three-part text, a stored stepped range carries its stride as the
            // fourth element, and an implied-start range carries its
            // ascending-only flag as the fifth element so negative ends remain
            // empty instead of turning descending.
            writer.write("(");
            generate_expr(codegen, start, writer)?;
            writer.write(", ");
            generate_expr(codegen, end, writer)?;
            writer.write(if *kind == radix_hir::HirRangeKind::Inclusive {
                ", True"
            } else {
                ", False"
            });
            if let Some(step) = step {
                writer.write(", ");
                generate_expr(codegen, step, writer)?;
                if *implied_start {
                    writer.write(", True");
                }
            } else if *implied_start {
                writer.write(", 1, True");
            }
            writer.write(")");
        }
        HirExpressionKind::FormatCall(template, args) => {
            crate::show::write_scriptum(codegen, codegen.resolve_symbol(*template), args, writer)?;
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_async_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::ReadLine => writer.write("_faber_readall()"),
        // An expression-bodied closure is a `lambda`; one with statements or
        // writes to a captured name is a `def` hoisted before its statement.
        HirExpressionKind::Closure(params, _, _, body) => {
            if !crate::closure::needs_def(codegen, params, body) {
                crate::closure::generate_lambda(codegen, params, body, writer)?;
            } else if codegen.is_hoisted(expr.id) {
                writer.write(&crate::closure::def_name(expr.id));
            } else {
                return Err(not_yet(
                    "clausura",
                    "closure with statements outside a statement head",
                ));
            }
        }
        HirExpressionKind::ReturnAwait(inner) | HirExpressionKind::Await(inner) => {
            write_await(codegen, inner, writer)?;
        }
        HirExpressionKind::Yield(inner) => {
            writer.write("(yield ");
            generate_expr(codegen, inner, writer)?;
            writer.write(")");
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_remaining_value(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::PolicyDispatch { .. } | HirExpressionKind::PolicyTest { .. } => {
            return Err(not_yet(
                "policy_dispatch_unspecialized",
                "compile-time policy dispatch",
            ));
        }
        HirExpressionKind::Comptime(_) => {
            return Err(not_yet("praefixum", "compile-time evaluation"));
        }
        HirExpressionKind::Embed(_) => {
            return Err(not_yet("insere", "build-time embed"));
        }
        // Error, not a refusal: retired legacy cede HIR must never reach codegen.
        HirExpressionKind::LegacySuspend(_) => return Err(unsupported("cede", "legacy cede")),
        HirExpressionKind::Route { .. } => return Err(not_yet("ad", "stream ad")),
        HirExpressionKind::Reduction { .. } => {
            crate::reduction::generate_reduction_expr(codegen, expr, writer)?;
        }
        HirExpressionKind::CarriedReduction { .. } => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("python"));
        }
        HirExpressionKind::CarriedReduce { .. } => {
            crate::reduction::generate_carried_reduce(codegen, expr, writer)?;
        }
        HirExpressionKind::Scan { .. } => {
            crate::scan::generate_scan_expr(codegen, expr, writer)?;
        }
        HirExpressionKind::Sort { .. } => {
            crate::sort::generate_sort_expr(codegen, expr, writer)?;
        }
        HirExpressionKind::SortKeys { .. } => {
            return Err(not_yet(
                "triangle_sort_keys_not_lowered",
                "triangle sort keys and trailing observation ranges",
            ));
        }
        HirExpressionKind::ShapedConversion(_) | HirExpressionKind::ShapedConversionAssign(_) => {
            return Err(radix_codegen_shared::shaped_conversion_target_unsupported_named("python"));
        }
        HirExpressionKind::ShapedCompare(_) => {
            return Err(radix_codegen_shared::shaped_compare_target_unsupported_named("python"));
        }
        HirExpressionKind::ForLockstep {
            thread: Some(_), ..
        } => return Err(threaded_lockstep()),
        HirExpressionKind::ForLockstep { .. } => {
            return Err(not_yet("itera_lockstep", "N-ary lockstep walk"));
        }
        HirExpressionKind::ForFields { .. } => {
            return Err(not_yet("itera_campi", "concrete field walk"));
        }
        HirExpressionKind::MapFields {
            space_map: true, ..
        } => {
            return Err(not_yet("space_map", "space map"));
        }
        HirExpressionKind::MapFields { .. } => {
            return Err(not_yet("map_fields", "concrete field map"));
        }
        // NR-5 (nary-range-walk): standing fail-closed policy — the
        // Cartesian range product is outside the frozen floor; the named
        // itera_range decline fires before any guessed loop is emitted.
        HirExpressionKind::ForRange { .. } => {
            return Err(not_yet("itera_range", "N-ary Cartesian range walk"));
        }
        // `target ⇇ value` copies the value's lanes into the target's existing
        // storage, so every other handle on the target observes the write. The
        // value is evaluated once, before anything is written.
        HirExpressionKind::CopyInto { target, value } => {
            generate_expr(codegen, target, writer)?;
            writer.write(".writeValues(");
            generate_expr(codegen, value, writer)?;
            writer.write(")");
        }
        HirExpressionKind::SinkInto { sink, item } => {
            // `sink ⇇ item` is the operator form of the sink method: append
            // on a list, add on a set, and the capacity-checked append on a
            // bounded list (the MIR lowerer's `lower_sink_into` rows).
            let arg = HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: (**item).clone(),
                span: item.span,
            };
            match crate::arith::peel_type(
                codegen,
                sink.ty.ok_or_else(|| {
                    not_yet(
                        "sink_into",
                        "⇇ sink-into statement without a typed receiver",
                    )
                })?,
            ) {
                Type::Array(_) | Type::RangedArray { .. } => {
                    crate::intrinsic::write(
                        codegen,
                        crate::intrinsic::Intr::Append,
                        expr.id.0,
                        expr.ty,
                        sink,
                        &[arg],
                        writer,
                    )?;
                }
                Type::Set(_) => {
                    crate::intrinsic::write(
                        codegen,
                        crate::intrinsic::Intr::SetAdd,
                        expr.id.0,
                        expr.ty,
                        sink,
                        &[arg],
                        writer,
                    )?;
                }
                Type::BoundedArray { capacity, .. } => {
                    if let radix_types::IndexExpr::Literal(capacity) =
                        codegen.types.get_index(*capacity)
                    {
                        crate::intrinsic::write(
                            codegen,
                            crate::intrinsic::Intr::AppendBounded {
                                capacity: Some(*capacity),
                            },
                            expr.id.0,
                            expr.ty,
                            sink,
                            &[arg],
                            writer,
                        )?;
                    } else {
                        return Err(not_yet(
                            "sink_into",
                            "⇇ sink-into statement into a non-literal bounded capacity",
                        ));
                    }
                }
                _ => {
                    // A user genus's own `sink` method is the sink: the
                    // operator form calls it like the method form.
                    if recv_is_builtin(codegen, sink) {
                        return Err(not_yet("sink_into", "⇇ sink-into statement"));
                    }
                    write_call_expr(codegen, expr.id, &[arg], writer, |codegen, writer| {
                        generate_expr(codegen, sink, writer)?;
                        writer.write(".sink");
                        Ok(())
                    })?;
                }
            }
        }
        _ => return Err(unsupported("error", "recovery expression")),
    }
    Ok(())
}

fn write_mut_rebind(
    codegen: &PythonCodegen<'_>,
    target: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = &target.kind
        && let Some(box_name) = codegen.mut_box(*def_id)
    {
        writer.newline();
        writer.write(&format!(
            "{box_name}[0] = {}",
            codegen.resolve_def(*def_id)?
        ));
    }
    Ok(())
}

/// A `Genus { field = value, … }` construction: `Class(field=value, …)`.
/// Only plain `field = value` entries lower; shorthand, string and computed
/// keys and the `ex` copy-with-changes suffix stay declined.
fn write_struct_construction(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    target: radix_types::TypeId,
    entries: &[radix_hir::HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let decline = || {
        not_yet(
            "verte_entries",
            "ascription with field entries beyond `field = value` genus construction",
        )
    };
    // An anonymous `record<…>` is a by-label bag, so its construction is an
    // attribute object rather than a nominal class call.
    if crate::arith::is_record(codegen, target)
        || expr
            .ty
            .is_some_and(|ty| crate::arith::is_record(codegen, ty))
    {
        return write_record_construction(codegen, entries, writer);
    }
    // The written genus is the target; the expression's own type may be the
    // wider union or optional it is stored into.
    let Some(def_id) = construction_struct_def(codegen, target)
        .or_else(|| expr.ty.and_then(|ty| construction_struct_def(codegen, ty)))
    else {
        return Err(decline());
    };
    if let Some(source) = entries.iter().find_map(|entry| match &entry.key {
        radix_hir::HirObjectKey::Spread(source) => Some(source),
        _ => None,
    }) {
        return write_struct_update(codegen, def_id, entries, source, writer, &decline);
    }
    // The runner runs the genus `creo` hook once the fields are set, so a
    // construction with a hook goes through the wrapper that calls it.
    let creo = codegen.has_creo_hook(def_id);
    if creo {
        writer.write("_faber_creo(");
    }
    writer.write(codegen.resolve_def(def_id)?);
    writer.write("(");
    for (idx, entry) in entries.iter().enumerate() {
        let (radix_hir::HirObjectKey::Ident(name), Some(value)) = (&entry.key, &entry.value) else {
            return Err(decline());
        };
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.resolve_ident(*name));
        writer.write("=");
        generate_expr(codegen, value, writer)?;
    }
    writer.write(")");
    if creo {
        writer.write(")");
    }
    Ok(())
}

/// A `record<label: T, …> { label = value, … }` construction is a by-label
/// bag read and written with `.label`; a `types.SimpleNamespace` carries the
/// fields by name like the CLI args class and the runner's record value. Only
/// `field = value` entries lower.
fn write_record_construction(
    codegen: &PythonCodegen<'_>,
    entries: &[radix_hir::HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A spread entry is the copy-with-changes source: overrides evaluate first,
    // then the source, and every omitted label is read from the source copy.
    if let Some(source) = entries.iter().find_map(|entry| match &entry.key {
        radix_hir::HirObjectKey::Spread(source) => Some(source),
        _ => None,
    }) {
        return write_record_update(codegen, entries, source, writer);
    }
    writer.write("__import__(\"types\").SimpleNamespace(");
    for (idx, entry) in entries.iter().enumerate() {
        let (radix_hir::HirObjectKey::Ident(name), Some(value)) = (&entry.key, &entry.value) else {
            return Err(not_yet(
                "record_entries",
                "record construction with a spread or non-ident key",
            ));
        };
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&codegen.resolve_ident(*name));
        writer.write("=");
        generate_expr(codegen, value, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Record copy-with-changes (`record { … } from source`) as one lambda call:
/// the named fields bind to parameters, then `vars(source)` supplies every
/// omitted label, and the overrides replace theirs on the fresh namespace.
fn write_record_update(
    codegen: &PythonCodegen<'_>,
    entries: &[radix_hir::HirObjectField],
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    const SOURCE: &str = "_faber_src";
    let mut overrides: Vec<(radix_lexer::Symbol, &HirExpression)> = Vec::new();
    for entry in entries {
        match (&entry.key, &entry.value) {
            (radix_hir::HirObjectKey::Spread(_), _) => {}
            (radix_hir::HirObjectKey::Ident(name), Some(value)) => overrides.push((*name, value)),
            _ => {
                return Err(not_yet(
                    "record_entries",
                    "record construction with a spread or non-ident key",
                ));
            }
        }
    }
    let param = |index: usize| format!("_faber_set{index}");
    writer.write("(lambda");
    for index in 0..overrides.len() {
        writer.write(if index == 0 { " " } else { ", " });
        writer.write(&param(index));
    }
    writer.write(if overrides.is_empty() { " " } else { ", " });
    writer.write(SOURCE);
    writer.write(": __import__(\"types\").SimpleNamespace(**{**vars(");
    writer.write(SOURCE);
    writer.write(")");
    for (index, (name, _)) in overrides.iter().enumerate() {
        writer.write(", ");
        writer.write(&format!("{:?}", codegen.resolve_ident(*name)));
        writer.write(": ");
        writer.write(&param(index));
    }
    writer.write("}))(");
    for (index, (_, value)) in overrides.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        generate_expr(codegen, value, writer)?;
    }
    if !overrides.is_empty() {
        writer.write(", ");
    }
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// The genus behind a construction target: the type itself, or the base of an
/// explicit applied form (`Cista<int> { … }`) after peeling aliases and refs.
/// An applied enum or other base keeps declining. Python generics carry no
/// runtime type arguments, so the applied arguments are dropped.
fn construction_struct_def(
    codegen: &PythonCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<radix_hir::DefId> {
    match codegen.types.get(crate::arith::peel(codegen, ty)) {
        Type::Struct(def_id) => Some(*def_id),
        Type::Option(inner) => construction_struct_def(codegen, *inner),
        Type::Applied(base, _) => match codegen.types.get(crate::arith::peel(codegen, *base)) {
            Type::Struct(def_id) => Some(*def_id),
            _ => None,
        },
        _ => None,
    }
}

/// Copy-with-changes (`Genus { … } from source`): `from` takes VALUES (need
/// 38a83ac8, rule 5), so every inherited collection or object field is a deep
/// copy of the source's field and every other inherited field is read direct.
/// The overrides evaluate first, then the source, through one lambda call.
fn write_struct_update(
    codegen: &PythonCodegen<'_>,
    def_id: radix_hir::DefId,
    entries: &[radix_hir::HirObjectField],
    source: &HirExpression,
    writer: &mut CodeWriter,
    decline: &dyn Fn() -> CodegenError,
) -> Result<(), CodegenError> {
    const SOURCE: &str = "_faber_src";
    let fields = codegen.struct_fields(def_id);
    if fields.is_empty() {
        return Err(decline());
    }
    let mut overrides: Vec<(radix_lexer::Symbol, &HirExpression)> = Vec::new();
    for entry in entries {
        match (&entry.key, &entry.value) {
            (radix_hir::HirObjectKey::Spread(_), _) => {}
            (radix_hir::HirObjectKey::Ident(name), Some(value)) => overrides.push((*name, value)),
            _ => return Err(decline()),
        }
    }
    let param = |index: usize| format!("_faber_set{index}");
    // The runner runs the genus `creo` hook after the fields are set on every
    // construction path, `from` included, so the update result goes through
    // the same wrapper as a plain literal.
    let creo = codegen.has_creo_hook(def_id);
    if creo {
        writer.write("_faber_creo(");
    }
    writer.write("(lambda");
    for index in 0..overrides.len() {
        writer.write(if index == 0 { " " } else { ", " });
        writer.write(&param(index));
    }
    writer.write(if overrides.is_empty() { " " } else { ", " });
    writer.write(SOURCE);
    writer.write(": ");
    writer.write(codegen.resolve_def(def_id)?);
    writer.write("(");
    for (idx, (name, ty, _sponte)) in fields.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let ident = codegen.resolve_ident(*name);
        writer.write(&ident);
        writer.write("=");
        if let Some(index) = overrides.iter().position(|(set, _)| set == name) {
            writer.write(&param(index));
        } else if field_needs_value_copy(codegen, *ty) {
            writer.write(&format!("{}({SOURCE}.{ident})", crate::decl::DEEP_COPY));
        } else {
            writer.write(&format!("{SOURCE}.{ident}"));
        }
    }
    writer.write("))(");
    for (_, value) in &overrides {
        generate_expr(codegen, value, writer)?;
        writer.write(", ");
    }
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    if creo {
        writer.write(")");
    }
    Ok(())
}

/// Whether a field type is a referential value (collection, record, tuple or
/// genus instance, through aliases and options) that `from` must duplicate.
/// The unmarked bounded explicit values are values too (operator ruling,
/// issue 3566), so an inherited field of one is still deep-copied instead of
/// sharing the Python carrier; a marked view field keeps its view semantics.
fn field_needs_value_copy(codegen: &PythonCodegen<'_>, ty: radix_types::TypeId) -> bool {
    let mut ty = ty;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
            Type::Struct(_) | Type::Record(_) | Type::Tuple(_) => return true,
            _ => {
                let (marker, bare) = codegen.types.peel_access_marker(ty);
                return codegen.types.binds_by_sharing(ty)
                    || (marker.is_none() && codegen.types.is_explicit_value(bare))
                    || codegen.types.is_register_class_value(ty);
            }
        }
    }
}

fn write_tensor_select(
    codegen: &PythonCodegen<'_>,
    cond: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: Option<&radix_hir::HirBlock>,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !block_is_expr_only(then_block) {
        return Err(not_yet(
            "si_value",
            "statement-bearing then-branch in value position",
        ));
    }
    if let Some(else_block) = else_block
        && !block_is_expr_only(else_block)
    {
        return Err(not_yet(
            "si_value",
            "statement-bearing else-branch in value position",
        ));
    }
    writer.write("_FaberTensor.select(");
    generate_expr(codegen, cond, writer)?;
    writer.write(", ");
    if let Some(then_expr) = then_block.expr.as_deref() {
        generate_expr(codegen, then_expr, writer)?;
    } else {
        writer.write("None");
    }
    writer.write(", ");
    if let Some(else_expr) = else_block.and_then(|block| block.expr.as_deref()) {
        generate_expr(codegen, else_expr, writer)?;
    } else {
        writer.write("None");
    }
    writer.write(", store_policy=");
    let output_element = result_ty.and_then(|ty| {
        match crate::arith::peel_type(codegen, crate::arith::peel(codegen, ty)) {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        }
    });
    if let Some(policy) =
        output_element.and_then(|element| crate::store::tensor_store_policy(codegen, element))
    {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    writer.write(")");
    Ok(())
}

fn is_tensor_type(codegen: &PythonCodegen<'_>, ty: Option<radix_types::TypeId>) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, crate::arith::peel(codegen, ty)),
            Type::Tensor(..)
        )
    })
}

fn write_si_expr(
    codegen: &PythonCodegen<'_>,
    cond: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: Option<&radix_hir::HirBlock>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !block_is_expr_only(then_block) {
        return Err(not_yet(
            "si_value",
            "statement-bearing then-branch in value position",
        ));
    }
    if let Some(else_block) = else_block
        && !block_is_expr_only(else_block)
    {
        return Err(not_yet(
            "si_value",
            "statement-bearing else-branch in value position",
        ));
    }
    writer.write("(");
    if let Some(then_expr) = then_block.expr.as_deref() {
        generate_expr(codegen, then_expr, writer)?;
    } else {
        writer.write("None");
    }
    writer.write(" if ");
    generate_expr(codegen, cond, writer)?;
    writer.write(" else ");
    if let Some(else_expr) = else_block.and_then(|block| block.expr.as_deref()) {
        generate_expr(codegen, else_expr, writer)?;
    } else {
        writer.write("None");
    }
    writer.write(")");
    Ok(())
}

fn write_fuzzy_comparison(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    if negated {
        writer.write("not (");
    } else {
        writer.write("(");
    }
    if crate::store::is_integer_value(codegen, lhs) && crate::store::is_integer_value(codegen, rhs)
    {
        // xt-ap: integer `≈` is exact — `10^9 * |a - b| <= max(|a|, |b|)` over
        // Python's arbitrary-precision ints, never through a float product.
        writer.write("1000000000 * abs(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(" - ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(") <= max(abs(");
        generate_expr(codegen, lhs, writer)?;
        writer.write("), abs(");
        generate_expr(codegen, rhs, writer)?;
        writer.write("))");
        writer.write(")");
        return Ok(());
    }
    // The runner compares at `f32` width when a declared `f32` variable is an
    // operand and no declared `f64` one is: every operand and the relative
    // tolerance then round to `f32`. Otherwise an `f32`-typed operand still
    // reads as its `f32`-rounded value, and the rest stay doubles.
    let narrow = fuzzy_width_is_f32(codegen, lhs, rhs);
    let round =
        |operand: &HirExpression| narrow || float_width(codegen, operand) == Some(FloatWidth::F32);
    writer.write("abs(");
    write_fuzzy_operand(codegen, lhs, round(lhs), writer)?;
    writer.write(" - ");
    write_fuzzy_operand(codegen, rhs, round(rhs), writer)?;
    writer.write(") <= ");
    if narrow {
        // The `f32` of 1e-9, as the runner rounds the relative tolerance.
        #[expect(clippy::cast_possible_truncation)]
        let tolerance = f64::from(1e-9_f64 as f32);
        writer.write(&format!("{tolerance:e}"));
    } else {
        writer.write("1e-9");
    }
    writer.write(" * max(abs(");
    write_fuzzy_operand(codegen, lhs, round(lhs), writer)?;
    writer.write("), abs(");
    write_fuzzy_operand(codegen, rhs, round(rhs), writer)?;
    writer.write("))");
    writer.write(")");
    Ok(())
}

/// Whether a float `≈` compares at `f32` width, by the runner's rule: only a
/// plain variable operand carries a declared width (a computed operand or a
/// constant carries none); any `f64` variable wins over an `f32` one.
fn fuzzy_width_is_f32(
    codegen: &PythonCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let mut saw_f32 = false;
    for operand in [lhs, rhs] {
        let HirExpressionKind::Path(def_id) = &operand.kind else {
            continue;
        };
        if codegen.is_receiver_struct(*def_id) {
            continue;
        }
        match float_width(codegen, operand) {
            Some(FloatWidth::F64) => return false,
            Some(FloatWidth::F32) => saw_f32 = true,
            None => {}
        }
    }
    saw_f32
}

/// One `≈` operand (ruling 22): a decimal is unscaled to its value first
/// (`carrier / 10^scale`, the runner's `fuzzy_operand`); `round` narrows the
/// value to `f32` after that.
fn write_fuzzy_operand(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    round: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if decimal_expr_width(expr, codegen).is_some() {
        if round {
            writer.write("_faber_fuzzy_f32(");
        }
        writer.write("_faber_dec_f64(");
        write_dec(codegen, expr, writer)?;
        writer.write(")");
        if round {
            writer.write(")");
        }
        return Ok(());
    }
    write_float_operand(codegen, expr, round, writer)
}

// ≅/≇ (ruling 22): promoted exact equality. Python compares `int` and `float`
// by exact value natively (no cast: `float(2**53 + 1)` would round), keeps NaN
// unordered and orders ±inf, so the plain operator is the runner's verdict
// (the cross-width 2^53+1 and -1 / u64::MAX rows stay falsum).
fn write_value_equality(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let numeric = |expr: &HirExpression| {
        expr.ty
            .is_some_and(|ty| is_numerus(codegen, ty) || is_fractus(codegen, ty))
    };
    if !numeric(lhs) || !numeric(rhs) {
        return Err(not_yet(
            "binop",
            format!("value equality {op:?} on non-numeric carriers"),
        ));
    }
    let token = if matches!(op, HirBinOp::ApproxNotEq) {
        "!="
    } else {
        "=="
    };
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(" ");
    writer.write(token);
    writer.write(" ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// The Python operator for an `ordo` ordering glyph, or `None` for a binary
/// operation that does not order members.
fn ordo_order_token(op: HirBinOp) -> Option<&'static str> {
    match op {
        HirBinOp::Lt => Some("<"),
        HirBinOp::Gt => Some(">"),
        HirBinOp::LtEq => Some("<="),
        HirBinOp::GtEq => Some(">="),
        _ => None,
    }
}

fn write_binary(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let round_f32 = expr.ty.is_some_and(|ty| crate::arith::is_f32(codegen, ty))
        && matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
        );
    if round_f32 {
        writer.write("_faber_f32(");
    }
    let result = write_binary_inner(codegen, expr, op, lhs, rhs, writer);
    if round_f32 {
        writer.write(")");
    }
    result
}

fn write_binary_inner(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if write_ordo_ordering(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if crate::pages::write_binary(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if crate::bits::write_binary(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if crate::register::write_binary(codegen, op, lhs, rhs, expr.ty, writer)? {
        return Ok(());
    }
    // The elementwise list forms lower as comprehensions (lift.rs); Python's
    // `+ *` would otherwise concatenate and repeat lists.
    if crate::lift::write_binary(codegen, op, lhs, rhs, expr.ty, writer)? {
        return Ok(());
    }
    // An `instans` comparison truncates both operands to the coarser
    // declared precision, exactly as the runner's `cmp_at_coarser`.
    if crate::instans::write_binary(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::InRange | HirBinOp::NotInRange | HirBinOp::Between | HirBinOp::NotBetween
    ) {
        return write_membership(codegen, op, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::Contains | HirBinOp::NotContains) {
        return write_reverse_membership(codegen, op, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        return write_fuzzy_comparison(codegen, op, lhs, rhs, writer);
    }
    // f3b + ruling 22 + D11.7: a comparison with a decimal operand compares
    // the exact values at any scale, across integers, widths and floats.
    if matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    ) && (decimal_expr_width(lhs, codegen).is_some()
        || decimal_expr_width(rhs, codegen).is_some())
    {
        return write_decimal_ordering(codegen, op, lhs, rhs, writer);
    }
    if let Some(negated) = crate::structural_eq::classify(codegen, op, lhs, rhs) {
        return crate::structural_eq::write(codegen, negated, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq) {
        return write_value_equality(codegen, op, lhs, rhs, writer);
    }
    // decimal-widths D5: decimal arithmetic rescales through the `int`
    // carrier; add/sub/mod stay in carrier units, mul/div rescale with
    // round-half-even via a helper.
    if decimal_binop_width(op, lhs, rhs, codegen).is_some() {
        return write_decimal_binary(codegen, op, lhs, rhs, writer);
    }
    if op == HirBinOp::TrueDiv {
        let class = crate::arith::classify_true_div(codegen, expr, lhs, rhs);
        return crate::arith::write_true_div(codegen, class, lhs, rhs, writer);
    }
    if let Some(class) = crate::arith::classify_binary(codegen, expr, op, lhs, rhs) {
        return crate::arith::write_int_binary(codegen, expr, class, op, lhs, rhs, writer);
    }
    if crate::arith::is_float_division(codegen, expr, op, lhs, rhs) {
        return crate::arith::write_float_div(codegen, lhs, rhs, writer);
    }
    if crate::arith::is_float_rem(codegen, expr, op, lhs, rhs) {
        writer.write("_faber_fmod(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    write_remaining_binary(codegen, expr, op, lhs, rhs, writer)
}

fn write_ordo_ordering(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let Some(token) = ordo_order_token(op)
        && let Some(rows) = codegen.ordo_order_rows(lhs.id)
        && rows
            .first()
            .is_some_and(|(variant, _)| codegen.is_local_enum_variant(*variant))
        && rows
            .iter()
            .all(|(variant, _)| codegen.is_local_enum_variant(*variant))
    {
        writer.write("((");
        for (index, operand) in [lhs, rhs].into_iter().enumerate() {
            if index == 1 {
                writer.write(")");
                writer.write(" ");
                writer.write(token);
                writer.write(" (");
            }
            // A member value *is* its class object: an ordo member is
            // payload-free, so `Status.pending` lowers to the `pending` class
            // constant. The table is therefore keyed by that class and looked up
            // by the operand itself; keying the lookup by `type(operand)` would
            // ask for the shared `__FaberUnit` metaclass and miss every row.
            writer.write("{");
            for (row_index, (variant, discriminant)) in rows.iter().enumerate() {
                if row_index > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_def(*variant)?);
                writer.write(": ");
                writer.write(&discriminant.to_string());
            }
            writer.write("}[");
            generate_expr(codegen, operand, writer)?;
            writer.write("]");
        }
        writer.write("))");
        return Ok(true);
    }
    Ok(false)
}

/// Whether a collection membership test reads a float element, which compares
/// by value (`NaN` is never a member) where Python's `in` also tests identity.
pub(crate) fn membership_float_elements(codegen: &PythonCodegen<'_>, rhs: &HirExpression) -> bool {
    rhs.ty.is_some_and(|ty| {
        let element = match codegen.types.get(crate::arith::peel(codegen, ty)) {
            Type::Array(element) | Type::BoundedArray { element, .. } | Type::Set(element) => {
                *element
            }
            _ => return false,
        };
        is_fractus(codegen, element)
    })
}

/// `x ∈ lo‥hi`, `x ∈ collection` and their negations. A range literal is a
/// pair of comparisons (exclusive or inclusive end); a list, set or map tests
/// membership of the value (of the key, for a map).
fn write_membership(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::NotInRange | HirBinOp::NotBetween);
    if matches!(op, HirBinOp::InRange | HirBinOp::NotInRange) {
        let HirExpressionKind::Range {
            start,
            end,
            step: None,
            kind,
            ..
        } = &rhs.kind
        else {
            return Err(not_yet(
                "range_membership",
                "membership in a range value or a stepped range",
            ));
        };
        writer.write(if negated { "(not (" } else { "(" });
        generate_expr(codegen, start, writer)?;
        writer.write(" <= ");
        generate_expr(codegen, lhs, writer)?;
        writer.write(if *kind == radix_hir::HirRangeKind::Inclusive {
            " <= "
        } else {
            " < "
        });
        generate_expr(codegen, end, writer)?;
        writer.write(if negated { "))" } else { ")" });
        return Ok(());
    }
    let is_text = rhs.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    });
    if is_text {
        writer.write(if negated {
            "(lambda __lhs, __rhs: __lhs not in __rhs)("
        } else {
            "(lambda __lhs, __rhs: __lhs in __rhs)("
        });
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    let sequence = rhs.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Set(_)
                | Type::Map(_, _)
        )
    });
    if !sequence {
        return Err(not_yet(
            "collection_membership",
            "membership in a value that is not a list, set, map, or text",
        ));
    }
    if membership_float_elements(codegen, rhs) {
        writer.write(if negated {
            "(not _faber_contains("
        } else {
            "_faber_contains("
        });
        generate_expr(codegen, rhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, lhs, writer)?;
        writer.write(if negated { "))" } else { ")" });
        return Ok(());
    }
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(if negated { " not in " } else { " in " });
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// `carrier ∋ probe` / `carrier ∌ probe`, preserving written LHS-then-RHS
/// once-only evaluation order via left-to-right Python lambda arguments.
fn write_reverse_membership(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::NotContains);
    let lhs_shape = lhs
        .ty
        .map(|ty| codegen.types.get(crate::arith::peel(codegen, ty)).clone());
    match lhs_shape {
        Some(Type::Space(_)) => {
            return Err(not_yet(
                "reverse_membership_space",
                "reverse membership over spaces",
            ));
        }
        Some(Type::Ledger(..)) => {
            return Err(not_yet(
                "reverse_membership_ledger",
                "reverse membership over ledger",
            ));
        }
        Some(Type::Range(..)) => {
            let HirExpressionKind::Range {
                start,
                end,
                step: None,
                kind,
                ..
            } = &lhs.kind
            else {
                return Err(not_yet(
                    "reverse_range_membership",
                    "reverse membership in a range value or a stepped range",
                ));
            };
            let upper = if *kind == radix_hir::HirRangeKind::Inclusive {
                "<="
            } else {
                "<"
            };
            let open = if negated {
                format!("(lambda __lo, __hi, __x: not (__lo <= __x {upper} __hi))(")
            } else {
                format!("(lambda __lo, __hi, __x: __lo <= __x {upper} __hi)(")
            };
            writer.write(&open);
            generate_expr(codegen, start, writer)?;
            writer.write(", ");
            generate_expr(codegen, end, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        Some(
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Set(_)
            | Type::Map(_, _)
            | Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. },
        ) => {
            if membership_float_elements(codegen, lhs) {
                writer.write(if negated {
                    "(lambda __h, __n: not _faber_contains(__h, __n))("
                } else {
                    "(lambda __h, __n: _faber_contains(__h, __n))("
                });
            } else {
                writer.write(if negated {
                    "(lambda __h, __n: __n not in __h)("
                } else {
                    "(lambda __h, __n: __n in __h)("
                });
            }
            generate_expr(codegen, lhs, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        _ => Err(not_yet(
            "reverse_membership",
            "reverse membership in a value that is not a list, set, map, range, or text",
        )),
    }
}

/// The fall-through binary emission: the coalesce form and the plain
/// operator-token form.
fn write_remaining_binary(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if op == HirBinOp::Coalesce {
        // `a coalesce b`: `b` only when `a` is `None`; `a` is evaluated once.
        let id = expr.id.0;
        writer.write(&format!("(__c{id} if (__c{id} := "));
        generate_expr(codegen, lhs, writer)?;
        writer.write(") is not None else ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    let token = match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => {
            if expr.ty.is_some_and(|ty| is_numerus(codegen, ty))
                || lhs.ty.is_some_and(|ty| is_numerus(codegen, ty))
            {
                "//"
            } else {
                "/"
            }
        }
        HirBinOp::Mod => "%",
        HirBinOp::Eq => "==",
        HirBinOp::NotEq => "!=",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        HirBinOp::Dot | HirBinOp::Cross | HirBinOp::TensorProduct | HirBinOp::Hadamard => {
            return Err(not_yet("binop", format!("tensor glyph {op:?}")));
        }
        HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
            return Err(not_yet("binop", format!("strict/fuzzy compare {op:?}")));
        }
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor | HirBinOp::Shl | HirBinOp::Shr => {
            return Err(not_yet("binop", format!("bitwise {op:?}")));
        }
        other => return Err(not_yet("binop", format!("{other:?}"))),
    };
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(" ");
    writer.write(token);
    writer.write(" ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether an expression's type is a `lista` (through aliases and references).
fn is_list_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Array(_) | Type::BoundedArray { .. }
        )
    })
}

/// Whether the subscript `recv[index]` needs the negative-index guard: a
/// list or text receiver (Python wraps a negative subscript from the end where
/// the runner traps) and an index that is not a written (hence non-negative) integer literal.
pub(crate) fn index_needs_guard(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    index: &HirExpression,
) -> bool {
    let sequence = recv.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
        )
    });
    sequence
        && !matches!(&index.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
        && !matches!(&index.kind, HirExpressionKind::Path(def_id) if codegen.is_nonneg_binding(*def_id))
        && index.ty.is_none_or(|ty| is_numerus(codegen, ty))
}

/// Whether a bracket index on a tensor is the range-slice form: a single
/// `Range` (rank one) or an all-expression array holding at least one `Range`
/// (one slot per axis). An all-coordinate array stays a scalar element read.
fn is_tensor_slice_index(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    index: &HirExpression,
) -> bool {
    let tensor = recv
        .ty
        .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Tensor(..)));
    tensor
        && match &index.kind {
            HirExpressionKind::Range { .. } => true,
            HirExpressionKind::Array(elements) => {
                !elements.is_empty()
                    && elements
                        .iter()
                        .all(|element| matches!(element, HirArrayElement::Expr(_)))
                    && elements.iter().any(|element| {
                        matches!(
                            element,
                            HirArrayElement::Expr(element)
                                if matches!(element.kind, HirExpressionKind::Range { .. })
                        )
                    })
            }
            _ => false,
        }
}

/// Write one slice slot per axis: a range becomes its bounds and step, a
/// coordinate becomes the bare integer the carrier drops its axis at.
fn write_tensor_slice_specs(
    codegen: &PythonCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let elements: Vec<&HirExpression> = match &index.kind {
        HirExpressionKind::Range { .. } => vec![index],
        HirExpressionKind::Array(elements) => elements
            .iter()
            .filter_map(|element| match element {
                HirArrayElement::Expr(element) => Some(element),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    for (position, element) in elements.iter().enumerate() {
        if position > 0 {
            writer.write(", ");
        }
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &element.kind
        else {
            generate_expr(codegen, element, writer)?;
            continue;
        };
        writer.write("{\"lo\": ");
        generate_expr(codegen, start, writer)?;
        writer.write(", \"hi\": ");
        generate_expr(codegen, end, writer)?;
        writer.write(if *kind == radix_hir::HirRangeKind::Inclusive {
            ", \"inclusive\": True, \"step\": "
        } else {
            ", \"inclusive\": False, \"step\": "
        });
        match step {
            Some(step) => generate_expr(codegen, step, writer)?,
            None => writer.write("1"),
        }
        writer.write("}");
    }
    Ok(())
}

/// Emit a subscript operand, through `_faber_idx` when the guard applies.
pub(crate) fn write_index(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let guard = index_needs_guard(codegen, recv, index);
    if guard {
        writer.write("_faber_idx(");
    }
    generate_expr(codegen, index, writer)?;
    if guard {
        writer.write(")");
    }
    Ok(())
}

/// Whether a method receiver is a builtin value: any type other than a
/// user-declared struct, enum, interface or an unresolved generic.
fn recv_is_builtin(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    let Some(ty) = recv.ty else {
        return false;
    };
    !matches!(
        codegen.types.get(crate::arith::peel(codegen, ty)),
        Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::Applied(..)
            | Type::Union(_)
            | Type::Infer(_)
    )
}

/// Whether an expression's type is `textus` or `ascii`.
fn is_text_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii)
        )
    })
}

pub(crate) fn is_rank_one_tensor(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Tensor(_, shape)
                if matches!(codegen.types.get_index(*shape), radix_types::IndexExpr::Tuple(axes) if axes.len() == 1)
        )
    })
}

/// Whether `expr`'s type peels to a tabula.
pub(crate) fn is_map_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Map(_, _)
        )
    })
}

/// The Python spelling of a typed empty collection beyond `lista`: `tabula`
/// is `{}` and `copia` is `set()`.
fn empty_collection_python(
    codegen: &PythonCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<&'static str> {
    match codegen.types.get(crate::arith::peel(codegen, ty)) {
        Type::Map(_, _) | Type::Sparse(_, _) => Some("{}"),
        Type::Set(_) => Some("set()"),
        _ => None,
    }
}

fn is_norma_tensor_construct(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    name: radix_lexer::Symbol,
) -> bool {
    codegen.resolve_symbol(name) == "construct"
        && matches!(recv.kind, HirExpressionKind::Path(def_id) if codegen.is_norma_tensor_binding(def_id))
}

/// The local bridge can enforce a constructor's length only when the result
/// carries a concrete rank-one extent, so reject unsupported shape facts rather
/// than silently accepting a list of the wrong length.
fn norma_tensor_construct_size(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
) -> Result<u64, CodegenError> {
    let Some(ty) = expr.ty else {
        return Err(unsupported(
            "tensor_construct_shape",
            "constructor result has no resolved tensor type",
        ));
    };
    let Type::Tensor(_, shape) = crate::arith::peel_type(codegen, ty) else {
        return Err(unsupported(
            "tensor_construct_shape",
            "constructor result is not a tensor",
        ));
    };
    let radix_types::IndexExpr::Tuple(axes) = codegen.types.get_index(*shape) else {
        return Err(not_yet(
            "tensor_construct_shape",
            "constructor shape is not a concrete rank-one tuple",
        ));
    };
    let [extent] = axes.as_slice() else {
        return Err(not_yet(
            "tensor_construct_shape",
            "constructor shape is not rank one",
        ));
    };
    radix_types::evaluate_index_dimension(*extent, codegen.types)
        .ok()
        .flatten()
        .ok_or_else(|| {
            not_yet(
                "tensor_construct_shape",
                "constructor extent is not a concrete natural number",
            )
        })
}

/// Emit the Norma tensor constructor's call-specific shape as a keyword
/// argument. Its local bridge has no runtime type arguments, so the resolved
/// HIR result type supplies the concrete rank-one size.
fn write_call_expr_with_trailing_keyword(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    args: &[HirCallArg],
    keyword: &str,
    value: u64,
    writer: &mut CodeWriter,
    write_callee: impl FnOnce(&PythonCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    write_call_expr_inner(
        codegen,
        id,
        args,
        Some((keyword, value)),
        &[],
        &[],
        writer,
        write_callee,
    )
}

fn write_call_expr(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
    write_callee: impl FnOnce(&PythonCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    write_call_expr_inner(codegen, id, args, None, &[], &[], writer, write_callee)
}

fn write_call_expr_with_edge_policies(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    args: &[HirCallArg],
    edge_policies: &[String],
    writer: &mut CodeWriter,
    write_callee: impl FnOnce(&PythonCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    write_call_expr_inner(
        codegen,
        id,
        args,
        None,
        &[],
        edge_policies,
        writer,
        write_callee,
    )
}

fn write_call_expr_with_keywords(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    args: &[HirCallArg],
    size_fallbacks: &[(String, String)],
    edge_policies: &[String],
    writer: &mut CodeWriter,
    write_callee: impl FnOnce(&PythonCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    write_call_expr_inner(
        codegen,
        id,
        args,
        None,
        size_fallbacks,
        edge_policies,
        writer,
        write_callee,
    )
}

fn write_call_expr_inner(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    args: &[HirCallArg],
    trailing_keyword: Option<(&str, u64)>,
    size_fallbacks: &[(String, String)],
    edge_policies: &[String],
    writer: &mut CodeWriter,
    write_callee: impl FnOnce(&PythonCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let mut boxes: Vec<Option<String>> = vec![None; args.len()];
    let mut places: Vec<(String, String)> = Vec::new();
    for (idx, arg) in args.iter().enumerate() {
        if arg.marker != Some(radix_hir::HirArgMarker::Mut) {
            continue;
        }
        let HirExpressionKind::Path(def_id) = &arg.expr.kind else {
            return Err(not_yet(
                "mut_argument",
                "mut argument that is not a plain name",
            ));
        };
        let name = codegen.resolve_def(*def_id)?.to_owned();
        let box_name = format!("__faber_mb{}_{idx}", id.0);
        boxes[idx] = Some(box_name.clone());
        places.push((name, box_name));
    }
    let has_before_fallbacks = !args.is_empty() || trailing_keyword.is_some();
    let has_before_policies = has_before_fallbacks || !size_fallbacks.is_empty();
    if places.is_empty() {
        write_callee(codegen, writer)?;
        writer.write("(");
        write_args(codegen, args, &boxes, writer)?;
        write_trailing_keyword(trailing_keyword, !args.is_empty(), writer);
        write_keyword_pairs(size_fallbacks, has_before_fallbacks, writer);
        write_edge_policy_keywords(edge_policies, has_before_policies, writer);
        writer.write(")");
        return Ok(());
    }
    writer.write("[");
    for (name, box_name) in &places {
        writer.write(&format!("{box_name} := [{name}], "));
    }
    write_callee(codegen, writer)?;
    writer.write("(");
    write_args(codegen, args, &boxes, writer)?;
    write_trailing_keyword(trailing_keyword, !args.is_empty(), writer);
    write_keyword_pairs(size_fallbacks, has_before_fallbacks, writer);
    write_edge_policy_keywords(edge_policies, has_before_policies, writer);
    writer.write(")");
    for (name, box_name) in &places {
        writer.write(&format!(", {name} := {box_name}[0]"));
    }
    writer.write(&format!("][{}]", places.len()));
    Ok(())
}

fn write_keyword_pairs(pairs: &[(String, String)], has_args: bool, writer: &mut CodeWriter) {
    for (idx, (keyword, value)) in pairs.iter().enumerate() {
        if has_args || idx > 0 {
            writer.write(", ");
        }
        writer.write(keyword);
        writer.write("=");
        writer.write(value);
    }
}

fn write_trailing_keyword(
    trailing_keyword: Option<(&str, u64)>,
    has_args: bool,
    writer: &mut CodeWriter,
) {
    if let Some((keyword, value)) = trailing_keyword {
        if has_args {
            writer.write(", ");
        }
        writer.write(keyword);
        writer.write("=");
        writer.write(&value.to_string());
    }
}

fn write_args(
    codegen: &PythonCodegen<'_>,
    args: &[HirCallArg],
    boxes: &[Option<String>],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if arg.spread {
            writer.write("*");
        }
        if let Some(name) = arg.name {
            writer.write(&codegen.resolve_ident(name));
            writer.write("=");
        }
        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
            // Without a caller box the writeback has no landing place; the
            // only paths that reach here with a `mut` argument are ones this
            // target cannot honour, so refuse by name.
            let Some(box_name) = boxes.get(idx).and_then(Option::as_ref) else {
                return Err(not_yet(
                    "mut_argument",
                    "mut argument in expression position",
                ));
            };
            writer.write(box_name);
        } else if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
            // A `copy` argument is duplicated where it is evaluated, before a
            // later argument can mutate the caller's value.
            writer.write(crate::decl::DEEP_COPY);
            writer.write("(");
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write(")");
        } else {
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                writer.write(crate::decl::DEEP_COPY);
                writer.write("(");
            }
            generate_expr(codegen, &arg.expr, writer)?;
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                writer.write(")");
            }
        }
    }
    Ok(())
}

pub(crate) fn write_literal(
    codegen: &PythonCodegen<'_>,
    literal: &HirLiteral,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match literal {
        HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
            writer.write(&value.to_string())
        }
        // inf ruling 34: the lexer's digit text (decimal, or `0x`/`0o`/`0b`
        // prefixed) is already a Python integer literal of any length.
        HirLiteral::BigInt(text) => writer.write(text.as_ref()),
        HirLiteral::Infinity => write_float_literal(f64::INFINITY, writer),
        HirLiteral::NaN => write_float_literal(f64::NAN, writer),
        // decimal-widths D1: text-carrying decimals emit via the same f64 path.
        HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
            write_float_literal(*value, writer);
        }
        // The interner keeps the source escapes verbatim; the value is decoded
        // once here (`\\` is one backslash, `\n` a newline), as in the other
        // text backends.
        HirLiteral::String(sym) | HirLiteral::Ascii(sym) => writer.write(&python_string(
            &radix_lexer::string_literal::decode_textus_literal(codegen.resolve_symbol(*sym)),
        )),
        HirLiteral::Bool(true) => writer.write("True"),
        HirLiteral::Bool(false) => writer.write("False"),
        HirLiteral::Nil => writer.write("None"),
        HirLiteral::Bytes(sym) => {
            let bytes =
                radix_lexer::byte_literal::decode_hex_bytes(codegen.resolve_symbol(*sym))
                    .map_err(|_| unsupported("literal", "octeti literal that fails validation"))?;
            writer.write("[");
            for (index, byte) in bytes.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                writer.write(&byte.to_string());
            }
            writer.write("]");
        }
        // A JSON object/array value is the same Python dict/list the `valor`
        // carrier uses; the display and read rows decide what it means.
        HirLiteral::JsonValue(value) => write_json_value(codegen, value, writer)?,
        // d381ae56: the regex pattern symbol is the raw slash body, so it is
        // passed through unchanged; `regex::write_literal` is the only escape
        // pass (via `python_string`).
        HirLiteral::Regex(pattern, flags) => crate::regex::write_literal(
            codegen.resolve_symbol(*pattern),
            flags.map(|flags| codegen.resolve_symbol(flags)),
            writer,
        )?,
    }
    Ok(())
}

/// Write a Faber float literal in Python's spelling, including the `.0`
/// suffix Python needs to keep an integral value a `float`.
fn write_float_literal(value: f64, writer: &mut CodeWriter) {
    if value.is_nan() {
        writer.write("float(\"nan\")");
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            writer.write("float(\"-inf\")");
        } else {
            writer.write("float(\"inf\")");
        }
    } else {
        let mut text = value.to_string();
        if !text.contains('.') && !text.contains('e') && !text.contains('E') {
            text.push_str(".0");
        }
        writer.write(&text);
    }
}

/// Emit one JSON text payload (a member key or string leaf) as a Python
/// string literal. The interner keeps the parser's raw source escapes for JSON
/// text, so the payload is decoded once here, as `HirLiteral::String` does.
fn json_text(codegen: &PythonCodegen<'_>, symbol: radix_lexer::Symbol) -> String {
    python_string(&radix_lexer::string_literal::decode_textus_literal(
        codegen.resolve_symbol(symbol),
    ))
}

/// Emit a `tabula<K,V>` written as a quoted-key JSON object. The JSON members
/// are the map's entries in source order; the Python dict literal keeps that
/// order, matching the runner's map construction.
fn write_json_map_literal(
    codegen: &PythonCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let radix_syntax::JsonValue::Object(members) = value else {
        return Err(not_yet("literal", "json"));
    };
    writer.write("{");
    for (idx, member) in members.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&json_text(codegen, member.key));
        writer.write(": ");
        write_json_value(codegen, &member.value, writer)?;
    }
    writer.write("}");
    Ok(())
}

/// Emit a compile-time JSON constant tree as Python literals. Numbers keep
/// their int-or-float spelling; `null` is `None`.
fn write_json_value(
    codegen: &PythonCodegen<'_>,
    value: &radix_syntax::JsonValue,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_syntax::JsonValue;
    match value {
        JsonValue::Object(_) => write_json_map_literal(codegen, value, writer)?,
        JsonValue::Array(elements) => {
            writer.write("[");
            for (idx, element) in elements.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                write_json_value(codegen, element, writer)?;
            }
            writer.write("]");
        }
        JsonValue::String(symbol) => {
            writer.write(&json_text(codegen, *symbol));
        }
        JsonValue::Int(value) => writer.write(&value.to_string()),
        JsonValue::Float(value) => write_float_literal(*value, writer),
        JsonValue::Bool(value) => writer.write(if *value { "True" } else { "False" }),
        JsonValue::Null => writer.write("None"),
    }
    Ok(())
}

pub(crate) fn python_string(raw: &str) -> String {
    let mut out = String::from("\"");
    for c in raw.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Whether an expression is a loop or handled form that must emit as a statement.
#[must_use]
pub(crate) fn is_statement_form(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::If { .. }
            | HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::Block(_)
    )
}

/// Emit `for name in expr` / `while` / `while True` / `try` as statements.
///
/// # Errors
///
/// Returns [`CodegenError`] when a loop mode or cape surface is outside the floor.
pub fn generate_control_stmt(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            writer.write("if ");
            generate_expr(codegen, cond, writer)?;
            writer.writeln(":");
            if let Some(catch) = then_catch {
                // The cape guards the then-arm only; the condition and the
                // else arm are ordinary statements of the enclosing body.
                // Inside the guarded arm a failed conversion recovers through
                // the cape, so the arm enters the error context; the handler
                // body inherits it.
                writer.indent();
                writer.writeln("try:");
                let body = codegen.with_err_context(true, |codegen| {
                    write_indented_block(codegen, then_block, writer)
                });
                let handler = body.and_then(|()| write_cape_handler(codegen, catch, writer));
                writer.dedent();
                handler?;
            } else {
                write_indented_block(codegen, then_block, writer)?;
            }
            if let Some(else_block) = else_block {
                writer.writeln("else:");
                write_indented_block(codegen, else_block, writer)?;
            }
        }
        HirExpressionKind::For {
            mode,
            coordinates,
            binding: def_id,
            iter: source,
            guard_prelude_len,
            guard,
            filter,
            body,
            filum,
            ..
        } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                body,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let body = materialized.as_ref();
            let result = if filum.is_some() {
                crate::lane_launch::write_lane_loop(
                    codegen,
                    crate::lane_launch::LaneLoopInput {
                        expression: expr,
                        mode: *mode,
                        coordinates,
                        binding: *def_id,
                        source,
                        body,
                    },
                    writer,
                )
            } else {
                write_itera_stmt(codegen, *mode, coordinates, *def_id, source, body, writer)
            };
            codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::Match { .. } => {
            crate::pattern::generate_discerne(codegen, expr, writer)?;
        }
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let result = write_range_product(codegen, expr.id, ranges, bindings, body, writer);
            codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            thread,
            ..
        } => {
            if thread.is_some() {
                return Err(threaded_lockstep());
            }
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                body,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let result = write_lockstep(
                codegen,
                sources,
                coordinates,
                bindings,
                materialized.as_ref(),
                writer,
            );
            codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::Handled { body, catch } => {
            write_handled_stmt(codegen, body, catch, writer)?;
        }
        HirExpressionKind::Block(block) => {
            if breakable_shell(block)? {
                // `rumpe` leaves a plain `fac` block; Python's `break` needs a
                // loop, so the block runs once inside a one-shot `while`.
                writer.writeln("while True:");
                write_indented_block(codegen, block, writer)?;
                writer.indent();
                writer.writeln("break");
                writer.dedent();
            } else {
                generate_block(codegen, block, writer)?;
            }
        }
        _ => {
            generate_expr(codegen, expr, writer)?;
            writer.newline();
        }
    }
    Ok(())
}

fn threaded_lockstep() -> CodegenError {
    CodegenError::not_yet(
        "Python lockstep iteration cannot carry a thread lane",
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "python_lockstep_thread_lane",
        )],
    )
}

fn write_itera_stmt(
    codegen: &PythonCodegen<'_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    def_id: DefId,
    source: &HirExpression,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let construct = "itera";
    if let Some(walk) = map_walk(codegen, mode, coordinates, source)? {
        generate_map_itera(codegen, &walk, def_id, source, body, writer)?;
    } else if let (HirForMode::Range, HirExpressionKind::Range { .. }) = (&mode, &source.kind) {
        write_counted_range(codegen, def_id, source, body, writer)?;
    } else if mode == HirForMode::Ref && coordinates.is_empty() && is_lista_source(codegen, source)
    {
        // `itera de` over a list binds each index.
        writer.write("for ");
        writer.write(codegen.resolve_def(def_id)?);
        writer.write(" in range(len(");
        generate_expr(codegen, source, writer)?;
        writer.writeln(")):");
        write_indented_block(codegen, body, writer)?;
    } else if mode == HirForMode::From
        && source
            .ty
            .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Matrix(..)))
        && !coordinates.is_empty()
    {
        let literal_shape = source
            .ty
            .and_then(|ty| crate::register::matrix_shape(codegen, ty))
            .is_some_and(|(rows, columns)| {
                u8::try_from(rows).is_ok() && u8::try_from(columns).is_ok()
            });
        if coordinates.len() != 2 || !literal_shape {
            return Err(unsupported(
                construct,
                "matrix walk requires two coordinates and literal dimensions",
            ));
        }
        let row = format!("__matrix_row_{}", def_id.0);
        let r = format!("__matrix_r_{}", def_id.0);
        let c = format!("__matrix_c_{}", def_id.0);
        let cell = format!("__matrix_cell_{}", def_id.0);
        writer.write("for (");
        writer.write(codegen.resolve_def(coordinates[0].0)?);
        writer.write(", ");
        writer.write(codegen.resolve_def(coordinates[1].0)?);
        writer.write("), ");
        writer.write(codegen.resolve_def(def_id)?);
        writer.write(&format!(
            " in ((({r}, {c}), {cell}) for {r}, {row} in enumerate("
        ));
        write_iter_source(codegen, source, writer)?;
        writer.writeln(&format!(") for {c}, {cell} in enumerate({row})):"));
        write_indented_block(codegen, body, writer)?;
    } else if mode == HirForMode::From
        && !coordinates.is_empty()
        && let Some(rank) = tensor_rank(codegen, source)
    {
        if rank != coordinates.len() {
            return Err(unsupported(
                construct,
                "tensor coordinate count differs from rank",
            ));
        }
        writer.write("for (");
        for (index, (coordinate, _)) in coordinates.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(codegen.resolve_def(*coordinate)?);
        }
        writer.write("), ");
        writer.write(codegen.resolve_def(def_id)?);
        writer.write(" in ");
        write_iter_source(codegen, source, writer)?;
        writer.writeln("._coordinate_items():");
        write_indented_block(codegen, body, writer)?;
    } else if !matches!(mode, HirForMode::From) {
        return Err(not_yet("itera", format!("iteration mode {mode:?}")));
    } else {
        // `at [i]` over a list binds the position beside the element:
        // an `enumerate` loop.
        let index = match coordinates {
            [(index, _)] if is_lista_source(codegen, source) => Some(*index),
            _ => None,
        };
        let asynchronous = source
            .ty
            .is_some_and(|ty| matches!(codegen.types.get(ty), Type::AsyncCursor(..)));
        writer.write(if asynchronous { "async for " } else { "for " });
        if let Some(index) = index {
            writer.write(codegen.resolve_def(index)?);
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(def_id)?);
        writer.write(" in ");
        if index.is_some() {
            writer.write("enumerate(");
            write_iter_source(codegen, source, writer)?;
            writer.write(")");
        } else {
            write_iter_source(codegen, source, writer)?;
        }
        writer.writeln(":");
        write_indented_block(codegen, body, writer)?;
    }
    Ok(())
}

/// The statically known rank of a tensor source, if it is at least two.
fn tensor_rank(codegen: &PythonCodegen<'_>, source: &HirExpression) -> Option<usize> {
    let ty = crate::arith::peel(codegen, source.ty?);
    let Type::Tensor(_, shape) = codegen.types.get(ty) else {
        return None;
    };
    match codegen.types.get_index(*shape) {
        radix_types::IndexExpr::Tuple(axes) if axes.len() > 1 => Some(axes.len()),
        _ => None,
    }
}

/// Emit a try/except statement, including its breakable shell when required.
fn write_handled_stmt(
    codegen: &PythonCodegen<'_>,
    body: &HirBlock,
    catch: &radix_hir::HirCatch,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shell = breakable_shell(body)?;
    if shell {
        writer.writeln("while True:");
        writer.indent();
    }
    writer.writeln("try:");
    // A `do … catch` body recovers a failed conversion through its cape, so
    // the body enters the error context; the handler body inherits it.
    codegen.with_err_context(true, |codegen| write_indented_block(codegen, body, writer))?;
    let catch_result = write_cape_handler(codegen, catch, writer);
    if shell {
        if catch_result.is_ok() {
            writer.writeln("break");
        }
        writer.dedent();
    }
    catch_result?;
    Ok(())
}

/// `expr est T` / `expr non est T`. A `nihil` target is the `None` probe; any
/// other target tests the tag of a `valor` payload (a Python scalar, list or
/// dict). `bool` is a Python `int`, so the integer tags exclude it.
fn write_type_check(
    codegen: &PythonCodegen<'_>,
    positive: bool,
    scrutinee: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_ty = crate::arith::peel_type(codegen, target);
    if matches!(target_ty, Type::Primitive(radix_types::Primitive::None)) {
        writer.write("(");
        generate_expr(codegen, scrutinee, writer)?;
        writer.write(if positive {
            " is None)"
        } else {
            " is not None)"
        });
        return Ok(());
    }
    if matches!(target_ty, Type::Union(_) | Type::Option(_)) {
        let mut probes = Vec::new();
        collect_python_type_check_probes(codegen, scrutinee, target, "_faber_v", &mut probes)?;
        if !positive {
            writer.write("not ");
        }
        writer.write("((lambda _faber_v: ");
        writer.write(&probes.join(" or "));
        writer.write(")(");
        generate_expr(codegen, scrutinee, writer)?;
        writer.write("))");
        return Ok(());
    }
    let probe = single_python_type_check_probe(codegen, scrutinee, target_ty)?;
    let Some((head, tail)) = probe.split_once('§') else {
        return Err(unsupported("type_check", "malformed probe"));
    };
    if !positive {
        writer.write("not ");
    }
    writer.write("(");
    writer.write(head);
    generate_expr(codegen, scrutinee, writer)?;
    writer.write(tail);
    writer.write(")");
    Ok(())
}

fn single_python_type_check_probe(
    codegen: &PythonCodegen<'_>,
    scrutinee: &HirExpression,
    target_ty: &Type,
) -> Result<String, CodegenError> {
    Ok(match target_ty {
        Type::Primitive(radix_types::Primitive::None) => "(§ is None)".to_owned(),
        // A genus behind a value keeps its kind on the carrier, so the tag is
        // nominal: only its own type matches (a `discerne` pattern over a
        // typed subject stays an `isinstance` in the pattern emitter). Over a
        // union of classes or variants the value is the instance itself, so
        // the test is the class.
        Type::Struct(def_id) if crate::valor::is_valor_scrutinee(codegen, scrutinee.ty) => {
            crate::valor::kind_probe(codegen, *def_id)
        }
        Type::Struct(def_id) => format!("isinstance(§, {})", codegen.resolve_def(*def_id)?),
        _ => valor_probe(target_ty)
            .ok_or_else(|| not_yet("type_check", "`est` target is not a valor variant"))?
            .to_owned(),
    })
}

fn collect_python_type_check_probes(
    codegen: &PythonCodegen<'_>,
    scrutinee: &HirExpression,
    target: radix_types::TypeId,
    var: &str,
    out: &mut Vec<String>,
) -> Result<(), CodegenError> {
    match crate::arith::peel_type(codegen, target) {
        Type::Union(members) => {
            for member in members {
                collect_python_type_check_probes(codegen, scrutinee, *member, var, out)?;
            }
        }
        Type::Option(inner) => {
            collect_python_type_check_probes(codegen, scrutinee, *inner, var, out)?;
            out.push(format!("({var} is None)"));
        }
        other => {
            let probe = single_python_type_check_probe(codegen, scrutinee, other)?;
            out.push(format!("({})", probe.replace('§', var)));
        }
    }
    Ok(())
}

/// The tag test of a `valor` payload (`§` stands for the tested value), or
/// `None` for a type that is not a value variant. A genus target is not a
/// payload probe: it carries its kind on the carrier, so the caller decides.
pub(crate) fn valor_probe(target_ty: &Type) -> Option<&'static str> {
    Some(match target_ty {
        Type::Primitive(radix_types::Primitive::Bool) => "isinstance(§, bool)",
        Type::Primitive(radix_types::Primitive::Float) => "isinstance(§, float)",
        Type::Primitive(radix_types::Primitive::String) => "isinstance(§, str)",
        Type::Array(_) | Type::BoundedArray { .. } | Type::BoundedBytes { .. } => {
            "isinstance(§, list)"
        }
        Type::Map(_, _) => "isinstance(§, dict)",
        Type::Primitive(radix_types::Primitive::Int) => "_faber_valor_int(§, True)",
        Type::SizedNumeric(radix_types::Primitive::Int, width) if width.is_unbounded() => {
            "_faber_valor_int(§, False)"
        }
        Type::SizedNumeric(radix_types::Primitive::Int, width)
            if width.integer_range().is_some() =>
        {
            "_faber_valor_int(§, True)"
        }
        _ => return None,
    })
}

/// A counted range walk: the step is a positive stride, explicit bounds pick
/// the direction, implied-zero ranges only ascend, and the range kind picks
/// whether the end is part of the walk. An unbounded `∞` / `-∞` end walks until
/// the body breaks. A `varia` binder is rebound each pass, so a write to it
/// never steers the walk.
fn write_counted_range(
    codegen: &PythonCodegen<'_>,
    binding: DefId,
    range: &HirExpression,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        implied_start,
        ..
    } = &range.kind
        && let Some(direction) = radix_hir::unbounded_range_direction(end)
    {
        return write_unbounded_range(
            codegen,
            binding,
            range.id.0,
            start,
            step.as_deref(),
            *implied_start,
            direction,
            body,
            writer,
        );
    }
    writer.write("for ");
    writer.write(codegen.resolve_def(binding)?);
    writer.write(" in ");
    write_range_call(codegen, range, writer)?;
    writer.writeln(":");
    write_indented_block(codegen, body, writer)
}

/// An unbounded range walk (`for ∞` / `for range start ‥ ±∞`) as `while True:`.
///
/// The binder sequence lives in a private counter so a `varia` binder's own
/// writes cannot move it, and a written step advances at the top of the next
/// pass so `perge` still advances. A written step keeps the counted-range
/// positivity trap.
fn write_unbounded_range(
    codegen: &PythonCodegen<'_>,
    binding: DefId,
    key: u32,
    start: &HirExpression,
    step: Option<&HirExpression>,
    implied_start: bool,
    direction: radix_hir::HirUnboundedRangeDirection,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let binder = codegen.resolve_def(binding)?;
    let counter = format!("__unbounded_{key}");
    let stride = format!("__unbounded_step_{key}");
    let first = format!("__unbounded_first_{key}");
    writer.write(&format!("{counter} = "));
    write_unbounded_origin(codegen, start, implied_start, writer)?;
    writer.newline();
    if let Some(step) = step {
        writer.write(&format!("{stride} = "));
        generate_expr(codegen, step, writer)?;
        writer.newline();
        writer.writeln(&format!("if {stride} <= 0:"));
        writer.indent();
        writer.writeln(&format!(
            "raise FaberTrap({:?}, {})",
            radix_runtime_contract::trap::text::RANGE_STEP,
            crate::trap::program_logic_class()
        ));
        writer.dedent();
    } else {
        // A stepless walk keeps the counted range's default stride of one.
        writer.writeln(&format!("{stride} = 1"));
    }
    writer.writeln(&format!("{first} = True"));
    writer.writeln("while True:");
    writer.indent();
    writer.writeln(&format!("if {first}:"));
    writer.indent();
    writer.writeln(&format!("{first} = False"));
    writer.dedent();
    writer.writeln("else:");
    writer.indent();
    let operator = if direction == radix_hir::HirUnboundedRangeDirection::Ascending {
        "+"
    } else {
        "-"
    };
    writer.writeln(&format!("{counter} = {counter} {operator} {stride}"));
    writer.dedent();
    writer.writeln(&format!("{binder} = {counter}"));
    writer.dedent();
    write_indented_block(codegen, body, writer)
}

/// The unbounded walk's first value: an implied origin is zero, otherwise the
/// written start expression.
fn write_unbounded_origin(
    codegen: &PythonCodegen<'_>,
    start: &HirExpression,
    implied_start: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if implied_start {
        writer.write("0");
        Ok(())
    } else {
        generate_expr(codegen, start, writer)
    }
}

/// `_faber_range(lo, hi, step, inclusive, descending)` for a written range expression.
pub(crate) fn write_range_call(
    codegen: &PythonCodegen<'_>,
    range: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        implied_start,
        descending,
        ..
    } = &range.kind
    else {
        return Err(not_yet("itera", "counted range source"));
    };
    writer.write("_faber_range(");
    if *implied_start {
        writer.write("0");
    } else {
        generate_expr(codegen, start, writer)?;
    }
    writer.write(", ");
    generate_expr(codegen, end, writer)?;
    writer.write(", ");
    match step {
        Some(step) => generate_expr(codegen, step, writer)?,
        None => writer.write("1"),
    }
    writer.write(if *kind == radix_hir::HirRangeKind::Inclusive {
        ", True"
    } else {
        ", False"
    });
    writer.write(if *descending { ", True)" } else { ", False)" });
    Ok(())
}

/// `itera ab a‥b, c‥d` — the Cartesian walk, leftmost range outermost. Every
/// range is evaluated once, before the first pass, as the runner does.
fn write_range_product(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    ranges: &[HirExpression],
    bindings: &[(DefId, radix_lexer::Symbol)],
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if ranges.is_empty() {
        return Err(unsupported("itera_range", "empty range product"));
    }
    if ranges.len() != bindings.len() {
        return Err(unsupported("itera_range", "range and binder counts differ"));
    }
    let temps: Vec<String> = (0..ranges.len())
        .map(|index| format!("__rp{}_{index}", id.0))
        .collect();
    for (temp, range) in temps.iter().zip(ranges) {
        writer.write(&format!("{temp} = "));
        write_range_call(codegen, range, writer)?;
        writer.newline();
    }
    for ((def_id, _), temp) in bindings.iter().zip(&temps) {
        writer.writeln(&format!("for {} in {temp}:", codegen.resolve_def(*def_id)?));
        writer.indent();
    }
    let result = generate_block(codegen, body, writer);
    for _ in bindings {
        writer.dedent();
    }
    result
}

/// `itera ex a, b` — check alignment before entering the walk.
fn write_lockstep(
    codegen: &PythonCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, radix_lexer::Symbol)],
    bindings: &[(DefId, radix_lexer::Symbol)],
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if sources.len() < 2 || sources.len() != bindings.len() || coordinates.len() > 1 {
        return Err(unsupported("itera_lockstep", "binder counts differ"));
    }
    if sources.iter().any(|source| {
        source
            .ty
            .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Tensor(..)))
    }) {
        return Err(unsupported("itera_lockstep", "tensor source"));
    }
    if sources.iter().any(|source| {
        !matches!(source.kind, HirExpressionKind::Range { .. })
            && source
                .ty
                .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Range(..)))
    }) {
        return Err(unsupported("itera_lockstep", "range source"));
    }
    let names = bindings
        .iter()
        .map(|(def_id, _)| codegen.resolve_def(*def_id).map(str::to_owned))
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    writer.write("for ");
    if let Some((index, _)) = coordinates.first() {
        writer.write(&format!(
            "{}, ({names}) in enumerate(",
            codegen.resolve_def(*index)?
        ));
    } else {
        writer.write(&format!("{names} in "));
    }
    writer.write("_faber_lockstep(");
    for source in sources {
        if matches!(source.kind, HirExpressionKind::Range { .. }) {
            write_range_call(codegen, source, writer)?;
        } else {
            generate_expr(codegen, source, writer)?;
        }
        writer.write(", ");
    }
    writer.write(")");
    if !coordinates.is_empty() {
        writer.write(")");
    }
    writer.writeln(":");
    write_indented_block(codegen, body, writer)
}

/// The `except FaberError` clause of a `cape`: the binding receives the value
/// the failure carried.
fn write_cape_handler(
    codegen: &PythonCodegen<'_>,
    catch: &radix_hir::HirCatch,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("except FaberError as ");
    writer.write(codegen.cape_temp());
    writer.writeln(":");
    writer.indent();
    writer.write(codegen.resolve_def(catch.binding_def_id)?);
    writer.write(" = ");
    writer.write(codegen.cape_temp());
    writer.writeln(".value");
    let result = generate_block(codegen, &catch.body, writer);
    writer.dedent();
    result
}

/// Whether a `fac` body needs the one-shot loop shell for its `rumpe`.
///
/// A `perge` that passes through the body to an enclosing loop would be
/// captured by the shell, and Python has no labeled `continue`, so that shape
/// is refused by name.
fn breakable_shell(block: &HirBlock) -> Result<bool, CodegenError> {
    use radix_codegen_shared::breakable;
    if !breakable::is_breakable(block) || !breakable::block_contains_rumpe(block) {
        return Ok(false);
    }
    if !breakable::passthrough_perge_sites(block).is_empty() {
        return Err(not_yet(
            "fac_perge",
            "`perge` through a breakable `fac` block",
        ));
    }
    Ok(true)
}

/// A `tabula` iteration walk: which projection the loop binds and how the
/// binders map onto it.
enum MapWalk {
    /// `itera ex m` — each value in the carrier's iteration order.
    Values,
    /// `itera de m` — each key.
    Keys,
    /// `itera ex m at [k]` (or `at [k1, k2, …]` over a tuple key) — each key
    /// beside its value. The flag records a tuple key type: a single
    /// coordinate then binds `key[0]`, not the whole tuple (the MIR lowerer's
    /// `lower_map_entry_key_binding` rule).
    Entries(Vec<DefId>, bool),
}

impl MapWalk {
    /// The `dict` projection the walk reads (`m.values()`, `m.keys()`,
    /// `m.items()`).
    fn projection(&self) -> &'static str {
        match self {
            Self::Values => "values",
            Self::Keys => "keys",
            Self::Entries(_, _) => "items",
        }
    }
}

/// The walk an `itera` source names when that source is a `tabula`:
/// `ex` binds values, `de` binds keys, and `at [k]` coordinates bind the key
/// (destructured when the key is a tuple) beside the value. Any other shape
/// over a map fails closed so no loop silently falls back to Python's key
/// iteration.
fn map_walk(
    codegen: &PythonCodegen<'_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    source: &HirExpression,
) -> Result<Option<MapWalk>, CodegenError> {
    let Some(ty) = source.ty else {
        return Ok(None);
    };
    let peeled = crate::arith::peel_type(codegen, ty);
    let Type::Map(key, _) = peeled else {
        return Ok(None);
    };
    let key_is_tuple = matches!(crate::arith::peel_type(codegen, *key), Type::Tuple(_));
    match (mode, coordinates) {
        (HirForMode::From, []) => Ok(Some(MapWalk::Values)),
        (HirForMode::Ref, []) => Ok(Some(MapWalk::Keys)),
        (HirForMode::From, keys) if !keys.is_empty() => Ok(Some(MapWalk::Entries(
            keys.iter().map(|(key, _)| *key).collect(),
            key_is_tuple,
        ))),
        _ => Err(not_yet("itera", "map iteration form")),
    }
}

/// Whether any `itera` loop in the unit walks a map whose body
/// bracket-stores into the walked map local: those loops carry the size
/// guard that raises `FaberTrap`, so the unit must carry the class too.
pub(crate) fn module_uses_map_guard(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::For {
                mode,
                coordinates,
                iter: source,
                body,
                ..
            } = &expr.kind
                && map_walk(self.codegen, *mode, coordinates, source)
                    .ok()
                    .flatten()
                    .is_some()
                && MapSizeGuard::detect(source, body).is_some()
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// The size-check temporaries of one guarded map walk (O1(3)): the map's
/// recorded length and the snapshot cursor. The `__`-prefixed spelling keeps
/// them out of the source-name space the same way `stable_operand`'s
/// `__t{id}`/`__i{id}` temporaries do.
struct MapSizeGuard {
    size: String,
    cursor: String,
}

impl MapSizeGuard {
    /// The guard for a loop over `source` whose `body` bracket-stores into
    /// that same map local or parameter, or `None` when the loop cannot change
    /// the map's size.
    fn detect(source: &HirExpression, body: &HirBlock) -> Option<Self> {
        let object = match &source.kind {
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => inner,
            _ => source,
        };
        let HirExpressionKind::Path(def) = &object.kind else {
            return None;
        };
        if !body_bracket_stores_into(body, *def) {
            return None;
        }
        let id = source.id.0;
        Some(Self {
            size: format!("__z{id}"),
            cursor: format!("__u{id}"),
        })
    }
}

/// Whether `body` holds a bracket store `place[k] ← v` whose `place` is the
/// local or parameter `def`. The sameness rule matches the MIR lowering and
/// the Rust target's map size guard (need b5ecd2a4, ruling O1(3)).
fn body_bracket_stores_into(body: &HirBlock, def: DefId) -> bool {
    use radix_hir::visit::{HirVisitor, walk_expr};

    struct Stores {
        def: DefId,
        found: bool,
    }

    impl Stores {
        fn is_target(&self, target: &HirExpression) -> bool {
            let HirExpressionKind::Index(object, _) = &target.kind else {
                return false;
            };
            let object = match &object.kind {
                HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => inner,
                _ => object,
            };
            matches!(&object.kind, HirExpressionKind::Path(def) if *def == self.def)
        }
    }

    impl HirVisitor for Stores {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                    if self.is_target(target) =>
                {
                    self.found = true;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut stores = Stores { def, found: false };
    stores.visit_block(body);
    stores.found
}

/// Emit `itera` over a `tabula`: values, keys, or keyed entries in the
/// carrier's own iteration order. A loop whose body bracket-stores into the
/// walked map snapshots the walk, records the map's length before it, and
/// re-checks the length at the head of every step — the exhausted test
/// included — raising a `FaberTrap` on a size change, so `cape` cannot catch
/// it and the process exits with the program-logic class (need b5ecd2a4,
/// ruling O1(3)). `perge` returns to that head; `rumpe` skips it.
fn generate_map_itera(
    codegen: &PythonCodegen<'_>,
    walk: &MapWalk,
    binding: DefId,
    source: &HirExpression,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let binders = match walk {
        MapWalk::Values | MapWalk::Keys => codegen.resolve_def(binding)?.to_owned(),
        MapWalk::Entries(keys, key_is_tuple) => {
            let value = codegen.resolve_def(binding)?;
            let parts = keys
                .iter()
                .map(|key| codegen.resolve_def(*key))
                .collect::<Result<Vec<_>, _>>()?;
            match parts.as_slice() {
                // One coordinate over a tuple key binds the first part (the
                // MIR lowerer zips coordinates with the tuple's parts).
                [key] if *key_is_tuple => format!("({key},), {value}"),
                [key] => format!("{key}, {value}"),
                _ => format!("({}), {value}", parts.join(", ")),
            }
        }
    };
    if let Some(guard) = MapSizeGuard::detect(source, body) {
        writer.write(&guard.size);
        writer.write(" = len(");
        generate_expr(codegen, source, writer)?;
        writer.writeln(")");
        writer.write(&guard.cursor);
        writer.write(" = iter(list(");
        generate_expr(codegen, source, writer)?;
        writer.write(".");
        writer.write(walk.projection());
        writer.writeln("()))");
        writer.writeln("while True:");
        writer.indent();
        writer.write("if len(");
        generate_expr(codegen, source, writer)?;
        writer.write(") != ");
        writer.write(&guard.size);
        writer.writeln(":");
        writer.indented(|writer| {
            writer.writeln(&format!(
                "raise FaberTrap(\"map changed size during iteration\", {})",
                crate::trap::program_logic_class()
            ));
        });
        writer.writeln("try:");
        writer.indent();
        writer.write(&binders);
        writer.write(" = next(");
        writer.write(&guard.cursor);
        writer.writeln(")");
        writer.dedent();
        writer.writeln("except StopIteration:");
        writer.indent();
        writer.writeln("break");
        writer.dedent();
        let result = generate_block(codegen, body, writer);
        writer.dedent();
        result?;
        return Ok(());
    }
    writer.write("for ");
    writer.write(&binders);
    writer.write(" in ");
    generate_expr(codegen, source, writer)?;
    writer.write(".");
    writer.write(walk.projection());
    writer.writeln("():");
    write_indented_block(codegen, body, writer)
}

/// Whether an `itera` source is a Python list carrier whose single `at` coordinate is a position.
fn is_lista_source(codegen: &PythonCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Array(_) | Type::BoundedArray { .. }
        )
    }) || is_rank_one_tensor(codegen, source)
}

pub(crate) fn write_indented_block(
    codegen: &PythonCodegen<'_>,
    block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.indent();
    let result = generate_block(codegen, block, writer);
    writer.dedent();
    result
}

#[cfg(test)]
#[path = "literal_test.rs"]
mod literal_tests;

/// The decimal literal text and width for a literal expression, if its target
/// type is decimal (decimal-widths D5).
fn decimal_literal_payload(
    expr: &HirExpression,
    codegen: &PythonCodegen<'_>,
) -> Option<(radix_lexer::Symbol, NumericWidth)> {
    radix_codegen_shared::decimal::decimal_literal_payload(expr, codegen.types)
}

/// Emit a decimal-typed literal as the scaled carrier constant (`int`).
fn write_decimal_literal_python(
    codegen: &PythonCodegen<'_>,
    text: radix_lexer::Symbol,
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let text = codegen.resolve_symbol(text);
    let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(text, width) else {
        return Err(unsupported(
            "literal",
            "decimal literal carrier outside the declared width",
        ));
    };
    writer.write(&carrier.to_string());
    Ok(())
}

fn write_decimal_ordering(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let token = match op {
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
        _ => "!=",
    };
    let is_float = |expr: &HirExpression| expr.ty.is_some_and(|ty| is_fractus(codegen, ty));
    let lhs_dec = decimal_expr_width(lhs, codegen).is_some();
    let rhs_dec = decimal_expr_width(rhs, codegen).is_some();
    if (lhs_dec && is_float(rhs)) || (rhs_dec && is_float(lhs)) {
        // Ruling 22: the decimal's order against the float's exact value; a
        // NaN float orders and equals nothing.
        let (decimal, float, flip) = if lhs_dec {
            (lhs, rhs, false)
        } else {
            (rhs, lhs, true)
        };
        let test = match (token, flip) {
            ("==", _) => "== 0",
            ("!=", _) => "!= 0",
            ("<", false) | (">", true) => "== -1",
            (">", false) | ("<", true) => "== 1",
            ("<=", false) | (">=", true) => "in (-1, 0)",
            _ => "in (0, 1)",
        };
        writer.write("(_faber_dec_float_cmp(");
        write_dec(codegen, decimal, writer)?;
        writer.write(", ");
        generate_expr(codegen, float, writer)?;
        writer.write(") ");
        writer.write(test);
        writer.write(")");
        return Ok(());
    }
    writer.write("(_faber_dec_cmp(");
    write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    write_dec(codegen, rhs, writer)?;
    writer.write(") ");
    writer.write(token);
    writer.write(" 0)");
    Ok(())
}

// Keep the selected pair exact until its enclosing decimal store.
fn write_decimal_extremum(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    arg: &HirExpression,
    extremum: IntrinsicId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let comparison = if extremum == IntrinsicId::Minimum {
        "<"
    } else {
        ">"
    };
    writer.write(&format!(
        "(lambda a, b: a if _faber_dec_cmp(a, b) {comparison} 0 else b)("
    ));
    write_dec(codegen, recv, writer)?;
    writer.write(", ");
    write_dec(codegen, arg, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit `expr` as an exact `(carrier, scale)` decimal (D11.7).
pub(crate) fn write_dec(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_codegen_shared::decimal::{ExactDecimal, decimal_leaf_scale, exact_decimal};
    if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind
        && decimal_expr_width(recv, codegen).is_some()
        && let [arg] = args.as_slice()
        && !arg.spread
        && let Some(extremum @ (IntrinsicId::Minimum | IntrinsicId::Maximum)) =
            canonical_id(codegen.resolve_symbol(*name))
    {
        return write_decimal_extremum(codegen, recv, &arg.expr, extremum, writer);
    }
    if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind
        && decimal_expr_width(recv, codegen).is_some()
        && args.is_empty()
        && canonical_id(codegen.resolve_symbol(*name)) == Some(IntrinsicId::Sqrt)
    {
        writer.write("_faber_dec_sqrt(");
        write_dec(codegen, recv, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind
        && decimal_expr_width(recv, codegen).is_some()
        && args.is_empty()
        && canonical_id(codegen.resolve_symbol(*name)) == Some(IntrinsicId::Abs)
        && radix_codegen_shared::decimal::is_decimal_computation(
            recv,
            codegen.types,
            codegen.interner(),
        )
    {
        // `abs` over an unstored computation keeps the receiver's exact pair:
        // the sign flips the carrier at the receiver's own scale, so nothing
        // rounds before the store. A stored receiver keeps its own path.
        writer.write("(lambda t: _faber_dec_neg(t) if t[0] < 0 else t)(");
        write_dec(codegen, recv, writer)?;
        writer.write(")");
        return Ok(());
    }
    if exact_branching(expr, codegen) {
        return write_dec_branching(codegen, expr, writer);
    }
    match exact_decimal(expr, codegen.types) {
        ExactDecimal::Binary(op, lhs, rhs) => write_dec_binary(codegen, op, lhs, rhs, writer),
        ExactDecimal::Neg(operand) => {
            writer.write("_faber_dec_neg(");
            write_dec(codegen, operand, writer)?;
            writer.write(")");
            Ok(())
        }
        ExactDecimal::Leaf(leaf) => {
            writer.write(if decimal_leaf_scale(leaf, codegen.types) == 0 {
                "_faber_dec_int("
            } else {
                "_faber_dec_of("
            });
            generate_expr(codegen, leaf, writer)?;
            writer.write(")");
            Ok(())
        }
    }
}

/// Whether `expr` is an expression-only block or conditional whose branch tails
/// carry unstored decimal arithmetic and that [`write_dec_branching`] can emit
/// (n5c). A `si` with a `cape` handler or without an `else`, a
/// statement-bearing branch, and `discerne` (no Python value emission) keep
/// their existing path.
pub(crate) fn exact_branching(expr: &HirExpression, codegen: &PythonCodegen<'_>) -> bool {
    let shape = match &expr.kind {
        HirExpressionKind::Block(block) => block_is_expr_only(block),
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } => block_is_expr_only(then_block) && block_is_expr_only(else_block),
        _ => false,
    };
    shape
        && radix_codegen_shared::decimal::yields_exact_decimal_tail(
            expr,
            codegen.types,
            codegen.interner(),
        )
}

fn branch_tail(block: &radix_hir::HirBlock) -> Result<&HirExpression, CodegenError> {
    block.expr.as_deref().ok_or_else(|| {
        unsupported(
            "decimal_branch_tail",
            "exact decimal branch without a tail value",
        )
    })
}

/// Emit a block or conditional as an exact `(carrier, scale)` decimal: each
/// branch tail is itself written through [`write_dec`], so nothing rounds
/// inside a branch.
fn write_dec_branching(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Block(block) => write_dec(codegen, branch_tail(block)?, writer),
        HirExpressionKind::If {
            cond,
            then_block,
            else_block: Some(else_block),
            ..
        } => {
            writer.write("(");
            write_dec(codegen, branch_tail(then_block)?, writer)?;
            writer.write(" if ");
            generate_expr(codegen, cond, writer)?;
            writer.write(" else ");
            write_dec(codegen, branch_tail(else_block)?, writer)?;
            writer.write(")");
            Ok(())
        }
        _ => Err(unsupported(
            "decimal_branch_tail",
            "exact decimal branching called for a non-branching expression",
        )),
    }
}

/// Emit `lhs op rhs` as an exact decimal.
fn write_dec_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let helper = match op {
        HirBinOp::Add => "_faber_dec_add(",
        HirBinOp::Sub => "_faber_dec_sub(",
        HirBinOp::Mul => "_faber_dec_mul(",
        // `÷` over decimals is `/` (d11-6 ruling 15).
        HirBinOp::Div | HirBinOp::TrueDiv => "_faber_dec_div(",
        HirBinOp::Mod => "_faber_dec_rem(",
        _ => return Err(not_yet("binop", format!("decimal binary {op:?}"))),
    };
    writer.write(helper);
    write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    write_dec(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// The decimal width of a same-width arithmetic binop, if any (decimal-widths
/// D5).
fn decimal_binop_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &PythonCodegen<'_>,
) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_binop_width(op, lhs, rhs, codegen.types)
}

fn decimal_expr_width(expr: &HirExpression, codegen: &PythonCodegen<'_>) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types)
}

/// Emit decimal arithmetic (D11.7): the operation evaluates exactly through the
/// `_faber_dec_*` helpers and, read without an explicit store node, rounds
/// half-even to scale 8 where it is consumed as a stored carrier. Consumers
/// that keep the exact value (display, comparison, conversion sources,
/// operands of further arithmetic) call [`write_dec`] instead.
fn write_decimal_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_dec_store(");
    write_dec_binary(codegen, op, lhs, rhs, writer)?;
    writer.write(", \"\", \"\")");
    Ok(())
}

#[cfg(test)]
#[path = "copy_into_test.rs"]
mod copy_into_test;

/// The source and target types of a conversion no row lowers, for the refusal.
fn conversio_detail(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> String {
    let HirExpressionKind::Conversion { source, target, .. } = &expr.kind else {
        return "runtime conversion".to_owned();
    };
    let from = source.ty.map_or_else(
        || "untyped".to_owned(),
        |ty| format!("{:?}", crate::arith::peel_type(codegen, ty)),
    );
    let radix_hir::HirConversionTarget::Type(ty) = target;
    let to = format!("{:?}", crate::arith::peel_type(codegen, *ty));
    format!("runtime conversion {from} to {to}")
}

/// `await inner`, parenthesised for embedding. A call is awaited as its bare
/// coroutine, so it runs inline rather than as a spawned task.
pub(crate) fn write_await(
    codegen: &PythonCodegen<'_>,
    inner: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(await ");
    if matches!(
        inner.kind,
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
    ) {
        codegen.set_awaited_call(Some(inner.id));
    }
    let result = generate_expr(codegen, inner, writer);
    codegen.set_awaited_call(None);
    result?;
    writer.write(")");
    Ok(())
}

/// The iterable of a `for`: a call to a sync stream function pulls the lazy
/// generator, so the body interleaves with the producer.
fn write_iter_source(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(Type::Enum(def)) = source
        .ty
        .map(|ty| codegen.types.get(crate::arith::peel(codegen, ty)))
        && matches!(&source.kind, HirExpressionKind::Path(path_def) if *path_def == *def)
        && let Some(enum_item) = codegen.enum_item(*def)
        && enum_item.type_params.is_empty()
        && enum_item.commune_fields.is_empty()
        && !enum_item.variants.is_empty()
        && enum_item
            .variants
            .iter()
            .all(|variant| variant.fields.is_empty())
    {
        writer.write("[");
        // HirEnum::variants preserves declaration order; variant_info is
        // name-sorted and would violate the language's iteration law.
        for (index, variant) in enum_item.variants.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(codegen.resolve_def(variant.def_id)?);
        }
        writer.write("]");
        return Ok(());
    }
    if let HirExpressionKind::Call(callee, _, args, None) = &source.kind
        && let HirExpressionKind::Path(def_id) = callee.kind
        && codegen.is_generator_def(def_id)
    {
        let size_fallbacks = crate::size_binding::call_size_fallback_keywords(
            codegen,
            source,
            callee,
            Some(def_id),
            args,
        )?;
        writer.write(codegen.resolve_def(def_id)?);
        writer.write(crate::decl::LAZY_SUFFIX);
        writer.write("(");
        write_args(codegen, args, &[], writer)?;
        write_keyword_pairs(&size_fallbacks, !args.is_empty(), writer);
        writer.write(")");
        return Ok(());
    }
    generate_expr(codegen, source, writer)
}

/// Whether a receiver is a foreign (trusted) value: in a module bound by a
/// target-native import, every `ignotum` value is the target's own, so calls
/// and members on it print verbatim.
fn is_target_rooted(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    !codegen.target_roots.is_empty()
        && expr.ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(crate::arith::peel(codegen, ty)),
                Type::Primitive(radix_types::Primitive::Unknown)
            )
        })
}
