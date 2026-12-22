#![allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::{HirCallArg, HirItemKind};

/// Literal row and column extents supported by the Go matrix carrier.
pub(in crate::expr) fn literal_matrix_shape(
    codegen: &GoCodegen<'_>,
    shape: radix_types::IndexId,
) -> Option<(usize, usize)> {
    let radix_types::IndexExpr::Tuple(axes) = codegen.types.get_index(shape) else {
        return None;
    };
    let [rows, cols] = axes.as_slice() else {
        return None;
    };
    let radix_types::IndexExpr::Literal(rows) = codegen.types.get_index(*rows) else {
        return None;
    };
    let radix_types::IndexExpr::Literal(cols) = codegen.types.get_index(*cols) else {
        return None;
    };
    Some((usize::try_from(*rows).ok()?, usize::try_from(*cols).ok()?))
}

pub(in crate::expr) fn matrix_go_type(
    codegen: &GoCodegen<'_>,
    element: radix_types::TypeId,
) -> Result<String, CodegenError> {
    Ok(format!(
        "{}[{}]",
        codegen.rt_helper(&MATRIX_MATRIX)?,
        types::type_to_go(codegen, element)?
    ))
}

/// Lower a nested matrix literal to copied row-major data and the matrix carrier.
pub(in crate::expr) fn generate_matrix_literal(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    element: radix_types::TypeId,
    shape: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some((rows, cols)) = literal_matrix_shape(codegen, shape) else {
        return Err(matrix_shape_unsupported());
    };
    let HirExpressionKind::Array(row_values) = &source.kind else {
        return Err(matrix_literal_shape_error());
    };
    if row_values.len() != rows {
        return Err(matrix_literal_shape_error());
    }
    for row in row_values {
        let HirArrayElement::Expr(HirExpression {
            kind: HirExpressionKind::Array(cells),
            ..
        }) = row
        else {
            return Err(matrix_literal_shape_error());
        };
        if cells.len() != cols
            || cells
                .iter()
                .any(|cell| !matches!(cell, HirArrayElement::Expr(_)))
        {
            return Err(matrix_literal_shape_error());
        }
    }
    let element_go = types::type_to_go(codegen, element)?;
    writer.write(&codegen.rt_helper(&MATRIX_FROM_LIST)?);
    writer.write("([]");
    writer.write(&element_go);
    writer.write("{");
    let mut wrote_any = false;
    for row in row_values {
        let HirArrayElement::Expr(HirExpression {
            kind: HirExpressionKind::Array(cells),
            ..
        }) = row
        else {
            return Err(matrix_literal_shape_error());
        };
        for cell in cells {
            let HirArrayElement::Expr(cell) = cell else {
                return Err(matrix_literal_shape_error());
            };
            if wrote_any {
                writer.write(", ");
            }
            generate_expr_for_go_type(codegen, cell, element, writer)?;
            wrote_any = true;
        }
    }
    writer.write("}, ");
    writer.write(&rows.to_string());
    writer.write(", ");
    writer.write(&cols.to_string());
    writer.write(")");
    Ok(())
}

pub(in crate::expr) fn matrix_literal_shape_error() -> CodegenError {
    CodegenError {
        message: "Go matrix literal rows do not match the declared matrix shape".to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "go_matrix_literal_shape_mismatch",
        )],
    }
}

/// Lower list, tensor and matrix conversions through the row-major carrier.
pub(in crate::expr) fn generate_matrix_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = normalized_source_type(source, codegen.types) else {
        return Ok(false);
    };
    match (
        source_ty,
        normalize_receiver_type(codegen.types.get(target), codegen.types),
    ) {
        (
            Type::Array(source_element)
            | Type::BoundedArray {
                element: source_element,
                ..
            },
            Type::Matrix(target_element, shape),
        ) => {
            let Some((rows, cols)) = literal_matrix_shape(codegen, *shape) else {
                return Err(matrix_shape_unsupported());
            };
            let (inner_source_element, nested) = match codegen.types.get(*source_element) {
                Type::Array(inner) | Type::BoundedArray { element: inner, .. } => (*inner, true),
                _ => (*source_element, false),
            };
            let target_go = matrix_go_type(codegen, *target_element)?;
            writer.write("func() ");
            writer.write(&target_go);
            writer.write(" { ");
            if nested {
                let target_element_go = types::type_to_go(codegen, *target_element)?;
                if let HirExpressionKind::Array(literal_rows) = &source.kind {
                    let literal_shape_matches = literal_rows.len() == rows
                        && literal_rows.iter().all(|row| {
                            matches!(
                                row,
                                HirArrayElement::Expr(HirExpression {
                                    kind: HirExpressionKind::Array(cells),
                                    ..
                                }) if cells.len() == cols
                            )
                        });
                    writer.write("data := []");
                    writer.write(&target_element_go);
                    writer.write("{");
                    let mut wrote_any = false;
                    generate_flattened_tensor_literal(
                        codegen,
                        literal_rows,
                        *target_element,
                        writer,
                        &mut wrote_any,
                    )?;
                    writer.write("}; ");
                    if !literal_shape_matches {
                        if let Some(fallback) = recovery {
                            writer.write("return ");
                            generate_expr_for_go_type(codegen, fallback, target, writer)?;
                        } else {
                            writer.write(&crate::trap_form::conversion_fail(
                                codegen,
                                "list to matrix conversion failed",
                            ));
                        }
                        writer.write("; ");
                    }
                } else {
                    writer.write("data, matrixShapeOK := func() ([]");
                    writer.write(&target_element_go);
                    writer.write(", bool) { src := ");
                    generate_expr(codegen, source, writer)?;
                    writer.write("; out := make([]");
                    writer.write(&target_element_go);
                    writer.write(", 0, ");
                    writer.write(&(rows * cols).to_string());
                    writer.write(&format!("); if len(src) != {rows} {{ return nil, false }}; for _, row := range src {{ if len(row) != {cols} {{ return nil, false }}; for _, value := range row {{ out = append(out, "));
                    generate_typed_value_conversion(
                        codegen,
                        "value",
                        inner_source_element,
                        *target_element,
                        writer,
                    )?;
                    writer.write(" ) } }; return out, true }(); if !matrixShapeOK { ");
                    if let Some(fallback) = recovery {
                        writer.write("return ");
                        generate_expr_for_go_type(codegen, fallback, target, writer)?;
                    } else {
                        writer.write(&crate::trap_form::conversion_fail(
                            codegen,
                            "list to matrix conversion failed",
                        ));
                    }
                    writer.write(" }");
                }
            } else {
                writer.write("data := ");
                if let HirExpressionKind::Array(elements) = &source.kind {
                    let element_go = types::type_to_go(codegen, *target_element)?;
                    writer.write("[]");
                    writer.write(&element_go);
                    writer.write("{");
                    let mut wrote_any = false;
                    generate_flattened_tensor_literal(
                        codegen,
                        elements,
                        *target_element,
                        writer,
                        &mut wrote_any,
                    )?;
                    writer.write("}");
                } else {
                    generate_array_data_conversion(
                        codegen,
                        source,
                        *source_element,
                        *target_element,
                        writer,
                    )?;
                }
            }
            writer.write("; if len(data) != ");
            writer.write(&codegen.rt_helper(&MATRIX_ELEMENT_COUNT)?);
            writer.write("(");
            writer.write(&rows.to_string());
            writer.write(", ");
            writer.write(&cols.to_string());
            writer.write(") { ");
            if let Some(fallback) = recovery {
                writer.write("return ");
                generate_expr_for_go_type(codegen, fallback, target, writer)?;
            } else {
                writer.write(&crate::trap_form::conversion_fail(
                    codegen,
                    "list to matrix conversion failed",
                ));
            }
            writer.write(" }; return ");
            writer.write(&codegen.rt_helper(&MATRIX_FROM_LIST)?);
            writer.write("(data, ");
            writer.write(&rows.to_string());
            writer.write(", ");
            writer.write(&cols.to_string());
            writer.write(") }()");
            Ok(true)
        }
        (Type::Tensor(source_element, _), Type::Matrix(target_element, shape)) => {
            let Some((rows, cols)) = literal_matrix_shape(codegen, *shape) else {
                return Err(matrix_shape_unsupported());
            };
            let target_go = matrix_go_type(codegen, *target_element)?;
            writer.write("func() ");
            writer.write(&target_go);
            writer.write(" { data := ");
            generate_tensor_data_conversion(
                codegen,
                source,
                *source_element,
                *target_element,
                writer,
            )?;
            writer.write("; if len(data) != ");
            writer.write(&codegen.rt_helper(&MATRIX_ELEMENT_COUNT)?);
            writer.write("(");
            writer.write(&rows.to_string());
            writer.write(", ");
            writer.write(&cols.to_string());
            writer.write(") { ");
            if let Some(fallback) = recovery {
                writer.write("return ");
                generate_expr_for_go_type(codegen, fallback, target, writer)?;
            } else {
                writer.write(&crate::trap_form::conversion_fail(
                    codegen,
                    "list to matrix conversion failed",
                ));
            }
            writer.write(" }; return ");
            writer.write(&codegen.rt_helper(&MATRIX_FROM_LIST)?);
            writer.write("(data, ");
            writer.write(&rows.to_string());
            writer.write(", ");
            writer.write(&cols.to_string());
            writer.write(") }()");
            Ok(true)
        }
        (Type::Matrix(source_element, _), Type::Array(target_element)) => {
            let target_element_go = types::type_to_go(codegen, *target_element)?;
            writer.write("func() []");
            writer.write(&target_element_go);
            writer.write(" { src := (");
            generate_expr(codegen, source, writer)?;
            writer.write(").Planata(); out := make([]");
            writer.write(&target_element_go);
            writer.write(", len(src)); for i, value := range src { out[i] = ");
            generate_typed_value_conversion(
                codegen,
                "value",
                *source_element,
                *target_element,
                writer,
            )?;
            writer.write(" }; return out }()");
            Ok(true)
        }
        (Type::Matrix(source_element, _), Type::Tensor(target_element, target_shape)) => {
            let target_element_go = types::type_to_go(codegen, *target_element)?;
            let tensor_go = format!(
                "{}[{target_element_go}]",
                codegen.rt_helper(&TENSOR_TENSOR)?
            );
            let loud = recovery.is_none() && super::loud_error_exit(codegen, source)?;
            if loud {
                writer.write(&format!("func() ({tensor_go}, error)"));
            } else {
                writer.write("func() ");
                writer.write(&tensor_go);
            }
            writer.write(" { data := func() []");
            writer.write(&target_element_go);
            writer.write(" { src := (");
            generate_expr(codegen, source, writer)?;
            writer.write(").Planata(); out := make([]");
            writer.write(&target_element_go);
            writer.write(", len(src)); for i, value := range src { out[i] = ");
            generate_typed_value_conversion(
                codegen,
                "value",
                *source_element,
                *target_element,
                writer,
            )?;
            writer.write(" }; return out }(); shape := ");
            super::generate_shape_for_data(*target_shape, codegen, Some("data"), writer)?;
            writer.write("; if ");
            writer.write(&codegen.rt_helper(&TENSOR_ELEMENT_COUNT)?);
            writer.write("(shape) != len(data) { ");
            if let Some(fallback) = recovery {
                writer.write("return ");
                generate_expr_for_go_type(codegen, fallback, target, writer)?;
            } else if loud {
                writer.write(&format!(
                    "var zero {tensor_go}; return zero, fmt.Errorf(\"matrix to tensor conversion failed\")"
                ));
            } else {
                writer.write(&crate::trap_form::conversion_fail(
                    codegen,
                    "matrix to tensor conversion failed",
                ));
            }
            writer.write(" }; return ");
            writer.write(&tensor_go);
            if loud {
                writer.write("{}.Strue(data, shape), nil }()");
            } else {
                writer.write("{}.Strue(data, shape) }()");
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(in crate::expr) fn matrix_shape_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "Go matrix conversion requires a literal rank-two shape".to_owned(),
        vec![DiagnosticArg::new("issue", "go_matrix_shape_unsupported")],
    )
}
pub(in crate::expr) fn generate_aggregate_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if generate_intervallum_conversio_expr(codegen, source, target, writer)? {
        return Ok(true);
    }
    if generate_matrix_conversio_expr(codegen, source, target, recovery, writer)? {
        return Ok(true);
    }
    if generate_collection_tensor_conversio_expr(codegen, source, target, recovery, writer)? {
        return Ok(true);
    }
    if generate_collection_conversio_expr(codegen, source, target, recovery, writer)? {
        return Ok(true);
    }
    generate_tensor_sparsa_conversio_expr(codegen, source, target, writer)
}

/// `intervallum<T>` conversion: materialize to a list or a 1-d tensor.
///
/// The source is an interval expression (literal or stored carrier); both
/// targets honor the interval's declared inclusivity through the Go
/// `rt.IntervallumIntervallum` carrier's `AdLista` method.
pub(in crate::expr) fn generate_intervallum_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(Type::Range(source_bound, _)) = normalized_source_type(source, codegen.types) else {
        return Ok(false);
    };
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);
    match target_ty {
        Type::Array(target_elem) => {
            write_intervallum_list_data(codegen, source, *source_bound, *target_elem, writer)?;
            Ok(true)
        }
        Type::Tensor(target_elem, target_shape) => {
            writer.write(&codegen.rt_helper(&TENSOR_TENSOR)?);
            writer.write("[");
            writer.write(&types::type_to_go(codegen, *target_elem)?);
            writer.write("]{}.Strue(");
            write_intervallum_list_data(codegen, source, *source_bound, *target_elem, writer)?;
            writer.write(", ");
            generate_shape_literal(*target_shape, codegen, writer)?;
            writer.write(")");
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The `AdLista` materialization of an interval source into `[]E`: the Go
/// closure shared by the list and tensor conversion arms.
pub(in crate::expr) fn write_intervallum_list_data(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_bound: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(func() []");
    writer.write(&types::type_to_go(codegen, target_elem)?);
    writer.write(" { src := (");
    generate_expr(codegen, source, writer)?;
    writer.write(").AdLista(); out := make([]");
    writer.write(&types::type_to_go(codegen, target_elem)?);
    writer.write(", len(src)); for i, value := range src { out[i] = ");
    generate_typed_value_conversion(codegen, "value", source_bound, target_elem, writer)?;
    writer.write(" }; return out })()");
    Ok(())
}

pub(in crate::expr) fn generate_bounded_list_to_padded_tensor(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    element: radix_types::TypeId,
    shape: radix_types::IndexId,
    capacity: radix_types::IndexId,
    fill: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bound = super::collection::literal_list_capacity(codegen, capacity)?;
    let element_go = types::type_to_go(codegen, element)?;
    let tensor_go = format!("{}[{element_go}]", codegen.rt_helper(&TENSOR_TENSOR)?);
    writer.write(&format!("func() {tensor_go} {{ src := "));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!("; data := make([]{element_go}, {bound})"));
    if let Some(fill) = fill {
        writer.write("; fill := ");
        super::generate_expr_for_go_type(codegen, fill, element, writer)?;
        writer.write("; for i := range data { data[i] = fill }");
    }
    writer.write("; copy(data, src); return ");
    writer.write(&tensor_go);
    writer.write("{}.Strue(data, ");
    super::generate_shape_literal(shape, codegen, writer)?;
    writer.write(") }()");
    Ok(())
}

/// Build the tensor `data` of `shape` through `Strue`. `Strue` traps when the
/// element count does not match the shape; under `⊥` the count is tested first
/// and the recovery tensor is returned instead.
pub(in crate::expr) fn write_tensor_strue(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    elem: radix_types::TypeId,
    shape: radix_types::IndexId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
    write_data: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let tensor_ty = format!(
        "{}[{}]",
        codegen.rt_helper(&TENSOR_TENSOR)?,
        types::type_to_go(codegen, elem)?
    );
    if recovery.is_none() && super::loud_error_exit(codegen, source)? {
        writer.write(&format!("func() ({tensor_ty}, error) {{ data := "));
        write_data(writer)?;
        writer.write("; shape := ");
        super::generate_shape_for_data(shape, codegen, Some("data"), writer)?;
        let count_helper = codegen.rt_helper(&TENSOR_ELEMENT_COUNT)?;
        writer.write(&format!(
            "; if expected := {count_helper}(shape); expected != len(data) {{ var zero {tensor_ty}; return zero, fmt.Errorf(\"tensor conversion expected %d elements, got %d\", expected, len(data)) }}; return {tensor_ty}{{}}.Strue(data, shape), nil }}()"
        ));
        return Ok(());
    }
    let needs_data = super::shape_needs_data(shape, codegen);
    let Some(recovery) = recovery else {
        if needs_data {
            writer.write(&format!("func() {tensor_ty} {{ data := "));
            write_data(writer)?;
            writer.write("; return ");
            writer.write(&tensor_ty);
            writer.write("{}.Strue(data, ");
            super::generate_shape_for_data(shape, codegen, Some("data"), writer)?;
            writer.write(") }()");
            return Ok(());
        }
        writer.write(&tensor_ty);
        writer.write("{}.Strue(");
        write_data(writer)?;
        writer.write(", ");
        generate_shape_literal(shape, codegen, writer)?;
        writer.write(")");
        return Ok(());
    };
    writer.write(&format!("func() {tensor_ty} {{ data := "));
    write_data(writer)?;
    writer.write("; shape := ");
    super::generate_shape_for_data(shape, codegen, Some("data"), writer)?;
    writer.write(&format!(
        "; if {}(shape) != len(data) {{ return ",
        codegen.rt_helper(&TENSOR_ELEMENT_COUNT)?
    ));
    generate_expr_for_go_type(codegen, recovery, target, writer)?;
    writer.write(&format!(
        " }}; return {tensor_ty}{{}}.Strue(data, shape) }}()"
    ));
    Ok(())
}

/// Emit a call to the `norma:tensor` `construct` bridge as the conversion its
/// body spells (`data ↦ tensor<T, Shape>`).
///
/// The provider module is compiler-consumed, so the single-file emit carries no
/// `tensor` package and the qualified call would name an undefined symbol. The
/// bridge's own body is the list conversion this backend already owns; the
/// declared `⇥ string` channel closes through the loud-exit form, which returns
/// the `(T, error)` pair the failable hoist unpacks.
///
/// Returns `false` (writing nothing) for any other call.
pub(in crate::expr) fn try_generate_tensor_construct_bridge(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    member: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if codegen.resolve_symbol(member) != "construct"
        || !is_tensor_provider_member(codegen, object, member)
    {
        return Ok(false);
    }
    let [arg] = args else {
        return Ok(false);
    };
    let Some(target) = expr.ty else {
        return Ok(false);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Tensor(..)
    ) {
        return Ok(false);
    }
    // The bridge is failable: the hoist emits it as a raw `(T, error)` pair, so
    // the conversion must leave through the error channel rather than trap.
    codegen.arm_loud_exit(&arg.expr);
    let emitted = match bounded_numeric_tensor_target(codegen, &arg.expr, target) {
        // A numeric bounded list (an array literal among them) normally takes
        // the padded conversion arm, which cannot leave through the error
        // channel; the bridge reports a short lista on that channel instead,
        // so its checked conversion is emitted directly. The bounded list's Go
        // carrier is the `[]E` slice itself and its element already matches
        // the tensor's, so the data is the argument as emitted.
        Some((element, shape)) => write_tensor_strue(
            codegen,
            &arg.expr,
            target,
            element,
            shape,
            None,
            writer,
            |writer| generate_expr(codegen, &arg.expr, writer),
        )
        .map(|()| true),
        None => generate_collection_tensor_conversio_expr(codegen, &arg.expr, target, None, writer),
    };
    let taken = codegen.disarm_loud_exit();
    if !emitted? {
        return Ok(false);
    }
    if !taken {
        return Err(CodegenError {
            message:
                "Go cannot return this tensor construction's failure through the error channel"
                    .to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "go_tensor_construct_bridge_error_channel",
            )],
        });
    }
    Ok(true)
}

/// Lower the thin tensor provider delegates to the corresponding carrier methods.
pub(in crate::expr) fn try_generate_tensor_value_bridge(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    member: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method = match codegen.resolve_symbol(member) {
        "sum" | "sum_f32" => capitalize(radix_intrinsics::IntrinsicId::Sum.canonical_key()),
        "flatten" => "Planata".to_owned(),
        _ => return Ok(false),
    };
    let [arg] = args else { return Ok(false) };
    if !is_tensor_provider_member(codegen, object, member)
        || !matches!(
            normalized_source_type(&arg.expr, codegen.types),
            Some(Type::Tensor(..))
        )
    {
        return Ok(false);
    }
    writer.write("(");
    generate_expr(codegen, &arg.expr, writer)?;
    writer.write(&format!(").{method}()"));
    Ok(true)
}

/// The tensor `(element, shape)` a numeric bounded list argument converts to
/// when its element already matches the target's: the pair the checked bridge
/// conversion needs, where the padded arm would swallow the ⇥ failure.
fn bounded_numeric_tensor_target(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> Option<(radix_types::TypeId, radix_types::IndexId)> {
    let Type::BoundedArray {
        element: source_elem,
        ..
    } = normalized_source_type(source, codegen.types)?
    else {
        return None;
    };
    let Type::Tensor(target_elem, target_shape) =
        normalize_receiver_type(codegen.types.get(target), codegen.types)
    else {
        return None;
    };
    if !codegen.types.equals(*source_elem, *target_elem)
        || !super::is_numeric_type(normalize_receiver_type(
            codegen.types.get(*source_elem),
            codegen.types,
        ))
    {
        return None;
    }
    Some((*target_elem, *target_shape))
}

/// Whether `object.member` names a member of the `norma:tensor` provider.
fn is_tensor_provider_member(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    member: radix_lexer::Symbol,
) -> bool {
    let HirExpressionKind::Path(module) = &object.kind else {
        return false;
    };
    if codegen.imported_function_sig(*module, member).is_none() {
        return false;
    }
    // The provider path, not the local binding name: an alias names the same
    // bridge, and a user module named `tensor` is not this provider.
    codegen
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Import(import)
                if !import.selective
                    && import.target.is_none()
                    && import.items.iter().any(|item| item.def_id == *module) =>
            {
                Some(import.path)
            }
            _ => None,
        })
        .is_some_and(|path| codegen.resolve_symbol(path) == "norma:tensor")
}

pub(in crate::expr) fn generate_collection_tensor_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = normalized_source_type(source, codegen.types) else {
        return Ok(false);
    };
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);

    match (source_ty, target_ty) {
        // Bounded literal sources share the dynamic list arms (7562d0cf1
        // gave array literals exact `list<T, magnitudo N>` bounds).
        (
            Type::BoundedArray {
                element: source_elem,
                capacity,
            },
            Type::Tensor(target_elem, target_shape),
        ) if codegen.types.equals(*source_elem, *target_elem)
            && super::is_numeric_type(normalize_receiver_type(
                codegen.types.get(*source_elem),
                codegen.types,
            )) =>
        {
            generate_bounded_list_to_padded_tensor(
                codegen,
                source,
                *target_elem,
                *target_shape,
                *capacity,
                recovery,
                writer,
            )?;
            Ok(true)
        }
        (
            Type::Array(source_elem)
            | Type::BoundedArray {
                element: source_elem,
                ..
            },
            Type::Tensor(target_elem, target_shape),
        ) => {
            write_tensor_strue(
                codegen,
                source,
                target,
                *target_elem,
                *target_shape,
                recovery,
                writer,
                |writer| {
                    if let HirExpressionKind::Array(elements) = &source.kind {
                        writer.write("[]");
                        writer.write(&types::type_to_go(codegen, *target_elem)?);
                        writer.write("{");
                        let mut wrote_any = false;
                        generate_flattened_tensor_literal(
                            codegen,
                            elements,
                            *target_elem,
                            writer,
                            &mut wrote_any,
                        )?;
                        writer.write("}");
                        Ok(())
                    } else {
                        generate_array_data_conversion(
                            codegen,
                            source,
                            *source_elem,
                            *target_elem,
                            writer,
                        )
                    }
                },
            )?;
            Ok(true)
        }
        (Type::Tensor(source_elem, _), Type::Array(target_elem)) => {
            generate_tensor_data_conversion(codegen, source, *source_elem, *target_elem, writer)?;
            Ok(true)
        }
        (Type::Tensor(source_elem, _), Type::Tensor(target_elem, target_shape)) => {
            write_tensor_strue(
                codegen,
                source,
                target,
                *target_elem,
                *target_shape,
                recovery,
                writer,
                |writer| {
                    generate_tensor_data_conversion(
                        codegen,
                        source,
                        *source_elem,
                        *target_elem,
                        writer,
                    )
                },
            )?;
            Ok(true)
        }
        (Type::Vector(source_elem, _), Type::Array(target_elem)) => {
            generate_vector_data_conversion(codegen, source, *source_elem, *target_elem, writer)?;
            Ok(true)
        }
        (Type::Vector(source_elem, _), Type::Vector(target_elem, width)) => {
            let Some(width_value) = types::literal_vector_width(codegen, *width) else {
                return Err(CodegenError {
                    message: "Go vector conversio requires a literal vector width".to_owned(),
                    args: Vec::new(),
                });
            };
            writer.write(&codegen.rt_helper(&VECTOR_FROM_LIST)?);
            writer.write("(");
            generate_vector_data_conversion(codegen, source, *source_elem, *target_elem, writer)?;
            writer.write(", ");
            writer.write(&width_value.to_string());
            writer.write(")");
            Ok(true)
        }
        // `list<T> ↦ vector<T, size N>`: construct the register carrier from the
        // list data with a runtime width check (compile-time width is enforced
        // by the semantic phase; the emitted helper traps on mismatch).
        (
            Type::Array(source_elem)
            | Type::BoundedArray {
                element: source_elem,
                ..
            },
            Type::Vector(target_elem, width),
        ) => {
            generate_vector_from_list_conversio(
                codegen,
                source,
                *source_elem,
                *target_elem,
                *width,
                writer,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(in crate::expr) fn generate_vector_data_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target_elem)?;
    writer.write("func() []");
    writer.write(&target_go);
    writer.write(" { src := (");
    generate_expr(codegen, source, writer)?;
    writer.write(").AdLista(); out := make([]");
    writer.write(&target_go);
    writer.write(", len(src)); for i, value := range src { out[i] = ");
    generate_typed_value_conversion(codegen, "value", source_elem, target_elem, writer)?;
    writer.write(" }; return out }()");
    Ok(())
}

/// `Type::Vector` sources have no direct Go slice carrier: materialize their
/// lanes through the runtime's value-copy accessor before element conversion.
pub(in crate::expr) fn generate_vector_from_list_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    width: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(width_value) = types::literal_vector_width(codegen, width) else {
        return Err(CodegenError {
            message: "Go vector conversio requires a literal vector width".to_owned(),
            args: Vec::new(),
        });
    };
    writer.write(&codegen.rt_helper(&VECTOR_FROM_LIST)?);
    writer.write("(");
    if let HirExpressionKind::Array(elements) = &source.kind {
        generate_typed_array_expr(codegen, target_elem, None, elements, writer)?;
    } else {
        generate_array_data_conversion(codegen, source, source_elem, target_elem, writer)?;
    }
    writer.write(", ");
    writer.write(&width_value.to_string());
    writer.write(")");
    Ok(())
}

/// Cross-collection and value→collection conversion (U2).
///
/// Covers the bridges the tensor/sparsa arms do not own: `list ↦ copia`
/// (dedupe), `copia ↦ list` (materialize), `tabula ↦ list<K>` / `↦ list<V>`
/// (keys or values projected from the target element type), `list ↔ cursor`
/// (same Go slice), and the value→collection extraction arms that the audit
/// flagged as missing (dynamic `[]any` / `map[string]any` roots convert
/// element-wise).
#[allow(clippy::match_same_arms)]
pub(in crate::expr) fn generate_collection_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = normalized_source_type(source, codegen.types) else {
        return Ok(false);
    };
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);

    // Target-native list door: a target-rooted or `ignotum` value entering
    // `list<T>` is walked with reflect and each element lands through the
    // matching scalar door. An element family without a door has no sound
    // extraction, so a rooted source fails closed by name.
    if let Type::Array(target_elem) = target_ty
        && (codegen.is_target_rooted(source)
            || matches!(source_ty, Type::Primitive(Primitive::Unknown)))
        && try_generate_target_list_door_conversio(codegen, source, *target_elem, writer)?
    {
        return Ok(true);
    }

    if matches!(
        source_ty,
        Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown)
    ) {
        return generate_dynamic_source_conversio(
            codegen, source, target, target_ty, recovery, writer,
        );
    }

    if has_dynamic_collection_members(source_ty, codegen.types)
        && matches!(
            (source_ty, target_ty),
            (Type::Array(_) | Type::BoundedArray { .. }, Type::Array(_))
                | (Type::Map(_, _), Type::Map(_, _))
        )
    {
        return generate_dynamic_source_conversio(
            codegen, source, target, target_ty, recovery, writer,
        );
    }

    match (source_ty, target_ty) {
        // list<T> → copia<T>: dedupe through the target element type.
        (
            Type::Array(source_elem)
            | Type::BoundedArray {
                element: source_elem,
                ..
            },
            Type::Set(target_elem),
        ) => {
            generate_list_to_set_conversio(codegen, source, *source_elem, *target_elem, writer)?;
            Ok(true)
        }
        // copia<T> → list<T>: materialize (unordered).
        (Type::Set(source_elem), Type::Array(target_elem)) => {
            generate_set_to_list_conversio(codegen, source, *source_elem, *target_elem, writer)?;
            Ok(true)
        }
        // tabula → list<K> / list<V>: keys or values projected from the
        // target element type (values win when the element matches both).
        (Type::Map(source_key, source_value), Type::Array(target_elem)) => {
            generate_map_to_list_conversio(
                codegen,
                source,
                *source_key,
                *source_value,
                *target_elem,
                writer,
            )?;
            Ok(true)
        }
        // Slice-to-slice conversions retain the original element-policy order.
        (
            Type::Array(source_elem)
            | Type::BoundedArray {
                element: source_elem,
                ..
            },
            Type::Array(target_elem),
        ) => generate_list_element_conversio(codegen, source, *source_elem, *target_elem, writer),
        // list<b8> (the byte buffer) → list<integer>: one pass, each byte
        // cast to the element type; the result does not alias the buffer.
        (
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. },
            Type::Array(target_elem),
        ) if matches!(
            normalize_receiver_type(codegen.types.get(*target_elem), codegen.types),
            Type::SizedNumeric(Primitive::Int, width)
                if !width.is_decimal() && !width.is_unbounded()
        ) =>
        {
            let elem_go = types::type_to_go(codegen, *target_elem)?;
            writer.write(&format!("func() []{elem_go} {{ src := "));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                "; out := make([]{elem_go}, len(src)); for i, value := range src {{ out[i] = {elem_go}(value) }}; return out }}()"
            ));
            Ok(true)
        }
        // `list<b8>` (the byte buffer) → `list<i8|u8, size N>`: the same
        // element cast, behind the bounded target's capacity check.
        (
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. },
            Type::BoundedArray {
                element: target_elem,
                capacity,
            },
        ) if matches!(
            normalize_receiver_type(codegen.types.get(*target_elem), codegen.types),
            Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::I8 | radix_types::NumericWidth::U8
            )
        ) =>
        {
            generate_bounded_byte_list_conversio(
                codegen,
                source,
                *target_elem,
                (target, *capacity),
                recovery,
                writer,
            )?;
            Ok(true)
        }
        // list<T> / list<T, magnitudo N> → list<U, magnitudo M>: a fresh
        // fixed-capacity target carrier is filled with typed zero before the
        // live prefix is copied into it; the conversion checks the prefix length.
        (
            Type::Array(source_elem)
            | Type::BoundedArray {
                element: source_elem,
                ..
            },
            Type::BoundedArray {
                element: target_elem,
                capacity,
            },
        ) => {
            generate_bounded_list_conversio(
                codegen,
                source,
                (*source_elem, *target_elem),
                (target, *capacity),
                recovery,
                writer,
            )?;
            Ok(true)
        }
        // list<T> ↔ cursor<T>: the same Go slice; no data movement.
        (Type::Array(_) | Type::BoundedArray { .. } | Type::Cursor(_), Type::Cursor(_))
        | (Type::Cursor(_), Type::Array(_) | Type::BoundedArray { .. }) => {
            generate_expr(codegen, source, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Convert a list's elements, or copy its prefix when the element types agree.
pub(in crate::expr) fn generate_list_element_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // An inf boundary takes precedence over widening, copying, and bit casts.
    if super::inf::is_inf_type(codegen, source_elem)
        != super::inf::is_inf_type(codegen, target_elem)
    {
        generate_array_data_conversion(codegen, source, source_elem, target_elem, writer)?;
        return Ok(true);
    }
    if source_elem != target_elem && lossless_integer_elements(codegen, source_elem, target_elem) {
        generate_array_data_conversion(codegen, source, source_elem, target_elem, writer)?;
        return Ok(true);
    }
    if source_elem == target_elem {
        let elem_go = types::type_to_go(codegen, target_elem)?;
        writer.write(&format!("append([]{elem_go}{{}}, "));
        generate_expr(codegen, source, writer)?;
        writer.write("...)");
        return Ok(true);
    }
    let source_element = normalize_receiver_type(codegen.types.get(source_elem), codegen.types);
    let target_element = normalize_receiver_type(codegen.types.get(target_elem), codegen.types);
    if matches!(
        target_element,
        Type::ModularWord(_) | Type::SaturatingWord(_)
    ) && (integer_source_signed(source_element).is_some()
        || matches!(
            source_element,
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        )
        || matches!(
            source_element,
            Type::Primitive(Primitive::Float | Primitive::Value | Primitive::Unknown)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
        ))
    {
        generate_array_data_conversion(codegen, source, source_elem, target_elem, writer)?;
        return Ok(true);
    }
    if bits_integer_conversio(codegen.types, source_elem, target_elem) {
        generate_array_data_conversion(codegen, source, source_elem, target_elem, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// A collection already holding dynamic members uses the same strict per-cell
/// extraction as a boxed collection; it never parses a float or text as int.
pub(crate) fn has_dynamic_collection_members(ty: &Type, types: &TypeTable) -> bool {
    let inner = match normalize_receiver_type(ty, types) {
        Type::Array(inner) | Type::BoundedArray { element: inner, .. } | Type::Map(_, inner) => {
            *inner
        }
        _ => return false,
    };
    matches!(
        normalize_receiver_type(types.get(inner), types),
        Type::Primitive(Primitive::Value)
    )
}

pub(in crate::expr) fn generate_dynamic_source_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // A `json` document lowers to a concrete `map[string]any`; the value
    // IIFEs may not type-assert over it ("not an interface" fails the Go
    // build), so the object root converts directly and list/set roots take
    // the failure arm.
    let concrete = matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::Json))
    );
    match target_ty {
        // value/json/ignotum → list<T> | cursor<T>: dynamic root extraction.
        Type::Array(target_elem) | Type::Cursor(target_elem) => {
            generate_valor_to_list_conversio(
                codegen,
                source,
                target,
                *target_elem,
                recovery,
                concrete,
                writer,
            )?;
            Ok(true)
        }
        // value/json/ignotum → copia<T>: dynamic root → set.
        Type::Set(target_elem) => {
            generate_valor_to_set_conversio(
                codegen,
                source,
                target,
                *target_elem,
                recovery,
                concrete,
                writer,
            )?;
            Ok(true)
        }
        // value/json/ignotum → tabula<K, V>: dynamic map → typed map.
        Type::Map(key_ty, value_ty) => {
            generate_valor_to_map_conversio(
                codegen,
                source,
                target,
                (*key_ty, *value_ty),
                recovery,
                concrete,
                writer,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(in crate::expr) fn generate_bounded_list_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    (source_elem, target_elem): (radix_types::TypeId, radix_types::TypeId),
    (target, capacity): (radix_types::TypeId, radix_types::IndexId),
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bound = super::collection::literal_list_capacity(codegen, capacity)?;
    let elem_go = types::type_to_go(codegen, target_elem)?;
    // WHY: the element comes from the normalized bounded arm, so a target that
    // names an alias (`type Pair = list<int, size 2>`) still has it.
    let zero = types::zero_value_to_go(codegen, target_elem)?;
    writer.write(&format!("func() []{elem_go} {{ v := "));
    if source_elem == target_elem {
        generate_expr(codegen, source, writer)?;
    } else if let Some(reinterpret) =
        super::bits_float_reinterpret(codegen.types, source_elem, target_elem)
    {
        writer.write(&format!("func() []{elem_go} {{ src := "));
        generate_expr(codegen, source, writer)?;
        writer.write(&format!("; out := make([]{elem_go}, len(src)); for i, value := range src {{ out[i] = math.{reinterpret}(value) }}; return out }}()"));
    } else {
        generate_array_data_conversion(codegen, source, source_elem, target_elem, writer)?;
    }
    writer.write(&format!("; if len(v) > {bound} {{ "));
    if let Some(recovery) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, recovery, target, writer)?;
    } else {
        writer.write(&crate::trap_form::conversion_fail(
            codegen,
            over_capacity_failure(codegen, target_elem),
        ));
    }
    writer.write(" }; ");
    writer.write(&format!("out := make([]{elem_go}, {bound}, {bound}); for i := range out {{ out[i] = {zero} }}; copy(out, v); return out[:len(v)] }}()"));
    Ok(())
}

/// The runner's shared over-capacity words for a bounded list target: the
/// byte-carrier failure for a `b8` element, the list failure otherwise.
fn over_capacity_failure(
    codegen: &GoCodegen<'_>,
    target_elem: radix_types::TypeId,
) -> &'static str {
    if matches!(
        normalize_receiver_type(codegen.types.get(target_elem), codegen.types),
        Type::Bits(BitsWidth::B8)
    ) {
        radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED
    } else {
        radix_runtime_contract::trap::text::LIST_TO_BOUNDED_FAILED
    }
}

/// `bytes|list<b8> → list<i8|u8, size N>`: one pass casting each byte to the
/// element carrier, then the bounded target's capacity check and typed
/// zero-filled carrier — the same shape as [`generate_bounded_list_conversio`],
/// whose element handoff needs a `b8` id the byte carrier does not carry.
pub(in crate::expr) fn generate_bounded_byte_list_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target_elem: radix_types::TypeId,
    (target, capacity): (radix_types::TypeId, radix_types::IndexId),
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bound = super::collection::literal_list_capacity(codegen, capacity)?;
    let elem_go = types::type_to_go(codegen, target_elem)?;
    let zero = types::zero_value_to_go(codegen, target_elem)?;
    writer.write(&format!("func() []{elem_go} {{ src := "));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        "; v := make([]{elem_go}, len(src)); for i, value := range src {{ v[i] = {elem_go}(value) }}; "
    ));
    writer.write(&format!("if len(v) > {bound} {{ "));
    if let Some(recovery) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, recovery, target, writer)?;
    } else {
        writer.write(&crate::trap_form::conversion_fail(
            codegen,
            over_capacity_failure(codegen, target_elem),
        ));
    }
    writer.write(" }; ");
    writer.write(&format!("out := make([]{elem_go}, {bound}, {bound}); for i := range out {{ out[i] = {zero} }}; copy(out, v); return out[:len(v)] }}()"));
    Ok(())
}

/// Opens a `value ↦ collection` closure that leaves a failed root or element
/// through the `error` result when the failable hoist armed the loud exit: the
/// conversion's own `value ...` panics are recovered into the returned error
/// (every other panic passes through). Returns whether the error form is on;
/// the caller closes it with [`write_valor_loud_close`].
pub(in crate::expr) fn write_valor_loud_open(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    go_ty: &str,
    writer: &mut CodeWriter,
) -> bool {
    if recovery.is_some() || !codegen.take_loud_exit(source) {
        return false;
    }
    codegen.note_trap_family();
    writer.write(&format!(
        "func() (res {go_ty}, err error) {{ defer func() {{ if r := recover(); r != nil {{ if s, ok := r.(string); ok && len(s) > 6 && s[:6] == \"value \" {{ err = fmt.Errorf(\"%s\", s) }} else if t, ok := r.(rt.FaberTrap); ok && !t.Abort && t.Class == rt.ExitConversion && len(t.Text) > 6 && t.Text[:6] == \"value \" {{ err = fmt.Errorf(\"%s\", t.Text) }} else {{ panic(r) }} }} }}(); return "
    ));
    true
}

/// Tail of [`write_valor_loud_open`]: the inner closure's value is the result.
pub(in crate::expr) fn write_valor_loud_close(loud: bool, writer: &mut CodeWriter) {
    if loud {
        writer.write(", nil }()");
    }
}

/// `value ↦ list<T>` / `value ↦ cursor<T>`: the dynamic root is either
/// already `[]T` (typed boxing) or a slice of another element type (a boxed
/// `[]int`, a json `[]any`); each element extracts through the target element
/// type. A root that is not a slice, or an element of the wrong shape, takes
/// the `⊥` recovery or panics, as the runner fails the conversion.
pub(in crate::expr) fn generate_valor_to_list_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    concrete: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target_elem)?;
    let loud = write_valor_loud_open(codegen, source, recovery, &format!("[]{target_go}"), writer);
    let result = generate_valor_to_list_conversio_body(
        codegen,
        source,
        target,
        target_elem,
        &target_go,
        recovery,
        concrete,
        writer,
    );
    write_valor_loud_close(loud, writer);
    result
}

/// The target-native list door: a target-rooted or `ignotum` value entering
/// `list<T>` is a reflect walk over its elements, each landing through the
/// element's scalar door inside `faberDoorList` (emitted once through
/// GoNeeds). The result is the ordinary Go slice carrier, so no further
/// wrapping is needed. `Ok(false)` leaves an `ignotum` source whose element
/// has no door to its own extraction route; a rooted source has no other road
/// and fails closed by name.
pub(in crate::expr) fn try_generate_target_list_door_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some((helper, _)) = crate::expr::target_list_element_door(codegen.types, target_elem)
    else {
        if codegen.is_target_rooted(source) {
            return Err(target_list_element_door_unsupported(codegen, target_elem));
        }
        return Ok(false);
    };
    let elem_go = types::type_to_go(codegen, target_elem)?;
    writer.write("faberDoorList(");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ", func(value any) {elem_go} {{ return {helper}(value) }})"
    ));
    Ok(true)
}

/// A target-native list whose element type has no scalar door: the door
/// cannot enforce a width and the reflect walk has no sound extraction, so the
/// conversion is refused by name instead of storing an untyped element.
pub(in crate::expr) fn target_list_element_door_unsupported(
    codegen: &GoCodegen<'_>,
    element: radix_types::TypeId,
) -> CodegenError {
    let spelling = types::type_to_go(codegen, element).unwrap_or_else(|_| {
        format!(
            "{:?}",
            normalize_receiver_type(codegen.types.get(element), codegen.types)
        )
    });
    CodegenError::not_yet(
        format!(
            "Go cannot transfer a target-native list into `{spelling}`; the element type has no scalar door"
        ),
        vec![
            DiagnosticArg::new("issue", "go_target_list_element_door_unsupported"),
            DiagnosticArg::new("element", spelling),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::expr) fn generate_valor_to_list_conversio_body(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    target_go: &str,
    recovery: Option<&HirExpression>,
    concrete: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() []");
    writer.write(target_go);
    writer.write(" { ");
    // A concrete `json` root is an object (`map[string]any`): the slice
    // extraction arms cannot run and the conversion fails as the runner
    // does for an object root.
    if concrete {
        writer.write("raw := ");
        generate_expr(codegen, source, writer)?;
        writer.write("; _ = raw; ");
        generate_valor_failure(codegen, target, recovery, writer, "value list required")?;
        writer.write(" }()");
        return Ok(());
    }
    writer.write(" var raw any = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; if v, ok := raw.([]");
    writer.write(target_go);
    writer.write("); ok { return v }; v, ok := raw.([]any); if !ok { rv := reflect.ValueOf(raw); if rv.Kind() != reflect.Slice { ");
    generate_valor_failure(codegen, target, recovery, writer, "value list required")?;
    writer.write(" }; v = make([]any, rv.Len()); for i := range v { v[i] = rv.Index(i).Interface() } }; out := make([]");
    writer.write(target_go);
    writer.write(", len(v)); for i, item := range v { ");
    let slot = ValorElementSlot {
        item: "item".to_owned(),
        dest: "out[i]".to_owned(),
        depth: 0,
    };
    generate_valor_list_element(codegen, target, target_elem, recovery, &slot, writer)?;
    writer.write(" }; return out }()");
    Ok(())
}

/// The failure arm of a `value ↦ list<T>` / `copia<T>` / `tabula<K, V>` IIFE:
/// the `⊥` recovery typed as the target collection, or the panic.
pub(in crate::expr) fn generate_valor_failure(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
    panic_message: &str,
) -> Result<(), CodegenError> {
    if let Some(fb) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, fb, target, writer)
    } else {
        // Every inner failure belongs to the outer collection conversion.
        let message = match normalize_receiver_type(codegen.types.get(target), codegen.types) {
            Type::Array(_) | Type::BoundedArray { .. } => "value to list conversion failed",
            Type::Map(_, _) => "value to map conversion failed",
            _ => panic_message,
        };
        generate_conversion_failure_result(codegen, None, writer, message)
    }
}

/// Where one `value ↦ list<T>` element is read from and stored to. `depth`
/// numbers the nested list levels so each level's inline names stay distinct.
pub(in crate::expr) struct ValorElementSlot {
    item: String,
    dest: String,
    depth: usize,
}

/// One element of `value ↦ list<T>`, stored into `slot.dest`. Text and boolean
/// elements must already be text and boolean, a genus element must already be
/// that genus, a numeric element parses from its display form (`json.Number`
/// is produced by the JSON decoder's `UseNumber` option, while integer
/// carriers can also widen into a float), and a list element extracts like the
/// root; a mismatch takes the list's failure arm.
pub(in crate::expr) fn generate_valor_list_element(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    slot: &ValorElementSlot,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    const MESSAGE: &str = "value list element conversion failed";
    let ValorElementSlot { item, dest, .. } = slot;
    let elem_ty = normalize_receiver_type(codegen.types.get(target_elem), codegen.types);
    if let Type::Array(inner_elem) = elem_ty {
        return generate_valor_nested_list_element(
            codegen,
            target,
            *inner_elem,
            recovery,
            slot,
            writer,
        );
    }
    if let Type::Map(key_ty, value_ty) = elem_ty {
        return generate_valor_map_element(
            codegen, target, *key_ty, *value_ty, recovery, slot, writer,
        );
    }
    if target_is_word(codegen, target_elem) {
        return generate_valor_word_element(codegen, target, target_elem, recovery, slot, writer);
    }
    if matches!(elem_ty, Type::Primitive(Primitive::Int)) {
        let convert = codegen.rt_helper(&VALOR_NUMERUS)?;
        writer.write(&format!("parsed, ok := {convert}({item}); if !ok {{ "));
        generate_valor_failure(codegen, target, recovery, writer, MESSAGE)?;
        writer.write(&format!(" }}; {dest} = parsed"));
        return Ok(());
    }
    // A sized numeric parses like its bare shape and lands through the Go
    // carrier of its width; `inf` stays out of the parse rows (its own arm
    // reads the exact integer).
    let parse = match elem_ty {
        Type::SizedNumeric(Primitive::Int, width) if !width.is_unbounded() => {
            Some(format!("strconv.Atoi(fmt.Sprint({item}))"))
        }
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(_, _) => Some(format!(
            "{}(fmt.Sprint({item}), 64)",
            codegen.rt_helper(&TEXT_PARSE_FLOAT)?
        )),
        _ => None,
    };
    if let Some(parse) = parse {
        let integer_only = matches!(elem_ty, Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() && !width.is_unbounded());
        let numeric_float = matches!(
            elem_ty,
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
        );
        if integer_only || numeric_float {
            writer.write(&format!("switch {item}.(type) {{ case "));
            writer.write(if integer_only {
                "int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, json.Number"
            } else {
                "int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, float32, float64, json.Number"
            });
            writer.write(": default: ");
            generate_valor_failure(codegen, target, recovery, writer, MESSAGE)?;
            writer.write(" }");
        }
        writer.write("; parsed, err := ");
        writer.write(&parse);
        writer.write("; if err != nil { ");
        generate_valor_failure(codegen, target, recovery, writer, MESSAGE)?;
        writer.write(" }");
        // WHY: `strconv.Atoi` yields Go's `int`, and a narrowing conversion
        // at the store would wrap (`uint8(300)` is 44). A parsed value outside
        // the cell width's inclusive range takes the same failure arm as a
        // parse error. The guards are computed against the `int` carrier, so
        // a bound it can never hold (`u64`'s max) is omitted instead of
        // emitting a constant that does not fit Go's `int`.
        if let Type::SizedNumeric(Primitive::Int, width) = elem_ty {
            let (lower, upper) = radix_types::NumericWidth::checked_integer_guards(
                radix_types::NumericWidth::I64,
                *width,
            );
            let guards: Vec<String> = lower
                .map(|lo| format!("parsed < {lo}"))
                .into_iter()
                .chain(upper.map(|hi| format!("parsed > {hi}")))
                .collect();
            if !guards.is_empty() {
                writer.write("; if ");
                writer.write(&guards.join(" || "));
                writer.write(" { ");
                generate_valor_failure(codegen, target, recovery, writer, MESSAGE)?;
                writer.write(" }");
            }
        }
        let stored = if matches!(elem_ty, Type::SizedNumeric(_, _) | Type::PolicyFloat(_, _)) {
            format!(
                "; {dest} = {}(parsed)",
                types::type_to_go(codegen, target_elem)?
            )
        } else {
            format!("; {dest} = parsed")
        };
        writer.write(&stored);
        return Ok(());
    }
    let asserted = match elem_ty {
        Type::Primitive(Primitive::String | Primitive::Ascii) => Some("string".to_owned()),
        Type::Primitive(Primitive::Bool) => Some("bool".to_owned()),
        _ if target_struct_def_id(target_elem, codegen).is_some() => {
            Some(types::type_to_go(codegen, target_elem)?)
        }
        _ => None,
    };
    if let Some(asserted) = asserted {
        writer.write(&format!("typed, ok := {item}.("));
        writer.write(&asserted);
        writer.write("); if !ok { ");
        generate_valor_failure(codegen, target, recovery, writer, MESSAGE)?;
        writer.write(&format!(" }}; {dest} = typed"));
        return Ok(());
    }
    // The item is untyped (`any`). It lands unmodified only when the target
    // Go carrier is that same dynamic `any` (`value`, `ignotum`, `nihil`, a
    // union), or lifts exactly into `inf`; every other unarmed element type
    // fails closed by name, because the runner refuses it or Go has no sound
    // extraction for it.
    let value = codegen.types.primitive(Primitive::Value);
    if super::inf::is_inf_type(codegen, target_elem) {
        writer.write(&format!("{dest} = "));
        return generate_typed_value_conversion(codegen, item, value, target_elem, writer);
    }
    if types::type_to_go(codegen, target_elem)? == types::type_to_go(codegen, value)? {
        writer.write(&format!("{dest} = {item}"));
        return Ok(());
    }
    Err(unsupported_valor_element(codegen, target_elem))
}

pub(in crate::expr) fn generate_valor_word_element(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    slot: &ValorElementSlot,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ValorElementSlot { item, dest, .. } = slot;
    let mut types = Vec::new();
    types.push(("int", true));
    types.extend([
        ("int8", true),
        ("int16", true),
        ("int32", true),
        ("int64", true),
    ]);
    types.extend([
        ("uint", false),
        ("uint8", false),
        ("uint16", false),
        ("uint32", false),
        ("uint64", false),
    ]);
    writer.write(&format!("switch v := {item}.(type) {{ "));
    for (go_type, signed) in types {
        writer.write(&format!("case {go_type}: {dest} = "));
        exact::generate_word_from_integer_value(codegen, "v", target_elem, signed, writer)?;
        writer.write("; ");
    }
    for (index, go_type) in ["float32", "float64"].into_iter().enumerate() {
        writer.write(&format!("case {go_type}: rounded{index} := math.Trunc(float64(v)); if math.IsNaN(rounded{index}) || math.IsInf(rounded{index}, 0) {{ "));
        generate_valor_failure(
            codegen,
            target,
            recovery,
            writer,
            "value list element conversion failed",
        )?;
        writer.write(&format!(" }}; {dest} = "));
        let shape = exact::shape_of_type_id(codegen, target_elem).ok_or_else(|| CodegenError {
            message: "word conversion target is not an integer word".to_owned(),
            args: Vec::new(),
        })?;
        write_policy_word_float_result(
            codegen,
            &format!("rounded{index}"),
            target_elem,
            shape,
            writer,
        )?;
        writer.write("; ");
    }
    writer.write("default: ");
    generate_valor_failure(
        codegen,
        target,
        recovery,
        writer,
        "value list element conversion failed",
    )?;
    writer.write(" }");
    Ok(())
}

/// A `list<list<T>>` element: the boxed item is already `[]T` or a slice of
/// another element type, and each of its elements extracts through `T` exactly
/// as the root's do. It stays inline in the root's IIFE, so a failure returns
/// the root's recovery.
pub(in crate::expr) fn generate_valor_nested_list_element(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    inner_elem: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    slot: &ValorElementSlot,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ValorElementSlot { item, dest, depth } = slot;
    let depth = depth + 1;
    let inner_go = types::type_to_go(codegen, inner_elem)?;
    let (nested, dynamic, rv, j, inner_item) = (
        format!("nested{depth}"),
        format!("v{depth}"),
        format!("rv{depth}"),
        format!("j{depth}"),
        format!("item{depth}"),
    );
    writer.write(&format!(
        "{nested}, ok := {item}.([]{inner_go}); if !ok {{ {dynamic}, ok := {item}.([]any); if !ok {{ {rv} := reflect.ValueOf({item}); if {rv}.Kind() != reflect.Slice {{ "
    ));
    generate_valor_failure(
        codegen,
        target,
        recovery,
        writer,
        "value list element conversion failed",
    )?;
    writer.write(&format!(
        " }}; {dynamic} = make([]any, {rv}.Len()); for {j} := range {dynamic} {{ {dynamic}[{j}] = {rv}.Index({j}).Interface() }} }}; {nested} = make([]{inner_go}, len({dynamic})); for {j}, {inner_item} := range {dynamic} {{ "
    ));
    let inner = ValorElementSlot {
        item: inner_item,
        dest: format!("{nested}[{j}]"),
        depth,
    };
    generate_valor_list_element(codegen, target, inner_elem, recovery, &inner, writer)?;
    writer.write(&format!(" }} }}; {dest} = {nested}"));
    Ok(())
}

/// A `tabula<K, V>` element behind a `value`: the item is either the typed
/// map already or a `map[string]any` json object. Keys and values extract
/// through the same rules as the root map conversion, so a value type the
/// element funnel refuses fails closed before any Go is written.
pub(in crate::expr) fn generate_valor_map_element(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    key_ty: radix_types::TypeId,
    value_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    slot: &ValorElementSlot,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    const MESSAGE: &str = "value list element conversion failed";
    reject_inf_key(codegen, key_ty)?;
    let ValorElementSlot { item, dest, depth } = slot;
    let depth = depth + 1;
    let key_go = types::map_key_type_to_go(codegen, key_ty)?;
    let value_go = types::type_to_go(codegen, value_ty)?;
    let text = codegen.types.primitive(Primitive::String);
    let (converted, dynamic, key, value, mapped) = (
        format!("converted{depth}"),
        format!("dynamic{depth}"),
        format!("key{depth}"),
        format!("value{depth}"),
        format!("mapped{depth}"),
    );
    writer.write(&format!(
        "{converted}, ok := {item}.(map[{key_go}]{value_go}); if !ok {{ {dynamic}, ok := {item}.(map[string]any); if !ok {{ "
    ));
    generate_valor_failure(codegen, target, recovery, writer, MESSAGE)?;
    writer.write(&format!(
        " }}; {converted} = make(map[{key_go}]{value_go}, len({dynamic})); for {key}, {value} := range {dynamic} {{ "
    ));
    writer.write(&format!("var {mapped} {value_go}; "));
    let value_slot = ValorElementSlot {
        item: value.clone(),
        dest: mapped.clone(),
        depth,
    };
    generate_valor_list_element(codegen, target, value_ty, recovery, &value_slot, writer)?;
    writer.write(&format!("; {converted}["));
    generate_typed_value_conversion(codegen, &key, text, key_ty, writer)?;
    writer.write(&format!("] = {mapped} }} }}; {dest} = {converted}"));
    Ok(())
}

/// `value ↦ copia<T>`: the dynamic root is already a set, a typed list, or an
/// `[]any` json array; elements dedupe through the target element type. Any
/// other root takes the `⊥` recovery or panics.
pub(in crate::expr) fn generate_valor_to_set_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    concrete: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    reject_inf_key(codegen, target_elem)?;
    let target_go = types::type_to_go(codegen, target_elem)?;
    writer.write("func() map[");
    writer.write(&target_go);
    writer.write("]struct{} { ");
    // A concrete `json` root is an object; the set/list extraction arms
    // cannot run and the conversion fails as the runner does.
    if concrete {
        writer.write("raw := ");
        generate_expr(codegen, source, writer)?;
        writer.write("; _ = raw; ");
        generate_valor_failure(codegen, target, recovery, writer, "value set/list required")?;
        writer.write(" }()");
        return Ok(());
    }
    let clear_record_key = super::super::is_non_empty_record(codegen, target_elem);
    writer.write(" raw := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; if v, ok := raw.(map[");
    writer.write(&target_go);
    writer.write("]struct{}); ok { return v }; out := make(map[");
    writer.write(&target_go);
    writer.write("]struct{}); switch v := raw.(type) { case []");
    writer.write(&target_go);
    writer.write(": for _, item := range v { out[");
    if clear_record_key {
        super::super::write_record_key_clear(&target_go, "item", writer);
    } else {
        writer.write("item");
    }
    writer.write("] = struct{}{} }; case []any: for _, item := range v { var key ");
    writer.write(&target_go);
    writer.write("; ");
    let slot = ValorElementSlot {
        item: "item".to_owned(),
        dest: "key".to_owned(),
        depth: 0,
    };
    generate_valor_list_element(codegen, target, target_elem, recovery, &slot, writer)?;
    writer.write("; out[");
    if clear_record_key {
        super::super::write_record_key_clear(&target_go, "key", writer);
    } else {
        writer.write("key");
    }
    writer.write("] = struct{}{} } default: ");
    generate_valor_failure(codegen, target, recovery, writer, "value set/list required")?;
    writer.write(" }; return out }()");
    Ok(())
}

/// `value ↦ tabula<K, V>`: the dynamic root is either already `map[K]V` or a
/// `map[string]any` json object; keys and values convert to the target types.
/// Any other root takes the `⊥` recovery or panics.
pub(in crate::expr) fn generate_valor_to_map_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    (key_ty, value_ty): (radix_types::TypeId, radix_types::TypeId),
    recovery: Option<&HirExpression>,
    concrete: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    reject_inf_key(codegen, key_ty)?;
    let key_go = types::type_to_go(codegen, key_ty)?;
    let value_go = types::type_to_go(codegen, value_ty)?;
    let text = codegen.types.primitive(Primitive::String);
    let loud = write_valor_loud_open(
        codegen,
        source,
        recovery,
        &format!("map[{key_go}]{value_go}"),
        writer,
    );
    writer.write("func() map[");
    writer.write(&key_go);
    writer.write("]");
    writer.write(&value_go);
    writer.write(if concrete {
        " { raw := "
    } else {
        " { var raw any = "
    });
    generate_expr(codegen, source, writer)?;
    writer.write("; ");
    // A concrete `json` root already IS the `map[string]any` object; no
    // assertion compiles over it, so the elementwise loop reads it directly.
    let root = if concrete { "raw" } else { "m" };
    if !concrete {
        writer.write("if m, ok := raw.(map[");
        writer.write(&key_go);
        writer.write("]");
        writer.write(&value_go);
        writer.write("); ok { return m }; m, ok := raw.(map[string]any); if !ok { ");
        generate_valor_failure(codegen, target, recovery, writer, "value map required")?;
        writer.write(" }; ");
    }
    writer.write("out := make(map[");
    writer.write(&key_go);
    writer.write("]");
    writer.write(&value_go);
    writer.write(&format!(
        ", len({root})); for k, item := range {root} {{ var mapped "
    ));
    writer.write(&value_go);
    writer.write("; ");
    let slot = ValorElementSlot {
        item: "item".to_owned(),
        dest: "mapped".to_owned(),
        depth: 0,
    };
    generate_valor_list_element(codegen, target, value_ty, recovery, &slot, writer)?;
    writer.write("; out[");
    generate_typed_value_conversion(codegen, "k", text, key_ty, writer)?;
    writer.write("] = mapped }; return out }()");
    write_valor_loud_close(loud, writer);
    Ok(())
}

/// `list<T> ↦ copia<T>`: dedupe through the target element type.
pub(in crate::expr) fn generate_list_to_set_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // An `inf` element is a Go map key by its decimal string (`rt.InfKey`),
    // so equal values dedupe whatever their allocation.
    let inf_key = super::is_inf_key(codegen, target_elem);
    let optional_key = super::optional_key_go(codegen, target_elem)?;
    let target_go = types::map_key_type_to_go(codegen, target_elem)?;
    writer.write("func() map[");
    writer.write(&target_go);
    writer.write("]struct{} { out := make(map[");
    writer.write(&target_go);
    writer.write("]struct{}); for _, item := range ");
    generate_expr(codegen, source, writer)?;
    writer.write(" { out[");
    if inf_key {
        writer.write(&format!("{}(", codegen.rt_helper(&INF_KEY)?));
    }
    if let Some(key_go) = &optional_key {
        let mut ptr = CodeWriter::new();
        generate_typed_value_conversion(codegen, "item", source_elem, target_elem, &mut ptr)?;
        let ptr_go = types::type_to_go(codegen, target_elem)?;
        writer.write(&super::optional_key_wrap(key_go, &ptr_go, &ptr.finish()));
    } else if super::super::is_non_empty_record(codegen, target_elem) {
        let mut rec = CodeWriter::new();
        generate_typed_value_conversion(codegen, "item", source_elem, target_elem, &mut rec)?;
        super::super::write_record_key_clear(&target_go, &rec.finish(), writer);
    } else {
        generate_typed_value_conversion(codegen, "item", source_elem, target_elem, writer)?;
    }
    if inf_key {
        writer.write(")");
    }
    writer.write("] = struct{}{} }; return out }()");
    Ok(())
}

/// `copia<T> ↦ list<T>`: materialize (unordered) through the target element
/// type.
pub(in crate::expr) fn generate_set_to_list_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target_elem)?;
    // An `inf` element is stored as its decimal-string key; read it back.
    let item = if super::is_inf_key(codegen, source_elem) {
        format!("{}(item)", codegen.rt_helper(&INF_FROM_KEY)?)
    } else if let Some(key_go) = super::optional_key_go(codegen, source_elem)? {
        let ptr_go = types::type_to_go(codegen, source_elem)?;
        format!(
            "{}(item)",
            super::optional_key_unwrap_func(&key_go, &ptr_go)
        )
    } else {
        "item".to_owned()
    };
    writer.write("func() []");
    writer.write(&target_go);
    writer.write(" { src := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; out := make([]");
    writer.write(&target_go);
    writer.write(", 0, len(src)); for item := range src { out = append(out, ");
    generate_typed_value_conversion(codegen, &item, source_elem, target_elem, writer)?;
    writer.write(") }; return out }()");
    Ok(())
}

/// `tabula ↦ list<K>` / `tabula ↦ list<V>`: project keys when the target
/// element type matches the key type, otherwise values (the semantic phase
/// admits only these two shapes).
pub(in crate::expr) fn generate_map_to_list_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_key: radix_types::TypeId,
    source_value: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target_elem)?;
    let value_go = types::type_to_go(codegen, source_value)?;
    let project_values = target_go == value_go;
    // An `inf` key is stored as its decimal string; read it back.
    let key = if super::is_inf_key(codegen, source_key) {
        format!("{}(key)", codegen.rt_helper(&INF_FROM_KEY)?)
    } else {
        "key".to_owned()
    };
    writer.write("func() []");
    writer.write(&target_go);
    writer.write(" { out := make([]");
    writer.write(&target_go);
    writer.write(", 0, len(");
    generate_expr(codegen, source, writer)?;
    writer.write(")); for ");
    if project_values {
        writer.write("_, item := range ");
    } else {
        writer.write("key := range ");
    }
    generate_expr(codegen, source, writer)?;
    writer.write(" { out = append(out, ");
    if project_values {
        generate_typed_value_conversion(codegen, "item", source_value, target_elem, writer)?;
    } else {
        generate_typed_value_conversion(codegen, &key, source_key, target_elem, writer)?;
    }
    writer.write(") }; return out }()");
    Ok(())
}

/// Both element types are integers and every source value fits the target.
pub(in crate::expr) fn lossless_integer_elements(
    codegen: &GoCodegen<'_>,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
) -> bool {
    match (
        radix_types::numeric_width::numerus_integer_width(codegen.types, source_elem),
        radix_types::numeric_width::numerus_integer_width(codegen.types, target_elem),
    ) {
        (Some(from), Some(to)) => {
            !radix_types::NumericWidth::is_checked_integer_conversio(from, to)
        }
        _ => false,
    }
}

pub(in crate::expr) fn generate_array_data_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target_elem)?;
    writer.write("func() []");
    writer.write(&target_go);
    writer.write(" { src := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; out := make([]");
    writer.write(&target_go);
    writer.write(", len(src)); for i, value := range src { ");
    if is_dynamic_value_source(codegen, source_elem) {
        // The element funnel carries the `⊥`-less failure arm (a panic), so
        // the recovery type is unused here.
        let slot = ValorElementSlot {
            item: "value".to_owned(),
            dest: "out[i]".to_owned(),
            depth: 0,
        };
        generate_valor_list_element(codegen, target_elem, target_elem, None, &slot, writer)?;
    } else {
        writer.write("out[i] = ");
        generate_typed_value_conversion(codegen, "value", source_elem, target_elem, writer)?;
    }
    writer.write(" }; return out }()");
    Ok(())
}

pub(in crate::expr) fn generate_flattened_tensor_literal(
    codegen: &GoCodegen<'_>,
    elements: &[HirArrayElement],
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
    wrote_any: &mut bool,
) -> Result<(), CodegenError> {
    for element in elements {
        let HirArrayElement::Expr(expr) = element else {
            return Err(CodegenError::not_yet(
                "Go tensor conversio does not support spread elements in nested list literals"
                    .to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_tensor_literal_spread_unsupported",
                )],
            ));
        };
        if let HirExpressionKind::Array(nested) = &expr.kind {
            generate_flattened_tensor_literal(codegen, nested, target_elem, writer, wrote_any)?;
            continue;
        }
        if *wrote_any {
            writer.write(", ");
        }
        generate_expr_for_go_type(codegen, expr, target_elem, writer)?;
        *wrote_any = true;
    }
    Ok(())
}

pub(in crate::expr) fn generate_tensor_data_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    source_elem: radix_types::TypeId,
    target_elem: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target_elem)?;
    writer.write("func() []");
    writer.write(&target_go);
    writer.write(" { src := (");
    generate_expr(codegen, source, writer)?;
    writer.write(").Planata(); out := make([]");
    writer.write(&target_go);
    writer.write(", len(src)); for i, value := range src { out[i] = ");
    generate_typed_value_conversion(codegen, "value", source_elem, target_elem, writer)?;
    writer.write(" }; return out }()");
    Ok(())
}
