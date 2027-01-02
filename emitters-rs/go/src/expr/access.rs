//! Member and index lowering for Go expressions.
//!
//! Faber fields are source-language names, while generated Go fields must be
//! exported when structs cross helper boundaries. This file owns that naming
//! bridge, the special `self` path used while emitting struct methods, and the
//! places where map and dynamic `ignotum` access intentionally use Go runtime
//! checks instead of pretending the value has a static shape.
//!
//! TARGET COMPROMISES
//! ==================
//! - Struct field access capitalizes source names to match generated exported
//!   Go fields.
//! - `length`/`longitudo` lower to `len` for arrays and `len([]rune(..))` for
//!   `text` (Unicode scalar count, not UTF-8 bytes).
//! - `text` indexing walks runes and **traps** (panic) on scalar out-of-bounds
//!   for plain access (G2); use `accipe` for optional.
//! - Dynamic `ignotum` member access only succeeds for `map[string]any` and
//!   otherwise returns `nil`.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::hygiene;
use radix_codegen_shared::runtime_api::{
    MATRIX_FROM_LIST, MATRIX_INDEX_RANGE, MATRIX_INDEX_VALUE, MATRIX_SELECT, VECTOR_FROM_LIST,
    VECTOR_VECTOR,
};
use radix_types::TypeId;

const SCOPE: u32 = 0;

pub(crate) fn generate_field_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let field_name = codegen.resolve_symbol(field);
    if let HirExpressionKind::Path(def_id) = object.kind {
        if codegen.is_time_sleep(def_id, field) {
            return super::call::write_time_sleep(codegen, writer);
        }
        if let Some(shim) = codegen.console_write(def_id, field) {
            super::call::write_console_write(shim, writer);
            return Ok(());
        }
        if let Some(value) = codegen.imported_constant(def_id, field) {
            // An imported module constant folds to its literal: the single-file
            // Go emit has no provider-module namespace to qualify it with.
            match value {
                crate::ImportedConst::Int(v) => writer.write(&v.to_string()),
                crate::ImportedConst::Float(v) => writer.write(&go_float_literal(*v)),
                crate::ImportedConst::Bool(v) => writer.write(if *v { "true" } else { "false" }),
                crate::ImportedConst::Text(v) => writer.write(&go_source_text_literal(v)),
            }
            return Ok(());
        }
        if let Some(init) = codegen.imported_static_field(def_id, field) {
            // A static read through an imported genus is the field's
            // initializer: the provider module is not part of this emit.
            return generate_expr(codegen, init, writer);
        }
        if let Some(var) = codegen.static_field_var(def_id, field) {
            // A static field is declared once per type as a package-level
            // variable; the type-qualified read names it.
            writer.write(var);
            return Ok(());
        }
        if codegen.is_struct_def(def_id) {
            // A struct definition path inside its own methods names the Go
            // receiver, not a package-level value.
            writer.write("self.");
            writer.write(&capitalize(field_name));
            return Ok(());
        }
        if codegen.is_error_binding(def_id)
            && codegen.error_nominal_binding_ty(def_id).is_none()
            && field_name == "nuntius"
        {
            writer.write(codegen.resolve_def(def_id));
            writer.write(".Error()");
            return Ok(());
        }
    }
    // A module-qualified static read `module.Type.field`; a field of a field of
    // a genus value (`a.h.marks`) is an ordinary nested field read, not this.
    if let HirExpressionKind::Field(module, type_name) = &object.kind
        && matches!(&module.kind, HirExpressionKind::Path(_))
        && !module.ty.is_some_and(|ty| {
            is_genus_value_type(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                codegen.types,
            )
        })
    {
        generate_expr(codegen, module, writer)?;
        writer.write(".");
        writer.write(&crate::decl::static_field_var_name(
            codegen.resolve_symbol(*type_name),
            field_name,
        ));
        return Ok(());
    }
    let object_ty = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
    if let Some(Type::Vector(element, width)) = object_ty
        && (1..=4).contains(&field_name.len())
        && let Some(width @ 1..=4) = types::literal_vector_width(codegen, *width)
        && let Some(lanes) = field_name
            .chars()
            .map(|c| "xyzw".find(c))
            .collect::<Option<Vec<_>>>()
    {
        if lanes.iter().any(|&lane| lane >= width as usize) {
            return Err(not_yet("vector coordinate exceeds source width"));
        }
        if let [lane] = lanes.as_slice() {
            writer.write("(");
            generate_narrowed_use_expr(codegen, object, writer)?;
            writer.write(&format!(").ReadAt({lane})"));
        } else {
            // Capture once, including for repeated coordinates.
            let elem = types::type_to_go(codegen, *element)?;
            let vector = codegen.rt_helper(&VECTOR_VECTOR)?;
            let from_list = codegen.rt_helper(&VECTOR_FROM_LIST)?;
            writer.write(&format!("func() {vector}[{elem}] {{ __vector := "));
            generate_narrowed_use_expr(codegen, object, writer)?;
            writer.write(&format!("; return {from_list}([]{elem}{{"));
            for lane in &lanes {
                writer.write(&format!("__vector.ReadAt({lane}),"));
            }
            writer.write(&format!("}}, {}) }}()", lanes.len()));
        }
        return Ok(());
    }
    // WHY: `length` is the English field alias the reader surface may carry, so
    // this pair stays a field-name comparison, not an `IntrinsicId` method key.
    if matches!(field_name, "length" | "longitudo")
        && matches!(
            object_ty,
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::Primitive(Primitive::String))
        )
    {
        // WHY: text length is the Unicode scalar count on every target; `len`
        // of a Go string is its UTF-8 byte count. Agrees with the method form.
        let is_textus = matches!(object_ty, Some(Type::Primitive(Primitive::String)));
        writer.write(if is_textus { "len([]rune(" } else { "len(" });
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(if is_textus { "))" } else { ")" });
        return Ok(());
    }
    if let Some(Type::Map(_, value_ty)) = object_ty {
        return write_map_member_expr(codegen, object, field_name, *value_ty, expr.ty, writer);
    }
    if codegen.is_target_rooted(object) {
        // A target-rooted member read is verbatim Go: the alias's own member
        // spelling, never a capitalized Faber field name.
        generate_expr(codegen, object, writer)?;
        writer.write(".");
        writer.write(field_name);
        return Ok(());
    }
    if matches!(object_ty, Some(Type::Primitive(Primitive::Unknown))) {
        // In a module with target imports every dynamic member access is
        // target-rooted: a chain that is not cannot be statically checked and
        // is refused by name instead of the nil-returning map arm.
        if codegen.has_target_imports() {
            return Err(CodegenError {
                message: format!(
                    "member `{field_name}` on a dynamic value is not rooted at a target-native import"
                ),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "go_target_value_untyped_member",
                )],
            });
        }
        // Dynamic member access is deliberately narrow: only string-keyed
        // dynamic maps participate, and all other runtime values produce nil.
        writer.write("func() any { if m, ok := ");
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(".(map[string]any); ok { return m[");
        writer.write(&format!("{field_name:?}"));
        writer.write("] }; return nil }()");
        return Ok(());
    }
    if let Some(enum_def) = enum_def_of(object.ty, codegen)
        && codegen.commune_field(enum_def, field)
    {
        return generate_commune_field_expr(codegen, expr, object, enum_def, field, writer);
    }
    if super::union_dispatch::try_generate_union_field_read(codegen, expr, object, field, writer)? {
        return Ok(());
    }
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(".");
    writer.write(&capitalize(field_name));
    Ok(())
}

fn enum_def_of(ty: Option<TypeId>, codegen: &GoCodegen<'_>) -> Option<radix_hir::DefId> {
    let mut ty = ty?;
    loop {
        match codegen.types.get(ty) {
            Type::Enum(def_id) => return Some(*def_id),
            Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => ty = *inner,
            _ => return None,
        }
    }
}

/// Shared union fields are not a single Go place. Type-switch every variant
/// struct so `e.message` reads the commune payload without a mirror method.
fn generate_commune_field_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    enum_def: radix_hir::DefId,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(ret_ty) = expr.ty else {
        return Err(CodegenError {
            message: "Go commune field emission is missing a field type".to_owned(),
            args: Vec::new(),
        });
    };
    let variants = codegen.enum_variants(enum_def);
    if variants.is_empty() {
        return Err(CodegenError {
            message: "Go commune field emission is missing enum variant metadata".to_owned(),
            args: Vec::new(),
        });
    }
    writer.write("func() ");
    writer.write(&crate::types::type_to_go(codegen, ret_ty)?);
    writer.write(" { switch __radixCommune := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(".(type) {");
    for (index, variant) in variants.iter().enumerate() {
        writer.write(if index == 0 { " case " } else { "; case " });
        writer.write(codegen.resolve_def(*variant));
        writer.write(": return __radixCommune.");
        writer.write(&capitalize(codegen.resolve_symbol(field)));
    }
    writer.write(&format!(
        "; default: {} }} }}()",
        crate::trap_form::fail(codegen, "shared field")
    ));
    Ok(())
}

pub(super) fn generate_index_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A position is a machine integer; an `inf` index would be `int(*big.Int)`
    // (the runner rejects it as well). Only a map takes an `inf` key.
    if super::inf::is_inf_expr(codegen, index)
        && !matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Map(_, _))
        )
    {
        return Err(super::inf_not_yet("indexing by an `inf`"));
    }
    if matches!(
        object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Primitive(Primitive::String) | Type::BoundedString { .. })
    ) {
        return generate_textus_index_expr(codegen, object, index, writer);
    }

    if matches!(
        object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. })
    ) {
        return generate_ascii_index_expr(codegen, object, index, writer);
    }

    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
        && matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::BoundedAscii { .. })
        )
    {
        return write_text_window_call(
            codegen,
            object,
            "",
            start,
            end,
            step.as_deref(),
            *kind,
            writer,
        );
    }

    if let HirExpressionKind::Range {
        start, end, kind, ..
    } = &index.kind
        && matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. })
        )
    {
        return generate_octeti_window_expr(codegen, object, start, end, *kind, writer);
    }

    if let Some(Type::Map(_, value_ty)) = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        if map_lookup_returns_optional(expr.ty, codegen) {
            return generate_map_optional_lookup_expr(codegen, object, index, *value_ty, writer);
        }
        // G2 plain tabula: comma-ok + panic on missing key (not zero-value).
        return generate_map_trap_lookup_expr(codegen, object, index, *value_ty, expr.ty, writer);
    }

    if let Some(
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. },
    ) = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        && let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &index.kind
    {
        return generate_lista_window_expr(
            codegen,
            object,
            *element,
            start,
            end,
            step.as_deref(),
            *kind,
            writer,
        );
    }

    if matches!(
        object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. })
    ) {
        return generate_array_index_expr(codegen, object, index, writer);
    }

    // A tuple is the `[]any` carrier: a read asserts the element's declared
    // type back so the value is usable as that type (E-DEC-GO2).
    if let Some(Type::Tuple(parts)) = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        return generate_tuple_index_expr(codegen, expr, object, index, parts, writer);
    }

    // Matrix bracket access uses the carrier's checked row-major coordinate
    // read, or a typed projection of its coordinate/range selection.
    if matches!(
        object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Matrix(_, _))
    ) {
        return generate_matrix_index_expr(codegen, expr, object, index, writer);
    }

    // Tensor bracket sugar: `tensor[index]` yields `T` or traps (like a list
    // index) through the carrier's `ReadAt`; the optional `*T` read is the
    // `.accipe(...)` method form. Scalar indices are wrapped in a rank-1
    // index list; array-literal indices (rank-N) are passed through.
    if matches!(
        object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Tensor(_, _))
    ) {
        return generate_tensor_index_expr(codegen, object, index, writer);
    }

    if object_is_vector(codegen, object)
        && let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &index.kind
    {
        let Some(Type::Vector(element, width)) = expr
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        else {
            return Err(not_yet("vector range requires a vector result"));
        };
        let Some(width) = super::types::literal_vector_width(codegen, *width) else {
            return Err(not_yet("vector range requires a literal result width"));
        };
        let literal = |expr: &HirExpression| match expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => Some(value),
            _ => None,
        };
        let (Some(start), Some(end), Some(step)) = (
            literal(start),
            literal(end),
            step.as_deref().map_or(Some(1), literal),
        ) else {
            return Err(not_yet("vector range requires literal bounds"));
        };
        let end = if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
            end.checked_add(1)
        } else {
            Some(end)
        };
        let Some(end) = end.filter(|end| *end >= start && step > 0) else {
            return Err(not_yet("invalid vector range"));
        };
        let Some(Type::Vector(_, source_width)) = object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        else {
            return Err(not_yet("vector range requires a vector source"));
        };
        let Some(source_width) = super::types::literal_vector_width(codegen, *source_width) else {
            return Err(not_yet("vector range requires a literal source width"));
        };
        if end > u64::from(source_width) || (end - start).div_ceil(step) != u64::from(width) {
            return Err(not_yet("invalid vector range width"));
        }
        let elem = types::type_to_go(codegen, *element)?;
        let vector = codegen.rt_helper(&VECTOR_VECTOR)?;
        let from_list = codegen.rt_helper(&VECTOR_FROM_LIST)?;
        writer.write(&format!("func() {vector}[{elem}] {{ __vector := "));
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(&format!("; _ = __vector; return {from_list}([]{elem}{{"));
        let mut lane = start;
        while lane < end {
            writer.write(&format!("__vector.ReadAt({lane}),"));
            let Some(next) = lane.checked_add(step) else {
                break;
            };
            lane = next;
        }
        writer.write(&format!("}}, {width}) }}()"));
        return Ok(());
    }

    // A vector lane read traps outside `0 ≼ i < N` through the carrier.
    if object_is_vector(codegen, object) {
        writer.write("(");
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(").ReadAt(int(");
        generate_expr(codegen, index, writer)?;
        writer.write("))");
        return Ok(());
    }

    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("[");
    generate_expr(codegen, index, writer)?;
    writer.write("]");
    Ok(())
}

/// Read a matrix cell or lower a matrix coordinate/range selection.
fn generate_matrix_index_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Array(axes) = &index.kind else {
        return Err(matrix_index_unsupported(
            "matrix index must contain two axes",
        ));
    };
    if axes.len() != 2 {
        return Err(matrix_index_unsupported(
            "matrix index must contain two axes",
        ));
    }
    let mut ranges = 0;
    let mut axis_exprs = Vec::with_capacity(2);
    for axis in axes {
        let HirArrayElement::Expr(axis) = axis else {
            return Err(not_yet("matrix index spread is unsupported"));
        };
        if matches!(axis.kind, HirExpressionKind::Range { .. }) {
            ranges += 1;
        }
        axis_exprs.push(axis);
    }
    if ranges == 0 {
        writer.write("(");
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(").ReadAt(");
        emit_tensor_index_list(codegen, index, axes, writer)?;
        writer.write(")");
        return Ok(());
    }

    let result = expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
    let (result_go, projection) = match result {
        Some(Type::Vector(element, width)) => {
            let Some(width) = super::types::literal_vector_width(codegen, *width) else {
                return Err(not_yet(
                    "matrix range result requires a literal vector width",
                ));
            };
            (
                format!(
                    "{}[{}]",
                    codegen.rt_helper(&VECTOR_VECTOR)?,
                    super::types::type_to_go(codegen, *element)?
                ),
                Some(width),
            )
        }
        Some(Type::Matrix(element, _)) => (
            format!(
                "{}[{}]",
                codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX)?,
                super::types::type_to_go(codegen, *element)?
            ),
            None,
        ),
        _ => {
            return Err(not_yet("matrix range has an unsupported result type"));
        }
    };
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { selected := ");
    writer.write(&codegen.rt_helper(&MATRIX_SELECT)?);
    writer.write("(");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(", ");
    emit_matrix_axis_index(codegen, axis_exprs[0], writer)?;
    writer.write(", ");
    emit_matrix_axis_index(codegen, axis_exprs[1], writer)?;
    writer.write("); return ");
    if let Some(width) = projection {
        writer.write(&codegen.rt_helper(&VECTOR_FROM_LIST)?);
        writer.write("(selected.Data, ");
        writer.write(&width.to_string());
        writer.write(")");
    } else {
        writer.write(&codegen.rt_helper(&MATRIX_FROM_LIST)?);
        writer.write("(selected.Data, selected.Rows, selected.Cols)");
    }
    writer.write(" }()");
    Ok(())
}

fn emit_matrix_axis_index(
    codegen: &GoCodegen<'_>,
    axis: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &axis.kind {
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => {
            if step.is_some() {
                return Err(not_yet("stepped matrix ranges are unsupported"));
            }
            writer.write(&codegen.rt_helper(&MATRIX_INDEX_RANGE)?);
            writer.write("(int(");
            generate_expr(codegen, start, writer)?;
            writer.write("), int(");
            generate_expr(codegen, end, writer)?;
            writer.write("), ");
            writer.write(if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
                "true)"
            } else {
                "false)"
            });
        }
        _ => {
            writer.write(&codegen.rt_helper(&MATRIX_INDEX_VALUE)?);
            writer.write("(int(");
            generate_expr(codegen, axis, writer)?;
            writer.write("))");
        }
    }
    Ok(())
}

/// A valid feature this crate has not implemented yet.
fn not_yet(message: &str) -> CodegenError {
    CodegenError::not_yet(
        message.to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_matrix_index_unsupported",
        )],
    )
}

fn matrix_index_unsupported(message: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_matrix_index_unsupported",
        )],
    }
}

/// Read a tensor cell, wrapping scalar indices in the rank-one index carrier.
fn generate_tensor_index_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_tensor_range_index(index) {
        return generate_tensor_range_index_expr(codegen, object, index, writer);
    }
    writer.write("(");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(").ReadAt(");
    emit_tensor_bracket_index(codegen, index, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether a tensor bracket index is the range form of a slice: a single
/// `Intervallum` or an all-`Expr` array holding at least one `Intervallum`.
fn is_tensor_range_index(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => {
            elements
                .iter()
                .all(|element| matches!(element, HirArrayElement::Expr(_)))
                && elements.iter().any(|element| {
                    matches!(
                        element,
                        HirArrayElement::Expr(element)
                            if matches!(element.kind, HirExpressionKind::Range { ..})
                    )
                })
        }
        _ => false,
    }
}

/// `t[a ‥ b, k, …]`: the carrier's `IndexSliceNd` over one slot per axis. A
/// range slot keeps its axis (start, end, step, inclusive); an index slot
/// names one position and drops the axis. The result is a fresh tensor.
fn generate_tensor_range_index_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let slots: Vec<&HirExpression> = match &index.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .filter_map(|element| match element {
                HirArrayElement::Expr(expr) => Some(expr),
                _ => None,
            })
            .collect(),
        _ => vec![index],
    };
    let mut starts = CodeWriter::new();
    let mut ends = CodeWriter::new();
    let mut steps = CodeWriter::new();
    let mut keeps = Vec::with_capacity(slots.len());
    let mut inclusives = Vec::with_capacity(slots.len());
    for (position, slot) in slots.iter().enumerate() {
        if position > 0 {
            for list in [&mut starts, &mut ends, &mut steps] {
                list.write(", ");
            }
        }
        match &slot.kind {
            HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                ..
            } => {
                write_tensor_slot_int(codegen, start, &mut starts)?;
                write_tensor_slot_int(codegen, end, &mut ends)?;
                match step {
                    Some(step) => write_tensor_slot_int(codegen, step, &mut steps)?,
                    None => steps.write("1"),
                }
                keeps.push("true");
                inclusives.push(if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
                    "true"
                } else {
                    "false"
                });
            }
            _ => {
                write_tensor_slot_int(codegen, slot, &mut starts)?;
                write_tensor_slot_int(codegen, slot, &mut ends)?;
                steps.write("1");
                keeps.push("false");
                inclusives.push("true");
            }
        }
    }
    writer.write("(");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(").IndexSliceNd([]int{");
    writer.write(&starts.finish());
    writer.write("}, []int{");
    writer.write(&ends.finish());
    writer.write("}, []int{");
    writer.write(&steps.finish());
    writer.write(&format!(
        "}}, []bool{{{}}}, []bool{{{}}})",
        keeps.join(", "),
        inclusives.join(", ")
    ));
    Ok(())
}

fn write_tensor_slot_int(
    codegen: &GoCodegen<'_>,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("int(");
    generate_expr(codegen, operand, writer)?;
    writer.write(")");
    Ok(())
}

/// Read a tuple element and assert its declared Go type from the `[]any` carrier.
fn generate_tuple_index_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
    parts: &[TypeId],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let part = match index.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(i)) => {
            usize::try_from(i).ok().and_then(|i| parts.get(i).copied())
        }
        _ => expr.ty,
    };
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("[");
    generate_expr(codegen, index, writer)?;
    writer.write("]");
    if let Some(go_ty) = part
        .map(|part| super::show::tuple_part_go_type(codegen, part))
        .transpose()?
        .flatten()
    {
        writer.write(".(");
        writer.write(&go_ty);
        writer.write(")");
    }
    Ok(())
}

/// Whether `object` is a vector, or an optional vector read after a null
/// assertion or narrowing.
pub(super) fn object_is_vector(codegen: &GoCodegen<'_>, object: &HirExpression) -> bool {
    let Some(ty) = object.ty else {
        return false;
    };
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Vector(_, _) => true,
        Type::Option(inner) => matches!(
            normalize_receiver_type(codegen.types.get(*inner), codegen.types),
            Type::Vector(_, _)
        ),
        _ => false,
    }
}

/// `list[lo‥hi]` is a fully-in-bounds copy of the range, with an optional
/// positive `step`; out-of-range or backward bounds trap like the Rust carrier.
/// A bounded list `list<T, magnitudo N>` shares the slice carrier, so the same window
/// applies to it (the capacity is a construction fact, not a bound here).
/// The copy keeps value semantics, so the receiver, bounds and step are each
/// bound once before the guard and the loop.
#[allow(clippy::too_many_arguments)]
fn generate_lista_window_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    element: TypeId,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: radix_hir::HirRangeKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_go = types::type_to_go(codegen, element)?;
    writer.write("func() []");
    writer.write(&element_go);
    writer.write(" { __xs := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; __start := ");
    generate_expr(codegen, start, writer)?;
    writer.write("; __end := ");
    generate_expr(codegen, end, writer)?;
    writer.write("; __d := ");
    if let Some(step) = step {
        writer.write("int(");
        generate_expr(codegen, step, writer)?;
        writer.write(")");
    } else {
        writer.write("1");
    }
    let range_step = crate::trap_form::fail(codegen, "interval step must be positive");
    let window = crate::trap_form::fail_raw(
        codegen,
        r#"fmt.Sprintf("list range %d‥%d outside 0‥%d", __start, __end, len(__xs))"#,
    );
    writer.write(&format!("; if __d <= 0 {{ {range_step} }}"));
    let negative = crate::trap_form::fail(codegen, "expected non-negative integer index");
    writer.write(&format!("; if __start < 0 || __end < 0 {{ {negative} }}"));
    if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
        let inclusive_window = crate::trap_form::fail_raw(
            codegen,
            r#"fmt.Sprintf("list range %d‥%d outside 0‥%d", __start, uint64(__end) + 1, len(__xs))"#,
        );
        let maximum_window = crate::trap_form::fail_raw(
            codegen,
            r#"fmt.Sprintf("list range %d‥18446744073709551616 outside 0‥%d", __start, len(__xs))"#,
        );
        writer.write(&format!(
            "; if uint64(__end) == ^uint64(0) {{ {maximum_window} }}; if uint64(__start) > uint64(len(__xs)) || uint64(__end) >= uint64(len(__xs)) {{ {inclusive_window} }}"
        ));
    } else {
        writer.write(&format!(
            "; if uint64(__start) > uint64(len(__xs)) || uint64(__end) > uint64(len(__xs)) {{ {window} }}"
        ));
    }
    writer.write("; __s := int(__start); __e := int(__end)");
    if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
        writer.write("; __e++");
    }
    let window = crate::trap_form::fail_raw(
        codegen,
        r#"fmt.Sprintf("list range %d‥%d outside 0‥%d", __s, __e, len(__xs))"#,
    );
    writer.write(&format!(
        "; if __s > __e || __e > len(__xs) {{ {window} }}; __out := make([]",
    ));
    writer.write(&element_go);
    writer.write(
        ", 0, (__e-__s+__d-1)/__d); for __i := __s; __i < __e; __i += __d { __out = append(__out, __xs[__i]) }; return __out }()",
    );
    Ok(())
}

fn generate_array_index_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Plain list: bounds-checked index trap.
    writer.write("func() ");
    if let Some(elem_ty) = object.ty.and_then(|ty| {
        match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
            Type::Array(e)
            | Type::BoundedArray { element: e, .. }
            | Type::RangedArray { element: e, .. } => Some(*e),
            _ => None,
        }
    }) {
        writer.write(&types::type_to_go(codegen, elem_ty)?);
    } else {
        writer.write("any");
    }
    writer.write(" { __xs := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; __i := ");
    write_window_int(codegen, index, writer)?;
    let trap = crate::trap_form::fail(codegen, "array index out of bounds");
    writer.write(&format!(
        "; if __i < 0 || __i >= len(__xs) {{ {trap} }}; return __xs[__i] }}()",
    ));
    Ok(())
}

/// `bytes[lo‥hi]` is a fully-in-bounds copy of the byte window (the shape
/// `bytes[i‥i+1] ↦ ascii` and `↦ W via be` read, D10.6). Out of range
/// traps like the Rust carrier; the copy keeps value semantics.
fn generate_octeti_window_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    kind: radix_hir::HirRangeKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() []byte { __xs := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("; __s := int(");
    generate_expr(codegen, start, writer)?;
    writer.write("); __e := int(");
    generate_expr(codegen, end, writer)?;
    writer.write(")");
    if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
        writer.write(" + 1");
    }
    let trap = crate::trap_form::fail(
        codegen,
        radix_runtime_contract::trap::text::BYTES_INDEX_TRAP,
    );
    writer.write(&format!(
        "; if __s < 0 || __s > __e || __e > len(__xs) {{ {trap} }}; return append([]byte(nil), __xs[__s:__e]...) }}()"
    ));
    Ok(())
}

/// Emit the index operand of a tensor bracket read/write.
///
/// `rt.TensorTensor`'s `Accipe`/`Ponde` accept an index slice
/// (`[]int`/`[]uint32`/…) and read it in the runtime; a scalar bracket index is sugar for a rank-1
/// index list.
pub(super) fn emit_tensor_bracket_index(
    codegen: &GoCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Array(elements) = &index.kind {
        return emit_tensor_index_list(codegen, index, elements, writer);
    }
    writer.write("[]int{int(");
    generate_expr(codegen, index, writer)?;
    writer.write(")}");
    Ok(())
}

/// Emit a rank-N tensor index list as `[]int{..}`. A component whose Go type is
/// not `int` (a sized lane coordinate such as `int32`) is converted with
/// `int(..)`, since a Go slice literal does not convert its elements. A list
/// with a spread or inference hole keeps the ordinary array-literal emission.
pub(super) fn emit_tensor_index_list(
    codegen: &GoCodegen<'_>,
    index: &HirExpression,
    elements: &[radix_hir::HirArrayElement],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut components = Vec::with_capacity(elements.len());
    for element in elements {
        let radix_hir::HirArrayElement::Expr(expr) = element else {
            return generate_expr(codegen, index, writer);
        };
        components.push(expr);
    }
    writer.write("[]int{");
    for (i, expr) in components.into_iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        let is_int = match expr.ty {
            Some(ty) => types::type_to_go(codegen, ty)? == "int",
            None => false,
        };
        if is_int {
            generate_expr(codegen, expr, writer)?;
        } else {
            writer.write("int(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
        }
    }
    writer.write("}");
    Ok(())
}

/// Plain map index traps when the key is absent (G2 access policy).
fn generate_map_trap_lookup_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    key: &HirExpression,
    value_ty: radix_types::TypeId,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let asserted_ty = asserted_map_value_type(value_ty, result_ty, codegen);
    let value_go_ty = types::type_to_go(codegen, asserted_ty.unwrap_or(value_ty))?;
    writer.write("func() ");
    writer.write(&value_go_ty);
    writer.write(" { v, ok := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("[");
    super::generate_map_key_expr(
        codegen,
        key,
        map_key_type(object, codegen).unwrap_or(key.ty.unwrap_or(value_ty)),
        writer,
    )?;
    let trap = crate::trap_form::fail(codegen, "map missing key");
    writer.write(&format!("]; if !ok {{ {trap} }}; return v"));
    if asserted_ty.is_some() {
        writer.write(".(");
        writer.write(&value_go_ty);
        writer.write(")");
    }
    writer.write(" }()");
    Ok(())
}

/// TARGET: Go map index returns the zero value when a key is absent. Optional
/// Faber lookups must use comma-ok and lower to `*V` so `nihil` stays distinct.
pub(super) fn generate_map_optional_lookup_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    key: &HirExpression,
    value_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let value_go_ty = types::type_to_go(codegen, value_ty)?;
    // need cb2b9c47: an optional value is already a Go pointer; the read
    // returns it as is, so a present none and an absent key are both nil.
    // The dynamic value already holds `none` as nil, so it is returned as is
    // too: a `*any` would be read back as a pointer, never as its content.
    let value_is_optional = optional_read_shape(codegen, value_ty).0 == "func() "
        || matches!(
            normalize_receiver_type(codegen.types.get(value_ty), codegen.types),
            Type::Primitive(Primitive::Value | Primitive::Unknown)
        );
    writer.write(if value_is_optional {
        "func() "
    } else {
        "func() *"
    });
    writer.write(&value_go_ty);
    writer.write(" { v, ok := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("[");
    super::generate_map_key_expr(
        codegen,
        key,
        map_key_type(object, codegen).unwrap_or(key.ty.unwrap_or(value_ty)),
        writer,
    )?;
    writer.write(if value_is_optional {
        "]; if !ok { return nil }; return v }()"
    } else {
        "]; if !ok { return nil }; return &v }()"
    });
    Ok(())
}

fn map_key_type(object: &HirExpression, codegen: &GoCodegen<'_>) -> Option<radix_types::TypeId> {
    object.ty.and_then(
        |ty| match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
            Type::Map(key, _) => Some(*key),
            _ => None,
        },
    )
}

fn map_lookup_returns_optional(
    result_ty: Option<radix_types::TypeId>,
    codegen: &GoCodegen<'_>,
) -> bool {
    result_ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Option(_)
        )
    })
}

/// Emit `rt.TrapTextWindow(<text>, start, end, step, inclusive)`: `text[start‥end]` by
/// Unicode character, dying outside `0‥len` like the MIR runner.
#[allow(clippy::too_many_arguments)]
fn write_text_window_call(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    text_suffix: &str,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: radix_hir::HirRangeKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::TRAP_TEXT_WINDOW)?);
    writer.write("(");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(text_suffix);
    writer.write(", ");
    write_window_int(codegen, start, writer)?;
    writer.write(", ");
    write_window_int(codegen, end, writer)?;
    writer.write(", ");
    if let Some(step) = step {
        write_window_int(codegen, step, writer)?;
    } else {
        writer.write("1");
    }
    writer.write(if matches!(kind, radix_hir::HirRangeKind::Inclusive) {
        ", true)"
    } else {
        ", false)"
    });
    Ok(())
}

pub(super) fn write_window_int(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if super::inf::uses_big_int(codegen, expr) {
        writer.write(&format!(
            "int({}(",
            codegen.rt_store_helper(
                &radix_codegen_shared::runtime_api::INF_STORE_I,
                &super::exact::carrier_exit_site()
            )?
        ));
        super::inf::write_operand(codegen, expr, writer)?;
        writer.write(", int64(-int(^uint(0) >> 1) - 1), int64(int(^uint(0) >> 1)), \"int\", \"text window\", \"\"))");
    } else {
        writer.write("int(");
        generate_expr(codegen, expr, writer)?;
        writer.write(")");
    }
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn generate_textus_index_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Go strings index bytes. Faber `text` indexing is expressed through
    // runes here so common Unicode scalar values do not split into bytes.
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        // WHY: a range must lie fully inside the text or the program dies
        // (the MIR runner's law); the runtime helper owns the check and the
        // failure text, so the emitted source is one call.
        write_text_window_call(
            codegen,
            object,
            "",
            start,
            end,
            step.as_deref(),
            *kind,
            writer,
        )?;
    } else {
        // WHY: a text scalar index yields one Unicode scalar (`char` / Go `rune`).
        // Negative and out-of-range indices have distinct trap diagnostics.
        let g = hygiene::RUNES;
        let n = codegen.temp_name('n', SCOPE);
        writer.write(&format!("func() rune {{ {g} := []rune("));
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(&format!("); {n} := "));
        generate_expr(codegen, index, writer)?;
        let negative = crate::trap_form::fail(codegen, "expected non-negative integer index");
        let trap = crate::trap_form::fail(codegen, "text index out of bounds");
        writer.write(&format!(
            "; if {n} < 0 {{ {negative} }}; if uint64({n}) >= uint64(len({g})) {{ {trap} }}; return {g}[int({n})] }}()"
        ));
    }
    Ok(())
}

/// Emit a scalar index on an `ascii` value in Go.
///
/// WHY: `ascii` is guaranteed single-byte-per-character, so direct byte
/// indexing is O(1) and zero-allocation. The byte value is the Unicode
/// scalar for all ASCII characters (0x00–0x7F). OOB panics.
#[allow(clippy::many_single_char_names)]
fn generate_ascii_index_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        // ASCII carriers are Go strings too, so the shared text-window helper
        // can check bounds by character without an extra conversion method.
        write_text_window_call(
            codegen,
            object,
            "",
            start,
            end,
            step.as_deref(),
            *kind,
            writer,
        )?;
    } else {
        // WHY: ascii scalar index returns `littera` (D10.3), a Go `rune`.
        // ascii is guaranteed ASCII, so every byte is one scalar; OOB
        // panics. GC-001 U4: fixed scratch name (IIFE-scoped, no collision).
        let b = "faberIdx".to_owned();
        let n = codegen.temp_name('n', SCOPE + 1);
        writer.write(&format!("func() rune {{ {b} := []byte("));
        generate_narrowed_use_expr(codegen, object, writer)?;
        writer.write(&format!("); {n} := int("));
        generate_expr(codegen, index, writer)?;
        let trap = crate::trap_form::fail(codegen, "ascii index trap");
        writer.write(&format!(
            "); if {n} < 0 || {n} >= len({b}) {{ {trap} }}; return rune({b}[{n}]) }}()"
        ));
    }
    Ok(())
}

pub(super) fn write_map_member_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    field_name: &str,
    value_ty: radix_types::TypeId,
    _result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Dot-like map member access is sugar for a string key. G2: trap on miss.
    let value_go_ty = types::type_to_go(codegen, value_ty)?;
    writer.write("func() ");
    writer.write(&value_go_ty);
    writer.write(" { v, ok := ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("[");
    writer.write(&format!("{field_name:?}"));
    let trap = crate::trap_form::fail(codegen, "map missing key");
    writer.write(&format!("]; if !ok {{ {trap} }}; return v }}()"));
    Ok(())
}

pub(super) fn asserted_map_value_type(
    value_ty: radix_types::TypeId,
    result_ty: Option<radix_types::TypeId>,
    codegen: &GoCodegen<'_>,
) -> Option<radix_types::TypeId> {
    if !matches!(
        normalize_receiver_type(codegen.types.get(value_ty), codegen.types),
        Type::Primitive(Primitive::Unknown)
    ) {
        return None;
    }

    result_ty.filter(|ty| {
        !matches!(
            normalize_receiver_type(codegen.types.get(*ty), codegen.types),
            Type::Primitive(Primitive::Unknown | Primitive::None) | Type::Option(_)
        )
    })
}
