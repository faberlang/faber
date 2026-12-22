//! Collection and aggregate expression lowering for the Go backend.
//!
//! This module owns expression forms whose Go representation depends on both
//! the HIR shape and the resolved Faber type: structs, tuples, arrays, and
//! maps. The code generator writes Go expressions directly, so the contracts
//! here are deliberately conservative:
//! known aggregate types are emitted with their target shape, spread support is
//! lowered only where Go can model it cleanly, and missing semantic type data
//! remains visible instead of being guessed late in codegen.
//!
//! TARGET CONTRACTS
//! ================
//! - Struct fields are emitted as exported Go field names and `sponte` fields
//!   are wrapped as pointers at construction time.
//! - Tuples are represented as `[]any` because Go has no tuple value type.
//! - Array spread lowers through an immediately invoked function that appends
//!   elements in source order.
//! - Object spread is not merged into Go struct or map literals here; a spread
//!   entry fails closed (map literals report
//!   `go_map_literal_object_spread_unsupported`) rather than being skipped or
//!   claiming partial merge semantics.
//! - Ident and string object keys are emitted as string keys for maps; computed
//!   keys keep their expression form.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirObjectKey;

pub(super) fn generate_struct_expr(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    ty: Option<radix_types::TypeId>,
    fields: &[(radix_lexer::Symbol, HirExpression)],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A genus is carried as `*T`, so the construction is `&T{...}`.
    let type_name = if codegen.is_size_phantom_struct(def_id) {
        let ty = ty.ok_or_else(|| {
            CodegenError::not_yet("missing generic class type".to_owned(), Vec::new())
        })?;
        if !matches!(codegen.types.get(ty), Type::Applied(_, _)) {
            return Err(CodegenError::not_yet(
                "missing generic class type".to_owned(),
                Vec::new(),
            ));
        }
        types::type_to_go(codegen, ty)?
    } else {
        format!("*{}", codegen.resolve_def(def_id))
    };
    // A generic genus instantiated at concrete arguments emits its field
    // defaults at those arguments.
    codegen.with_applied_subst(def_id, ty, || {
        with_creo_hook(codegen, def_id, &type_name, writer, |writer| {
            generate_struct_literal_expr(codegen, def_id, &type_name, fields, writer)
        })
    })
}

/// Emit a genus construction, running the genus's `creo` hook on the
/// freshly allocated value when it declares one. The literal evaluates
/// first, then `Creo` runs on the pointer temporary, whose value is the
/// expression's result.
pub(super) fn with_creo_hook(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    type_name: &str,
    writer: &mut CodeWriter,
    literal: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if !codegen.struct_has_creo_hook(def_id) {
        return literal(writer);
    }
    writer.write("func() ");
    writer.write(type_name);
    writer.write(" { creoSelf := ");
    literal(writer)?;
    writer.write("; creoSelf.Creo(); return creoSelf }()");
    Ok(())
}

fn generate_struct_literal_expr(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    type_name: &str,
    fields: &[(radix_lexer::Symbol, HirExpression)],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("&");
    writer.write(type_name.strip_prefix('*').unwrap_or(type_name));
    writer.write("{");
    let mut wrote_any = false;
    for (name, value) in fields {
        if wrote_any {
            writer.write(", ");
        }
        writer.write(&capitalize(codegen.resolve_symbol(*name)));
        writer.write(": ");
        if let Some(field_ty) = codegen.struct_field_type(def_id, *name) {
            // WHY: Faber `sponte` fields are nullable declaration slots; Go
            // represents that optionality as a pointer to the concrete field type.
            if codegen.struct_field_is_sponte(def_id, *name) {
                generate_option_wrapped_expr(codegen, value, field_ty, writer)?;
            } else {
                generate_expr_for_go_type(codegen, value, field_ty, writer)?;
            }
        } else {
            generate_expr(codegen, value, writer)?;
        }
        wrote_any = true;
    }

    if let Some(field_order) = codegen.struct_fields(def_id) {
        for field in field_order {
            if fields.iter().any(|(name, _)| name == field) {
                continue;
            }
            let Some(default) = codegen.struct_field_default(def_id, *field) else {
                continue;
            };
            let Some(field_ty) = codegen.struct_field_type(def_id, *field) else {
                continue;
            };
            if wrote_any {
                writer.write(", ");
            }
            writer.write(&capitalize(codegen.resolve_symbol(*field)));
            writer.write(": ");
            if codegen.struct_field_is_sponte(def_id, *field) {
                generate_option_wrapped_expr(codegen, default, field_ty, writer)?;
            } else {
                generate_expr_for_go_type(codegen, default, field_ty, writer)?;
            }
            wrote_any = true;
        }
    }
    writer.write("}");
    Ok(())
}

/// Go spellings a tuple part converts to explicitly when it is boxed: an
/// untyped constant (`4`) would otherwise box as `int` and miss the read's
/// assertion at the declared part type.
const GO_SCALARS: &[&str] = &[
    "int", "int8", "int16", "int32", "int64", "uint", "uint8", "uint16", "uint32", "uint64",
    "uintptr", "float32", "float64", "bool", "string", "rune", "byte",
];

/// A tuple is the `[]any` carrier (Go has no tuple value type; fork F1). Each
/// element boxes at the tuple's declared part type, not at the type of its
/// untyped expression, so the element read can assert that type back.
pub(super) fn generate_tuple_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    elements: &[HirExpression],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let parts = match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Tuple(parts)) if parts.len() == elements.len() => Some(parts.as_slice()),
        _ => None,
    };
    writer.write("[]any{");
    for (idx, element) in elements.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        match parts {
            Some(parts) => generate_tuple_element(codegen, element, parts[idx], writer)?,
            None => generate_expr(codegen, element, writer)?,
        }
    }
    writer.write("}");
    Ok(())
}

fn generate_tuple_element(
    codegen: &GoCodegen<'_>,
    element: &HirExpression,
    part: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(go_ty) = super::show::tuple_part_go_type(codegen, part)? else {
        return generate_expr(codegen, element, writer);
    };
    let option = matches!(
        normalize_receiver_type(codegen.types.get(part), codegen.types),
        Type::Option(_)
    );
    if GO_SCALARS.contains(&go_ty.as_str()) {
        writer.write(&go_ty);
        writer.write("(");
    } else if option {
        writer.write("(");
        writer.write(&go_ty);
        writer.write(")(");
    } else {
        return generate_expr_for_go_type(codegen, element, part, writer);
    }
    generate_expr_for_go_type(codegen, element, part, writer)?;
    writer.write(")");
    Ok(())
}

/// Panic message of a bounded list literal wider than its capacity.
const BOUNDED_LITERAL_OVERFLOW: &str = "bounded collection literal exceeds capacity";

/// Panic message of a push onto a full bounded list (the runner's law,
/// `radix-mir-interpreter` `bounded collection push at capacity`).
pub(crate) const BOUNDED_PUSH_AT_CAPACITY: &str = "bounded collection push at capacity";

/// Literal capacity of a bounded list, or the decline for a capacity Go
/// cannot see at the emission site (a `magnitudo` parameter).
pub(crate) fn literal_list_capacity(
    codegen: &GoCodegen<'_>,
    capacity: radix_types::IndexId,
) -> Result<u64, CodegenError> {
    match codegen.types.get_index(capacity) {
        radix_types::IndexExpr::Literal(n) => Ok(*n),
        _ => Err(CodegenError::not_yet(
            "Go bounded list needs a literal capacity at this site".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_bounded_list_capacity_unsupported",
            )],
        )),
    }
}

/// Element type and literal capacity of a list-shaped literal type; the
/// capacity is `Some` only for a bounded list.
pub(super) fn list_literal_shape(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> Result<(Option<radix_types::TypeId>, Option<u64>), CodegenError> {
    let Some(ty) = ty else {
        return Ok((None, None));
    };
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Array(elem) => Ok((Some(*elem), None)),
        Type::BoundedArray { element, capacity } => Ok((
            Some(*element),
            Some(literal_list_capacity(codegen, *capacity)?),
        )),
        _ => Ok((None, None)),
    }
}

/// A literal with more elements than its bound: the construction traps.
fn write_overflowing_literal(codegen: &GoCodegen<'_>, writer: &mut CodeWriter, elem_go_ty: &str) {
    writer.write(&format!(
        "func() []{elem_go_ty} {{ {} }}()",
        crate::trap_form::fail(codegen, BOUNDED_LITERAL_OVERFLOW)
    ));
}

/// `if len(<acc>) > N { panic(..) }; ` inside a spread literal's IIFE.
fn write_literal_bound_check(codegen: &GoCodegen<'_>, writer: &mut CodeWriter, bound: Option<u64>) {
    if let Some(bound) = bound {
        writer.write(&format!(
            "if len(acc) > {bound} {{ {} }}; ",
            crate::trap_form::fail(codegen, BOUNDED_LITERAL_OVERFLOW)
        ));
    }
}

pub(super) fn generate_array_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    elements: &[HirArrayElement],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Infer(_)))
    {
        return Err(shape_hole_error());
    }
    let (elem, bound) = list_literal_shape(codegen, expr.ty)?;
    if let (Some(elem), Some(bound)) = (elem, bound) {
        return generate_typed_array_expr(codegen, elem, Some(bound), elements, writer);
    }
    let elem_ty = match elem {
        Some(elem) => types::type_to_go(codegen, elem)?,
        None => "any".to_owned(),
    };

    if elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Spread(_)))
    {
        // WHY: Go composite literals cannot contain spread elements, so an IIFE
        // preserves source ordering while letting append expand spread operands.
        writer.write("func() []");
        writer.write(&elem_ty);
        writer.write(" { acc := []");
        writer.write(&elem_ty);
        writer.write("{}; ");
        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    writer.write("acc = append(acc, ");
                    generate_expr(codegen, expr, writer)?;
                    writer.write("); ");
                }
                HirArrayElement::Spread(expr) => {
                    writer.write("acc = append(acc, ");
                    generate_expr(codegen, expr, writer)?;
                    writer.write("...); ");
                }
                HirArrayElement::Infer(_) => return Err(shape_hole_error()),
            }
        }
        write_literal_bound_check(codegen, writer, bound);
        writer.write("return acc }()");
        return Ok(());
    }

    writer.write("[]");
    writer.write(&elem_ty);
    writer.write("{");
    for (idx, element) in elements.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let HirArrayElement::Expr(expr) = element else {
            continue;
        };
        generate_expr(codegen, expr, writer)?;
    }
    writer.write("}");
    Ok(())
}
/// GC-001 U2: statement-position array-spread lowering.
///
/// When a spread array literal is bound by a local declaration, emit the
/// append sequence as plain statements (`var xs []T; xs = append(xs, …)`)
/// instead of an immediately invoked function expression. Fires only for
/// literals containing at least one spread element.
pub(crate) fn try_generate_array_spread_statement(
    codegen: &GoCodegen<'_>,
    target_name: &str,
    expr: &HirExpression,
    elements: &[HirArrayElement],
    typed_elem_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Spread(_)))
    {
        return Ok(false);
    }
    let (shape_elem, bound) = list_literal_shape(codegen, expr.ty)?;
    let elem_ty = match typed_elem_ty.or(shape_elem) {
        Some(elem) => types::type_to_go(codegen, elem)?,
        None => "any".to_owned(),
    };

    writer.write("var ");
    writer.write(target_name);
    writer.write(" []");
    writer.writeln(&elem_ty);
    if let Some(bound) = bound {
        let element_ty = typed_elem_ty.or(shape_elem).ok_or_else(shape_hole_error)?;
        let zero = types::zero_value_to_go(codegen, element_ty)?;
        writer.writeln(&format!(
            "{target_name} = make([]{elem_ty}, {bound}, {bound})"
        ));
        writer.writeln(&format!(
            "for i := range {target_name} {{ {target_name}[i] = {zero} }}"
        ));
        writer.writeln(&format!("{target_name} = {target_name}[:0]"));
    }
    for element in elements {
        writer.write(target_name);
        writer.write(" = append(");
        writer.write(target_name);
        writer.write(", ");
        match element {
            HirArrayElement::Expr(expr) => {
                if let Some(elem) = typed_elem_ty {
                    generate_expr_for_go_type(codegen, expr, elem, writer)?;
                } else {
                    generate_expr(codegen, expr, writer)?;
                }
            }
            HirArrayElement::Spread(expr) => {
                generate_expr(codegen, expr, writer)?;
                writer.write("...");
            }
            HirArrayElement::Infer(_) => return Err(shape_hole_error()),
        }
        writer.writeln(")");
    }
    if let Some(bound) = bound {
        writer.writeln(&format!(
            "if len({target_name}) > {bound} {{ {} }}",
            crate::trap_form::fail(codegen, BOUNDED_LITERAL_OVERFLOW)
        ));
    }
    Ok(true)
}

pub(super) fn generate_typed_array_expr(
    codegen: &GoCodegen<'_>,
    elem_ty: radix_types::TypeId,
    bound: Option<u64>,
    elements: &[HirArrayElement],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Infer(_)))
    {
        return Err(shape_hole_error());
    }
    let elem_go_ty = types::type_to_go(codegen, elem_ty)?;

    if elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Spread(_)))
    {
        // A bounded list keeps `N` initialized carrier cells behind its live
        // slice length. The typed fill is needed for carriers whose semantic
        // zero differs from Go's native zero (for example `inf`).
        writer.write("func() []");
        writer.write(&elem_go_ty);
        writer.write(" { acc := ");
        if let Some(bound) = bound {
            let zero = types::zero_value_to_go(codegen, elem_ty)?;
            writer.write(&format!("make([]{elem_go_ty}, {bound}, {bound}); for i := range acc {{ acc[i] = {zero} }}; acc = acc[:0]"));
        } else {
            writer.write(&format!("[]{elem_go_ty}{{}}"));
        }
        writer.write("; ");
        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    writer.write("acc = append(acc, ");
                    generate_expr_for_go_type(codegen, expr, elem_ty, writer)?;
                    writer.write("); ");
                }
                HirArrayElement::Spread(expr) => {
                    writer.write("acc = append(acc, ");
                    generate_expr(codegen, expr, writer)?;
                    writer.write("...); ");
                }
                HirArrayElement::Infer(_) => return Err(shape_hole_error()),
            }
        }
        write_literal_bound_check(codegen, writer, bound);
        writer.write("return acc }()");
        return Ok(());
    }

    let literal_length = elements.len() as u64;
    if bound.is_some_and(|bound| literal_length > bound) {
        write_overflowing_literal(codegen, writer, &elem_go_ty);
        return Ok(());
    }
    // WHY: the closure below reserves `N` initialized carrier cells behind a
    // live slice shorter than the capacity. A literal that fills its carrier
    // exactly has no spare cells to keep typed zero: the Go composite literal
    // is already that carrier (len == cap == N, every cell initialized), so it
    // emits directly on the shared tail below.
    if let Some(bound) = bound.filter(|capacity| literal_length < *capacity) {
        let zero = types::zero_value_to_go(codegen, elem_ty)?;
        writer.write("func() []");
        writer.write(&elem_go_ty);
        // WHY: the carrier is `N` initialized cells; the live slice is the
        // literal's own length. Filling through the full-length slice keeps the
        // spare cells typed zero without writing past the live length.
        writer.write(&format!(
            " {{ acc := make([]{elem_go_ty}, {bound}, {bound}); for i := range acc {{ acc[i] = {zero} }}; acc = acc[:{}]; ",
            elements.len()
        ));
        for (index, element) in elements.iter().enumerate() {
            let HirArrayElement::Expr(expr) = element else {
                return Err(shape_hole_error());
            };
            writer.write(&format!("acc[{index}] = "));
            generate_expr_for_go_type(codegen, expr, elem_ty, writer)?;
            writer.write("; ");
        }
        writer.write("return acc }()");
        return Ok(());
    }

    writer.write("[]");
    writer.write(&elem_go_ty);
    writer.write("{");
    for (idx, element) in elements.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let HirArrayElement::Expr(expr) = element else {
            continue;
        };
        generate_expr_for_go_type(codegen, expr, elem_ty, writer)?;
    }
    writer.write("}");
    Ok(())
}

pub(super) fn shape_hole_error() -> CodegenError {
    CodegenError {
        message: "unresolved shape inference hole reached Go codegen".to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_shape_inference_hole_unresolved",
        )],
    }
}
pub(super) fn generate_map_literal(
    codegen: &GoCodegen<'_>,
    key_ty: radix_types::TypeId,
    value_ty: radix_types::TypeId,
    entries: Option<&[radix_hir::HirObjectField]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("map[");
    writer.write(&types::map_key_type_to_go(codegen, key_ty)?);
    writer.write("]");
    writer.write(&types::type_to_go(codegen, value_ty)?);
    writer.write("{");
    if let Some(entries) = entries {
        let mut wrote_any = false;
        for field in entries {
            if matches!(field.key, HirObjectKey::Spread(_)) {
                return Err(CodegenError::not_yet(
                    "object spread is not emitted by Go map literal codegen".to_owned(),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "go_map_literal_object_spread_unsupported",
                    )],
                ));
            }

            let Some(value) = &field.value else { continue };
            if wrote_any {
                writer.write(", ");
            }
            match &field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    writer.write(&format!("{:?}", codegen.resolve_symbol(*name)));
                }
                HirObjectKey::Computed(expr) if is_inf_key(codegen, key_ty) => {
                    writer.write(&format!(
                        "{}(",
                        codegen.rt_helper(&radix_codegen_shared::runtime_api::INF_KEY)?
                    ));
                    super::inf::write_operand(codegen, expr, writer)?;
                    writer.write(")");
                }
                HirObjectKey::Computed(expr) => {
                    if super::is_non_empty_record(codegen, key_ty) {
                        let key_go = types::map_key_type_to_go(codegen, key_ty)?;
                        let mut rec = CodeWriter::new();
                        generate_expr(codegen, expr, &mut rec)?;
                        super::write_record_key_clear(&key_go, &rec.finish(), writer);
                    } else {
                        generate_expr(codegen, expr, writer)?;
                    }
                }
                HirObjectKey::Spread(_) => {
                    return Err(CodegenError::not_yet(
                        "object spread is not emitted by Go map literal codegen".to_owned(),
                        vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "go_map_literal_object_spread_unsupported",
                        )],
                    ));
                }
            }
            writer.write(": ");
            generate_expr_for_go_type(codegen, value, value_ty, writer)?;
            wrote_any = true;
        }
    }
    writer.write("}");
    Ok(())
}
