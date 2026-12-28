//! Collection, tuple, and struct expression emission for the Rust backend.
//!
//! This module owns Faber collection construction policy after lowering has
//! already decided the expression shape. It deliberately keeps Rust temporaries
//! local to emitted blocks and names them from the HIR id so spread expansion
//! and shared object-key emission remain deterministic without
//! requiring a backend-wide name allocator.
//!
//! INVARIANTS
//! ==========
//! - Empty collection element/key/value types must arrive from earlier phases;
//!   this backend does not infer missing type information.
//! - Spread-bearing arrays lower to eager block-local `Vec` accumulation;
//!   non-spread arrays stay compact `vec![...]` expressions, except inside a
//!   `const` item where they emit `&[...]` (heap `Vec` is not const-legal).
//! - Struct field omission is semantic, not cosmetic: omitted optional fields
//!   become `None`, and omitted fields with initializers are emitted through the
//!   same field-value wrapper path as provided fields.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
#![allow(clippy::match_same_arms)]
use super::super::type_shape::{
    option_inner_or_self, type_from_id, type_id_is_dynamic_value, type_id_is_option,
    type_id_is_value, type_is_dynamic_value_storage,
};
use super::{
    CodeWriter, CodegenError, DefId, ExprEmitter, HirArrayElement, HirExpression,
    HirExpressionKind, HirId, HirLiteral, HirObjectKey, Primitive, RustCodegen, Symbol, Type,
    TypeId, TypeTable, boxed_dyn_interface_target, expr_may_already_produce_option,
    generate_ascription_expr,
};
use handroll::FxHashSet;

pub(super) fn generate_array_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    expr_ty: Option<TypeId>,
    elements: &[HirArrayElement],
    forced_elem_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let dynamic_elem_ty =
        forced_elem_ty.or_else(|| dynamic_array_element_type(expr_ty, emitter.types));

    if elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Spread(_)))
    {
        if emitter.policy.in_const_item {
            return Err(CodegenError {
                message: "const list initializer must be a literal list, not a spread".to_owned(),
                args: Vec::new(),
            });
        }
        generate_spread_array_expr(emitter, expr_id, elements, dynamic_elem_ty)?;
    } else if emitter.policy.in_const_item {
        // Rust `const` items cannot construct heap `Vec`. Emit a static slice
        // borrow; owned `Vec` uses adapt at the use site.
        emitter.writer.write("&[");
        for (i, elem) in elements.iter().enumerate() {
            if i > 0 {
                emitter.writer.write(", ");
            }
            let HirArrayElement::Expr(elem) = elem else {
                continue;
            };
            if let Some(elem_ty) = dynamic_elem_ty {
                write_array_element_as_type(emitter, elem, elem_ty)?;
            } else {
                emitter.expr(elem)?;
            }
        }
        emitter.writer.write("]");
    } else {
        emitter.writer.write("vec![");
        for (i, elem) in elements.iter().enumerate() {
            if i > 0 {
                emitter.writer.write(", ");
            }
            let HirArrayElement::Expr(elem) = elem else {
                continue;
            };
            if let Some(elem_ty) = dynamic_elem_ty {
                write_array_element_as_type(emitter, elem, elem_ty)?;
            } else if super::expr_requires_narrowed_option_unwrap(
                emitter.codegen,
                emitter.types,
                elem,
            ) {
                emitter.generate_narrowed_owned(elem)?;
            } else {
                emitter.expr(elem)?;
                write_array_element_clone(emitter, elem)?;
            }
        }
        emitter.writer.write("]");
    }
    Ok(())
}

/// Emit one array element against its element type, wrapping nullable elements
/// the way the struct-field seam does (68cc1432 pattern).
///
/// A nested struct literal (Verte) inside a nullable element (`Vec<Option<T>>`)
/// has `expr.ty` painted as the `Option<T>` carrier while its `target` stays
/// the non-option construction type. The `expr_as_type` seam prefers the
/// Verte's own target, so a nullable element would emit the bare struct with
/// no `Some(...)` wrap — a Rust element-type mismatch against `Vec<Option<T>>`.
/// Wrap exactly when the element type is Option-shaped and the element does not
/// already produce an option (mirror of `write_struct_field_value`).
fn write_array_element_as_type(
    emitter: &mut ExprEmitter<'_, '_>,
    elem: &HirExpression,
    elem_ty: TypeId,
) -> Result<(), CodegenError> {
    if type_id_is_option(elem_ty, emitter.types)
        && !expr_may_already_produce_option(emitter.codegen, elem, emitter.types)
    {
        emitter.writer.write("Some(");
        emitter.expr_as_type(elem, option_inner_or_self(elem_ty, emitter.types))?;
        write_array_element_clone(emitter, elem)?;
        emitter.writer.write(")");
        return Ok(());
    }
    emitter.expr_as_type(elem, elem_ty)?;
    write_array_element_clone(emitter, elem)
}

/// Append `.clone()` after a named non-Copy binding used as a list literal
/// element, so `[x, x]` duplicates at the use site instead of moving the
/// binding twice (E0382). A decided plan row is authoritative; the plan does
/// not cover literal elements yet, so an unplanned path falls back to the
/// call-argument carrier query. Const items hold `&[...]` slices and never
/// clone; rvalue elements move.
fn write_array_element_clone(
    emitter: &mut ExprEmitter<'_, '_>,
    elem: &HirExpression,
) -> Result<(), CodegenError> {
    if emitter.policy.in_const_item || !matches!(elem.kind, HirExpressionKind::Path(_)) {
        return Ok(());
    }
    let clones = match super::planned_clone_at(emitter.codegen, elem.id)? {
        Some(planned) => planned,
        None => super::call::call_arg_clones_owned_path(emitter.codegen, elem, emitter.types),
    };
    if clones {
        emitter.writer.write(super::owned_clone_suffix(
            emitter.codegen,
            elem,
            emitter.types,
        ));
    }
    Ok(())
}

pub(super) fn generate_vector_literal_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    elements: &[HirArrayElement],
    elem_ty: TypeId,
    width: radix_types::IndexId,
) -> Result<(), CodegenError> {
    let Some(width) = crate::vector_width::literal_vector_width(width, emitter.types) else {
        return Err(CodegenError {
            message: "vector literal target missing concrete width".to_owned(),
            args: Vec::new(),
        });
    };
    if elements.len() != width as usize {
        return Err(CodegenError {
            message: "vector literal element count does not match width".to_owned(),
            args: Vec::new(),
        });
    }

    emitter.writer.write("[");
    for (index, element) in elements.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        match element {
            HirArrayElement::Expr(expr) => emitter.expr_as_type(expr, elem_ty)?,
            HirArrayElement::Spread(_) => {
                return Err(CodegenError {
                    message: "vector literal spread reached Rust codegen".to_owned(),
                    args: Vec::new(),
                });
            }
            HirArrayElement::Infer(span) => {
                return Err(CodegenError {
                    message: format!(
                        "unresolved inferred vector extent reached Rust codegen at {span:?}"
                    ),
                    args: Vec::new(),
                });
            }
        }
    }
    emitter.writer.write("]");
    Ok(())
}

fn generate_spread_array_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    elements: &[HirArrayElement],
    dynamic_elem_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let temp = emitter.codegen.temp_name('t', expr_id.0);
    emitter.writer.writeln("{");
    let mut result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    emitter.writer.indented(|writer| {
        writer.writeln(&format!("let mut {temp} = Vec::new();"));
        let mut nested = ExprEmitter::new(codegen, types, writer, policy);
        for element in elements {
            if result.is_err() {
                return;
            }
            match element {
                HirArrayElement::Expr(elem) => {
                    nested.writer.write(&temp);
                    nested.writer.write(".push(");
                    if let Some(elem_ty) = dynamic_elem_ty {
                        result = write_array_element_as_type(&mut nested, elem, elem_ty);
                    } else {
                        result = nested.expr(elem);
                    }
                    if result.is_ok() {
                        nested.writer.writeln(");");
                    }
                }
                HirArrayElement::Spread(elem) => {
                    nested.writer.write(&temp);
                    nested.writer.write(".extend((");
                    result = nested.expr(elem);
                    if result.is_ok() {
                        nested.writer.write(").iter().cloned()");
                        if dynamic_elem_ty
                            .is_some_and(|elem_ty| type_id_is_dynamic_value(elem_ty, nested.types))
                        {
                            nested.writer.write(".map(Into::into)");
                        }
                        nested.writer.writeln(");");
                    }
                }
                HirArrayElement::Infer(span) => {
                    result = Err(CodegenError {
                        message: format!(
                            "unresolved inferred array extent reached Rust codegen at {span:?}"
                        ),
                        args: Vec::new(),
                    });
                }
            }
        }
        if result.is_ok() {
            nested.writer.writeln(&temp);
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

fn dynamic_array_element_type(expr_ty: Option<TypeId>, types: &TypeTable) -> Option<TypeId> {
    let elem_ty = match type_from_id(expr_ty?, types) {
        Type::Array(elem_ty)
        | Type::BoundedArray {
            element: elem_ty, ..
        }
        | Type::RangedArray {
            element: elem_ty, ..
        } => elem_ty,
        _ => return None,
    };
    if type_id_is_dynamic_value(elem_ty, types)
        || type_id_is_value(elem_ty, types)
        || type_id_is_option(elem_ty, types)
        || matches!(types.get(elem_ty), Type::Primitive(Primitive::String))
    {
        Some(elem_ty)
    } else {
        None
    }
}

pub(super) fn generate_struct_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    expr_ty: Option<TypeId>,
    def_id: DefId,
    fields: &[(Symbol, HirExpression)],
) -> Result<(), CodegenError> {
    if emitter.codegen.struct_has_creo_hook(def_id) {
        let temp = emitter.codegen.temp_name('t', expr_id.0);
        emitter.writer.writeln("{");
        let mut result = Ok(());
        let codegen = emitter.codegen;
        let types = emitter.types;
        let policy = emitter.policy;
        emitter.writer.indented(|writer| {
            let mut nested = ExprEmitter::new(codegen, types, writer, policy);
            nested.writer.write("let mut ");
            nested.writer.write(&temp);
            nested.writer.write(" = ");
            result = generate_struct_literal_expr(&mut nested, expr_id, expr_ty, def_id, fields);
            if result.is_err() {
                return;
            }
            nested.writer.writeln(";");
            nested.writer.write(&temp);
            nested.writer.writeln(".creo();");
            nested.writer.write(&temp);
            nested.writer.newline();
        });
        result?;
        emitter.writer.write("}");
        return Ok(());
    }

    generate_struct_literal_expr(emitter, expr_id, expr_ty, def_id, fields)
}

fn generate_struct_literal_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    struct_ty: Option<TypeId>,
    def_id: DefId,
    fields: &[(Symbol, HirExpression)],
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&emitter.codegen.rust_type_path_for_def(def_id));
    let expected = emitter
        .expected_ty
        .filter(|(id, _)| *id == expr_id)
        .map(|(_, ty)| ty);
    let suffix = emitter.codegen.nominal_policy_suffix(
        def_id,
        struct_ty
            .and_then(|ty| {
                if matches!(emitter.types.get(ty), Type::Applied(..)) {
                    Some(ty)
                } else {
                    expected
                }
            })
            .or(expected),
        emitter.types,
    )?;
    emitter.writer.write(&suffix);
    emitter.writer.writeln(" {");
    let mut struct_result = Ok(());
    let provided: FxHashSet<Symbol> = fields.iter().map(|(n, _)| *n).collect();
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    emitter.writer.indented(|writer| {
        let mut nested = ExprEmitter::new(codegen, types, writer, policy);
        for (name, value) in fields {
            nested.writer.write(&codegen.rust_field_ident(*name));
            nested.writer.write(": ");
            if struct_result.is_err() {
                return;
            }
            struct_result = write_struct_field_value(&mut nested, def_id, *name, value, struct_ty);
            nested.writer.writeln(",");
        }
        if struct_result.is_err() {
            return;
        }
        struct_result = write_omitted_struct_fields(&mut nested, def_id, &provided, struct_ty);
    });
    struct_result?;
    emitter.writer.write("}");
    Ok(())
}

pub(super) fn write_struct_field_value(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    name: Symbol,
    value: &HirExpression,
    struct_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(boxed) = emitter.codegen.boxed_field(def_id, name) {
        return write_boxed_field_value(emitter, boxed, value, |emitter, option_carrier| {
            if option_carrier {
                write_unboxed_struct_field_value(emitter, def_id, name, value, struct_ty)
            } else {
                write_struct_value_expr(emitter, def_id, name, value, struct_ty)
            }
        });
    }
    if emitter
        .codegen
        .struct_field_info(def_id, name)
        .is_some_and(|field| field.shared)
    {
        emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(");
        write_unboxed_struct_field_value(emitter, def_id, name, value, struct_ty)?;
        emitter.writer.write("))");
        return Ok(());
    }
    write_unboxed_struct_field_value(emitter, def_id, name, value, struct_ty)
}

/// Store a value into a field that closes a type cycle (D12.2). Direct
/// storage wraps `Box::new(v)`. Nullable storage (`Option<Box<T>>`) keeps
/// `nihil` as `None`, boxes a bare `T` as `Some(Box::new(v))`, and maps an
/// `Option<T>` value through `Option::map(v, Box::new)`. `write_value`
/// emits the value unboxed; its flag asks for the `Option<T>` carrier
/// (`true`) or the bare `T` (`false`).
pub(super) fn write_boxed_field_value(
    emitter: &mut ExprEmitter<'_, '_>,
    boxed: crate::recursive_fields::BoxedField,
    value: &HirExpression,
    write_value: impl FnOnce(&mut ExprEmitter<'_, '_>, bool) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let box_ty = emitter.codegen.rust_box_path();
    match boxed {
        crate::recursive_fields::BoxedField::Direct => {
            emitter.writer.write(&format!("{box_ty}::new("));
            write_value(emitter, false)?;
            emitter.writer.write(")");
        }
        crate::recursive_fields::BoxedField::Nullable => {
            if matches!(value.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
                emitter.writer.write("None");
            } else if expr_may_already_produce_option(emitter.codegen, value, emitter.types) {
                emitter.writer.write("Option::map(");
                write_value(emitter, true)?;
                emitter.writer.write(&format!(", {box_ty}::new)"));
            } else {
                emitter.writer.write(&format!("Some({box_ty}::new("));
                write_value(emitter, false)?;
                emitter.writer.write("))");
            }
        }
    }
    Ok(())
}

fn write_unboxed_struct_field_value(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    name: Symbol,
    value: &HirExpression,
    struct_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    // Optional field wrapping is decided against the Rust storage type, not the
    // source spelling. That keeps `T ∪ nihil` fields represented as `Option<T>`
    // even when the user supplies a bare non-option expression.
    if struct_field_stores_option(emitter.codegen, def_id, name, struct_ty, emitter.types)
        && !expr_may_already_produce_option(emitter.codegen, value, emitter.types)
    {
        emitter.writer.write("Some(");
        write_struct_value_expr(emitter, def_id, name, value, struct_ty)?;
        emitter.writer.write(")");
        return Ok(());
    }

    write_struct_value_expr(emitter, def_id, name, value, struct_ty)
}

pub(super) fn write_omitted_struct_fields(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    provided: &FxHashSet<Symbol>,
    struct_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    for entry in emitter.codegen.sorted_struct_omittable_entries(def_id) {
        let (field_name_str, field_sym, field_ty, field_sponte, field_shared, init, carried_init) =
            match entry {
                crate::module::OmittedStructField::Indexed { info, carried_init } => {
                    if provided.contains(&info.name) {
                        continue;
                    }
                    (
                        emitter.codegen.resolve_symbol(info.name).to_owned(),
                        Some(info.name),
                        info.ty,
                        info.sponte,
                        info.shared,
                        info.init,
                        carried_init,
                    )
                }
                crate::module::OmittedStructField::Extra(carried) => {
                    let sym = emitter.codegen.interner().lookup(&carried.name);
                    if sym.is_some_and(|s| provided.contains(&s)) {
                        continue;
                    }
                    (
                        carried.name,
                        sym,
                        carried.ty,
                        carried.sponte,
                        false,
                        None,
                        carried.init,
                    )
                }
            };
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident_str(&field_name_str));
        emitter.writer.write(": ");
        if let Some(init) = init.as_deref()
            && let Some(sym) = field_sym
        {
            write_struct_field_value(emitter, def_id, sym, init, struct_ty)?;
        } else if let Some(carried_init) = carried_init {
            super::carried_default::write_carried_struct_field_default(
                emitter,
                def_id,
                &field_name_str,
                field_ty,
                field_sponte,
                field_shared,
                &carried_init,
                struct_ty,
            )?;
        } else {
            let stores_option = field_sym.map_or_else(
                || field_sponte || type_id_is_option(field_ty, emitter.types),
                |sym| {
                    struct_field_stores_option(
                        emitter.codegen,
                        def_id,
                        sym,
                        struct_ty,
                        emitter.types,
                    )
                },
            );
            if field_shared {
                emitter
                    .writer
                    .write("std::rc::Rc::new(std::cell::RefCell::new(");
                if stores_option {
                    emitter.writer.write("None");
                } else if type_is_dynamic_value_storage(field_ty, emitter.types) {
                    emitter.writer.write("faber::Valor::Nihil");
                } else {
                    emitter.writer.write("None");
                }
                emitter.writer.write("))");
            } else if stores_option {
                emitter.writer.write("None");
            } else if type_is_dynamic_value_storage(field_ty, emitter.types) {
                emitter.writer.write("faber::Valor::Nihil");
            } else {
                emitter.writer.write("None");
            }
        }
        emitter.writer.writeln(",");
    }
    if !crate::decl::unused_struct_type_params(emitter.codegen, def_id).is_empty() {
        emitter.writer.write(crate::decl::STRUCT_TYPE_MARKER_FIELD);
        emitter.writer.writeln(": ::core::marker::PhantomData,");
    }
    Ok(())
}

fn write_struct_value_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    name: Symbol,
    value: &HirExpression,
    struct_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    // A generic map parameter may carry a caller-selected hasher, while a
    // nominal field stores the standard map carrier. Rebuild the owned map
    // using the field's hasher rather than transferring the foreign carrier.
    if emitter.codegen.specialized_nominal(def_id)
        && emitter
            .codegen
            .struct_field_info(def_id, name)
            .is_some_and(|field| matches!(type_from_id(field.ty, emitter.types), Type::Map(..)))
        && let Some(ty) = value.ty
        && let Type::Map(key, _) = type_from_id(ty, emitter.types)
        && emitter.codegen.generic_map_hasher(key).is_some()
    {
        if super::narrowed_use_requires_option_unwrap(emitter, value) {
            emitter.generate_narrowed_use(value)?;
        } else {
            emitter.expr(value)?;
        }
        emitter.writer.write(".clone().into_iter().collect()");
        return Ok(());
    }
    if emitter
        .codegen
        .struct_field_info(def_id, name)
        .is_some_and(|field| {
            !type_id_is_option(field.ty, emitter.types)
                && super::narrowed_use_requires_option_unwrap(emitter, value)
        })
    {
        return emitter.generate_narrowed_use(value);
    }
    if let HirExpressionKind::Literal(HirLiteral::Int(value)) = value.kind
        && struct_field_value_is_float(emitter.codegen, def_id, name, emitter.types)
    {
        emitter.writer.write(&format!("{value}.0"));
        return Ok(());
    }

    // When a JSON value literal initializes a tabula<K,V> field, emit a real
    // HashMap via the target-type-aware path rather than wrapping in
    // Json::try_from(value::Tabula(…)) (DEFER-115 Bug B).
    if matches!(
        value.kind,
        HirExpressionKind::Literal(HirLiteral::JsonValue(_))
    ) && let Some(field) = emitter.codegen.struct_field_info(def_id, name)
    {
        emitter.expr_as_type(value, field.ty)?;
        if path_value_needs_owned_clone(emitter, value) {
            emitter.writer.write(".clone()");
        }
        return Ok(());
    }

    // Interface-typed fields store `Box<dyn Trait>`; route through the
    // target-typed seam so concrete values get boxed (DEFER-117).
    if let Some(field) = emitter.codegen.struct_field_info(def_id, name)
        && boxed_dyn_interface_target(emitter.codegen, field.ty, emitter.types).is_some()
    {
        emitter.expr_as_type(value, field.ty)?;
        return Ok(());
    }

    // A nested struct literal (Verte) supplied to a nullable plain-struct
    // field has `expr.ty` painted as the `Option<T>` carrier by typecheck,
    // while the Verte's own `target` is the non-option construction type.
    // `generate_expr` would hand the painted Option type to the Verte emitter,
    // which falls through to the empty-tuple source and renders `Some(())`.
    // Prefer the Verte's own target (the same precedence `generate_expr_as_type`
    // applies) so `Some(...)` carries the real struct value.
    if let HirExpressionKind::Ascribe {
        source,
        target,
        entries,
    } = &value.kind
        && value
            .ty
            .is_some_and(|ty| type_id_is_option(ty, emitter.types))
        && !type_id_is_option(*target, emitter.types)
    {
        return generate_ascription_expr(emitter, value.id, source, *target, entries.as_deref());
    }

    // An array literal supplied to a bounded-list field (`list<T, size N>`,
    // optionally `∪ none`) builds the field's `ListaN` carrier through the same
    // coercion boundary a typed local uses; a bare `vec![..]` would not
    // type-check (E0308). The `Some(..)` of an optional field is the caller's.
    if matches!(value.kind, HirExpressionKind::Array(_))
        && let Some(field) = emitter.codegen.struct_field_info(def_id, name)
    {
        let stored = match type_from_id(field.ty, emitter.types) {
            Type::Option(inner) => inner,
            _ => field.ty,
        };
        if matches!(
            type_from_id(stored, emitter.types),
            Type::BoundedArray { .. }
        ) {
            return emitter.expr_as_type(value, stored);
        }
    }

    // A numeric value narrower than the field's carrier widens at the store
    // (`v: u8_value as i64`); the store node is elided because no check applies.
    if let Some(field) = emitter.codegen.struct_field_info(def_id, name)
        && super::numeric_widening_cast_ty(emitter, value, field.ty).is_some()
    {
        return emitter.expr_as_type(value, field.ty);
    }

    emitter.expr(value)?;
    if struct_field_value_is_text(emitter, def_id, name, struct_ty) {
        // String literals and `&'static str` const-name references both emit
        // as `&str`; the `textus` field takes the owned adapter. `.clone()`
        // here copies the reference and fails E0308 against the `String`
        // field. Const-item struct literals lower to LazyLock runtime
        // initializers, so this promotion is not const-context-limited.
        let is_str_source = matches!(
            value.kind,
            HirExpressionKind::Literal(HirLiteral::String(_))
        ) || path_value_is_str_const(emitter, value)
            || matches!(
                &value.kind,
                HirExpressionKind::Field(object, _)
                    if super::access::imported_namespace_const_is_static_str(emitter, object, value.ty)
            );
        if is_str_source {
            super::literal::write_owned_text_suffix(emitter.writer);
            return Ok(());
        }
    }
    // Owned non-Copy paths moved into struct fields inside loops must clone.
    if path_value_needs_owned_clone(emitter, value) {
        emitter.writer.write(super::owned_clone_suffix(
            emitter.codegen,
            value,
            emitter.types,
        ));
    } else if let HirExpressionKind::Path(value_def_id) = value.kind
        && emitter.codegen.self_alias_matches(value_def_id)
        && !emitter
            .codegen
            .struct_field_info(def_id, name)
            .is_some_and(|field| matches!(type_from_id(field.ty, emitter.types), Type::Ref(..)))
    {
        // Method receivers are borrowed (`&self`/`&mut self`). A direct
        // receiver path stored in an owned struct field must retain the
        // caller's value for the method's remaining work; moving `self`
        // produces `expected Connection, found &Connection` in generated
        // resource wrappers.
        emitter.writer.write(".clone()");
    }
    Ok(())
}

/// Whether a Path names a module-level `textus` const (`&'static str` in the
/// emitted Rust). Mirrors `const_use_shape`'s binding-table guards without
/// its `in_const_item` early-return, because struct literals in const items
/// lower to runtime `LazyLock` initializers where the owned adapter applies.
fn path_value_is_str_const(emitter: &ExprEmitter<'_, '_>, value: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &value.kind else {
        return false;
    };
    if emitter.codegen.binding_type(*def_id).is_some()
        || emitter.codegen.binding_is_parameter(*def_id)
        || emitter.codegen.current_self_def() == Some(*def_id)
        || emitter.codegen.variant_info(*def_id).is_some()
    {
        return false;
    }
    matches!(
        value.ty.map(|ty| type_from_id(ty, emitter.types)),
        Some(Type::Primitive(Primitive::String))
    )
}

fn path_value_needs_owned_clone(emitter: &ExprEmitter<'_, '_>, value: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &value.kind else {
        return false;
    };
    if emitter.codegen.self_alias_matches(*def_id) {
        return false;
    }
    let Some(ty) = emitter.codegen.binding_type(*def_id).or(value.ty) else {
        return true;
    };
    !type_is_trivially_copy_for_move(ty, emitter.types)
}

pub(super) fn type_is_trivially_copy_for_move(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Primitive(
            Primitive::Int | Primitive::Float | Primitive::Bool | Primitive::None | Primitive::Void,
        ) => true,
        // The unbounded `inf` is a heap bignum: cloned, never copied.
        Type::SizedNumeric(_, width) => !width.is_unbounded(),
        Type::Alias(_, resolved) => type_is_trivially_copy_for_move(resolved, types),
        Type::Option(inner) => type_is_trivially_copy_for_move(inner, types),
        _ => false,
    }
}

fn struct_field_value_is_float(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    name: Symbol,
    types: &TypeTable,
) -> bool {
    let Some(field) = codegen.struct_field_info(def_id, name) else {
        return false;
    };

    matches!(
        types.get(option_inner_or_self(field.ty, types)),
        Type::Primitive(Primitive::Float)
    )
}

fn struct_field_value_is_text(
    emitter: &ExprEmitter<'_, '_>,
    def_id: DefId,
    name: Symbol,
    struct_ty: Option<TypeId>,
) -> bool {
    let Some(field) = emitter.codegen.struct_field_info(def_id, name) else {
        return false;
    };
    let ty = struct_ty
        .and_then(|struct_ty| {
            instantiated_struct_field_type(emitter.types, def_id, struct_ty, &field)
        })
        .unwrap_or(field.ty);
    type_is_text_storage(ty, emitter.types)
}

/// Use the same instantiated storage type for construction and field loads:
/// a declared `T` can itself become `Option<_>` at an applied receiver.
pub(super) fn struct_field_stores_option(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    name: Symbol,
    struct_ty: Option<TypeId>,
    types: &TypeTable,
) -> bool {
    let Some(field) = codegen.struct_field_info(def_id, name) else {
        return false;
    };
    let stored_ty = struct_ty
        .and_then(|struct_ty| instantiated_struct_field_type(types, def_id, struct_ty, &field))
        .unwrap_or(field.ty);
    field.sponte || type_id_is_option(stored_ty, types)
}

pub(super) fn instantiated_struct_field_type(
    types: &TypeTable,
    def_id: DefId,
    struct_ty: TypeId,
    field: &crate::module::StructFieldInfo<'_>,
) -> Option<TypeId> {
    let (base, applied_args) = match type_from_id(struct_ty, types) {
        Type::Applied(base, applied_args) => (base, applied_args),
        Type::Ref(_, inner) | Type::Option(inner) => {
            return instantiated_struct_field_type(types, def_id, inner, field);
        }
        _ => return None,
    };
    if !matches!(type_from_id(base, types), Type::Struct(applied_def) if applied_def == def_id) {
        return None;
    }
    let mut bindings = handroll::FxHashMap::default();
    for (parameter, argument) in field.type_params.iter().zip(applied_args) {
        if let radix_types::AppliedArg::Type(argument) = argument {
            bindings.insert(*parameter, argument);
        }
    }
    Some(crate::types::substitute_bound_type_params(
        types, &bindings, field.ty,
    ))
}

fn type_is_text_storage(ty: TypeId, types: &TypeTable) -> bool {
    match type_from_id(ty, types) {
        Type::Primitive(Primitive::String) => true,
        Type::Option(inner) | Type::Alias(_, inner) => type_is_text_storage(inner, types),
        _ => false,
    }
}

pub(super) fn generate_tuple_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    elements: &[HirExpression],
    elem_tys: Option<&[TypeId]>,
) -> Result<(), CodegenError> {
    emitter.writer.write("(");
    for (i, elem) in elements.iter().enumerate() {
        if i > 0 {
            emitter.writer.write(", ");
        }
        match elem_tys.and_then(|tys| tys.get(i)) {
            // Element slots typed `T ∪ nihil` carry `Option<T>` in Rust; a
            // bare value literal must be wrapped exactly like optional args.
            Some(&ty) if type_id_is_option(ty, emitter.types) => {
                emitter.expr_as_optional_target(elem, option_inner_or_self(ty, emitter.types))?;
            }
            Some(&ty) => emitter.expr_as_type(elem, ty)?,
            None => emitter.expr(elem)?,
        }
        // Owned non-Copy paths moved into a tuple slot clone, exactly like
        // struct-literal fields: `m[[region, 2024]]` must not move `region`
        // out from under its next use (rustc E0382).
        if path_value_needs_owned_clone(emitter, elem) {
            emitter.writer.write(super::owned_clone_suffix(
                emitter.codegen,
                elem,
                emitter.types,
            ));
        }
    }
    // A one-element tuple needs the trailing comma in Rust or it is a
    // parenthesized expression of the inner type.
    if elements.len() == 1 {
        emitter.writer.write(",");
    }
    emitter.writer.write(")");
    Ok(())
}

pub(super) fn generate_object_map_key(
    emitter: &mut ExprEmitter<'_, '_>,
    key: &HirObjectKey,
    key_ty: TypeId,
) -> Result<(), CodegenError> {
    // Object keys are shared by literal maps and `verte` map construction. Bare
    // identifier keys become text only when the target map key type says so;
    // computed keys are already expressions and must not be stringified here.
    match key {
        HirObjectKey::Ident(key) | HirObjectKey::String(key) => {
            write_object_map_key(emitter.codegen, emitter.types, *key, key_ty, emitter.writer);
        }
        HirObjectKey::Computed(expr) => {
            emitter.expr(expr)?;
        }
        HirObjectKey::Spread(_) => {}
    }
    Ok(())
}

pub(super) fn write_object_map_key(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    key: Symbol,
    key_ty: TypeId,
    writer: &mut CodeWriter,
) {
    if matches!(types.get(key_ty), Type::Primitive(Primitive::String)) {
        writer.write("\"");
        for ch in codegen.resolve_symbol(key).chars() {
            match ch {
                '\\' => writer.write("\\\\"),
                '"' => writer.write("\\\""),
                '\n' => writer.write("\\n"),
                '\r' => writer.write("\\r"),
                '\t' => writer.write("\\t"),
                _ => writer.write(&ch.to_string()),
            }
        }
        writer.write("\"");
        super::literal::write_owned_text_suffix(writer);
        return;
    }

    writer.write(codegen.resolve_symbol(key));
}

#[cfg(test)]
#[path = "collection_test.rs"]
mod imported_generic_tests;
