//! `verte` target-conversion emission for the Rust backend.
//!
//! `verte` is the explicit target-shaped construction path: it can turn object
//! entries into structs or maps, array literals into typed vectors, and selected
//! primitives into Rust casts or formatted text. It is not a general inference
//! engine. Typechecking and lowering decide the target type; this module emits
//! the Rust construction policy for that already-known target.
//!
//! TRADE-OFFS
//! ==========
//! - Struct targets reuse normal struct field emission so optional wrapping and
//!   omitted-field initializers stay identical between literals and `verte`.
//! - Array and map targets use block-local temporaries when spreads require
//!   mutation; simple arrays stay compact `vec![...]` expressions.
//! - Primitive numeric and boolean targets use Rust `as` casts as the backend
//!   escape hatch. Sized integer ascriptions (`int<u8>`) use the same cast so
//!   a store into `Vec<u8>` is `as u8`, not a bare `i64`. Text targets use
//!   formatting because `as String` is not a Rust conversion.
//! - Non-primitive collection/`octeti` `as` maps elements
//!   (`iter().map(|x| *x as u8).collect()`). An identity `as` on an
//!   already-`Vec<u8>` value is dropped.
//! - `valor ∷ T` is rejected at typecheck; runtime JSON extraction uses `↦ T`
//!   (`FromValor` / genus policy). This emitter is not the value extraction path.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Kept-simple control flow.
#![allow(clippy::manual_let_else)]
use super::super::type_shape::{
    option_inner_or_self, type_from_id, type_id_is_dynamic_value, type_id_is_option,
};
use super::super::types::{boxed_dyn_interface_target, empty_map_to_rust, type_to_rust};
use super::collection::type_is_trivially_copy_for_move;
use super::{
    CodegenError, DefId, ExprEmitter, HirArrayElement, HirExpression, HirExpressionKind, HirId,
    HirLiteral, HirObjectField, HirObjectKey, Primitive, Type, TypeId, TypeTable,
    expr_may_already_produce_option, generate_object_map_key, source_expr_is_interface,
    source_expr_ty, write_omitted_struct_fields, write_struct_field_value,
};

pub(super) fn generate_ascription_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    source: &HirExpression,
    target: TypeId,
    entries: Option<&[HirObjectField]>,
) -> Result<(), CodegenError> {
    // Dispatch is target-first. Source shape only matters inside target-specific
    // constructors, which keeps fallback behavior explicit when the source does
    // not match a literal form this backend can construct.
    match crate::float_cell::bare_view(emitter.types, target) {
        Type::Struct(def_id) => {
            generate_ascription_struct_expr(emitter, expr_id, source, target, *def_id, entries)
        }
        // An `Applied` base that is not a struct has no `verte`-constructible
        // form and takes the same interface fallback as every other target.
        Type::Applied(base, _) => match type_from_id(*base, emitter.types) {
            Type::Struct(def_id) => {
                generate_ascription_struct_expr(emitter, expr_id, source, target, def_id, entries)
            }
            _ => generate_ascription_interface_expr(emitter, source, target),
        },
        Type::Array(elem) => {
            // Non-literal `list<T> ∷ list<U>` / `list<T> ↦ list<U>` cannot use
            // the empty-vec constructor: map elements, or drop an identity `as`.
            if !matches!(source.kind, HirExpressionKind::Array(_))
                && try_emit_vec_element_cast(emitter, source, target)?
            {
                return Ok(());
            }
            generate_ascription_array_expr(emitter, expr_id, source, *elem)
        }
        Type::Vector(elem, width) => {
            generate_ascription_vector_expr(emitter, source, *elem, *width)
        }
        Type::Matrix(elem, shape)
            if super::convert::generate_matrix_literal_expr(emitter, source, *elem, *shape)? =>
        {
            Ok(())
        }
        Type::Map(key_ty, value_ty) => {
            // A quoted-key brace literal is a JSON constant, not entries.
            if entries.is_none()
                && let HirExpressionKind::Literal(HirLiteral::JsonValue(value)) = &source.kind
            {
                return super::generate_json_map_literal(emitter, value, *key_ty, *value_ty);
            }
            generate_ascription_map_expr(emitter, expr_id, *key_ty, *value_ty, entries)
        }
        Type::Set(elem) if matches!(source.kind, HirExpressionKind::Array(_)) => {
            generate_ascription_set_expr(emitter, expr_id, source, *elem)
        }
        Type::Record(fields) => {
            generate_ascription_record_expr(emitter, source, target, fields, entries)
        }
        Type::Primitive(Primitive::Int | Primitive::Float | Primitive::Bool)
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => super::ops::generate_parenthesized_as_cast(
            emitter,
            source,
            &type_to_rust(emitter.codegen, target, emitter.types),
        ),
        Type::Primitive(Primitive::Bytes) => {
            if try_emit_vec_element_cast(emitter, source, target)? {
                return Ok(());
            }
            generate_ascription_interface_expr(emitter, source, target)
        }
        Type::Primitive(Primitive::String) => {
            emitter.writer.write("format!(\"{}\", ");
            emitter.expr(source)?;
            emitter.writer.write(")");
            Ok(())
        }
        Type::Enum(_) => emitter.expr(source),
        _ => generate_ascription_interface_expr(emitter, source, target),
    }
}

/// `x ∷ Iface` ascription fallback: positions storing the result render a bare
/// `dyn Trait` interface as `Box<dyn Trait>`, so box the concrete source once —
/// unless it is already that interface (DEFER-117). All other targets pass
/// through unchanged.
fn generate_ascription_interface_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
) -> Result<(), CodegenError> {
    match boxed_dyn_interface_target(emitter.codegen, target, emitter.types) {
        Some(def_id)
            if !source_expr_is_interface(
                source_expr_ty(emitter, source),
                def_id,
                emitter.types,
            ) =>
        {
            emitter.writer.write("Box::new(");
            emitter.expr(source)?;
            emitter.writer.write(")");
            Ok(())
        }
        _ => emitter.expr(source),
    }
}

/// Emit a `Vec`/`octeti` remapping, or the source alone when the Rust
/// element type already matches. Returns `false` when either side is not a
/// `Vec<_>` / `octeti` carrier — callers keep their existing fallback.
fn try_emit_vec_element_cast(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
) -> Result<bool, CodegenError> {
    let Some(target_elem) = rust_vec_element_ty(emitter, target) else {
        return Ok(false);
    };
    let Some(source_ty) = source_expr_ty(emitter, source) else {
        return Ok(false);
    };
    let Some(source_elem) = rust_vec_element_ty(emitter, source_ty) else {
        return Ok(false);
    };
    if source_elem == target_elem {
        emitter.expr(source)?;
        // An identity element cast drops the cast and reads the source place
        // by value; a named plain-value place is reusable (D-8), so duplicate
        // it at this use instead of moving it out from under later reads
        // (E0382), matching the `lista<u8> ↦ octeti` mirror arm.
        if super::convert::conversion_source_needs_clone(emitter, source) {
            emitter.writer.write(".clone()");
        }
        return Ok(true);
    }
    emitter.expr(source)?;
    emitter.writer.write(".iter().map(|x| *x as ");
    emitter.writer.write(&target_elem);
    emitter.writer.write(").collect()");
    Ok(true)
}

fn rust_vec_element_ty(emitter: &ExprEmitter<'_, '_>, type_id: TypeId) -> Option<String> {
    match type_from_id(type_id, emitter.types) {
        Type::Array(elem) => Some(type_to_rust(emitter.codegen, elem, emitter.types)),
        Type::Primitive(Primitive::Bytes) => Some("u8".to_owned()),
        _ => None,
    }
}

fn generate_ascription_vector_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    elem: TypeId,
    width: radix_types::IndexId,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Array(elements) = &source.kind else {
        return emitter.expr(source);
    };
    if crate::vector_width::literal_vector_width(width, emitter.types).is_none() {
        return emitter.expr(source);
    }
    emitter.writer.write("[");
    for (index, element) in elements.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        match element {
            HirArrayElement::Expr(expr) => emitter.expr_as_type(expr, elem)?,
            HirArrayElement::Spread(_) => {
                return Err(CodegenError {
                    message: "vector constructor spread reached Rust codegen".to_owned(),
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

fn generate_ascription_struct_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    source: &HirExpression,
    target: TypeId,
    def_id: DefId,
    entries: Option<&[HirObjectField]>,
) -> Result<(), CodegenError> {
    let Some(entries) = entries else {
        return emitter.expr(source);
    };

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
            result = generate_ascription_struct_literal_expr(
                &mut nested,
                expr_id,
                target,
                def_id,
                entries,
            );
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

    generate_ascription_struct_literal_expr(emitter, expr_id, target, def_id, entries)
}

fn generate_ascription_struct_literal_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    target: TypeId,
    def_id: DefId,
    entries: &[HirObjectField],
) -> Result<(), CodegenError> {
    // Entry-backed struct construction mirrors `generate_struct_expr` so
    // defaulted and optional fields do not diverge under `verte`.
    let literal_target = if matches!(type_from_id(target, emitter.types), Type::Struct(_))
        && emitter.expected_ty.is_some_and(|(id, ty)| id == expr_id && matches!(type_from_id(ty, emitter.types),
            Type::Applied(base, _) if matches!(type_from_id(base, emitter.types), Type::Struct(id) if id == def_id)))
    {
        emitter.expected_ty.map_or(target, |(_, ty)| ty)
    } else {
        target
    };
    let path = struct_literal_path(emitter.codegen, literal_target, emitter.types)?;
    emitter.writer.write(&path);
    emitter.writer.writeln(" {");
    let mut struct_result = Ok(());
    let provided = entries
        .iter()
        .filter_map(|field| match (&field.key, &field.value) {
            (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(_)) => Some(*name),
            _ => None,
        })
        .collect::<handroll::FxHashSet<_>>();
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    emitter.writer.indented(|writer| {
        let mut nested = ExprEmitter::new(codegen, types, writer, policy);
        for field in entries {
            let (name, value) = match (&field.key, &field.value) {
                (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(value)) => {
                    (name, value)
                }
                _ => continue,
            };
            nested.writer.write(&codegen.rust_field_ident(*name));
            nested.writer.write(": ");
            if struct_result.is_err() {
                return;
            }
            struct_result =
                write_struct_field_value(&mut nested, def_id, *name, value, Some(target));
            nested.writer.writeln(",");
        }
        if struct_result.is_err() {
            return;
        }
        // Copy-with-changes (`Genus { … } from source`, D15.1; need 38a83ac8
        // rule 5): the source supplies every omitted field as a VALUE, so
        // field defaults never apply and nothing is moved out of the source.
        // A path or field source names each inherited field and clones it
        // (`items: a.items.clone()`); the source stays whole. Any other source
        // is evaluated once and cloned whole, after the explicit fields,
        // matching Faber source order.
        let source = entries.iter().find_map(|field| match &field.key {
            HirObjectKey::Spread(source) => Some(source),
            _ => None,
        });
        struct_result = match source {
            Some(source) => write_inherited_struct_fields(&mut nested, def_id, &provided, source),
            None => write_omitted_struct_fields(&mut nested, def_id, &provided, Some(target)),
        };
    });
    struct_result?;
    emitter.writer.write("}");
    Ok(())
}

/// Writes the inherited tail of `Genus { … } from source`: every field the
/// braces did not name, taken from `source` by value.
fn write_inherited_struct_fields(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    provided: &handroll::FxHashSet<radix_lexer::Symbol>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some(suffix) = source
        .ty
        .and_then(|ty| crate::class_state::copy_suffix(emitter.codegen, ty, false, emitter.types))
    {
        // `from` duplicates untouched state; struct-update syntax by itself
        // would transfer the original cells.
        emitter.writer.write("..(");
        emitter.expr(source)?;
        emitter.writer.write(")");
        emitter.writer.writeln(&suffix);
        return Ok(());
    }
    let bare = matches!(
        source.kind,
        HirExpressionKind::Path(_) | HirExpressionKind::Field(..)
    );
    if !bare {
        emitter.writer.write("..(");
        let result = emitter.expr(source);
        emitter.writer.writeln(").clone()");
        return result;
    }
    let mut fields = emitter.codegen.struct_instance_fields(def_id);
    fields.sort_by(|a, b| {
        emitter
            .codegen
            .resolve_symbol(a.name)
            .cmp(emitter.codegen.resolve_symbol(b.name))
    });
    for field in fields {
        if provided.contains(&field.name) {
            continue;
        }
        let ident = emitter.codegen.rust_field_ident(field.name);
        emitter.writer.write(&ident);
        emitter.writer.write(": ");
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write(".");
        emitter.writer.write(&ident);
        if !type_is_trivially_copy_for_move(field.ty, emitter.types) {
            emitter.writer.write(".clone()");
        }
        emitter.writer.writeln(",");
    }
    if !crate::decl::unused_struct_type_params(emitter.codegen, def_id).is_empty() {
        emitter.writer.write(crate::decl::STRUCT_TYPE_MARKER_FIELD);
        emitter.writer.writeln(": ::core::marker::PhantomData,");
    }
    Ok(())
}

fn struct_literal_path(
    codegen: &crate::RustCodegen<'_>,
    target: TypeId,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    Ok(match type_from_id(target, types) {
        Type::Struct(def) if codegen.specialized_nominal(def) => {
            let mut name = type_to_rust(codegen, target, types);
            name.push_str(&codegen.nominal_policy_suffix(def, Some(target), types)?);
            name
        }
        Type::Applied(base, args) if matches!(type_from_id(base, types), Type::Struct(_)) => {
            let mut base_str = type_to_rust(codegen, base, types);
            if matches!(type_from_id(base, types), Type::Struct(def) if codegen.specialized_nominal(def))
            {
                base_str.push_str(&codegen.applied_policy_suffix(&args));
            }
            // U5: constructor literals obey the same def-emitted size-param
            // policy as use sites — the filter is single-sourced in decl.rs.
            let args = crate::decl::applied_args_to_rust(codegen, base, &args, types);
            if args.is_empty() {
                base_str
            } else {
                format!("{}::<{}>", base_str, args.join(", "))
            }
        }
        _ => type_to_rust(codegen, target, types),
    })
}

fn generate_ascription_record_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
    entries: Option<&[HirObjectField]>,
) -> Result<(), CodegenError> {
    let Some(entries) = entries else {
        return emitter.expr(source);
    };
    emitter
        .writer
        .write(&type_to_rust(emitter.codegen, target, emitter.types));
    emitter.writer.writeln(" {");
    let mut result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    let source = entries.iter().find_map(|entry| match &entry.key {
        HirObjectKey::Spread(source) => Some(source),
        _ => None,
    });
    let provided = entries
        .iter()
        .filter_map(|entry| match (&entry.key, &entry.value) {
            (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(_)) => Some(*name),
            _ => None,
        })
        .collect::<handroll::FxHashSet<_>>();
    emitter.writer.indented(|writer| {
        let mut nested = ExprEmitter::new(codegen, types, writer, policy);
        let explicit_labels = entries
            .iter()
            .filter_map(|entry| match (&entry.key, &entry.value) {
                (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(_)) => {
                    Some(codegen.resolve_symbol(*name))
                }
                _ => None,
            });
        let mut inherited_labels = if source.is_some() {
            fields
                .keys()
                .filter(|name| !provided.contains(name))
                .map(|name| codegen.resolve_symbol(*name))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        inherited_labels.sort();
        crate::record_display::write_order_value(
            nested.writer,
            &crate::record_display::order_field(codegen, fields),
            explicit_labels.chain(inherited_labels.iter().copied()),
        );
        // Rust evaluates struct fields in their written order too. Do not sort
        // value expressions just because the structural type sorts its labels.
        for entry in entries {
            if result.is_err() {
                return;
            }
            let (name, value) = match (&entry.key, &entry.value) {
                (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(value)) => {
                    (*name, value)
                }
                (HirObjectKey::Spread(_), _) => continue,
                (HirObjectKey::Computed(_), _) => {
                    result = Err(CodegenError {
                        message: "record construction requires static fields on Rust".to_owned(),
                        args: Vec::new(),
                    });
                    return;
                }
                (_, None) => continue,
            };
            let Some(field_ty) = fields.get(&name) else {
                result = Err(CodegenError {
                    message: format!("record construction references unknown field {name:?}"),
                    args: Vec::new(),
                });
                return;
            };
            nested.writer.write(&codegen.rust_field_ident(name));
            nested.writer.write(": ");
            result = generate_ascription_value_expr(&mut nested, value, *field_ty);
            nested.writer.writeln(",");
        }
        if result.is_err() {
            return;
        }
        // Record copy-with-changes (`record { … } ex source`): every omitted
        // label comes from the source, which stays whole. A path or field
        // source names each inherited field and clones it; any other source is
        // evaluated once and cloned whole with struct update syntax.
        if let Some(source) = source {
            result = write_inherited_record_fields(&mut nested, fields, &provided, source);
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

/// Writes the inherited tail of `record { … } ex source`: every label the
/// record literal did not name, taken from `source` by value.
fn write_inherited_record_fields(
    emitter: &mut ExprEmitter<'_, '_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
    provided: &handroll::FxHashSet<radix_lexer::Symbol>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    let bare = matches!(
        source.kind,
        HirExpressionKind::Path(_) | HirExpressionKind::Field(..)
    );
    if !bare {
        emitter.writer.write("..(");
        let result = emitter.generate_narrowed_use(source);
        emitter.writer.writeln(").clone()");
        return result;
    }
    let mut names: Vec<_> = fields
        .iter()
        .filter(|(name, _)| !provided.contains(name))
        .collect();
    names.sort_by_key(|(name, _)| emitter.codegen.resolve_symbol(**name));
    for (name, field_ty) in names {
        let ident = emitter.codegen.rust_field_ident(*name);
        emitter.writer.write(&ident);
        emitter.writer.write(": ");
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write(".");
        emitter.writer.write(&ident);
        if !type_is_trivially_copy_for_move(*field_ty, emitter.types) {
            emitter.writer.write(".clone()");
        }
        emitter.writer.writeln(",");
    }
    Ok(())
}

fn generate_ascription_array_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    source: &HirExpression,
    elem: TypeId,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Array(elements) = &source.kind {
        if elements.is_empty() {
            // Empty vectors need the target element type because Rust cannot
            // infer it from `vec![]` in all generated contexts.
            emitter.writer.write("Vec::<");
            emitter
                .writer
                .write(&type_to_rust(emitter.codegen, elem, emitter.types));
            emitter.writer.write(">::new()");
            return Ok(());
        }
        if elements
            .iter()
            .any(|element| matches!(element, HirArrayElement::Spread(_)))
        {
            // Spread arrays need mutation; the HIR id makes the generated
            // temporary stable and unique within the emitted expression tree.
            let temp = emitter.codegen.temp_name('t', expr_id.0);
            emitter.writer.writeln("{");
            let mut array_result = Ok(());
            let codegen = emitter.codegen;
            let types = emitter.types;
            let policy = emitter.policy;
            emitter.writer.indented(|writer| {
                let mut nested = ExprEmitter::new(codegen, types, writer, policy);
                nested.writer.write("let mut ");
                nested.writer.write(&temp);
                nested.writer.writeln(" = Vec::new();");
                for element in elements {
                    if array_result.is_err() {
                        return;
                    }
                    match element {
                        HirArrayElement::Expr(elem_expr) => {
                            nested.writer.write(&temp);
                            nested.writer.write(".push(");
                            array_result = generate_ascription_value_expr(&mut nested, elem_expr, elem);
                            nested.writer.writeln(");");
                        }
                        HirArrayElement::Spread(elem_expr) => {
                            nested.writer.write(&temp);
                            nested.writer.write(".extend((");
                            array_result = nested.expr(elem_expr);
                            if type_id_is_dynamic_value(elem, types) {
                                nested.writer.writeln(").iter().cloned().map(Into::into));");
                            } else {
                                nested.writer.writeln(").iter().cloned());");
                            }
                        }
                        HirArrayElement::Infer(span) => {
                            array_result = Err(CodegenError {
                                message: format!("unresolved inferred array extent reached Rust codegen at {span:?}"),
                                args: Vec::new(),
                            });
                        }
                    }
                }
                nested.writer.write(&temp);
                nested.writer.newline();
            });
            array_result?;
            emitter.writer.write("}");
            return Ok(());
        }

        emitter.writer.write("vec![");
        for (i, elem_expr) in elements.iter().enumerate() {
            if i > 0 {
                emitter.writer.write(", ");
            }
            let HirArrayElement::Expr(elem_expr) = elem_expr else {
                if let HirArrayElement::Infer(span) = elem_expr {
                    return Err(CodegenError {
                        message: format!(
                            "unresolved inferred array extent reached Rust codegen at {span:?}"
                        ),
                        args: Vec::new(),
                    });
                }
                // Spreads are handled by the mutating branch above.
                continue;
            };
            generate_ascription_value_expr(emitter, elem_expr, elem)?;
        }
        emitter.writer.write("]");
        return Ok(());
    }

    emitter.writer.write("Vec::<");
    emitter
        .writer
        .write(&type_to_rust(emitter.codegen, elem, emitter.types));
    emitter.writer.write(">::new()");
    Ok(())
}

/// A list literal ascribed to `set<T>`: the elements built as the list, then
/// collected so duplicates drop.
fn generate_ascription_set_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    source: &HirExpression,
    elem: TypeId,
) -> Result<(), CodegenError> {
    let shared = emitter.codegen.uses_shared_collection_handles();
    if shared {
        emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(");
    }
    generate_ascription_array_expr(emitter, expr_id, source, elem)?;
    emitter
        .writer
        .write(".into_iter().collect::<std::collections::HashSet<");
    emitter
        .writer
        .write(&type_to_rust(emitter.codegen, elem, emitter.types));
    emitter.writer.write(">>()");
    if shared {
        emitter.writer.write("))");
    }
    Ok(())
}

fn generate_ascription_map_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_id: HirId,
    key_ty: TypeId,
    value_ty: TypeId,
    entries: Option<&[HirObjectField]>,
) -> Result<(), CodegenError> {
    if let Some(entries) = entries {
        // Map construction always states key/value types up front. That avoids
        // depending on insert order or spread contents for Rust type inference.
        if emitter.codegen.uses_shared_collection_handles() {
            emitter
                .writer
                .write("std::rc::Rc::new(std::cell::RefCell::new({");
        } else {
            emitter.writer.write("{");
        }
        let map_name = emitter.codegen.temp_name('t', expr_id.0);
        let mut map_result = Ok(());
        let codegen = emitter.codegen;
        let types = emitter.types;
        let policy = emitter.policy;
        emitter.writer.indented(|writer| {
            let mut nested = ExprEmitter::new(codegen, types, writer, policy);
            nested.writer.write("let mut ");
            nested.writer.write(&map_name);
            nested.writer.write(" = ");
            nested.writer.writeln(&format!(
                "{};",
                empty_map_to_rust(codegen, key_ty, value_ty, types)
            ));
            for field in entries {
                match (&field.key, &field.value) {
                    (HirObjectKey::Spread(expr), _) => {
                        nested.writer.write(&map_name);
                        nested.writer.write(".extend((");
                        if map_result.is_err() {
                            return;
                        }
                        map_result = nested.expr(expr);
                        if type_id_is_dynamic_value(value_ty, types) {
                            nested.writer.writeln(&format!(
                                ").iter().map(|({k}, {w})| ({k}.clone(), {w}.clone().into())));",
                                k = radix_codegen_shared::hygiene::MAP_KEY,
                                w = radix_codegen_shared::hygiene::MAP_VAL
                            ));
                        } else {
                            nested.writer.writeln(&format!(
                                ").iter().map(|({k}, {w})| ({k}.clone(), {w}.clone())));",
                                k = radix_codegen_shared::hygiene::MAP_KEY,
                                w = radix_codegen_shared::hygiene::MAP_VAL
                            ));
                        }
                    }
                    (_, Some(value)) => {
                        nested.writer.write(&map_name);
                        nested.writer.write(".insert(");
                        if map_result.is_err() {
                            return;
                        }
                        map_result = generate_object_map_key(&mut nested, &field.key, key_ty);
                        if map_result.is_err() {
                            return;
                        }
                        nested.writer.write(", ");
                        map_result = generate_ascription_value_expr(&mut nested, value, value_ty);
                        nested.writer.writeln(");");
                    }
                    (_, None) => {}
                }
            }
            nested.writer.write(&map_name);
            nested.writer.newline();
        });
        map_result?;
        emitter.writer.write("}");
        if emitter.codegen.uses_shared_collection_handles() {
            emitter.writer.write("))");
        }
        return Ok(());
    }

    let empty = empty_map_to_rust(emitter.codegen, key_ty, value_ty, emitter.types);
    if emitter.codegen.uses_shared_collection_handles() {
        emitter.writer.write(&format!(
            "std::rc::Rc::new(std::cell::RefCell::new({empty}))"
        ));
    } else {
        emitter.writer.write(&empty);
    }
    Ok(())
}

fn generate_ascription_value_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    target_ty: TypeId,
) -> Result<(), CodegenError> {
    // Nullable array elements / map values (`Vec<Option<T>>` ascription, maps
    // with Option values): typecheck paints a nested struct-literal Verte's
    // `expr.ty` as the `Option<T>` carrier while its `target` stays the
    // non-option construction type. The fallback below re-enters
    // `generate_verte_expr` with the painted carrier, which falls through to the
    // empty-tuple source. Wrap exactly when the target is Option-shaped and the
    // element does not already produce an option (mirror of
    // `write_struct_field_value` / `write_array_element_as_type`); `expr_as_type`
    // with the inner type prefers the Verte's own target, so the wrap carries
    // the real struct value — never `()`.
    if type_id_is_option(target_ty, emitter.types)
        && !expr_may_already_produce_option(emitter.codegen, value, emitter.types)
    {
        emitter.writer.write("Some(");
        emitter.expr_as_type(value, option_inner_or_self(target_ty, emitter.types))?;
        emitter.writer.write(")");
        return Ok(());
    }

    if let Type::Array(elem_ty) = type_from_id(target_ty, emitter.types)
        && type_id_is_dynamic_value(elem_ty, emitter.types)
    {
        return generate_ascription_array_expr(emitter, value.id, value, elem_ty);
    }

    if type_id_is_dynamic_value(target_ty, emitter.types)
        || matches!(
            type_from_id(target_ty, emitter.types),
            Type::Primitive(Primitive::String | Primitive::Value)
        )
    {
        return emitter.expr_as_type(value, target_ty);
    }

    emitter.expr(value)
}

#[cfg(test)]
#[path = "ascription_record_test.rs"]
mod ascription_record_tests;
