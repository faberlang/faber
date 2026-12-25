//! Consumer-side emission for carried producer struct field defaults.

use super::collection::{
    instantiated_struct_field_type, struct_field_stores_option, write_omitted_struct_fields,
    write_struct_field_value,
};
use super::literal::{
    apply_regex_flags, decimal_target_width, rust_float_literal, write_decimal_carrier,
    write_owned_text_suffix, write_rust_string_literal,
};
use super::trap_form::{self, TrapKind};
use super::{CodegenError, ExprEmitter, type_from_id};
use crate::carried_defaults::{
    CarriedStructFieldDefault, ImportedDefaultArrayElement, ImportedDefaultConversionTarget,
    ImportedDefaultObjectKey, ImportedEnumVariantTarget, ImportedFieldDefault,
    ImportedFieldLiteral, ImportedOwnedJsonValue, ImportedStructDefaultTarget,
};
use crate::runtime_spelling::runtime_helper;
use crate::type_shape::{option_inner_or_self, type_id_is_option, type_is_dynamic_value_storage};
use crate::types::type_to_rust;
use handroll::FxHashSet;
use radix_codegen_shared::runtime_api::REGEX_LITERAL_OR_TRAP;
use radix_hir::{DefId, HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp};
use radix_lexer::Span;
use radix_types::{Primitive, Type, TypeId, TypeTable};

#[allow(clippy::too_many_arguments)]
pub(super) fn write_carried_struct_field_default(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    field_name: &str,
    field_ty: TypeId,
    field_sponte: bool,
    field_shared: bool,
    default: &ImportedFieldDefault,
    struct_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let field_sym = emitter.codegen.interner().lookup(field_name);
    let effective_field_ty = field_sym
        .and_then(|sym| emitter.codegen.struct_field_info(def_id, sym))
        .and_then(|info| {
            struct_ty
                .and_then(|s_ty| instantiated_struct_field_type(emitter.types, def_id, s_ty, &info))
        })
        .unwrap_or(field_ty);

    if let Some(sym) = field_sym
        && let Some(hir_expr) = default.to_hir_expression(emitter.codegen.interner())
    {
        let hir_expr = substitute_empty_generic_ty(hir_expr, effective_field_ty, emitter.types);
        return write_struct_field_value(emitter, def_id, sym, &hir_expr, struct_ty);
    }

    let boxed = field_sym.and_then(|sym| emitter.codegen.boxed_field(def_id, sym));
    let stores_option = field_sym.map_or_else(
        || field_sponte || type_id_is_option(effective_field_ty, emitter.types),
        |sym| struct_field_stores_option(emitter.codegen, def_id, sym, struct_ty, emitter.types),
    );
    let produces_option = default_produces_option(default, emitter.types);
    let box_ty = emitter.codegen.rust_box_path();

    if let Some(boxed) = boxed {
        match boxed {
            crate::recursive_fields::BoxedField::Direct => {
                emitter.writer.write(&format!("{box_ty}::new("));
                write_default_value(emitter, default, Some(effective_field_ty))?;
                emitter.writer.write(")");
            }
            crate::recursive_fields::BoxedField::Nullable => {
                if matches!(
                    default,
                    ImportedFieldDefault::Literal {
                        value: ImportedFieldLiteral::Nil,
                        ..
                    }
                ) {
                    emitter.writer.write("None");
                } else if produces_option {
                    emitter.writer.write("Option::map(");
                    write_default_value(emitter, default, Some(effective_field_ty))?;
                    emitter.writer.write(&format!(", {box_ty}::new)"));
                } else {
                    emitter.writer.write(&format!("Some({box_ty}::new("));
                    write_default_value(
                        emitter,
                        default,
                        Some(option_inner_or_self(effective_field_ty, emitter.types)),
                    )?;
                    emitter.writer.write("))");
                }
            }
        }
        return Ok(());
    }

    if field_shared {
        emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(");
        write_unboxed_default(
            emitter,
            default,
            effective_field_ty,
            stores_option,
            produces_option,
        )?;
        emitter.writer.write("))");
        return Ok(());
    }

    write_unboxed_default(
        emitter,
        default,
        effective_field_ty,
        stores_option,
        produces_option,
    )
}

fn substitute_empty_generic_ty(
    mut expr: HirExpression,
    effective_field_ty: TypeId,
    types: &TypeTable,
) -> HirExpression {
    if matches!(expr.kind, HirExpressionKind::Empty) {
        let target_ty = option_inner_or_self(effective_field_ty, types);
        let (_, peeled) = types.peel_access_marker(target_ty);
        if expr.ty.is_none() || !matches!(types.get(peeled), Type::Param(_)) {
            expr.ty = Some(peeled);
        }
    }
    expr
}

fn default_produces_option(default: &ImportedFieldDefault, types: &TypeTable) -> bool {
    match default {
        ImportedFieldDefault::Literal {
            value: ImportedFieldLiteral::Nil,
            ..
        } => true,
        ImportedFieldDefault::Ascribe { target, .. } => type_id_is_option(*target, types),
        ImportedFieldDefault::Conversion {
            target: ImportedDefaultConversionTarget::Type(target),
            ..
        } => type_id_is_option(*target, types),
        _ => false,
    }
}

fn write_unboxed_default(
    emitter: &mut ExprEmitter<'_, '_>,
    default: &ImportedFieldDefault,
    field_ty: TypeId,
    stores_option: bool,
    produces_option: bool,
) -> Result<(), CodegenError> {
    if stores_option && !produces_option {
        let inner_ty = option_inner_or_self(field_ty, emitter.types);
        emitter.writer.write("Some(");
        write_default_value(emitter, default, Some(inner_ty))?;
        emitter.writer.write(")");
        return Ok(());
    }
    if type_is_dynamic_value_storage(field_ty, emitter.types)
        && matches!(
            default,
            ImportedFieldDefault::Literal {
                value: ImportedFieldLiteral::Nil,
                ..
            }
        )
    {
        emitter.writer.write("faber::Valor::Nihil");
        return Ok(());
    }
    write_default_value(emitter, default, Some(field_ty))
}

fn write_default_value(
    emitter: &mut ExprEmitter<'_, '_>,
    default: &ImportedFieldDefault,
    target_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(hir_expr) = default.to_hir_expression(emitter.codegen.interner()) {
        let hir_expr = match target_ty {
            Some(ty) => substitute_empty_generic_ty(hir_expr, ty, emitter.types),
            None => hir_expr,
        };
        if let Some(ty) = target_ty {
            let stored = option_inner_or_self(ty, emitter.types);
            if matches!(
                hir_expr.kind,
                HirExpressionKind::Literal(HirLiteral::Int(_))
            ) && matches!(emitter.types.get(stored), Type::Primitive(Primitive::Float))
            {
                if let HirExpressionKind::Literal(HirLiteral::Int(value)) = hir_expr.kind {
                    emitter.writer.write(&format!("{value}.0"));
                    return Ok(());
                }
            }
            return emitter.expr_as_type(&hir_expr, stored);
        }
        return emitter.expr(&hir_expr);
    }

    match default {
        ImportedFieldDefault::Empty { ty } => {
            let effective = target_ty
                .map(|t| option_inner_or_self(t, emitter.types))
                .or(*ty);
            let hir = HirExpression {
                id: HirId(0),
                kind: HirExpressionKind::Empty,
                ty: effective,
                span: Span::default(),
            };
            super::generate_vacua_expr(&hir, emitter)
        }
        ImportedFieldDefault::Literal { value, ty } => {
            write_default_literal(emitter, value, target_ty.or(*ty))
        }
        ImportedFieldDefault::Unary { op, operand, ty } => {
            write_default_unary(emitter, *op, operand, target_ty.or(*ty))
        }
        ImportedFieldDefault::Binary { op, lhs, rhs, ty } => {
            write_default_binary(emitter, *op, lhs, rhs, target_ty.or(*ty))
        }
        ImportedFieldDefault::Array { elements, ty } => {
            write_default_array(emitter, elements, target_ty.or(*ty))
        }
        ImportedFieldDefault::Tuple {
            elements,
            type_args,
            ty,
        } => write_default_tuple(emitter, elements, type_args.as_deref(), target_ty.or(*ty)),
        ImportedFieldDefault::FormatCall { template, args, .. } => {
            write_default_format_call(emitter, template, args)
        }
        ImportedFieldDefault::Widen {
            operand, from, to, ..
        } => write_default_widen(emitter, operand, *from, *to),
        ImportedFieldDefault::Ascribe {
            source,
            target,
            entries,
            ..
        } => write_default_ascribe(emitter, source, *target, entries.as_deref()),
        ImportedFieldDefault::Conversion {
            source,
            target,
            params,
            recovery,
            ..
        } => write_default_conversion(emitter, source, target, params, recovery.as_deref()),
        ImportedFieldDefault::Struct { target, fields, ty } => {
            write_default_struct(emitter, target, fields, target_ty.or(*ty))
        }
        ImportedFieldDefault::EnumVariant { target, args, .. } => {
            write_default_enum_variant(emitter, target, args)
        }
    }
}

fn write_default_literal(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &ImportedFieldLiteral,
    ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let target = ty.map(|t| option_inner_or_self(t, emitter.types));
    let dynamic_valor = target.is_some_and(|t| type_is_dynamic_value_storage(t, emitter.types));
    match value {
        ImportedFieldLiteral::String(text) => {
            if dynamic_valor {
                emitter.writer.write("faber::Valor::Textus(");
                write_rust_string_literal(text, emitter.writer);
                write_owned_text_suffix(emitter.writer);
                emitter.writer.write(")");
                return Ok(());
            }
            if let Some(cap) = target.and_then(|t| {
                super::literal::bounded_string_capacity_for_type(emitter.codegen, t, emitter.types)
            }) {
                emitter.writer.write(&trap_form::ok_open());
                emitter.writer.write("faber::TextusN::<");
                emitter.writer.write(&cap);
                emitter.writer.write(">::new(");
                write_rust_string_literal(text, emitter.writer);
                emitter.writer.write(")");
                emitter.writer.write(&trap_form::ok_close(TrapKind::Other(
                    "text literal validation failed",
                )));
                return Ok(());
            }
            write_rust_string_literal(text, emitter.writer);
            let needs_owned = target.is_some_and(|t| {
                matches!(
                    type_from_id(emitter.types.peel_access_marker(t).1, emitter.types),
                    Type::Primitive(Primitive::String)
                )
            });
            if needs_owned {
                write_owned_text_suffix(emitter.writer);
            }
            Ok(())
        }
        ImportedFieldLiteral::FloatText { value, text, .. } => {
            if let Some(width) = decimal_target_width(target, Some(emitter.types)) {
                return write_decimal_carrier(text, width, emitter.writer);
            }
            emitter
                .writer
                .write(&rust_float_literal(*value, target, Some(emitter.types)));
            Ok(())
        }
        ImportedFieldLiteral::Ascii(decoded) => {
            if let Some(cap) = target.and_then(|t| {
                super::literal::bounded_ascii_capacity_for_type(emitter.codegen, t, emitter.types)
            }) {
                if cap == "1" {
                    emitter.writer.write("faber::Ascii::new(");
                    write_rust_string_literal(decoded, emitter.writer);
                    emitter.writer.write(")");
                } else {
                    emitter.writer.write(&trap_form::ok_open());
                    emitter.writer.write("faber::AsciiN::<");
                    emitter.writer.write(&cap);
                    emitter.writer.write(">::new(");
                    write_rust_string_literal(decoded, emitter.writer);
                    emitter.writer.write(")");
                    emitter.writer.write(&trap_form::ok_close(TrapKind::Other(
                        "ascii literal validated",
                    )));
                }
            } else {
                emitter.writer.write("faber::Ascii::new(");
                write_rust_string_literal(decoded, emitter.writer);
                emitter.writer.write(")");
            }
            Ok(())
        }
        ImportedFieldLiteral::Bytes(raw_hex) => {
            let bytes = radix_lexer::byte_literal::decode_hex_bytes(raw_hex).map_err(|err| {
                CodegenError {
                    message: format!("list<b8> literal failed codegen validation: {err:?}"),
                    args: Vec::new(),
                }
            })?;
            emitter.writer.write(if emitter.policy.in_const_item {
                "&["
            } else {
                "vec!["
            });
            for (idx, byte) in bytes.iter().enumerate() {
                if idx > 0 {
                    emitter.writer.write(", ");
                }
                emitter.writer.write(&format!("0x{byte:02x}"));
            }
            emitter.writer.write("]");
            Ok(())
        }
        ImportedFieldLiteral::Regex { pattern, flags } => {
            let regex_pattern = apply_regex_flags(pattern, flags.as_deref());
            emitter
                .writer
                .write(&runtime_helper(&REGEX_LITERAL_OR_TRAP));
            emitter.writer.write("(");
            write_rust_string_literal(&regex_pattern, emitter.writer);
            emitter.writer.write(")");
            Ok(())
        }
        ImportedFieldLiteral::JsonValue(json) => {
            emitter.writer.write(&trap_form::ok_open());
            emitter.writer.write("faber::Json::try_from(");
            write_owned_json_value(emitter, json);
            emitter.writer.write(")");
            emitter.writer.write(&trap_form::ok_close(TrapKind::Other(
                "compiler-proven JSON literal",
            )));
            Ok(())
        }
        ImportedFieldLiteral::Int(n) => {
            let hir = HirLiteral::Int(*n);
            super::literal::generate_literal_with_type(
                emitter.codegen,
                &hir,
                target,
                Some(emitter.types),
                emitter.writer,
            )
        }
        ImportedFieldLiteral::BigInt(digits) => {
            let hir = HirLiteral::BigInt(digits.clone());
            super::literal::generate_literal_with_type(
                emitter.codegen,
                &hir,
                target,
                Some(emitter.types),
                emitter.writer,
            )
        }
        ImportedFieldLiteral::Infinity => super::literal::generate_literal_with_type(
            emitter.codegen,
            &HirLiteral::Infinity,
            target,
            Some(emitter.types),
            emitter.writer,
        ),
        ImportedFieldLiteral::NaN => super::literal::generate_literal_with_type(
            emitter.codegen,
            &HirLiteral::NaN,
            target,
            Some(emitter.types),
            emitter.writer,
        ),
        ImportedFieldLiteral::Float(f) => super::literal::generate_literal_with_type(
            emitter.codegen,
            &HirLiteral::Float(*f),
            target,
            Some(emitter.types),
            emitter.writer,
        ),
        ImportedFieldLiteral::Bool(b) => {
            emitter.writer.write(if *b { "true" } else { "false" });
            Ok(())
        }
        ImportedFieldLiteral::Nil => {
            emitter.writer.write(if dynamic_valor {
                "faber::Valor::Nihil"
            } else {
                "None"
            });
            Ok(())
        }
    }
}

fn write_owned_json_value(emitter: &mut ExprEmitter<'_, '_>, value: &ImportedOwnedJsonValue) {
    match value {
        ImportedOwnedJsonValue::Object(members) => {
            let value_ty = emitter.codegen.value_rust_ident();
            emitter.writer.write(&format!(
                "faber::Valor::Tabula(faber::Tabula::new({{ let mut __m = std::collections::BTreeMap::<String, {value_ty}>::new(); ",
            ));
            for (key, val) in members {
                emitter.writer.write("__m.insert(");
                write_rust_string_literal(key, emitter.writer);
                write_owned_text_suffix(emitter.writer);
                emitter.writer.write(", ");
                write_owned_json_value(emitter, val);
                emitter.writer.write("); ");
            }
            emitter.writer.write("__m }))");
        }
        ImportedOwnedJsonValue::Array(items) => {
            emitter.writer.write("faber::Valor::Lista(vec![");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    emitter.writer.write(", ");
                }
                write_owned_json_value(emitter, item);
            }
            emitter.writer.write("])");
        }
        ImportedOwnedJsonValue::String(text) => {
            emitter.writer.write("faber::Valor::Textus(");
            write_rust_string_literal(text, emitter.writer);
            write_owned_text_suffix(emitter.writer);
            emitter.writer.write(")");
        }
        ImportedOwnedJsonValue::Int(n) => {
            emitter
                .writer
                .write(&format!("faber::Valor::Numerus({n}i64)"));
        }
        ImportedOwnedJsonValue::Float(n) => {
            emitter
                .writer
                .write(&format!("faber::Valor::Fractus({n}_f64)"));
        }
        ImportedOwnedJsonValue::Bool(b) => {
            emitter
                .writer
                .write(&format!("faber::Valor::Bivalens({b})"));
        }
        ImportedOwnedJsonValue::Null => emitter.writer.write("faber::Valor::Nihil"),
    }
}

fn write_default_unary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &ImportedFieldDefault,
    ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if matches!(op, HirUnOp::Neg)
        && let ImportedFieldDefault::Literal {
            value: ImportedFieldLiteral::FloatText { value, text, .. },
            ..
        } = operand
    {
        let target = ty.map(|t| option_inner_or_self(t, emitter.types));
        if let Some(width) = decimal_target_width(target, Some(emitter.types)) {
            return write_decimal_carrier(&format!("-{text}"), width, emitter.writer);
        }
        emitter.writer.write("-");
        emitter
            .writer
            .write(&rust_float_literal(*value, target, Some(emitter.types)));
        return Ok(());
    }
    let prefix = match op {
        HirUnOp::Neg => "-",
        HirUnOp::Not | HirUnOp::BitNot => "!",
    };
    emitter.writer.write(prefix);
    write_default_value(emitter, operand, ty)
}

fn write_default_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &ImportedFieldDefault,
    rhs: &ImportedFieldDefault,
    ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let target = ty.map(|t| option_inner_or_self(t, emitter.types));
    if matches!(op, HirBinOp::Add)
        && target.is_some_and(|t| {
            matches!(
                type_from_id(emitter.types.peel_access_marker(t).1, emitter.types),
                Type::Primitive(Primitive::String)
            )
        })
    {
        emitter.writer.write("format!(\"{}{}\", ");
        write_default_value(emitter, lhs, None)?;
        emitter.writer.write(", ");
        write_default_value(emitter, rhs, None)?;
        emitter.writer.write(")");
        return Ok(());
    }
    let op_str = super::ops::binop_to_rust(op)?;
    emitter.writer.write("(");
    write_default_value(emitter, lhs, target)?;
    emitter.writer.write(&format!(" {op_str} "));
    write_default_value(emitter, rhs, target)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_default_array(
    emitter: &mut ExprEmitter<'_, '_>,
    elements: &[ImportedDefaultArrayElement],
    ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let target = ty.map(|t| option_inner_or_self(t, emitter.types));
    let elem_ty = target.and_then(|t| match type_from_id(t, emitter.types) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => Some(elem),
        _ => None,
    });
    let has_spread = elements
        .iter()
        .any(|elem| matches!(elem, ImportedDefaultArrayElement::Spread(_)));
    if !has_spread
        && elements.is_empty()
        && let Some(t) = target
        && let Type::BoundedArray { element, capacity } = type_from_id(t, emitter.types)
    {
        let elem_rust = type_to_rust(emitter.codegen, element, emitter.types);
        let cap = crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
        emitter
            .writer
            .write(&format!("faber::ListaN::<{elem_rust}, {cap}>::empty()"));
        return Ok(());
    }
    if has_spread {
        emitter.writer.write("{ let mut __arr = Vec::new(); ");
        for elem in elements {
            match elem {
                ImportedDefaultArrayElement::Expr(inner) => {
                    emitter.writer.write("__arr.push(");
                    write_array_elem(emitter, inner, elem_ty)?;
                    emitter.writer.write("); ");
                }
                ImportedDefaultArrayElement::Spread(inner) => {
                    emitter.writer.write("__arr.extend(");
                    write_default_value(emitter, inner, None)?;
                    emitter.writer.write(".iter().cloned()); ");
                }
            }
        }
        emitter.writer.write("__arr }");
        return Ok(());
    }
    emitter.writer.write(if emitter.policy.in_const_item {
        "&["
    } else {
        "vec!["
    });
    for (idx, elem) in elements.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        if let ImportedDefaultArrayElement::Expr(inner) = elem {
            write_array_elem(emitter, inner, elem_ty)?;
        }
    }
    emitter.writer.write("]");
    Ok(())
}

fn write_array_elem(
    emitter: &mut ExprEmitter<'_, '_>,
    elem: &ImportedFieldDefault,
    elem_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(ty) = elem_ty
        && type_id_is_option(ty, emitter.types)
        && !default_produces_option(elem, emitter.types)
    {
        let inner = option_inner_or_self(ty, emitter.types);
        emitter.writer.write("Some(");
        write_default_value(emitter, elem, Some(inner))?;
        emitter.writer.write(")");
        return Ok(());
    }
    write_default_value(emitter, elem, elem_ty)
}

fn write_default_tuple(
    emitter: &mut ExprEmitter<'_, '_>,
    elements: &[ImportedFieldDefault],
    type_args: Option<&[TypeId]>,
    ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let tuple_elems: Vec<TypeId> = type_args
        .map(<[TypeId]>::to_vec)
        .or_else(|| {
            ty.and_then(|t| {
                match type_from_id(option_inner_or_self(t, emitter.types), emitter.types) {
                    Type::Tuple(elems) => Some(elems),
                    _ => None,
                }
            })
        })
        .unwrap_or_default();
    emitter.writer.write("(");
    for (idx, elem) in elements.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        write_array_elem(emitter, elem, tuple_elems.get(idx).copied())?;
    }
    if elements.len() == 1 {
        emitter.writer.write(",");
    }
    emitter.writer.write(")");
    Ok(())
}

fn write_default_format_call(
    emitter: &mut ExprEmitter<'_, '_>,
    template: &str,
    args: &[ImportedFieldDefault],
) -> Result<(), CodegenError> {
    let fmt = template
        .replace('{', "{{")
        .replace('}', "}}")
        .replace('§', "{}");
    emitter.writer.write("format!(");
    write_rust_string_literal(&fmt, emitter.writer);
    for arg in args {
        emitter.writer.write(", ");
        write_default_value(emitter, arg, None)?;
    }
    emitter.writer.write(")");
    Ok(())
}

fn write_default_widen(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &ImportedFieldDefault,
    _from: TypeId,
    to: TypeId,
) -> Result<(), CodegenError> {
    write_default_value(emitter, operand, Some(to))
}

fn write_default_ascribe(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &ImportedFieldDefault,
    target: TypeId,
    entries: Option<&[crate::carried_defaults::ImportedDefaultObjectField]>,
) -> Result<(), CodegenError> {
    if let Some(entries) = entries
        && let Type::Struct(def_id) =
            type_from_id(option_inner_or_self(target, emitter.types), emitter.types)
    {
        let mut fields = Vec::new();
        for entry in entries {
            if let (
                ImportedDefaultObjectKey::Ident(name) | ImportedDefaultObjectKey::String(name),
                Some(val),
            ) = (&entry.key, &entry.value)
            {
                fields.push((name.clone(), val.clone()));
            }
        }
        return write_default_struct(
            emitter,
            &ImportedStructDefaultTarget::Mapped(def_id),
            &fields,
            Some(target),
        );
    }
    if type_id_is_option(target, emitter.types) && !default_produces_option(source, emitter.types) {
        let inner = option_inner_or_self(target, emitter.types);
        emitter.writer.write("Some(");
        write_default_value(emitter, source, Some(inner))?;
        emitter.writer.write(")");
        return Ok(());
    }
    write_default_value(emitter, source, Some(target))
}

fn write_default_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &ImportedFieldDefault,
    target: &ImportedDefaultConversionTarget,
    _params: &[String],
    _recovery: Option<&ImportedFieldDefault>,
) -> Result<(), CodegenError> {
    match target {
        ImportedDefaultConversionTarget::Type(ty) => {
            write_default_value(emitter, source, Some(*ty))
        }
    }
}

fn write_default_struct(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &ImportedStructDefaultTarget,
    fields: &[(String, ImportedFieldDefault)],
    struct_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    match target {
        ImportedStructDefaultTarget::Mapped(def_id) => {
            emitter
                .writer
                .write(&emitter.codegen.rust_type_path_for_def(*def_id));
            let suffix =
                emitter
                    .codegen
                    .nominal_policy_suffix(*def_id, struct_ty, emitter.types)?;
            emitter.writer.write(&suffix);
            emitter.writer.writeln(" {");
            let mut provided = FxHashSet::default();
            let codegen = emitter.codegen;
            let types = emitter.types;
            let policy = emitter.policy;
            let mut result = Ok(());
            emitter.writer.indented(|writer| {
                let mut nested = ExprEmitter::new(codegen, types, writer, policy);
                for (name, val) in fields {
                    if let Some(sym) = codegen.interner().lookup(name) {
                        provided.insert(sym);
                    }
                    nested.writer.write(&codegen.rust_field_ident_str(name));
                    nested.writer.write(": ");
                    let field_info = codegen
                        .interner()
                        .lookup(name)
                        .and_then(|sym| codegen.struct_field_info(*def_id, sym));
                    let field_ty = field_info
                        .as_ref()
                        .map(|info| info.ty)
                        .or_else(|| codegen.carried_field_ty(*def_id, name));
                    let field_sponte = field_info.as_ref().is_some_and(|info| info.sponte);
                    let field_shared = field_info.as_ref().is_some_and(|info| info.shared);
                    if let Some(ty) = field_ty {
                        result = write_carried_struct_field_default(
                            &mut nested,
                            *def_id,
                            name,
                            ty,
                            field_sponte,
                            field_shared,
                            val,
                            struct_ty,
                        );
                    } else {
                        result = write_default_value(&mut nested, val, None);
                    }
                    if result.is_err() {
                        return;
                    }
                    nested.writer.writeln(",");
                }
                result = write_omitted_struct_fields(&mut nested, *def_id, &provided, struct_ty);
            });
            result?;
            emitter.writer.write("}");
            Ok(())
        }
        ImportedStructDefaultTarget::External { rust_path, omitted } => {
            emitter.writer.write(rust_path);
            emitter.writer.writeln(" {");
            let codegen = emitter.codegen;
            let types = emitter.types;
            let policy = emitter.policy;
            let mut result = Ok(());
            emitter.writer.indented(|writer| {
                let mut nested = ExprEmitter::new(codegen, types, writer, policy);
                for (name, val) in fields {
                    nested.writer.write(&codegen.rust_field_ident_str(name));
                    nested.writer.write(": ");
                    result = write_default_value(&mut nested, val, None);
                    if result.is_err() {
                        return;
                    }
                    nested.writer.writeln(",");
                }
                for carried in omitted {
                    if result.is_err() {
                        return;
                    }
                    result = write_carried_external_omitted_field(&mut nested, carried);
                    nested.writer.writeln(",");
                }
            });
            result?;
            emitter.writer.write("}");
            Ok(())
        }
    }
}

fn write_carried_external_omitted_field(
    emitter: &mut ExprEmitter<'_, '_>,
    carried: &CarriedStructFieldDefault,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&emitter.codegen.rust_field_ident_str(&carried.name));
    emitter.writer.write(": ");
    if let Some(init) = &carried.init {
        let stores_option = carried.sponte || type_id_is_option(carried.ty, emitter.types);
        let produces_option = default_produces_option(init, emitter.types);
        write_unboxed_default(emitter, init, carried.ty, stores_option, produces_option)
    } else if type_is_dynamic_value_storage(carried.ty, emitter.types) {
        emitter.writer.write("faber::Valor::Nihil");
        Ok(())
    } else {
        emitter.writer.write("None");
        Ok(())
    }
}

fn write_default_enum_variant(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &ImportedEnumVariantTarget,
    args: &[(Option<String>, ImportedFieldDefault)],
) -> Result<(), CodegenError> {
    let mut arg_types: Option<Vec<TypeId>> = None;
    let mut arg_names: Option<Vec<String>> = None;
    match target {
        ImportedEnumVariantTarget::MappedVariant { variant_def } => {
            if let Some(variant) = emitter.codegen.variant_info(*variant_def) {
                emitter
                    .writer
                    .write(&emitter.codegen.rust_type_path_for_def(variant.enum_def));
                emitter.writer.write("::");
                emitter
                    .writer
                    .write(emitter.codegen.resolve_def(*variant_def));
                arg_types = Some(variant.field_types.clone());
                arg_names = Some(
                    variant
                        .fields
                        .iter()
                        .map(|sym| emitter.codegen.resolve_symbol(*sym).to_owned())
                        .collect(),
                );
            } else {
                emitter
                    .writer
                    .write(&emitter.codegen.rust_type_path_for_def(*variant_def));
            }
        }
        ImportedEnumVariantTarget::MappedEnum {
            enum_def,
            variant_name,
        } => {
            emitter
                .writer
                .write(&emitter.codegen.rust_type_path_for_def(*enum_def));
            emitter.writer.write("::");
            emitter
                .writer
                .write(&crate::ident::rust_ident(variant_name));
        }
        ImportedEnumVariantTarget::External {
            rust_path,
            variant_name,
        } => {
            emitter.writer.write(rust_path);
            emitter.writer.write("::");
            emitter
                .writer
                .write(&crate::ident::rust_ident(variant_name));
        }
    }
    if args.is_empty() {
        return Ok(());
    }
    emitter.writer.write(" { ");
    for (idx, (name, val)) in args.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        let field_name = name.as_deref().or_else(|| {
            arg_names
                .as_ref()
                .and_then(|names| names.get(idx))
                .map(String::as_str)
        });
        if let Some(field_name) = field_name {
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident_str(field_name));
            emitter.writer.write(": ");
        }
        let field_ty = arg_types.as_ref().and_then(|tys| tys.get(idx).copied());
        if let Some(ty) = field_ty
            && type_id_is_option(ty, emitter.types)
            && !default_produces_option(val, emitter.types)
        {
            let inner = option_inner_or_self(ty, emitter.types);
            emitter.writer.write("Some(");
            write_default_value(emitter, val, Some(inner))?;
            emitter.writer.write(")");
        } else {
            write_default_value(emitter, val, field_ty)?;
        }
    }
    emitter.writer.write(" }");
    Ok(())
}
