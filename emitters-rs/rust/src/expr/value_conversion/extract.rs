//! `valor ↦ genus` extraction: tabula walk, field policy, and nested defaults.
//!
//! Owns the value-to-genus extraction path including missing-field policy
//! (value vs json), nested struct/default recursion, and type-zero defaults.
//! Enters a value expression + target `DefId`; emits Rust source that produces
//! the genus struct.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Owned-arg signatures are the emitter contract.
#![allow(clippy::match_same_arms, clippy::needless_pass_by_value)]
use super::super::super::type_shape::{optional_value_type, type_from_id};
use super::super::super::types::{empty_map_to_rust, type_to_rust};
use super::super::collection::write_struct_field_value;
use super::super::expr_may_already_produce_option;
use super::super::instant_precision::runtime_instant_precision;
use super::{DefId, ExprEmitter, HirExpression, Primitive, RustCodegen, Type, TypeId, TypeTable};
use super::{VALUE_TO_GENUS_FAILED, write_from_value_outcome};
use crate::float_cell::effective_width;
use radix_codegen_shared::CodegenError;

pub(super) fn generate_value_to_genus(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    def_id: DefId,
    target: TypeId,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
    write_value_struct_extract_from_value_expr(
        emitter,
        def_id,
        target,
        ValueMatchSource::Expr(source),
        MissingFieldPolicy::Valor,
    )?;
    write_from_value_outcome(emitter, mark, recovery, VALUE_TO_GENUS_FAILED)
}

/// `valor ↦ list<Genus>` / `valor ↦ tabula<textus, Genus>`: the runtime
/// `FromValor` blanket needs `T: FromValor`, which a user genus has not, so the
/// container is walked element-wise through the genus extraction.
pub(super) fn generate_value_to_aggregate(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    expect_message: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let rust_ty = type_to_rust(emitter.codegen, target, emitter.types);
    let mark = super::super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("(|__valor: &faber::Valor| -> Option<");
    emitter.writer.write(&rust_ty);
    emitter.writer.write("> { ");
    write_value_value_extract_option(emitter, target, "__valor", MissingFieldPolicy::Valor)?;
    emitter.writer.write(" })(&");
    emitter.expr(source)?;
    emitter.writer.write(")");
    write_from_value_outcome(emitter, mark, recovery, expect_message)
}

pub(in crate::expr) fn write_value_struct_extract_from_binding(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    target: TypeId,
    binding: &str,
) -> Result<(), CodegenError> {
    write_value_struct_extract_from_value_expr(
        emitter,
        def_id,
        target,
        ValueMatchSource::Binding(binding),
        MissingFieldPolicy::Valor,
    )
}

pub(in crate::expr) fn write_json_struct_extract_from_binding(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    target: TypeId,
    binding: &str,
) -> Result<(), CodegenError> {
    write_value_struct_extract_from_value_expr(
        emitter,
        def_id,
        target,
        ValueMatchSource::Binding(binding),
        MissingFieldPolicy::Json,
    )
}

enum ValueMatchSource<'e> {
    Expr(&'e HirExpression),
    Binding(&'e str),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MissingFieldPolicy {
    Valor,
    Json,
}

fn write_value_struct_extract_from_value_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    struct_ty: TypeId,
    value_source: ValueMatchSource<'_>,
    missing_policy: MissingFieldPolicy,
) -> Result<(), CodegenError> {
    let struct_name = type_to_rust(emitter.codegen, struct_ty, emitter.types);
    emitter.writer.write("(|| -> Option<");
    emitter.writer.write(&struct_name);
    emitter.writer.write("> { let __tab = match ");
    match value_source {
        ValueMatchSource::Expr(source) => {
            emitter.writer.write("&");
            emitter.expr(source)?;
        }
        ValueMatchSource::Binding(binding) => {
            emitter.writer.write(binding);
        }
    }
    emitter
        .writer
        .write(" { faber::Valor::Tabula(__m) => __m, _ => return None }; Some(");
    emitter.writer.write(&struct_name);
    emitter.writer.write(" { ");
    for field in emitter.codegen.struct_instance_fields(def_id) {
        write_value_genus_field(emitter, def_id, &field, missing_policy)?;
        emitter.writer.write(", ");
    }
    emitter.writer.write("})})()");
    Ok(())
}

fn write_value_genus_field(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    field: &super::super::super::StructFieldInfo<'_>,
    missing_policy: MissingFieldPolicy,
) -> Result<(), CodegenError> {
    let field_name = emitter.codegen.struct_field_value_key(def_id, field);
    let rust_field_name = emitter.codegen.rust_field_ident(field.name);
    emitter.writer.write(&rust_field_name);
    emitter.writer.write(": ");
    let stores_option =
        emitter
            .codegen
            .struct_field_stores_option(def_id, field.name, emitter.types);
    let nullable = optional_value_type(field.ty, emitter.types).is_some();
    let defaultable = field_is_defaultable(
        emitter.codegen,
        emitter.types,
        def_id,
        field,
        missing_policy,
    );

    // S-B1: the wire key is raw `@ json { nomen = «…» }` payload text, so the
    // literal must come from the central escaper — hand-built quotes let a
    // payload `"` close the string mid-expression.
    emitter.writer.write("match __tab.get(");
    super::super::literal::write_rust_string_literal(field_name, emitter.writer);
    emitter.writer.write(") { ");
    if defaultable {
        emitter.writer.write("None => ");
        write_value_missing_field_default(emitter, def_id, field)?;
        emitter.writer.write(", Some(__fv) if __fv.is_nihil() && ");
        emitter.writer.write(if nullable || stores_option {
            "true"
        } else {
            "false"
        });
        emitter.writer.write(" => ");
        write_value_missing_field_default(emitter, def_id, field)?;
        emitter.writer.write(", Some(__fv) => ");
        write_value_field_extract(emitter, field, stores_option, "__fv", missing_policy)?;
        emitter.writer.write(", ");
    } else {
        emitter.writer.write("Some(__fv) => ");
        write_value_field_extract(emitter, field, stores_option, "__fv", missing_policy)?;
        emitter.writer.write(", _ => return None, ");
    }
    emitter.writer.write("}");
    Ok(())
}

fn write_value_field_extract(
    emitter: &mut ExprEmitter<'_, '_>,
    field: &super::super::super::StructFieldInfo<'_>,
    stores_option: bool,
    binding: &str,
    missing_policy: MissingFieldPolicy,
) -> Result<(), CodegenError> {
    let value_ty = optional_value_type(field.ty, emitter.types).unwrap_or(field.ty);
    if stores_option {
        emitter.writer.write("Some(");
    }
    write_value_value_extract_option(emitter, value_ty, binding, missing_policy)?;
    emitter.writer.write("?");
    if stores_option {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Emit strict dynamic extraction for a numerus collection element.
pub(super) fn write_dynamic_numerus_extract_option(
    emitter: &mut ExprEmitter<'_, '_>,
    target: TypeId,
    binding: &str,
) -> Result<(), CodegenError> {
    write_value_value_extract_option(emitter, target, binding, MissingFieldPolicy::Valor)
}

/// Opens a `FromValor` extraction after the target type: `<T` + this.
const FROM_VALOR_OPEN: &str = " as faber::FromValor>::from_valor(";

fn write_value_value_extract_option(
    emitter: &mut ExprEmitter<'_, '_>,
    value_ty: TypeId,
    binding: &str,
    missing_policy: MissingFieldPolicy,
) -> Result<(), CodegenError> {
    if let Type::Struct(nested_id) = type_from_id(value_ty, emitter.types) {
        write_value_struct_extract_from_value_expr(
            emitter,
            nested_id,
            value_ty,
            ValueMatchSource::Binding(binding),
            missing_policy,
        )?;
    } else if let Type::Array(elem_ty) = type_from_id(value_ty, emitter.types) {
        emitter.writer.write("match ");
        emitter.writer.write(binding);
        emitter
            .writer
            .write(" { faber::Valor::Lista(__items) | faber::Valor::Tensor(__items) => __items.iter().map(|__item| ");
        write_value_value_extract_option(emitter, elem_ty, "__item", missing_policy)?;
        emitter
            .writer
            .write(").collect::<Option<Vec<_>>>(), _ => None }");
    } else if let Type::Map(key_ty, value_ty) = type_from_id(value_ty, emitter.types) {
        if !matches!(
            type_from_id(key_ty, emitter.types),
            Type::Primitive(Primitive::String)
        ) {
            return Err(CodegenError::not_yet(
                "valor extraction only supports textus-keyed maps".to_owned(),
                Vec::new(),
            ));
        }
        emitter.writer.write("match ");
        emitter.writer.write(binding);
        emitter
            .writer
            .write(" { faber::Valor::Tabula(__map) => __map.iter().map(|(__k, __v)| { let __v = ");
        write_value_value_extract_option(emitter, value_ty, "__v", missing_policy)?;
        emitter.writer.write(
            "?; Some((__k.clone(), __v)) }).collect::<Option<std::collections::HashMap<_, _>>>(), _ => None }",
        );
        if emitter.codegen.uses_shared_collection_handles() {
            emitter
                .writer
                .write(".map(|__map| std::rc::Rc::new(std::cell::RefCell::new(__map)))");
        }
    } else if matches!(
        type_from_id(value_ty, emitter.types),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    ) {
        let instant_ty = type_from_id(value_ty, emitter.types);
        let Some(precision) = runtime_instant_precision(&instant_ty) else {
            return Err(CodegenError {
                message: "instans genus field missing runtime precision".to_owned(),
                args: Vec::new(),
            });
        };
        emitter.writer.write("faber::Instans::try_from_valor(");
        emitter.writer.write(binding);
        emitter.writer.write(", ");
        emitter.writer.write(precision);
        emitter.writer.write(")");
    } else if matches!(
        type_from_id(value_ty, emitter.types),
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()
    ) {
        emitter
            .writer
            .write("<faber::Magnus as faber::FromValor>::from_valor(");
        emitter.writer.write(binding);
        emitter.writer.write(")");
    } else if let Type::SizedNumeric(Primitive::Int, width) = type_from_id(value_ty, emitter.types)
    {
        emitter
            .writer
            .write("<i64 as faber::FromValor>::from_valor(");
        emitter.writer.write(binding);
        emitter.writer.write(").and_then(|__v| ");
        emitter.writer.write(width.rust_type());
        emitter.writer.write("::try_from(__v).ok())");
    } else if matches!(
        type_from_id(value_ty, emitter.types),
        Type::Primitive(Primitive::String)
    ) {
        if missing_policy == MissingFieldPolicy::Json {
            // A JSON genus extraction checks the field's primitive kind: a
            // number or bool where a `string` is declared fails the extraction.
            // The dynamic `valor` extraction below keeps its number-to-text
            // reading.
            emitter.writer.write("<String");
            emitter.writer.write(FROM_VALOR_OPEN);
            emitter.writer.write(binding);
            emitter.writer.write(")");
        } else {
            emitter.writer.write("match ");
            emitter.writer.write(binding);
            emitter.writer.write(" { faber::Valor::Textus(__v) => Some(__v.clone()), faber::Valor::Numerus(__v) => Some(__v.to_string()), faber::Valor::Fractus(__v) => Some(__v.to_string()), _ => None }");
        }
    } else {
        let extract_ty = value_extract_rust_type(emitter, value_ty);
        let cast_suffix = value_extract_cast_suffix(emitter, value_ty);
        emitter.writer.write("<");
        emitter.writer.write(&extract_ty);
        emitter.writer.write(FROM_VALOR_OPEN);
        emitter.writer.write(binding);
        emitter.writer.write(if cast_suffix.is_some() {
            ").map(|__v| (__v"
        } else {
            ")"
        });
        if let Some(cast) = &cast_suffix {
            emitter.writer.write(")");
            emitter.writer.write(cast);
            emitter.writer.write(")");
        }
    }
    Ok(())
}

fn write_value_missing_field_default(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    field: &super::super::super::StructFieldInfo<'_>,
) -> Result<(), CodegenError> {
    if let Some(init) = field.init.as_deref() {
        return write_struct_field_init_default(emitter, def_id, field, init);
    }
    if emitter
        .codegen
        .struct_field_stores_option(def_id, field.name, emitter.types)
        || optional_value_type(field.ty, emitter.types).is_some()
    {
        emitter.writer.write("None");
        return Ok(());
    }
    write_type_default_value(emitter, field.ty)
}

fn write_struct_field_init_default(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    field: &super::super::super::StructFieldInfo<'_>,
    init: &HirExpression,
) -> Result<(), CodegenError> {
    if emitter
        .codegen
        .struct_field_stores_option(def_id, field.name, emitter.types)
        && !expr_may_already_produce_option(emitter.codegen, init, emitter.types)
    {
        emitter.writer.write("Some(");
        write_struct_field_value(emitter, def_id, field.name, init, None)?;
        emitter.writer.write(")");
    } else {
        write_struct_field_value(emitter, def_id, field.name, init, None)?;
    }
    Ok(())
}

fn write_type_default_value(
    emitter: &mut ExprEmitter<'_, '_>,
    type_id: TypeId,
) -> Result<(), CodegenError> {
    match type_from_id(type_id, emitter.types) {
        Type::Primitive(Primitive::None) => emitter.writer.write("()"),
        Type::Primitive(Primitive::Bool) => emitter.writer.write("false"),
        Type::Primitive(Primitive::Int) => emitter.writer.write("0"),
        Type::Primitive(Primitive::Float) => emitter.writer.write("0.0"),
        Type::Primitive(Primitive::String) => emitter.writer.write("String::new()"),
        Type::Primitive(Primitive::Ascii) => emitter.writer.write("faber::Ascii::new(\"\")"),
        Type::Primitive(Primitive::Bytes) => emitter.writer.write("Vec::new()"),
        Type::Array(_) => emitter.writer.write("Vec::new()"),
        Type::Map(key, value) if emitter.codegen.uses_shared_collection_handles() => {
            let empty = empty_map_to_rust(emitter.codegen, key, value, emitter.types);
            emitter.writer.write(&format!(
                "std::rc::Rc::new(std::cell::RefCell::new({empty}))"
            ));
        }
        Type::Map(key, value) => {
            let empty = empty_map_to_rust(emitter.codegen, key, value, emitter.types);
            emitter.writer.write(&empty);
        }
        Type::Set(_) if emitter.codegen.uses_shared_collection_handles() => emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(HashSet::new()))"),
        Type::Set(_) => emitter.writer.write("HashSet::new()"),
        Type::Struct(def_id) => write_default_struct_value(emitter, def_id)?,
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            emitter.writer.write("faber::Magnus::zero()");
        }
        Type::SizedNumeric(Primitive::Int | Primitive::Float, width) => {
            emitter.writer.write("0 as ");
            emitter.writer.write(width.rust_type());
        }
        Type::Tensor(_, _) => emitter.writer.write("faber::Tensor::vacua()"),
        _ => {
            return Err(CodegenError {
                message: "valor genus extraction: field type has no default for missing JSON key"
                    .to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

fn write_default_struct_value(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
) -> Result<(), CodegenError> {
    if !struct_all_fields_defaultable(emitter.codegen, emitter.types, def_id) {
        return Err(CodegenError {
            message: "valor genus extraction: nested genus is mandatory when absent".to_owned(),
            args: Vec::new(),
        });
    }
    emitter
        .writer
        .write(&emitter.codegen.rust_type_path_for_def(def_id));
    emitter.writer.write(" { ");
    for field in emitter.codegen.struct_instance_fields(def_id) {
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident(field.name));
        emitter.writer.write(": ");
        write_type_default_value(emitter, field.ty)?;
        emitter.writer.write(", ");
    }
    emitter.writer.write("}");
    Ok(())
}

fn struct_all_fields_defaultable(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    codegen
        .struct_instance_fields(def_id)
        .iter()
        .all(|field| field_is_defaultable(codegen, types, def_id, field, MissingFieldPolicy::Valor))
}

fn field_is_defaultable(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
    field: &super::super::super::StructFieldInfo<'_>,
    missing_policy: MissingFieldPolicy,
) -> bool {
    field.init.is_some()
        || codegen.struct_field_stores_option(def_id, field.name, types)
        || optional_value_type(field.ty, types).is_some()
        || matches!(missing_policy, MissingFieldPolicy::Valor)
            && type_has_natural_zero(codegen, types, field.ty)
}

fn type_has_natural_zero(codegen: &RustCodegen<'_>, types: &TypeTable, type_id: TypeId) -> bool {
    match type_from_id(type_id, types) {
        Type::Primitive(
            Primitive::None
            | Primitive::Bool
            | Primitive::Int
            | Primitive::Float
            | Primitive::String
            | Primitive::Ascii
            | Primitive::Bytes,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        | Type::Array(_)
        | Type::Map(_, _)
        | Type::Set(_)
        | Type::Tensor(_, _) => true,
        Type::Struct(def_id) => struct_all_fields_defaultable(codegen, types, def_id),
        _ => false,
    }
}

fn value_extract_rust_type(emitter: &mut ExprEmitter<'_, '_>, type_id: TypeId) -> String {
    match type_from_id(type_id, emitter.types) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            "faber::Magnus".to_owned()
        }
        Type::SizedNumeric(Primitive::Int, _) => "i64".to_owned(),
        Type::SizedNumeric(Primitive::Float, _) => "f64".to_owned(),
        _ => type_to_rust(emitter.codegen, type_id, emitter.types),
    }
}

fn value_extract_cast_suffix(emitter: &mut ExprEmitter<'_, '_>, type_id: TypeId) -> Option<String> {
    effective_width(emitter.types, type_id)
        .filter(|width| !width.is_unbounded())
        .map(|width| format!(" as {}", width.rust_type()))
}
