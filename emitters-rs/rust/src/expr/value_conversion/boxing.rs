//! `genus ↦ valor` boxing into `Valor::Tabula` (and nested struct recursion).
//!
//! Owns the genus-to-value boxing path including JSON-mode instans serialization
//! and recursive struct field traversal. Enters a struct expression + `DefId`;
//! emits Rust source that produces `Valor::Tabula`.

use super::{DefId, ExprEmitter, HirExpression, Primitive, Type, TypeId};
use crate::expr::literal::{write_owned_text_suffix, write_rust_string_literal};
use crate::module::StructFieldInfo;
use crate::type_shape::{optional_value_type, type_from_id};
use radix_codegen_shared::CodegenError;

#[derive(Clone, Copy)]
enum ValueBoxingMode {
    BroadValue,
    Json,
}

pub(in crate::expr) fn generate_genus_to_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    def_id: DefId,
) -> Result<(), CodegenError> {
    generate_genus_to_value_with_mode(emitter, source, def_id, ValueBoxingMode::BroadValue)
}

pub(in crate::expr) fn generate_json_genus_to_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    def_id: DefId,
) -> Result<(), CodegenError> {
    generate_genus_to_value_with_mode(emitter, source, def_id, ValueBoxingMode::Json)
}

fn generate_genus_to_value_with_mode(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    def_id: DefId,
    mode: ValueBoxingMode,
) -> Result<(), CodegenError> {
    let fields = emitter.codegen.struct_instance_fields(def_id);
    emitter
        .writer
        .write("faber::Valor::Tabula(faber::Tabula::genus({ let __s = (");
    emitter.expr(source)?;
    emitter
        .writer
        .write(").clone(); let mut __m = std::collections::BTreeMap::new(); ");
    for field in &fields {
        let field_key = emitter.codegen.struct_field_value_key(def_id, field);
        // S-B1: the wire key is raw `@ json { nomen = «…» }` payload text, so
        // the literal must come from the central escaper — hand-built quotes
        // let a payload `"` close the string mid-expression.
        emitter.writer.write("__m.insert(");
        write_rust_string_literal(field_key, emitter.writer);
        write_owned_text_suffix(emitter.writer);
        emitter.writer.write(", ");
        write_genus_field_into_value(emitter, def_id, field, "__s", mode)?;
        emitter.writer.write("); ");
    }
    emitter.writer.write("__m }, vec![");
    for (index, field) in fields.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        let field_key = emitter.codegen.struct_field_value_key(def_id, field);
        write_rust_string_literal(field_key, emitter.writer);
        write_owned_text_suffix(emitter.writer);
    }
    emitter.writer.write("], ::core::any::type_name::<");
    let rust_path = emitter.codegen.rust_type_path_for_def(def_id);
    emitter.writer.write(&rust_path);
    emitter.writer.write(">()))");
    Ok(())
}

/// Boxes one genus field read through `receiver` (`__s` at the top level,
/// `__nested` inside a nested genus); a field stored as `Option<T>` matches
/// `Some`/`None` because `Valor` has no `From<Option<T>>`.
fn write_genus_field_into_value(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    field: &StructFieldInfo<'_>,
    receiver: &str,
    mode: ValueBoxingMode,
) -> Result<(), CodegenError> {
    let field_name = emitter.codegen.rust_field_ident(field.name);
    let stores_option =
        emitter
            .codegen
            .struct_field_stores_option(def_id, field.name, emitter.types);
    let value_ty = optional_value_type(field.ty, emitter.types).unwrap_or(field.ty);
    if stores_option {
        emitter.writer.write("match &");
        emitter.writer.write(receiver);
        emitter.writer.write(".");
        emitter.writer.write(&field_name);
        emitter.writer.write(" { Some(__v) => ");
        write_value_into_value(emitter, value_ty, "__v", mode)?;
        emitter.writer.write(", None => faber::Valor::Nihil }");
        return Ok(());
    }
    let binding = format!("{receiver}.{field_name}");
    write_value_into_value(emitter, value_ty, &binding, mode)
}

/// `list<T>` / `tabula<textus, T>` ↦ value where `T` holds a genus: the runtime
/// `From<Vec<T>>` blanket needs `T: Into<Valor>`, which a user genus has not, so
/// the container is walked element-wise through the same genus boxing.
pub(in crate::expr) fn generate_aggregate_to_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
) -> Result<(), CodegenError> {
    emitter.writer.write("{ let __agg = (");
    emitter.expr(source)?;
    emitter.writer.write(").clone(); ");
    write_type_into_value(
        emitter,
        source_ty.clone(),
        "__agg",
        ValueBoxingMode::BroadValue,
    )?;
    emitter.writer.write(" }");
    Ok(())
}

/// Whether a container type reaches a user genus through lists and string maps.
pub(in crate::expr) fn aggregate_holds_genus(ty: &Type, emitter: &ExprEmitter<'_, '_>) -> bool {
    match ty {
        Type::Struct(_) => true,
        Type::Array(elem) | Type::Map(_, elem) => {
            aggregate_holds_genus(&type_from_id(*elem, emitter.types), emitter)
        }
        _ => false,
    }
}

fn write_value_into_value(
    emitter: &mut ExprEmitter<'_, '_>,
    value_ty: TypeId,
    binding: &str,
    mode: ValueBoxingMode,
) -> Result<(), CodegenError> {
    let ty = type_from_id(value_ty, emitter.types);
    write_type_into_value(emitter, ty, binding, mode)
}

fn write_type_into_value(
    emitter: &mut ExprEmitter<'_, '_>,
    value_ty: Type,
    binding: &str,
    mode: ValueBoxingMode,
) -> Result<(), CodegenError> {
    if let Type::Array(elem_ty) = value_ty.clone() {
        emitter.writer.write("faber::Valor::Lista(");
        emitter.writer.write(binding);
        emitter.writer.write(".iter().map(|__item| ");
        write_value_into_value(emitter, elem_ty, "__item", mode)?;
        emitter.writer.write(").collect::<Vec<_>>())");
        return Ok(());
    }
    if let Type::Map(key_ty, value_ty) = value_ty.clone() {
        if !matches!(
            type_from_id(key_ty, emitter.types),
            Type::Primitive(Primitive::String)
        ) {
            return Err(CodegenError::not_yet(
                "valor boxing only supports textus-keyed maps".to_owned(),
                Vec::new(),
            ));
        }
        emitter.writer.write("faber::Valor::Tabula(");
        emitter.writer.write(binding);
        if emitter.codegen.uses_shared_collection_handles() {
            emitter.writer.write(".borrow()");
        }
        emitter
            .writer
            .write(".iter().map(|(__k, __v)| (__k.clone(), ");
        write_value_into_value(emitter, value_ty, "__v", mode)?;
        emitter
            .writer
            .write(")).collect::<std::collections::BTreeMap<_, _>>().into())");
        return Ok(());
    }
    if let Type::Struct(nested_id) = value_ty.clone() {
        let nested_fields = emitter.codegen.struct_instance_fields(nested_id);
        emitter
            .writer
            .write("faber::Valor::Tabula(faber::Tabula::genus({ let __nested = ");
        emitter.writer.write(binding);
        emitter
            .writer
            .write(".clone(); let mut __nm = std::collections::BTreeMap::new(); ");
        for nested_field in &nested_fields {
            let nested_key = emitter
                .codegen
                .struct_field_value_key(nested_id, nested_field);
            // S-B1: nested-genus wire keys are the same raw payload class —
            // same central escaper, same literal policy as `__m.insert`.
            emitter.writer.write("__nm.insert(");
            write_rust_string_literal(nested_key, emitter.writer);
            write_owned_text_suffix(emitter.writer);
            emitter.writer.write(", ");
            write_genus_field_into_value(emitter, nested_id, nested_field, "__nested", mode)?;
            emitter.writer.write("); ");
        }
        emitter.writer.write("__nm }, vec![");
        for (index, nested_field) in nested_fields.iter().enumerate() {
            if index > 0 {
                emitter.writer.write(", ");
            }
            let nested_key = emitter
                .codegen
                .struct_field_value_key(nested_id, nested_field);
            write_rust_string_literal(nested_key, emitter.writer);
            write_owned_text_suffix(emitter.writer);
        }
        emitter.writer.write("], ::core::any::type_name::<");
        let rust_path = emitter.codegen.rust_type_path_for_def(nested_id);
        emitter.writer.write(&rust_path);
        emitter.writer.write(">()))");
        return Ok(());
    }
    if matches!(mode, ValueBoxingMode::Json)
        && matches!(
            value_ty,
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
        )
    {
        emitter.writer.write("faber::Valor::Textus(");
        emitter.writer.write(binding);
        emitter.writer.write(".to_rfc3339())");
        return Ok(());
    }
    emitter.writer.write("faber::Valor::from(");
    emitter.writer.write(binding);
    emitter.writer.write(".clone())");
    Ok(())
}
