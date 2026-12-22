#![allow(clippy::wildcard_imports)]
use super::*;

/// `string ↦ list<b8>` and `list<b8> ↦ string` are the UTF-8 encode and
/// decode the retired `bytes` word had (need 6a13d711); only the wider
/// `list<b16|b32>` text rows stay refused by name.
pub(in crate::expr) fn is_byte_list_text_conversion(
    types: &radix_types::TypeTable,
    source: Option<radix_types::TypeId>,
    target: radix_types::TypeId,
) -> bool {
    let is_byte_list = |ty: radix_types::TypeId| match types.get(types.peel_access_marker(ty).1) {
        radix_types::Type::Array(element) => matches!(
            types.get(types.peel_access_marker(*element).1),
            radix_types::Type::Bits(radix_types::BitsWidth::B8)
        ),
        _ => false,
    };
    source.is_some_and(is_byte_list) || is_byte_list(target)
}

/// How an inherited field of a copy-with-changes is duplicated in Go.
pub(in crate::expr) enum GoFieldCopy {
    /// Plain value: struct assignment already copies it.
    Direct,
    /// A collection, genus (`*T`, or an option of one) or tuple holding
    /// storage: rebuilt by the `copy` recipe, element by element, since `from`
    /// takes values.
    Recipe,
}

/// The Go expression that duplicates inherited field `access`, or `None` when
/// the value is already copied by assignment. A field shape with no copy
/// recipe is refused by name; the emitter never prints a program that shares
/// a collection with the source.
pub(in crate::expr) fn go_inherited_copy(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
    sponte: bool,
    access: &str,
    depth: u8,
) -> Result<Option<String>, CodegenError> {
    let kind = go_field_copy_kind(codegen, ty, depth)?;
    match kind {
        GoFieldCopy::Direct if !sponte => Ok(None),
        // A sponte slot is the genus pointer itself (nil is none): cloning it
        // is the genus recipe. Any other sponte slot is a pointer to a value,
        // and copying its target is not a recipe.
        GoFieldCopy::Direct => Err(go_from_inherited_unsupported()),
        GoFieldCopy::Recipe if sponte && genus_def_id(codegen, ty).is_none() => {
            Err(go_from_inherited_unsupported())
        }
        // The update path keeps its own refusal name for a shape the copy
        // recipe cannot spell.
        GoFieldCopy::Recipe => crate::copy_value::copy_expr(codegen, ty, access)
            .map_err(|_| go_from_inherited_unsupported()),
    }
}

/// The genus a field type carries as `*T` (through aliases and options).
pub(in crate::expr) fn genus_def_id(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<radix_hir::DefId> {
    match codegen.types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => {
            genus_def_id(codegen, *inner)
        }
        Type::Struct(def_id)
            if codegen.is_struct_def(*def_id) && types::is_genus_pointer(codegen, ty) =>
        {
            Some(*def_id)
        }
        _ => None,
    }
}

pub(in crate::expr) fn go_from_inherited_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "copy-with-changes cannot copy this inherited field by value on the Go target".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "go_from_inherited_field_unsupported",
        )],
    )
}

pub(in crate::expr) fn go_field_copy_kind(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
    depth: u8,
) -> Result<GoFieldCopy, CodegenError> {
    if depth > 8 {
        return Err(go_from_inherited_unsupported());
    }
    let direct = |kind: GoFieldCopy| matches!(kind, GoFieldCopy::Direct);
    let component = |ty| -> Result<(), CodegenError> {
        if direct(go_field_copy_kind(codegen, ty, depth + 1)?) {
            Ok(())
        } else {
            Err(go_from_inherited_unsupported())
        }
    };
    if genus_def_id(codegen, ty).is_some() {
        return Ok(GoFieldCopy::Recipe);
    }
    match codegen.types.get(ty) {
        Type::Alias(_, inner) | Type::Option(inner) => {
            go_field_copy_kind(codegen, *inner, depth + 1)
        }
        Type::Array(_) | Type::Queue(_) | Type::Stack(_) | Type::Set(_) | Type::Map(..) => {
            Ok(GoFieldCopy::Recipe)
        }
        Type::BoundedArray { .. } => Ok(GoFieldCopy::Recipe),
        Type::Tuple(members) => {
            for member in members {
                if !direct(go_field_copy_kind(codegen, *member, depth + 1)?) {
                    return Ok(GoFieldCopy::Recipe);
                }
            }
            Ok(GoFieldCopy::Direct)
        }
        Type::Record(fields) => {
            for field in fields.values() {
                component(*field)?;
            }
            Ok(GoFieldCopy::Direct)
        }
        Type::Struct(def_id) => {
            for field in codegen.struct_fields(*def_id).unwrap_or_default() {
                if let Some(field_ty) = codegen.struct_field_type(*def_id, *field) {
                    component(field_ty)?;
                }
            }
            Ok(GoFieldCopy::Direct)
        }
        _ if codegen.types.binds_by_sharing(ty) => Err(go_from_inherited_unsupported()),
        // A bounded explicit value is a value, never a shared carrier
        // (operator ruling, issue 3566): the Go carrier (`[]T` / `string`,
        // erased capacity) would share its backing storage through a plain
        // struct copy, so it is rebuilt by the copy recipe; a shape the
        // recipe cannot spell is refused by name there. A marked view field
        // keeps its view semantics and stays Direct.
        _ if {
            let (marker, bare) = codegen.types.peel_access_marker(ty);
            marker.is_none() && codegen.types.is_explicit_value(bare)
        } =>
        {
            Ok(GoFieldCopy::Recipe)
        }
        _ if codegen.types.is_register_class_value(ty) => Err(go_from_inherited_unsupported()),
        _ => Ok(GoFieldCopy::Direct),
    }
}
