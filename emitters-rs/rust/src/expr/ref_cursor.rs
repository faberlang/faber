//! Borrowed payload lowering for rebindable, read-only optional locals.
//!
//! A cursor owns its optional reference, not the referent or a borrow of the
//! optional wrapper. Re-pointing copies references and never clones a payload.

use super::{
    CodegenError, ExprEmitter, HirExpression, HirExpressionKind, HirLiteral, HirParamMode,
    RustCodegen, TypeTable, expr_requires_narrowed_option_unwrap,
};
use crate::recursive_fields::BoxedField;
use crate::type_shape::{optional_ref_value_type, type_id_is_option};
use radix_hir::DefId;

pub(super) fn is_optional_ref_local(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    !codegen.binding_is_parameter(def_id)
        && codegen
            .binding_type(def_id)
            .is_some_and(|ty| optional_ref_value_type(ty, types).is_some())
}

/// Whether the path already stores an optional reference rather than an
/// optional value. Parameter ABI is independent of the local cursor carrier.
fn stores_optional_ref(emitter: &ExprEmitter<'_, '_>, def_id: DefId) -> bool {
    is_optional_ref_local(emitter.codegen, emitter.types, def_id)
        || (emitter.codegen.binding_param_mode(def_id) == Some(HirParamMode::Ref)
            && emitter.codegen.binding_stores_option(def_id)
            && !super::binding_declared_option(emitter.codegen, emitter.types, def_id))
}

pub(crate) fn write_optional_ref_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    if matches!(source.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        emitter.writer.write("None");
        return Ok(());
    }
    let narrowed = expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, source);
    let optional = !narrowed
        && (source.ty.is_some_and(|ty| {
            type_id_is_option(emitter.types.peel_access_marker(ty).1, emitter.types)
        }) || matches!(&source.kind, HirExpressionKind::Path(def_id)
            if emitter.codegen.binding_stores_option(*def_id)));
    if optional {
        if let HirExpressionKind::Path(def_id) = &source.kind
            && stores_optional_ref(emitter, *def_id)
        {
            // `Option<&T>` is Copy. Borrowing its wrapper would tie the new
            // cursor to the old cursor's storage and prevent the next rebind.
            super::narrow_shadow::note_violation(emitter.codegen, *def_id, source);
            emitter.writer.write(emitter.codegen.resolve_def(*def_id));
            return Ok(());
        }
        write_shared_place(emitter, source)?;
        let boxed = matches!(&source.kind, HirExpressionKind::Field(object, field)
            if super::access::boxed_field_of_object(emitter, object, *field)
                == Some(BoxedField::Nullable));
        emitter
            .writer
            .write(if boxed { ".as_deref()" } else { ".as_ref()" });
        return Ok(());
    }
    emitter.writer.write("Some(&");
    write_shared_place(emitter, source)?;
    emitter.writer.write(")");
    Ok(())
}

/// Project through stored values without using the owned field-load path.
/// In particular, following a link must borrow the original node, never a
/// `.clone().unwrap()` temporary that expires at the re-point statement.
fn write_shared_place(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    match &source.kind {
        HirExpressionKind::Path(def_id)
            if expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, source) =>
        {
            super::narrow_shadow::note_violation(emitter.codegen, *def_id, source);
            let suffix = if stores_optional_ref(emitter, *def_id) {
                ".unwrap())"
            } else {
                ".as_ref().unwrap())"
            };
            emitter.writer.write("(*");
            emitter.writer.write(emitter.codegen.resolve_def(*def_id));
            emitter.writer.write(suffix);
            Ok(())
        }
        HirExpressionKind::Field(object, field) => {
            let direct = super::access::boxed_field_of_object(emitter, object, *field)
                == Some(BoxedField::Direct);
            if direct {
                emitter.writer.write("(*");
            }
            write_shared_place(emitter, object)?;
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if direct {
                emitter.writer.write(")");
            }
            Ok(())
        }
        _ => super::ops::write_shared_alias_place(emitter, source),
    }
}
