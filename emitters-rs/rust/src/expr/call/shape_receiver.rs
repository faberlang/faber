//! Place-preserving receiver captures for runtime shape-checked method calls.
//!
//! The receiver is evaluated once before arguments and guards. Borrowed calls
//! must retain its stored value rather than borrow a cloned option or element.

use super::super::access::{boxed_field_of_object, write_usize_cast};
use super::super::trap_form::{self, TrapKind};
use super::{
    CodegenError, ExprEmitter, HirExpression, HirExpressionKind, Primitive, Type, type_from_id,
};
use crate::recursive_fields::BoxedField;
use radix_hir::{DefId, HirNonNullKind};

/// Keep a captured root's borrow guard in the call block, not a temporary
/// inside the receiver initializer. The receiver reference must survive the
/// argument evaluation and shape guards that follow it.
pub(super) fn write_capture(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    mutable: bool,
    name: &str,
) -> Result<(), CodegenError> {
    let storage = place_root(receiver).and_then(|def| {
        (emitter.codegen.shared_capture(def) == Some(crate::module::SharedCellKind::RefCell))
            .then(|| (def, format!("{name}_guard")))
    });
    if let Some((def, guard)) = &storage {
        emitter
            .writer
            .write(if mutable { "let mut " } else { "let " });
        emitter.writer.write(guard);
        emitter.writer.write(" = ");
        emitter.writer.write(emitter.codegen.resolve_def(*def));
        emitter.writer.write(if mutable {
            ".borrow_mut(); "
        } else {
            ".borrow(); "
        });
    }
    emitter.writer.write("let ");
    emitter.writer.write(name);
    emitter
        .writer
        .write(if mutable { " = &mut (" } else { " = &(" });
    write_place(emitter, receiver, mutable, storage.as_ref())?;
    emitter.writer.write("); ");
    Ok(())
}

fn place_root(receiver: &HirExpression) -> Option<DefId> {
    match &receiver.kind {
        HirExpressionKind::Path(def) => Some(*def),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::NonNull(object, _) => place_root(object),
        _ => None,
    }
}

fn write_storage(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    storage: Option<&(DefId, String)>,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def) = &receiver.kind
        && let Some((root, guard)) = storage
        && def == root
    {
        emitter.writer.write("(*");
        emitter.writer.write(guard);
        emitter.writer.write(")");
        return Ok(());
    }
    emitter.expr_unwrapped(receiver)
}

fn write_place(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    mutable: bool,
    storage: Option<&(DefId, String)>,
) -> Result<(), CodegenError> {
    if super::super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, receiver)
    {
        emitter.writer.write("(*");
        if !mutable
            && super::super::narrow_shadow::write_shadowed_ref(
                emitter.codegen,
                emitter.types,
                receiver,
                emitter.writer,
            )
        {
            emitter.writer.write(")");
            return Ok(());
        }
        // Use expression emission for the storage itself so captured paths
        // still dereference their shared cell, and parameters keep their ABI.
        write_storage(emitter, receiver, storage)?;
        emitter.writer.write(if mutable {
            ".as_mut().unwrap())"
        } else {
            ".as_ref().unwrap())"
        });
        return Ok(());
    }
    match &receiver.kind {
        HirExpressionKind::Field(object, field) => {
            let direct = boxed_field_of_object(emitter, object, *field) == Some(BoxedField::Direct);
            if direct {
                emitter.writer.write("(*");
            }
            write_place(emitter, object, mutable, storage)?;
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if direct {
                emitter.writer.write(")");
            }
            Ok(())
        }
        HirExpressionKind::Index(object, index) => {
            let object_ty = object
                .ty
                .map(|ty| type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types));
            match object_ty {
                Some(Type::Array(_) | Type::BoundedArray { .. } | Type::Map(_, _)) => {
                    emitter.writer.write("(*");
                    emitter.writer.write(&trap_form::some_open());
                    write_place(emitter, object, mutable, storage)?;
                    emitter
                        .writer
                        .write(if mutable { ".get_mut(" } else { ".get(" });
                    let trap = if let Some(Type::Map(key, _)) = object_ty {
                        let text_key = matches!(
                            type_from_id(key, emitter.types),
                            Type::Primitive(Primitive::String)
                        );
                        let literal = matches!(
                            index.kind,
                            HirExpressionKind::Literal(super::HirLiteral::String(_))
                        );
                        if !text_key || !literal {
                            emitter.writer.write("&");
                        }
                        emitter.expr(index)?;
                        TrapKind::LedgerKey
                    } else {
                        write_usize_cast(emitter, index)?;
                        TrapKind::ListIndex
                    };
                    emitter.writer.write(")");
                    emitter.writer.write(&trap_form::some_close(trap));
                    emitter.writer.write(")");
                    Ok(())
                }
                _ => {
                    // Register values are Copy; retain their existing native
                    // indexing and checked-index lowering.
                    if mutable {
                        emitter.generate_narrowed_use_mut(receiver)
                    } else {
                        emitter.generate_narrowed_use(receiver)
                    }
                }
            }
        }
        HirExpressionKind::NonNull(object, HirNonNullKind::Value) => {
            if !super::super::option::expr_type_is_option(object, emitter.types) {
                return write_place(emitter, object, mutable, storage);
            }
            emitter.writer.write("(*");
            emitter.writer.write(&trap_form::some_open());
            emitter.writer.write("(");
            write_place(emitter, object, mutable, storage)?;
            emitter
                .writer
                .write(if mutable { ").as_mut()" } else { ").as_ref()" });
            emitter
                .writer
                .write(&trap_form::some_close(TrapKind::Nonnull));
            emitter.writer.write(")");
            Ok(())
        }
        HirExpressionKind::Path(_) => write_storage(emitter, receiver, storage),
        _ => emitter.generate_narrowed_use(receiver),
    }
}
