//! Nested list-index selector hoisting and shared-receiver emission for
//! assignment places.
//!
//! When an assignment target passes through one or more list projections
//! (`rows[rows[0]][0]`, `holders[holders[0].index].shared_field`,
//! `holders[i].children[j].shared_field`), every non-literal list selector
//! must be evaluated into a statement temporary before any receiver
//! `borrow_mut()` guard opens.  For shared-field stores whose receiver passes
//! through a list or intervening field, the receiver is emitted through the
//! same temporaries using shared `.get(...)` borrows so `ref` list parameters
//! compile without `get_mut` and selectors are never evaluated twice.

use super::ops::{
    peeled_index_object_type, write_index_value, write_list_place_index, write_pre_eval_index,
};
use super::trap_form::{self, TrapKind};
use super::type_from_id;
use super::{CodegenError, ExprEmitter};
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_types::{Primitive, Type};

/// Collect every non-literal list selector along the projection chain of
/// `target` in outer-base-first (left-to-right) order.
pub(super) fn collect_nonliteral_list_selectors<'a>(
    emitter: &ExprEmitter<'_, '_>,
    target: &'a HirExpression,
    out: &mut Vec<&'a HirExpression>,
) {
    match &target.kind {
        HirExpressionKind::Field(base, _) | HirExpressionKind::NonNull(base, _) => {
            collect_nonliteral_list_selectors(emitter, base, out);
        }
        HirExpressionKind::Index(base, index) => {
            collect_nonliteral_list_selectors(emitter, base, out);
            if matches!(
                peeled_index_object_type(emitter, base),
                Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. })
            ) && !matches!(index.kind, HirExpressionKind::Literal(_))
            {
                out.push(index);
            }
        }
        _ => {}
    }
}

/// Returns `true` when `target` contains at least one non-literal list
/// selector along its assignment projection chain.
pub(super) fn has_nonliteral_list_selector(
    emitter: &ExprEmitter<'_, '_>,
    target: &HirExpression,
) -> bool {
    let mut selectors = Vec::new();
    collect_nonliteral_list_selectors(emitter, target, &mut selectors);
    !selectors.is_empty()
}

/// Emit `let` bindings for every non-literal list selector in `target` and
/// return the `(HirId, temp_name)` pairs.  The caller must already have opened
/// the enclosing `{ ` block.
pub(super) fn emit_list_selector_temps(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
) -> Result<Vec<(HirId, String)>, CodegenError> {
    let mut selectors = Vec::new();
    collect_nonliteral_list_selectors(emitter, target, &mut selectors);
    let mut temps = Vec::with_capacity(selectors.len());
    for index in selectors {
        let temp = emitter.codegen.temp_name('i', index.id.0);
        emitter.writer.write(&format!("let {temp} = "));
        if !super::access::try_write_wide_list_index(emitter, index)? {
            write_index_value(emitter, index)?;
        }
        emitter.writer.write("; ");
        temps.push((index.id, temp));
    }
    Ok(temps)
}

/// Emit a shared (immutable-borrow) receiver for a `RefCell` field store while
/// substituting hoisted selector temporaries through nested fields and list or
/// map indices.
///
/// Using `.get(...)` instead of `.get_mut(...)` keeps `ref` list parameters
/// writable when the mutated state lives inside a shared cell field, and
/// avoids cloning the indexed struct or re-evaluating any hoisted selector.
pub(super) fn write_shared_receiver_with_temps(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    temps: &[(HirId, String)],
) -> Result<(), CodegenError> {
    if let Some((_, temp)) = temps.iter().find(|(id, _)| *id == expr.id) {
        emitter.writer.write(temp);
        return Ok(());
    }
    match &expr.kind {
        HirExpressionKind::NonNull(inner, _) => {
            write_shared_receiver_with_temps(emitter, inner, temps)
        }
        HirExpressionKind::Field(base, field) => {
            let narrowed = super::access::field_is_narrowed(emitter, base, *field, expr.ty);
            let shared = super::access::field_is_shared(emitter, base, *field);
            let boxed = super::access::boxed_field_of_object(emitter, base, *field);
            let direct_box = matches!(boxed, Some(crate::recursive_fields::BoxedField::Direct));
            let nullable_box = matches!(boxed, Some(crate::recursive_fields::BoxedField::Nullable));
            if narrowed {
                emitter.writer.write("(*");
            }
            if direct_box {
                emitter.writer.write("(*");
            }
            if shared {
                emitter.writer.write("(*");
            }
            write_shared_receiver_with_temps(emitter, base, temps)?;
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if shared {
                emitter.writer.write(".borrow())");
            }
            if direct_box {
                emitter.writer.write(")");
            }
            if nullable_box {
                emitter.writer.write(".as_deref()");
            }
            if narrowed {
                if nullable_box {
                    emitter.writer.write(".unwrap())");
                } else {
                    emitter.writer.write(".as_ref().unwrap())");
                }
            }
            Ok(())
        }
        HirExpressionKind::Index(base, index) => match peeled_index_object_type(emitter, base) {
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }) => {
                emitter.writer.write(&trap_form::some_open());
                write_shared_receiver_with_temps(emitter, base, temps)?;
                emitter.writer.write(".get(");
                write_list_place_index(emitter, index, temps)?;
                emitter
                    .writer
                    .write(&format!("){}", trap_form::some_close(TrapKind::ListIndex)));
                Ok(())
            }
            Some(Type::Map(key_ty, _)) => {
                emitter.writer.write(&trap_form::some_open());
                write_shared_receiver_with_temps(emitter, base, temps)?;
                if emitter.codegen.uses_shared_collection_handles() {
                    emitter.writer.write(".borrow()");
                }
                emitter.writer.write(".get(");
                let text_key = matches!(
                    type_from_id(key_ty, emitter.types),
                    Type::Primitive(Primitive::String)
                );
                let literal_key = matches!(
                    index.kind,
                    HirExpressionKind::Literal(HirLiteral::String(_))
                );
                if !text_key || !literal_key {
                    emitter.writer.write("&");
                }
                write_pre_eval_index(emitter, index, temps)?;
                emitter
                    .writer
                    .write(&format!("){}", trap_form::some_close(TrapKind::LedgerKey)));
                Ok(())
            }
            _ => emitter.generate_narrowed_use_borrowed(expr),
        },
        _ => emitter.generate_narrowed_use_borrowed(expr),
    }
}
