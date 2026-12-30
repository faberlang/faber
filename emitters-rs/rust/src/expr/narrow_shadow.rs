//! Null-check rebinding for narrowed `Option` bindings.
//!
//! A binding that Faber narrows with a null check still lives in an `Option`
//! in Rust, and each narrowed read used to be `x.clone().unwrap()`. When the
//! check itself is emitted as a pattern, the proof that the value is present
//! travels with the pattern instead:
//!
//! ```text
//! if let Some(x) = &x { … x.clone() … }
//! ```
//!
//! The rebinding shadows `x` with a `&T` over the region the check narrows, and
//! a narrowed read of `x` becomes `x.clone()` (the same value, and the same
//! type, as `x.clone().unwrap()`).
//!
//! The shadow replaces the name for the whole region, so a region is only
//! emitted this way when every use of `x` inside it is a narrowed read that
//! the funnels below serve. Anything else (a mutating use, an assignment, an
//! `Option`-typed use, a closure capture) marks the region violated; the
//! caller then rewinds the writer and emits the original unwrap form.
//!
//! INVARIANTS
//! ==========
//! - Only owned, non-shared bindings with `Option` storage are rebound:
//!   borrowed parameters and shared-cell captures keep the unwrap form.
//! - A region that reads nothing through the rebinding is not rebound (the
//!   binding would be unused).
//! - The null check is a pure place read, so evaluating it as a pattern keeps
//!   the evaluation order of the original `x.is_some()` test.

use super::ops::{NullOperandShape, null_operand_shape};
use super::{
    CodegenError, ExprEmitPolicy, ExprEmitter, HirBinOp, HirBlock, HirExpression,
    HirExpressionKind, Primitive, RustCodegen, Type, TypeId, TypeTable,
    binding_stores_option_in_mut_position, expr_requires_narrowed_option_unwrap,
    generate_block_with_emitter_as_type, narrowed_option_storage_for, type_from_id,
};
use radix_hir::{DefId, HirId, HirStatementKind};

/// Whether `def_id` may be rebound over a narrowed region.
fn rebindable(codegen: &RustCodegen<'_>, types: &TypeTable, def_id: DefId) -> bool {
    narrowed_option_storage_for(codegen, types, def_id)
        && !binding_stores_option_in_mut_position(codegen, types, def_id)
        && codegen.shared_capture(def_id).is_none()
        && !codegen.self_alias_matches(def_id)
        && codegen.variant_info(def_id).is_none()
        && (codegen.binding_type(def_id).is_some() || codegen.binding_is_parameter(def_id))
}

/// The binding `expr` tests against `nihil`: `x != nihil` / `x not is nihil`
/// when `positive`, `x == nihil` / `x is nihil` otherwise. `None` unless `x`
/// is a rebindable `Option` path.
pub(super) fn null_check_target(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    expr: &HirExpression,
    positive: bool,
) -> Option<DefId> {
    let option_path = |path: &HirExpression| {
        let HirExpressionKind::Path(def_id) = &path.kind else {
            return None;
        };
        let option_side = matches!(
            null_operand_shape(path, types, codegen),
            NullOperandShape::Option
        );
        (option_side && rebindable(codegen, types, *def_id)).then_some(*def_id)
    };
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let op_matches = if positive {
                matches!(
                    op,
                    HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::IsNot
                )
            } else {
                matches!(op, HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::Is)
            };
            if !op_matches {
                return None;
            }
            [(lhs, rhs), (rhs, lhs)]
                .into_iter()
                .find_map(|(path, nil)| {
                    matches!(
                        null_operand_shape(nil, types, codegen),
                        NullOperandShape::Nil
                    )
                    .then(|| option_path(path))
                    .flatten()
                })
        }
        HirExpressionKind::TypeCheck {
            positive: is_nil,
            expr: operand,
            ty,
            ..
        } => (*is_nil != positive
            && matches!(type_from_id(*ty, types), Type::Primitive(Primitive::None)))
        .then(|| option_path(operand))
        .flatten(),
        _ => None,
    }
}

/// The binding `expr` reads when it is a narrowed read served by an active
/// rebinding (a region on the stack, or a guard occurrence).
fn shadowed_read(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    expr: &HirExpression,
) -> Option<DefId> {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return None;
    };
    let served =
        codegen.narrow_shadow_active(*def_id) || codegen.guard_shadow_def(expr.id) == Some(*def_id);
    (served && expr_requires_narrowed_option_unwrap(codegen, types, expr)).then_some(*def_id)
}

/// A use of the binding at `expr` that needs the original `Option`.
pub(super) fn note_violation(codegen: &RustCodegen<'_>, def_id: DefId, expr: &HirExpression) {
    codegen.note_narrow_shadow_violation(def_id);
    codegen.note_guard_shadow_violation(expr.id);
}

/// Write a narrowed read of `expr` through its rebinding. `false` when the
/// read is not served by one (the caller writes the unwrap form).
pub(crate) fn write_shadowed_read(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> bool {
    if !write_shadowed_ref(codegen, types, expr, writer) {
        return false;
    }
    writer.write(".clone()");
    true
}

/// Write a path whose enclosing non-null assertion is served by a guard
/// rebinding. The path itself retains its Option storage type in HIR, so the
/// ordinary narrowed-use predicate cannot identify it; the enclosing `!`
/// supplies that proof. Clone the rebound payload so a list/record field read
/// does not move out of the `&T` binding.
pub(crate) fn write_guard_shadowed_read(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> bool {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    if codegen.guard_shadow_def(expr.id) != Some(*def_id) {
        return false;
    }
    codegen.note_narrow_shadow_read(*def_id);
    writer.write(codegen.resolve_def(*def_id));
    writer.write(".clone()");
    true
}

/// Write `expr` as the rebound reference (`&T`) when a rebinding serves it.
pub(super) fn write_shadowed_ref(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> bool {
    let Some(def_id) = shadowed_read(codegen, types, expr) else {
        return false;
    };
    codegen.note_narrow_shadow_read(def_id);
    writer.write(codegen.resolve_def(def_id));
    true
}

/// Emit `attempt` as a rebinding region for `def_id`. Returns `true` when the
/// region was kept; `false` when it could not be expressed (or read nothing)
/// and the writer was rewound to where it stood before `attempt`.
pub(super) fn with_narrow_shadow<F>(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    attempt: F,
) -> Result<bool, CodegenError>
where
    F: FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
{
    let mark = emitter.writer.mark();
    emitter.codegen.begin_narrow_shadow(def_id);
    let result = attempt(emitter);
    let outcome = emitter.codegen.end_narrow_shadow();
    result?;
    if outcome.violated || !outcome.used {
        emitter.writer.rewind(mark);
        return Ok(false);
    }
    Ok(true)
}

/// Whether `block` ends in a statement that never falls through, so it can
/// be the `else` of a `let … else`.
fn block_diverges(block: &HirBlock) -> bool {
    if let Some(expr) = &block.expr {
        return matches!(
            expr.kind,
            HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_)
        );
    }
    let Some(last) = block.statements.last() else {
        return false;
    };
    match &last.kind {
        HirStatementKind::Return(_)
        | HirStatementKind::Break(_)
        | HirStatementKind::Continue(_) => true,
        HirStatementKind::Expr(expr) => {
            matches!(
                expr.kind,
                HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_)
            )
        }
        _ => false,
    }
}

/// The binding a nil-guard statement `si x est nihil { …exit… }` tests, from
/// the HIR shape alone (the emitter confirms the binding is rebindable).
pub(crate) fn nil_guard_cond_candidate(cond: &HirExpression) -> Option<DefId> {
    match &cond.kind {
        HirExpressionKind::TypeCheck {
            positive: true,
            expr: operand,
            ..
        } => match &operand.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            _ => None,
        },
        HirExpressionKind::Binary(HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::Is, lhs, rhs) => {
            [lhs, rhs].into_iter().find_map(|side| match &side.kind {
                HirExpressionKind::Path(def_id) => Some(*def_id),
                _ => None,
            })
        }
        _ => None,
    }
}

pub(crate) fn nil_guard_candidate(expr: &HirExpression) -> Option<DefId> {
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block: None,
    } = &expr.kind
    else {
        return None;
    };
    if !block_diverges(then_block) {
        return None;
    }
    nil_guard_cond_candidate(cond)
}

/// Emit a nil-guard statement as `let Some(x) = &x else { …exit… };` when
/// every later use of `x` in its block can read the rebound reference.
/// `false` leaves the statement to the ordinary `if`.
pub(crate) fn try_generate_guard_rebinding(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut radix_codegen_shared::CodeWriter,
    policy: ExprEmitPolicy,
    expr: &HirExpression,
    uses: &[(HirId, Option<TypeId>)],
) -> Result<bool, CodegenError> {
    let HirExpressionKind::If {
        cond, then_block, ..
    } = &expr.kind
    else {
        return Ok(false);
    };
    if !block_diverges(then_block) {
        return Ok(false);
    }
    try_generate_nil_guard_rebinding(codegen, types, writer, policy, cond, then_block, uses)
}

/// Same as [`try_generate_guard_rebinding`] for a borrowed condition and
/// diverging branch block without requiring a materialized `If` node.
pub(crate) fn try_generate_nil_guard_rebinding(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut radix_codegen_shared::CodeWriter,
    policy: ExprEmitPolicy,
    cond: &HirExpression,
    then_block: &HirBlock,
    uses: &[(HirId, Option<TypeId>)],
) -> Result<bool, CodegenError> {
    if !codegen.in_body() {
        return Ok(false);
    }
    let Some(def_id) = null_check_target(codegen, types, cond, false) else {
        return Ok(false);
    };
    if nil_guard_cond_candidate(cond) != Some(def_id) || codegen.guard_shadow_banned(def_id) {
        return Ok(false);
    }
    // The occurrence collector records the binding path's storage type. A
    // non-null assertion (`result!.field`) still carries the pre-narrowing
    // `Option<T>` type on that inner path, even though the enclosing access is
    // the narrowed use we need to serve. Attempt the rebinding for every
    // post-guard occurrence; any genuine Option-valued use calls
    // `note_guard_shadow_violation` during emission and rewinds to the ordinary
    // guard/unwrap path. Filtering those occurrences here would miss the
    // valid panic-guard + `!` field read and leave an `Option<T>.field` in Rust.
    let reads_narrowed = !uses.is_empty();
    if !reads_narrowed {
        return Ok(false);
    }
    let name = codegen.resolve_def(def_id).to_owned();
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    emitter.writer.write("let Some(");
    emitter.writer.write(&name);
    emitter.writer.write(") = &");
    emitter.writer.write(&name);
    emitter.writer.write(" else ");
    generate_block_with_emitter_as_type(&mut emitter, then_block, None)?;
    emitter.writer.writeln(";");
    let ids: Vec<HirId> = uses.iter().map(|(id, _)| *id).collect();
    codegen.begin_guard_shadow(def_id, &ids);
    Ok(true)
}
