//! Direction-policy resolution and keyed/keyless sort helpers for Rust list codegen.

use super::intrinsics::is_float_type;
use super::{CodegenError, ExprEmitter, HirExpression, Type, TypeId, type_from_id};
use crate::intrinsics::{IntrinsicReturnKind, MethodIntrinsic};
use radix_diagnostics::DiagnosticArg;

/// Sort a float `Vec` in place by IEEE 754 totalOrder (operator ruling
/// 2026-09-24): -NaN < -∞ < … < -0.0 < +0.0 < … < +∞ < +NaN.
pub(super) const FLOAT_TOTAL_ORDER_SORT: &str = ".sort_by(|a, b| a.total_cmp(b))";
/// Reverse IEEE 754 totalOrder for stable descending float sorts.
pub(super) const FLOAT_TOTAL_ORDER_SORT_DESC: &str = ".sort_by(|a, b| b.total_cmp(a))";
/// Reverse `Ord` comparison for stable descending list sorts.
pub(super) const ORD_SORT_DESC: &str = ".sort_by(|a, b| b.cmp(a))";

/// Resolve whether the list `ordina` / `ordinata` call expression `call_id` sorts
/// descending.
///
/// Specialized clones substitute the canonical policy word directly into
/// `type_args` even when clones share the template's source span. Direct calls
/// fall back to the `resolved_generic_calls` row recorded for `call_id`, refusing
/// any unspecialized forwarded policy by name rather than emitting ascending order.
pub(super) fn resolve_list_sort_descending(
    emitter: &ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
) -> Result<bool, CodegenError> {
    resolve_list_direction(emitter, call_id, type_args, false)
}

fn direction_keyword(word: &str) -> Option<radix_lexer::KeywordId> {
    use radix_lexer::KeywordId::{Ascendens, Descendens};
    radix_lexer::KeywordId::from_canonical_key(word)
        .filter(|key| matches!(key, Ascendens | Descendens))
        .or_else(|| {
            radix_lexer::lookup_foreign_keyword_surfaces(word)
                .find(|key| matches!(key, Ascendens | Descendens))
        })
}

/// Resolve a list direction policy with an explicit default, for `topk`
/// (descending) and `argsort` (ascending).
pub(super) fn resolve_list_direction(
    emitter: &ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
    descending_default: bool,
) -> Result<bool, CodegenError> {
    for &ty in type_args {
        if let Type::Param(symbol) = type_from_id(ty, emitter.types)
            && let Some(word) =
                radix_types::parse_explicit_policy(emitter.codegen.resolve_symbol(symbol))
        {
            match direction_keyword(word) {
                Some(radix_lexer::KeywordId::Ascendens) => return Ok(false),
                Some(radix_lexer::KeywordId::Descendens) => return Ok(true),
                _ => {}
            }
        }
    }
    let policy = radix_types::find_resolved_generic_call(
        &emitter.types.resolved_generic_calls,
        None,
        call_id,
    )
    .and_then(|row| row.policy_argument(emitter.codegen.interner(), "direction"));
    let policy = match policy {
        Some(radix_types::GenericPolicyArg::Param(name)) => {
            Some(radix_types::GenericPolicyArg::Policy(
                emitter.codegen.policy_binding(name).ok_or_else(|| {
                    CodegenError::not_yet("Rust list sort direction policy is not concrete", vec![])
                })?,
            ))
        }
        other => other,
    };
    match policy {
        None if type_args.is_empty() => Ok(descending_default),
        Some(radix_types::GenericPolicyArg::Policy(word)) => {
            match direction_keyword(emitter.codegen.resolve_symbol(word)) {
                Some(radix_lexer::KeywordId::Ascendens) => Ok(false),
                Some(radix_lexer::KeywordId::Descendens) => Ok(true),
                _ => Err(CodegenError {
                    message: "Rust list sort direction policy is not supported".to_owned(),
                    args: vec![DiagnosticArg::new("issue", "ordina_policy_invalid")],
                }),
            }
        }
        _ => Err(CodegenError::not_yet(
            "Rust list sort direction policy is not concrete",
            Vec::new(),
        )),
    }
}

/// Resolve whether list `biseca` selects the upper bound.
///
/// The default is the lower bound; `via superior` selects the upper bound. A
/// forwarded enclosing policy parameter is refused until specialization, as with
/// the sort direction.
pub(super) fn resolve_list_bisect_upper(
    emitter: &ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
) -> Result<bool, CodegenError> {
    for &ty in type_args {
        if let Type::Param(symbol) = type_from_id(ty, emitter.types)
            && let Some(word) =
                radix_types::parse_explicit_policy(emitter.codegen.resolve_symbol(symbol))
        {
            match radix_lexer::KeywordId::from_canonical_key(word) {
                Some(radix_lexer::KeywordId::Superior) => return Ok(true),
                Some(radix_lexer::KeywordId::Inferior) => return Ok(false),
                _ => {}
            }
        }
    }
    let policy = radix_types::find_resolved_generic_call(
        &emitter.types.resolved_generic_calls,
        None,
        call_id,
    )
    .and_then(|row| row.policy_argument(emitter.codegen.interner(), "direction"));
    match policy {
        None if type_args.is_empty() => Ok(false),
        Some(radix_types::GenericPolicyArg::Policy(word)) => {
            match radix_lexer::KeywordId::from_canonical_key(emitter.codegen.resolve_symbol(word)) {
                Some(radix_lexer::KeywordId::Superior) => Ok(true),
                Some(radix_lexer::KeywordId::Inferior) => Ok(false),
                _ => Err(CodegenError {
                    message: "Rust list bisect direction policy is not supported".to_owned(),
                    args: vec![DiagnosticArg::new("issue", "list_bisect_policy_invalid")],
                }),
            }
        }
        _ => Err(CodegenError::not_yet(
            "Rust list bisect direction policy is not concrete",
            Vec::new(),
        )),
    }
}

/// Keyed list sort (`ordina(key)` / `ordinata(key)`): `sort_by` is stable, so
/// equal keys keep source order in both directions. Float keys order by IEEE
/// 754 totalOrder; integer and `textus` keys use `Ord`.
pub(super) fn generate_list_sort_by_key(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    key: &HirExpression,
    descending: bool,
    is_float_key: bool,
) -> Result<(), CodegenError> {
    let key_fn = emitter.codegen.temp_name('m', receiver.id.0);
    let left = radix_codegen_shared::hygiene::CLOSURE_ACC;
    let right = radix_codegen_shared::hygiene::CLOSURE_ITEM;
    let (first, second) = if descending {
        (right, left)
    } else {
        (left, right)
    };
    let compare = if is_float_key { "total_cmp" } else { "cmp" };
    let in_place = matches!(entry.return_kind, IntrinsicReturnKind::Void);
    emitter.writer.write("{ let mut ");
    emitter.writer.write(&key_fn);
    emitter.writer.write(" = ");
    emitter.callback_expr(key)?;
    emitter.writer.write("; ");
    let temp = emitter.codegen.temp_name('t', receiver.id.0);
    if in_place {
        emitter.generate_narrowed_use_mut(receiver)?;
    } else {
        emitter.writer.write("let mut ");
        emitter.writer.write(&temp);
        emitter.writer.write(" = ");
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(".clone(); ");
        emitter.writer.write(&temp);
    }
    emitter.writer.write(&format!(
        ".sort_by(|{left}, {right}| {key_fn}({first}.clone()).{compare}(&{key_fn}({second}.clone())));"
    ));
    if !in_place {
        emitter.writer.write(" ");
        emitter.writer.write(&temp);
    }
    emitter.writer.write(" }");
    Ok(())
}

/// Emit the shared stable-index-order prefix of `argsort` and `topk`: bind the
/// receiver once into a source temp, then declare the index order and sort it
/// stably in the chosen direction (equal elements keep source order in both).
/// This is the one stability contract for both emitters. `between` runs after
/// the source binding and before the order declaration (topk's count binding
/// and assertion); returns `(source, order)` temp names.
fn emit_stable_order_prefix(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_ty: TypeId,
    descending: bool,
    between: Option<&mut dyn FnMut(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>>,
) -> Result<(String, String), CodegenError> {
    let source = emitter.codegen.temp_name('t', receiver.id.0);
    let order = emitter.codegen.temp_name('o', receiver.id.0);
    let is_float = is_float_type(&type_from_id(elem_ty, emitter.types));
    let compare = if is_float { "total_cmp" } else { "cmp" };
    let (first, second) = if descending { ("b", "a") } else { ("a", "b") };
    emitter.writer.write("{ let ");
    emitter.writer.write(&source);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(".clone(); ");
    if let Some(between) = between {
        between(emitter)?;
    }
    emitter.writer.write("let mut ");
    emitter.writer.write(&order);
    emitter.writer.write(": Vec<usize> = (0..");
    emitter.writer.write(&source);
    emitter.writer.write(".len()).collect(); ");
    emitter.writer.write(&order);
    emitter.writer.write(&format!(
        ".sort_by(|&a, &b| {source}[{first}].{compare}(&{source}[{second}])); "
    ));
    Ok((source, order))
}

/// `lista<T>.argsort()` — stable source-index permutation in the chosen direction.
/// Equal elements keep source order in both directions.
pub(super) fn generate_list_argsort(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_ty: TypeId,
    descending: bool,
) -> Result<(), CodegenError> {
    let (_source, order) = emit_stable_order_prefix(emitter, receiver, elem_ty, descending, None)?;
    emitter.writer.write(&order);
    emitter
        .writer
        .write(".into_iter().map(|i| i as i64).collect::<Vec<_>>() }");
    Ok(())
}

/// `lista<T>.topk(k)` — stable top-`k` values and their source indices.
/// `k` is a run-time count; a negative count is rejected, and a count above the
/// receiver length takes the whole list. Equal elements keep source order.
pub(super) fn generate_list_topk(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    elem_ty: TypeId,
    count: &HirExpression,
    descending: bool,
) -> Result<(), CodegenError> {
    let limit = emitter.codegen.temp_name('k', receiver.id.0);
    let mut bind_count = |emitter: &mut ExprEmitter<'_, '_>| -> Result<(), CodegenError> {
        emitter.writer.write("let ");
        emitter.writer.write(&limit);
        emitter.writer.write(" = ");
        emitter.expr(count)?;
        emitter.writer.write("; assert!(");
        emitter.writer.write(&limit);
        emitter
            .writer
            .write(" >= 0, \"topk count must be non-negative\"); ");
        Ok(())
    };
    let (source, order) = emit_stable_order_prefix(
        emitter,
        receiver,
        elem_ty,
        descending,
        Some(&mut bind_count),
    )?;
    emitter.writer.write(&order);
    emitter.writer.write(".truncate((");
    emitter.writer.write(&limit);
    emitter.writer.write(" as usize).min(");
    emitter.writer.write(&source);
    emitter.writer.write(".len())); let indices = ");
    emitter.writer.write(&order);
    emitter.writer.write(
        ".iter().map(|&i| i as i64).collect::<Vec<_>>(); let values = indices.iter().map(|&i| ",
    );
    emitter.writer.write(&source);
    emitter
        .writer
        .write("[i as usize].clone()).collect::<Vec<_>>(); (values, indices) }");
    Ok(())
}

#[cfg(test)]
#[path = "sort_policy_test.rs"]
mod tests;
