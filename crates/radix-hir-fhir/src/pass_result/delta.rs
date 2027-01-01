//! Semantic delta classifier for HIR pass outputs.

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirStatement, HirStatementKind, HirUnOp,
};
use radix_lexer::Span;
use radix_syntax::CallablePosture;
use radix_types::{
    DefId, IntPolicy, Magnus, NumericWidth, Primitive, Type, TypeId, TypeTableSnapshot,
};

use crate::artifact::HirArtifact;

use super::{
    AdmittedPassDelta, PassResultError, PassResultErrorKind, PassStageContext,
    ScalarIntReturnLiteralEdit,
};

const MAX_ALIAS_STEPS: usize = 256;

struct FnEditContext<'a> {
    previous: &'a HirArtifact,
    source_path: &'a str,
    stage: Option<&'a PassStageContext>,
    fn_def_id: DefId,
    fn_span: Span,
    prev_fn: &'a HirFunction,
}

#[allow(clippy::result_large_err)]
pub(super) fn classify_hir_delta(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    stage: Option<&PassStageContext>,
) -> Result<AdmittedPassDelta, PassResultError> {
    let source_path = previous.source_identity.relative_path.as_str();

    if proposed.hir.entry != previous.hir.entry {
        let span = proposed
            .hir
            .entry
            .as_ref()
            .or(previous.hir.entry.as_ref())
            .map(|block| block.span);
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_entry",
            source_path,
            span,
            stage,
            "pass mutated module entry block",
        ));
    }
    if proposed.hir.entry_annotations != previous.hir.entry_annotations
        || proposed.hir.entry_args_name != previous.hir.entry_args_name
        || proposed.hir.entry_is_async != previous.hir.entry_is_async
    {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_entry_metadata",
            source_path,
            None,
            stage,
            "pass mutated module entry metadata",
        ));
    }

    if proposed.hir.items.len() < previous.hir.items.len() {
        let missing_span = previous
            .hir
            .items
            .get(proposed.hir.items.len())
            .map(|item| item.span);
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "added_or_removed_item",
            source_path,
            missing_span,
            stage,
            format!(
                "pass changed module item count from {} to {}",
                previous.hir.items.len(),
                proposed.hir.items.len()
            ),
        ));
    }

    let mut edits = Vec::new();
    for (prev_item, next_item) in previous
        .hir
        .items
        .iter()
        .zip(&proposed.hir.items[..previous.hir.items.len()])
    {
        classify_item_delta(
            previous,
            prev_item,
            next_item,
            source_path,
            stage,
            &mut edits,
        )?;
    }

    let synthesized_helpers = if proposed.hir.items.len() > previous.hir.items.len() {
        super::synthesis::validate_synthesized_private_helpers(previous, proposed, stage)?
    } else {
        Vec::new()
    };

    match (edits.is_empty(), synthesized_helpers.is_empty()) {
        (true, true) => Ok(AdmittedPassDelta::Identity),
        (false, true) => Ok(AdmittedPassDelta::ScalarIntReturnLiteralEdits(edits)),
        (true, false) => Ok(AdmittedPassDelta::SynthesizedPrivateHelpers(
            synthesized_helpers,
        )),
        (false, false) => Ok(AdmittedPassDelta::Combined {
            literal_edits: edits,
            synthesized_helpers,
        }),
    }
}

#[allow(clippy::result_large_err)]
fn classify_item_delta(
    previous: &HirArtifact,
    prev_item: &HirItem,
    next_item: &HirItem,
    source_path: &str,
    stage: Option<&PassStageContext>,
    edits: &mut Vec<ScalarIntReturnLiteralEdit>,
) -> Result<(), PassResultError> {
    if prev_item.id != next_item.id {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_item_hir_id",
            source_path,
            Some(next_item.span),
            stage,
            format!(
                "item HirId changed from {} to {}",
                prev_item.id.0, next_item.id.0
            ),
        ));
    }
    if prev_item.def_id != next_item.def_id {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_def_id",
            source_path,
            Some(next_item.span),
            stage,
            format!(
                "item DefId changed from {} to {}",
                prev_item.def_id.0, next_item.def_id.0
            ),
        ));
    }
    if prev_item.span != next_item.span {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "mutated_span",
            source_path,
            Some(next_item.span),
            stage,
            format!(
                "item span changed from {}..{} to {}..{}",
                prev_item.span.start, prev_item.span.end, next_item.span.start, next_item.span.end
            ),
        ));
    }
    if prev_item.annotations != next_item.annotations {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_item_annotations",
            source_path,
            Some(next_item.span),
            stage,
            "pass mutated item annotations",
        ));
    }

    match (&prev_item.kind, &next_item.kind) {
        (HirItemKind::Function(prev_fn), HirItemKind::Function(next_fn)) => {
            check_function_signature_unchanged(
                prev_fn,
                next_fn,
                next_item.span,
                source_path,
                stage,
            )?;
            match (&prev_fn.body, &next_fn.body) {
                (None, None) => Ok(()),
                (Some(_), None) | (None, Some(_)) => Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "added_or_removed_function_body",
                    source_path,
                    Some(next_item.span),
                    stage,
                    "pass added or removed a function body",
                )),
                (Some(prev_body), Some(next_body)) if prev_body == next_body => Ok(()),
                (Some(prev_body), Some(next_body)) => {
                    let ctx = FnEditContext {
                        previous,
                        source_path,
                        stage,
                        fn_def_id: prev_item.def_id,
                        fn_span: prev_item.span,
                        prev_fn,
                    };
                    diff_block(prev_body, next_body, true, &ctx, edits)
                }
            }
        }
        (prev_kind, next_kind) => {
            if prev_kind != next_kind {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "mutated_non_function_item",
                    source_path,
                    Some(next_item.span),
                    stage,
                    "pass mutated a non-function declaration",
                ));
            }
            Ok(())
        }
    }
}

#[allow(clippy::result_large_err)]
fn check_function_signature_unchanged(
    prev_fn: &HirFunction,
    next_fn: &HirFunction,
    span: Span,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let sig_unchanged = prev_fn.name == next_fn.name
        && prev_fn.type_params == next_fn.type_params
        && prev_fn.params == next_fn.params
        && prev_fn.cli_args == next_fn.cli_args
        && prev_fn.ret_ty == next_fn.ret_ty
        && prev_fn.err_ty == next_fn.err_ty
        && prev_fn.posture == next_fn.posture
        && prev_fn.is_async == next_fn.is_async
        && prev_fn.is_generator == next_fn.is_generator
        && prev_fn.is_capturing == next_fn.is_capturing
        && prev_fn.is_pure == next_fn.is_pure
        && prev_fn.is_readonly == next_fn.is_readonly
        && prev_fn.is_static == next_fn.is_static
        && prev_fn.is_arena == next_fn.is_arena
        && prev_fn.is_kernel == next_fn.is_kernel
        && prev_fn.test == next_fn.test
        && prev_fn.field_walk_template == next_fn.field_walk_template
        && prev_fn.field_walk_instance == next_fn.field_walk_instance;
    if !sig_unchanged {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "changed_function_signature",
            source_path,
            Some(span),
            stage,
            "pass changed function signature or qualifiers",
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn diff_block(
    prev_block: &HirBlock,
    next_block: &HirBlock,
    in_tail_position: bool,
    ctx: &FnEditContext<'_>,
    edits: &mut Vec<ScalarIntReturnLiteralEdit>,
) -> Result<(), PassResultError> {
    if prev_block.span != next_block.span {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "mutated_span",
            ctx.source_path,
            Some(next_block.span),
            ctx.stage,
            "pass mutated block span",
        ));
    }
    if prev_block.discipline != next_block.discipline
        || prev_block.breakable != next_block.breakable
        || prev_block.end != next_block.end
    {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_block_metadata",
            ctx.source_path,
            Some(next_block.span),
            ctx.stage,
            "pass mutated block discipline or breakable metadata",
        ));
    }
    if prev_block.statements.len() != next_block.statements.len() {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "added_or_removed_statement",
            ctx.source_path,
            Some(next_block.span),
            ctx.stage,
            format!(
                "pass changed statement count from {} to {}",
                prev_block.statements.len(),
                next_block.statements.len()
            ),
        ));
    }

    for (prev_stmt, next_stmt) in prev_block.statements.iter().zip(&next_block.statements) {
        diff_statement(prev_stmt, next_stmt, ctx, edits)?;
    }

    match (prev_block.expr.as_deref(), next_block.expr.as_deref()) {
        (None, None) => Ok(()),
        (Some(_), None) | (None, Some(_)) => Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "added_or_removed_tail_expr",
            ctx.source_path,
            Some(next_block.span),
            ctx.stage,
            "pass added or removed block tail expression",
        )),
        (Some(prev_expr), Some(next_expr)) if prev_expr == next_expr => Ok(()),
        (Some(prev_expr), Some(next_expr)) if in_tail_position => {
            diff_return_expr(prev_expr, next_expr, None, ctx, edits)
        }
        (Some(prev_expr), Some(next_expr)) => {
            diff_non_tail_expr_for_returns(prev_expr, next_expr, ctx, edits)
        }
    }
}

#[allow(clippy::result_large_err)]
fn diff_statement(
    prev_stmt: &HirStatement,
    next_stmt: &HirStatement,
    ctx: &FnEditContext<'_>,
    edits: &mut Vec<ScalarIntReturnLiteralEdit>,
) -> Result<(), PassResultError> {
    if prev_stmt.id != next_stmt.id {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_stmt_id",
            ctx.source_path,
            Some(next_stmt.span),
            ctx.stage,
            format!(
                "statement HirId changed from {} to {}",
                prev_stmt.id.0, next_stmt.id.0
            ),
        ));
    }
    if prev_stmt.span != next_stmt.span {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "mutated_span",
            ctx.source_path,
            Some(next_stmt.span),
            ctx.stage,
            "pass mutated statement span",
        ));
    }
    if prev_stmt.kind == next_stmt.kind {
        return Ok(());
    }

    match (&prev_stmt.kind, &next_stmt.kind) {
        (HirStatementKind::Return(Some(prev_expr)), HirStatementKind::Return(Some(next_expr))) => {
            diff_return_expr(prev_expr, next_expr, Some(prev_stmt.id), ctx, edits)
        }
        (HirStatementKind::Expr(prev_expr), HirStatementKind::Expr(next_expr)) => {
            diff_non_tail_expr_for_returns(prev_expr, next_expr, ctx, edits)
        }
        (HirStatementKind::Guard(prev_guard), HirStatementKind::Guard(next_guard)) => {
            if prev_guard.clauses.len() != next_guard.clauses.len() {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "added_or_removed_statement",
                    ctx.source_path,
                    Some(next_stmt.span),
                    ctx.stage,
                    "pass added or removed guard clause",
                ));
            }
            for (prev_clause, next_clause) in prev_guard.clauses.iter().zip(&next_guard.clauses) {
                if prev_clause.span != next_clause.span {
                    return Err(PassResultError::new(
                        PassResultErrorKind::SpanViolation,
                        "mutated_span",
                        ctx.source_path,
                        Some(next_clause.span),
                        ctx.stage,
                        "pass mutated guard clause span",
                    ));
                }
                if prev_clause.cond != next_clause.cond {
                    return Err(PassResultError::new(
                        PassResultErrorKind::UnsupportedSemanticDelta,
                        "non_return_expression_edit",
                        ctx.source_path,
                        Some(next_clause.cond.span),
                        ctx.stage,
                        "pass mutated guard condition",
                    ));
                }
                diff_block(&prev_clause.body, &next_clause.body, false, ctx, edits)?;
            }
            Ok(())
        }
        _ => Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_statement",
            ctx.source_path,
            Some(next_stmt.span),
            ctx.stage,
            "pass mutated non-return statement",
        )),
    }
}

#[allow(clippy::result_large_err)]
fn diff_non_tail_expr_for_returns(
    prev_expr: &HirExpression,
    next_expr: &HirExpression,
    ctx: &FnEditContext<'_>,
    edits: &mut Vec<ScalarIntReturnLiteralEdit>,
) -> Result<(), PassResultError> {
    if prev_expr == next_expr {
        return Ok(());
    }
    check_expr_envelope_unchanged(prev_expr, next_expr, ctx)?;
    match (&prev_expr.kind, &next_expr.kind) {
        (HirExpressionKind::Block(prev_block), HirExpressionKind::Block(next_block)) => {
            diff_block(prev_block, next_block, false, ctx, edits)
        }
        (
            HirExpressionKind::If {
                cond: prev_cond,
                then_block: prev_then,
                then_catch: prev_catch,
                else_block: prev_else,
            },
            HirExpressionKind::If {
                cond: next_cond,
                then_block: next_then,
                then_catch: next_catch,
                else_block: next_else,
            },
        ) => {
            if prev_cond != next_cond {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "non_return_expression_edit",
                    ctx.source_path,
                    Some(next_cond.span),
                    ctx.stage,
                    "pass mutated `if` condition",
                ));
            }
            if prev_catch != next_catch {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "non_return_expression_edit",
                    ctx.source_path,
                    Some(next_expr.span),
                    ctx.stage,
                    "pass mutated `if` catch handler",
                ));
            }
            diff_block(prev_then, next_then, false, ctx, edits)?;
            match (prev_else, next_else) {
                (None, None) => Ok(()),
                (Some(prev_e), Some(next_e)) => diff_block(prev_e, next_e, false, ctx, edits),
                _ => Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "added_or_removed_branch",
                    ctx.source_path,
                    Some(next_expr.span),
                    ctx.stage,
                    "pass added or removed `else` block",
                )),
            }
        }
        (HirExpressionKind::Binary(op1, _, _), HirExpressionKind::Binary(op2, _, _))
            if op1 != op2 =>
        {
            Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "changed_operator",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass changed binary operator",
            ))
        }
        (HirExpressionKind::Unary(op1, _), HirExpressionKind::Unary(op2, _)) if op1 != op2 => {
            Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "changed_operator",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass changed unary operator",
            ))
        }
        _ => Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "non_return_expression_edit",
            ctx.source_path,
            Some(next_expr.span),
            ctx.stage,
            "pass edited an expression outside an ordinary direct scalar return",
        )),
    }
}

#[allow(clippy::result_large_err)]
fn diff_return_expr(
    prev_expr: &HirExpression,
    next_expr: &HirExpression,
    return_stmt_id: Option<HirId>,
    ctx: &FnEditContext<'_>,
    edits: &mut Vec<ScalarIntReturnLiteralEdit>,
) -> Result<(), PassResultError> {
    if prev_expr == next_expr {
        return Ok(());
    }
    check_expr_envelope_unchanged(prev_expr, next_expr, ctx)?;

    match (&prev_expr.kind, &next_expr.kind) {
        (HirExpressionKind::Block(prev_block), HirExpressionKind::Block(next_block)) => {
            diff_block(prev_block, next_block, true, ctx, edits)
        }
        (
            HirExpressionKind::If {
                cond: prev_cond,
                then_block: prev_then,
                then_catch: prev_catch,
                else_block: prev_else,
            },
            HirExpressionKind::If {
                cond: next_cond,
                then_block: next_then,
                then_catch: next_catch,
                else_block: next_else,
            },
        ) => {
            if prev_cond != next_cond {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "non_return_expression_edit",
                    ctx.source_path,
                    Some(next_cond.span),
                    ctx.stage,
                    "pass mutated `if` condition in return expression",
                ));
            }
            if prev_catch != next_catch {
                return Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "non_return_expression_edit",
                    ctx.source_path,
                    Some(next_expr.span),
                    ctx.stage,
                    "pass mutated `if` catch handler in return expression",
                ));
            }
            diff_block(prev_then, next_then, true, ctx, edits)?;
            match (prev_else, next_else) {
                (None, None) => Ok(()),
                (Some(prev_e), Some(next_e)) => diff_block(prev_e, next_e, true, ctx, edits),
                _ => Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "added_or_removed_branch",
                    ctx.source_path,
                    Some(next_expr.span),
                    ctx.stage,
                    "pass added or removed `else` block",
                )),
            }
        }
        (HirExpressionKind::Literal(prev_lit), HirExpressionKind::Literal(next_lit)) => {
            validate_scalar_int_literal_edit(
                prev_expr,
                next_expr,
                prev_lit,
                next_lit,
                None,
                return_stmt_id,
                ctx,
                edits,
            )
        }
        (
            HirExpressionKind::Unary(HirUnOp::Neg, prev_inner),
            HirExpressionKind::Unary(HirUnOp::Neg, next_inner),
        ) => {
            check_expr_envelope_unchanged(prev_inner, next_inner, ctx)?;
            match (&prev_inner.kind, &next_inner.kind) {
                (HirExpressionKind::Literal(prev_lit), HirExpressionKind::Literal(next_lit)) => {
                    validate_scalar_int_literal_edit(
                        prev_expr,
                        next_expr,
                        prev_lit,
                        next_lit,
                        Some(prev_inner.id),
                        return_stmt_id,
                        ctx,
                        edits,
                    )
                }
                _ => Err(PassResultError::new(
                    PassResultErrorKind::UnsupportedSemanticDelta,
                    "non_literal_return_edit",
                    ctx.source_path,
                    Some(next_expr.span),
                    ctx.stage,
                    "pass edited a non-literal negated return expression",
                )),
            }
        }
        (
            HirExpressionKind::Literal(prev_lit),
            HirExpressionKind::Unary(HirUnOp::Neg, next_inner),
        ) => {
            // Even when replacing a positive literal with `-N`, surface exact unsigned range
            // or wrong-return-type errors before refusing the structural operator/HirId change.
            if let HirExpressionKind::Literal(next_lit) = &next_inner.kind
                && is_plain_int_literal(prev_lit)
                && is_plain_int_literal(next_lit)
            {
                let (ret_ty, domain) =
                    check_ordinary_scalar_int_return(prev_expr, next_expr.span, ctx)?;
                let new_val = parse_signed_int_literal(
                    next_lit,
                    true,
                    next_expr.span,
                    ctx.source_path,
                    ctx.stage,
                )?;
                if !domain.contains(&new_val) {
                    return Err(PassResultError::new(
                        PassResultErrorKind::IntegerLiteralOutOfRange,
                        "out_of_range_integer_literal",
                        ctx.source_path,
                        Some(next_expr.span),
                        ctx.stage,
                        format!(
                            "integer literal {} is out of range for return type {}",
                            new_val.to_string_radix(handroll::Radix::Dec),
                            describe_scalar_int_domain(&ctx.previous.types, ret_ty, domain)
                        ),
                    ));
                }
            }
            Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "changed_operator",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass introduced a unary negation operator and new child expression identity",
            ))
        }
        (HirExpressionKind::Binary(op1, _, _), HirExpressionKind::Binary(op2, _, _))
            if op1 != op2 =>
        {
            Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "changed_operator",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass changed binary operator in return expression",
            ))
        }
        (HirExpressionKind::Unary(op1, _), HirExpressionKind::Unary(op2, _)) if op1 != op2 => {
            Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "changed_operator",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass changed unary operator in return expression",
            ))
        }
        _ => Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "non_literal_return_edit",
            ctx.source_path,
            Some(next_expr.span),
            ctx.stage,
            "pass edited a non-literal expression in return position",
        )),
    }
}

#[allow(clippy::result_large_err)]
fn check_expr_envelope_unchanged(
    prev_expr: &HirExpression,
    next_expr: &HirExpression,
    ctx: &FnEditContext<'_>,
) -> Result<(), PassResultError> {
    if prev_expr.id != next_expr.id {
        return Err(PassResultError::new(
            PassResultErrorKind::UnsupportedSemanticDelta,
            "mutated_expr_id",
            ctx.source_path,
            Some(next_expr.span),
            ctx.stage,
            format!(
                "expression HirId changed from {} to {}",
                prev_expr.id.0, next_expr.id.0
            ),
        ));
    }
    if prev_expr.span != next_expr.span {
        return Err(PassResultError::new(
            PassResultErrorKind::SpanViolation,
            "mutated_span",
            ctx.source_path,
            Some(next_expr.span),
            ctx.stage,
            format!(
                "expression span changed from {}..{} to {}..{}",
                prev_expr.span.start, prev_expr.span.end, next_expr.span.start, next_expr.span.end
            ),
        ));
    }
    if prev_expr.ty != next_expr.ty {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "mutated_expr_type",
            ctx.source_path,
            Some(next_expr.span),
            ctx.stage,
            "pass mutated expression TypeId",
        ));
    }
    Ok(())
}

pub(super) fn is_plain_int_literal(lit: &HirLiteral) -> bool {
    matches!(lit, HirLiteral::Int(_) | HirLiteral::BigInt(_))
}

#[allow(clippy::result_large_err)]
pub(super) fn parse_signed_int_literal(
    lit: &HirLiteral,
    negated: bool,
    span: Span,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<Magnus, PassResultError> {
    let magnitude = match lit {
        HirLiteral::Int(value) => Magnus::from_u64(*value),
        HirLiteral::BigInt(digits) => {
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(PassResultError::new(
                    PassResultErrorKind::ArtifactIntegrity,
                    "invalid_bigint_literal",
                    source_path,
                    Some(span),
                    stage,
                    format!("invalid BigInt decimal digits `{digits}`"),
                ));
            }
            Magnus::parse_decimal(digits).map_err(|err| {
                PassResultError::new(
                    PassResultErrorKind::ArtifactIntegrity,
                    "invalid_bigint_literal",
                    source_path,
                    Some(span),
                    stage,
                    format!("invalid BigInt literal `{digits}`: {err}"),
                )
            })?
        }
        _ => {
            return Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "unsupported_literal_kind",
                source_path,
                Some(span),
                stage,
                "expected plain integer literal",
            ));
        }
    };
    Ok(if negated { -magnitude } else { magnitude })
}

#[derive(Clone, Copy)]
pub(super) enum ScalarIntDomain {
    Width(NumericWidth),
    Ranged {
        width: NumericWidth,
        lo: i128,
        hi: i128,
    },
}

impl ScalarIntDomain {
    pub(super) fn contains(self, value: &Magnus) -> bool {
        match self {
            Self::Width(width) => width.contains_magnus(value),
            Self::Ranged { width, lo, hi } => {
                width.contains_magnus(value) && value.to_i128().is_some_and(|n| n >= lo && n <= hi)
            }
        }
    }
}

pub(super) fn is_signed_scalar_int_domain(domain: ScalarIntDomain) -> bool {
    match domain {
        ScalarIntDomain::Width(width) => width.is_signed_int() || width == NumericWidth::Inf,
        ScalarIntDomain::Ranged { width, .. } => width.is_signed_int(),
    }
}

pub(super) fn scalar_int_domains_match(a: ScalarIntDomain, b: ScalarIntDomain) -> bool {
    match (a, b) {
        (ScalarIntDomain::Width(wa), ScalarIntDomain::Width(wb)) => wa == wb,
        (
            ScalarIntDomain::Ranged {
                width: wa,
                lo: loa,
                hi: hia,
            },
            ScalarIntDomain::Ranged {
                width: wb,
                lo: lob,
                hi: hib,
            },
        ) => wa == wb && loa == lob && hia == hib,
        _ => false,
    }
}

pub(super) fn resolve_scalar_int_domain(
    snapshot: &TypeTableSnapshot,
    mut ty: TypeId,
) -> Option<ScalarIntDomain> {
    for _ in 0..MAX_ALIAS_STEPS {
        let entry = snapshot.types().get(ty.0 as usize)?;
        match entry {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                return Some(ScalarIntDomain::Width(NumericWidth::I64));
            }
            Type::Primitive(Primitive::Unsigned) => {
                return Some(ScalarIntDomain::Width(NumericWidth::U64));
            }
            Type::SizedNumeric(Primitive::Int, width) => {
                if *width == NumericWidth::Inf {
                    return Some(ScalarIntDomain::Width(NumericWidth::Inf));
                }
                if width.is_fixed_int() && is_valid_fixed_int_width(*width) {
                    return Some(ScalarIntDomain::Width(*width));
                }
                return None;
            }
            Type::RangedInt {
                policy: IntPolicy::Trapping,
                width,
                lo,
                hi,
            } => {
                if width.is_fixed_int() && is_valid_fixed_int_width(*width) {
                    return Some(ScalarIntDomain::Ranged {
                        width: *width,
                        lo: *lo,
                        hi: *hi,
                    });
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn is_valid_fixed_int_width(width: NumericWidth) -> bool {
    match width {
        NumericWidth::SignedBits(bits) => bits >= 2,
        NumericWidth::UnsignedBits(bits) => bits >= 1,
        NumericWidth::I8
        | NumericWidth::I16
        | NumericWidth::I32
        | NumericWidth::I64
        | NumericWidth::U8
        | NumericWidth::U16
        | NumericWidth::U32
        | NumericWidth::U64 => true,
        _ => false,
    }
}

fn peel_type_aliases(snapshot: &TypeTableSnapshot, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..MAX_ALIAS_STEPS {
        match snapshot.types().get(ty.0 as usize)? {
            Type::Alias(_, inner) => ty = *inner,
            _ => return Some(ty),
        }
    }
    None
}

pub(super) fn describe_scalar_int_domain(
    snapshot: &TypeTableSnapshot,
    ty: TypeId,
    domain: ScalarIntDomain,
) -> String {
    match domain {
        ScalarIntDomain::Width(width) => match peel_type_aliases(snapshot, ty)
            .and_then(|id| snapshot.types().get(id.0 as usize))
        {
            Some(Type::Primitive(Primitive::Unsigned)) => "unsigned/size (u64)".to_owned(),
            Some(Type::Primitive(Primitive::Signed)) => "signed (i64)".to_owned(),
            _ => width.faber_marker().into_owned(),
        },
        ScalarIntDomain::Ranged { width, lo, hi } => {
            format!("trapping<{}, {lo}…{hi}>", width.faber_marker())
        }
    }
}

#[allow(clippy::result_large_err)]
fn check_ordinary_scalar_int_return(
    prev_expr: &HirExpression,
    span: Span,
    ctx: &FnEditContext<'_>,
) -> Result<(TypeId, ScalarIntDomain), PassResultError> {
    let func = ctx.prev_fn;
    if func.posture != CallablePosture::SyncFinite
        || func.is_async
        || func.is_generator
        || func.is_kernel
        || !func.type_params.is_empty()
        || func.field_walk_template
        || func.field_walk_instance
        || func.test.is_some()
    {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "non_ordinary_function",
            ctx.source_path,
            Some(ctx.fn_span),
            ctx.stage,
            "integer literal return edit is permitted only in ordinary synchronous non-generic functions",
        ));
    }
    let Some(ret_ty) = func.ret_ty else {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "missing_return_type",
            ctx.source_path,
            Some(span),
            ctx.stage,
            "function has no declared scalar integer return type",
        ));
    };
    let Some(domain) = resolve_scalar_int_domain(&ctx.previous.types, ret_ty) else {
        return Err(PassResultError::new(
            PassResultErrorKind::IncompatibleReturnType,
            "wrong_return_type",
            ctx.source_path,
            Some(span),
            ctx.stage,
            format!(
                "function return TypeId({}) is not a plain scalar integer type",
                ret_ty.0
            ),
        ));
    };

    if let Some(expr_ty) = prev_expr.ty {
        let Some(expr_domain) = resolve_scalar_int_domain(&ctx.previous.types, expr_ty) else {
            return Err(PassResultError::new(
                PassResultErrorKind::IncompatibleReturnType,
                "wrong_expr_type",
                ctx.source_path,
                Some(span),
                ctx.stage,
                format!(
                    "return expression TypeId({}) is not a scalar integer type",
                    expr_ty.0
                ),
            ));
        };
        if !scalar_int_domains_match(domain, expr_domain) {
            return Err(PassResultError::new(
                PassResultErrorKind::IncompatibleReturnType,
                "mismatched_return_expr_type",
                ctx.source_path,
                Some(span),
                ctx.stage,
                format!(
                    "return expression TypeId({}) does not match declared function return TypeId({})",
                    expr_ty.0, ret_ty.0
                ),
            ));
        }
    }

    Ok((ret_ty, domain))
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn validate_scalar_int_literal_edit(
    prev_expr: &HirExpression,
    next_expr: &HirExpression,
    prev_lit: &HirLiteral,
    next_lit: &HirLiteral,
    inner_id: Option<HirId>,
    return_stmt_id: Option<HirId>,
    ctx: &FnEditContext<'_>,
    edits: &mut Vec<ScalarIntReturnLiteralEdit>,
) -> Result<(), PassResultError> {
    let negated = inner_id.is_some();
    match (prev_lit, next_lit) {
        (HirLiteral::IntText { .. }, _) | (_, HirLiteral::IntText { .. }) => {
            return Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "int_text_literal_mutation",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "cannot edit radix/formatted IntText literal without invalidating source spelling",
            ));
        }
        (a, b) if is_plain_int_literal(a) && is_plain_int_literal(b) => {}
        (a, b) if !is_plain_int_literal(a) && !is_plain_int_literal(b) => {
            return Err(PassResultError::new(
                PassResultErrorKind::UnsupportedSemanticDelta,
                "non_integer_literal_edit",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass edited a non-integer literal in return position",
            ));
        }
        _ => {
            return Err(PassResultError::new(
                PassResultErrorKind::IncompatibleReturnType,
                "changed_literal_kind",
                ctx.source_path,
                Some(next_expr.span),
                ctx.stage,
                "pass changed literal kind in return position",
            ));
        }
    }

    let (ret_ty, domain) = check_ordinary_scalar_int_return(prev_expr, next_expr.span, ctx)?;
    let prev_val = parse_signed_int_literal(
        prev_lit,
        negated,
        prev_expr.span,
        ctx.source_path,
        ctx.stage,
    )?;
    let next_val = parse_signed_int_literal(
        next_lit,
        negated,
        next_expr.span,
        ctx.source_path,
        ctx.stage,
    )?;

    if !domain.contains(&next_val) {
        return Err(PassResultError::new(
            PassResultErrorKind::IntegerLiteralOutOfRange,
            "out_of_range_integer_literal",
            ctx.source_path,
            Some(next_expr.span),
            ctx.stage,
            format!(
                "integer literal {} is out of range for return type {}",
                next_val.to_string_radix(handroll::Radix::Dec),
                describe_scalar_int_domain(&ctx.previous.types, ret_ty, domain)
            ),
        ));
    }

    check_no_dependent_retained_facts(
        ctx.previous,
        ctx.fn_def_id,
        prev_expr.id,
        prev_expr.span,
        inner_id,
        return_stmt_id,
        ctx.source_path,
        ctx.stage,
    )?;

    edits.push(ScalarIntReturnLiteralEdit {
        function: ctx.fn_def_id,
        expr_id: prev_expr.id,
        ty: ret_ty,
        previous_value: prev_val.to_string_radix(handroll::Radix::Dec),
        new_value: next_val.to_string_radix(handroll::Radix::Dec),
        span: prev_expr.span,
    });
    Ok(())
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn check_no_dependent_retained_facts(
    previous: &HirArtifact,
    fn_def_id: DefId,
    expr_id: HirId,
    expr_span: Span,
    inner_id: Option<HirId>,
    return_stmt_id: Option<HirId>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let matches_site =
        |id: HirId| id == expr_id || inner_id == Some(id) || return_stmt_id == Some(id);
    let reject = |table: &'static str, detail: &str| {
        Err(PassResultError::new(
            PassResultErrorKind::DependentFactInvalidated,
            table,
            source_path,
            Some(expr_span),
            stage,
            detail.to_owned(),
        ))
    };

    if previous
        .local_constant_facts
        .iter()
        .any(|fact| fact.owner == fn_def_id)
    {
        return reject(
            "dependent_local_constant_facts",
            "function owns retained local_constant_facts that depend on literal values",
        );
    }

    if previous
        .conversion_policy_verdicts
        .iter()
        .any(|(id, _)| matches_site(*id))
    {
        return reject(
            "dependent_conversion_policy_verdicts",
            "expression carries retained conversion_policy_verdicts",
        );
    }

    let shape = &previous.shape_obligations;
    if shape.functions.iter().any(|row| row.function == fn_def_id)
        || shape
            .function_size_bindings
            .iter()
            .any(|row| row.function == fn_def_id)
        || shape.calls.iter().any(|row| matches_site(row.call))
        || shape
            .call_size_bindings
            .iter()
            .any(|row| matches_site(row.call))
        || shape.stores.iter().any(|row| matches_site(row.initializer))
        || shape.proven_indexes.iter().any(|id| matches_site(*id))
        || shape.proven_slices.iter().any(|id| matches_site(*id))
        || shape.proven_ats.iter().any(|id| matches_site(*id))
        || shape.suffix_slices.iter().any(|id| matches_site(*id))
    {
        return reject(
            "dependent_shape_obligations",
            "function or expression carries retained shape_obligations",
        );
    }

    let edge = &previous.tensor_edge_policies;
    if edge
        .function_requirements
        .iter()
        .any(|row| row.function == fn_def_id)
        || edge.calls.iter().any(|row| matches_site(row.call))
        || edge.shifted_expressions.iter().any(|id| matches_site(*id))
        || edge
            .shifted_view_expressions
            .iter()
            .any(|(id, ctx)| matches_site(*id) || matches_site(ctx.shift_expression))
        || edge
            .limes_contexts
            .iter()
            .any(|(id, ctx)| matches_site(*id) || matches_site(ctx.shift_expression))
        || edge.ordo_order.iter().any(|row| matches_site(row.lhs))
        || edge.word_routes.iter().any(|row| matches_site(row.site))
    {
        return reject(
            "dependent_tensor_edge_policies",
            "function or expression carries retained tensor_edge_policies",
        );
    }

    if previous.capability_provenance.functions.iter().any(|row| {
        row.function == fn_def_id
            && (row.returned_borrow != crate::artifact::ReturnedBorrowWire::None
                || !row.required_regions.is_empty()
                || !row.last_uses.is_empty())
    }) {
        return reject(
            "dependent_provenance",
            "function carries non-trivial capability_provenance borrow/region facts",
        );
    }

    if previous
        .function_facts
        .entries
        .iter()
        .any(|(def_id, fact)| {
            *def_id == fn_def_id
                && (fact.has_direct_failure
                    || fact.may_fail
                    || fact.is_async
                    || fact.is_generator
                    || fact.requires_await
                    || fact.err_ty.is_some()
                    || !fact.call_edges.is_empty()
                    || !fact.captures.is_empty())
        })
    {
        return reject(
            "dependent_function_facts",
            "function carries dependent effect/call/failure function_facts",
        );
    }

    if previous.kernel_requirements.kernels.iter().any(|row| {
        row.def_id == fn_def_id
            && (!row.target_reports.is_empty() || !row.carried_intermediates.is_empty())
    }) {
        return reject(
            "dependent_kernel_requirements",
            "function carries retained kernel_requirements",
        );
    }

    if previous
        .discard_binding_exprs
        .iter()
        .any(|id| matches_site(*id))
    {
        return reject(
            "dependent_discard_exprs",
            "expression is listed in discard_binding_exprs",
        );
    }

    if previous
        .resolved_generic_calls
        .iter()
        .any(|row| row.callee == Some(fn_def_id) || row.call_id.is_some_and(matches_site))
    {
        return reject(
            "dependent_generic_calls",
            "function or expression has retained resolved_generic_calls",
        );
    }

    if previous
        .presentation
        .exprs
        .payloads
        .iter()
        .any(|payload| matches_site(payload.expr_id()))
        || previous
            .presentation
            .exprs
            .marks
            .iter()
            .any(|mark| matches_site(mark.id()))
    {
        return reject(
            "dependent_presentation_witness",
            "expression carries retained presentation marks or payloads",
        );
    }

    if previous.types.indices().iter().any(|index| {
        matches!(
            index,
            radix_types::IndexExpr::Runtime(
                radix_types::RuntimeExtentId::ScalarExpression { expression }
                    | radix_types::RuntimeExtentId::ExpressionAxis { expression, .. }
                    | radix_types::RuntimeExtentId::ExpressionFieldAxis { expression, .. }
            ) if matches_site(HirId(*expression))
        )
    }) {
        return reject(
            "dependent_runtime_index_extent",
            "expression is referenced by a TypeTable RuntimeExtentId",
        );
    }

    Ok(())
}
