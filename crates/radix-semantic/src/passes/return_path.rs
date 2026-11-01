//! Structural return-path checking for value-returning HIR bodies.
//!
//! Owns the fallthrough diagnostic for named functions, struct methods, and
//! explicitly typed statement-bodied closures. Return operand typing belongs to
//! `typecheck`; match coverage belongs to `exhaustive`. This is a recursive HIR
//! classification, not the control-flow graph used by MIR.
//!
//! `analyze` borrows HIR, its matching type arena, and closed enum-variant lists
//! keyed by definitions from the same analysis. The semantic coordinator runs it
//! after typecheck and the optional exhaustiveness diagnostic pass; coverage is
//! still consulted here when those diagnostics are disabled. No HIR or side
//! tables are changed. Missing-return errors accumulate in the returned list;
//! there is no file access, execution, or process termination. The coordinator
//! then continues with cursor-escape analysis and other post-typecheck checks.
//!
//! A terminating construct returns or diverges, so its end is not reached.
//! `Redde`, `Throw`, and `Panic` terminate; a plain tail value does not substitute
//! for a return. Conditionals inspect both branches; matches consult total
//! coverage and an arm-prefix termination scan. `Loop` and literal-true `Dum`
//! terminate when the break search finds no escape; other loops are not proved
//! divergent.
//! The recognized do-while lowering ignores its synthesized exit only for a
//! literal-true condition. A throw closes its current path without supplying a
//! normal result value.
//!
//! These rules intentionally have limited precision: `Handled` checks even a
//! dead catch, and the break search counts breaks in nested loops and closures.
//! Generators, absent function bodies or return annotations, and primitive
//! `vacuum`/`nihil` returns are skipped. Closures without an explicit result type
//! or with expression bodies remain the typechecker's responsibility.

use crate::passes::exhaustive::discerne_definitely_covered;
use crate::{SemanticError, SemanticErrorKind, TypeTable};
use handroll::FxHashMap;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItem, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
    visit::{HirVisitor, walk_expr, walk_program},
};

/// Reject bodies whose normal result can fall through under the structural rules.
///
/// Supply post-typecheck `hir` and its `types`, plus the enum-definition to
/// variant-definition map produced by `exhaustive::collect_all_enum_variants`.
/// A missing map entry can prevent proving match coverage. All identities must
/// belong to the same semantic analysis; this function does not infer types or
/// validate returned operands.
///
/// Checks top-level functions and struct methods, then visits the whole module
/// (including entry code) for closures. `Ok(())` means no checked body failed
/// these rules, not that every function was checked or the module is valid.
/// Inputs are borrowed without mutation.
///
/// # Errors
///
/// Returns one `ReturnAbsent` error with issue `control_flow_fallthrough` per
/// failing body, at its declaration or closure span. Errors are accumulated
/// rather than stopping at the first body.
pub fn analyze(
    hir: &HirModule,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = ReturnPathChecker {
        types,
        enum_variants,
        errors: Vec::new(),
    };
    checker.check_program(hir);

    if checker.errors.is_empty() {
        Ok(())
    } else {
        Err(checker.errors)
    }
}

/// Per-module context for named bodies; closures share its diagnostic buffer.
struct ReturnPathChecker<'a> {
    types: &'a TypeTable,
    enum_variants: &'a FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    errors: Vec<SemanticError>,
}

impl ReturnPathChecker<'_> {
    /// Separate declaration checking from expression traversal so nested closures
    /// are found even inside bodies that have no normal-return obligation.
    fn check_program(&mut self, hir: &HirModule) {
        for item in &hir.items {
            self.check_item(item);
        }
        walk_program(
            &mut ClosureReturnPathVisitor {
                types: self.types,
                enum_variants: self.enum_variants,
                errors: &mut self.errors,
            },
            hir,
        );
    }

    /// Check declarations with ordinary function bodies, including struct methods.
    fn check_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => self.check_function(func, item.span),
            // A method owes the same normal-return contract as a free
            // function; its body is no less able to fall off the end.
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    self.check_function(&method.func, method.span);
                }
            }
            _ => {}
        }
    }

    /// Skip declarations without a value-return obligation or implementation.
    fn check_function(&mut self, func: &HirFunction, span: radix_lexer::Span) {
        // Generators (`@ cursor`) are excluded: their declared `→ T` is the
        // yielded type produced by `cede`, not a normal return, so they owe
        // no `redde`. Async (`@ futura`) functions still return a value through
        // `redde` (wrapped in a future), so they are checked.
        if func.is_generator {
            return;
        }
        let Some(ret_ty) = func.ret_ty else { return };
        if is_unit_return(ret_ty, self.types) {
            return;
        }
        let Some(body) = &func.body else { return };
        if !block_terminates(body, self.types, self.enum_variants) {
            push_missing_return(&mut self.errors, span);
        }
    }
}

/// Find explicitly typed statement-bodied closures without pruning nested ones.
struct ClosureReturnPathVisitor<'a> {
    types: &'a TypeTable,
    enum_variants: &'a FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    errors: &'a mut Vec<SemanticError>,
}

impl HirVisitor for ClosureReturnPathVisitor<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Clausura(_, ret, _, body) = &expr.kind {
            let Some(ret_ty) = ret else {
                walk_expr(self, expr);
                return;
            };
            if !is_unit_return(*ret_ty, self.types)
                && is_statement_bodied_closure(body)
                && !expr_terminates(body, self.types, self.enum_variants)
            {
                push_missing_return(self.errors, expr.span);
            }
        }
        walk_expr(self, expr);
    }
}

/// Use the same diagnostic facts for declarations and closures.
fn push_missing_return(errors: &mut Vec<SemanticError>, span: radix_lexer::Span) {
    errors.push(
        SemanticError::structured(SemanticErrorKind::ReturnAbsent, span)
            .with_arg("issue", "control_flow_fallthrough"),
    );
}

/// Recognize the lowered block, handled-block, and loop closure body forms.
/// Other forms are expression bodies and are not checked by this pass.
fn is_statement_bodied_closure(body: &HirExpression) -> bool {
    matches!(
        body.kind,
        HirExpressionKind::Block(_)
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Loop(_)
    )
}

/// Classify a block by its statements, then its optional tail.
///
/// The first statement classified as terminating suffices. This does not track
/// reachability or distinguish loop jumps from ordinary fallthrough.
fn block_terminates(
    block: &HirBlock,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
) -> bool {
    // The first statement that terminates makes the rest unreachable. If no
    // statement terminates, the block's tail expression decides it: lowering
    // wraps bodies (`fac`, `si` arms) in `Block` expressions, so a terminating
    // construct can live in the tail rather than in a statement slot.
    if block
        .statements
        .iter()
        .any(|stmt| stmt_terminates(stmt, types, enum_variants))
    {
        return true;
    }
    block
        .expr
        .as_ref()
        .is_some_and(|expr| expr_terminates(expr, types, enum_variants))
}

/// Only a return or an expression with a recognized terminating form suffices.
/// Return operand validity is left to typecheck, including a missing operand.
fn stmt_terminates(
    stmt: &HirStatement,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
) -> bool {
    match &stmt.kind {
        // `redde` is the only statement that satisfies the normal channel.
        HirStatementKind::Redde(_) => true,
        // Control-flow expressions embedded as statements may terminate; other
        // expression statements (calls, assignments, projections) fall through.
        HirStatementKind::Expr(expr) => expr_terminates(expr, types, enum_variants),
        // A loop jump does not supply a function result. Other statement forms,
        // including local initializers, are not analyzed for divergence here.
        _ => false,
    }
}

/// Recognize returns embedded in structured expressions and explicit divergence.
/// Unlisted forms return false even if evaluating a child could diverge.
fn expr_terminates(
    expr: &HirExpression,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
) -> bool {
    match &expr.kind {
        // Recoverable throw and unrecoverable panic diverge the current path.
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        // Without an else, the false path can reach the following statement.
        // This rule inspects the two blocks, not an attached `then_catch`.
        HirExpressionKind::Si {
            then_block,
            else_block,
            ..
        } => else_block.as_ref().is_some_and(|els| {
            block_terminates(then_block, types, enum_variants)
                && block_terminates(els, types, enum_variants)
        }),
        // Coverage alone does not establish termination. The separate arm scan
        // must also succeed; its catchall cutoff is described at the helper.
        HirExpressionKind::Discerne {
            scrutinees, arms, ..
        } => {
            discerne_definitely_covered(scrutinees, arms, types, enum_variants)
                && reachable_arms_all_terminate(arms, types, enum_variants)
        }
        // A lowered do-while has a synthetic conditional break. Excluding that
        // tail is justified only by a literal-true test; all user statements
        // still participate in the conservative break search. No general
        // constant evaluation or loop-body termination proof is attempted.
        HirExpressionKind::Loop(body) => match body.fac_dum_parts() {
            Some((stmts, _test, cond)) => {
                is_literal_true(cond)
                    && stmts.iter().all(|stmt| !contains_rumpe_stmt(stmt))
                    && body
                        .expr
                        .as_ref()
                        .is_none_or(|expr| !contains_rumpe_expr(expr))
            }
            None => !contains_rumpe_block(body),
        },
        HirExpressionKind::Dum(cond, body) => is_literal_true(cond) && !contains_rumpe_block(body),
        // `Handled` (`fac { … } cape err { … }`) terminates when both the body
        // and the catch terminate: the body may throw into the catch, and the
        // catch's value becomes the expression's value when it does.
        HirExpressionKind::Handled { body, catch } => {
            block_terminates(body, types, enum_variants)
                && block_terminates(&catch.body, types, enum_variants)
        }
        // A nested block expression terminates iff its inner block does.
        HirExpressionKind::Block(inner) => block_terminates(inner, types, enum_variants),
        _ => false,
    }
}

/// Require terminating arm bodies through the first arm with a catchall pattern.
///
/// An empty list passes this scan; the separate coverage check decides whether
/// it covers the scrutinees. The cutoff uses any catchall component, not a proof
/// that a whole multi-scrutinee pattern row shadows every following arm.
fn reachable_arms_all_terminate(
    arms: &[radix_hir::HirCasuArm],
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
) -> bool {
    for arm in arms {
        if !expr_terminates(&arm.body, types, enum_variants) {
            return false;
        }
        // A single-subject catchall shadows later arms. This cutoff also applies
        // to any catchall component of a multi-subject row, without testing the
        // remaining components for totality.
        if arm.patterns.iter().any(is_catchall_pattern) {
            break;
        }
    }
    true
}

/// Recognize total patterns through aliases and alternatives, without types.
fn is_catchall_pattern(pattern: &radix_hir::HirPattern) -> bool {
    use radix_hir::HirPattern;
    match pattern {
        HirPattern::Wildcard | HirPattern::Binding(_, _) => true,
        HirPattern::Alias(_, _, inner) => is_catchall_pattern(inner),
        HirPattern::Or(alternatives) => alternatives.iter().any(is_catchall_pattern),
        HirPattern::Variant(_, _)
        | HirPattern::TypeTest { .. }
        | HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_) => false,
    }
}

/// Search the block's statements and tail for syntactically contained breaks.
///
/// This is not a jump-target or reachability analysis: a break found in a nested
/// loop, closure, or unreachable branch also prevents proving outer divergence.
/// Expression coverage is limited to the forms in `contains_rumpe_expr`.
fn contains_rumpe_block(block: &HirBlock) -> bool {
    block.statements.iter().any(contains_rumpe_stmt)
        || block.expr.as_ref().is_some_and(|e| contains_rumpe_expr(e))
}

/// Inspect statement forms that carry evaluated expressions or nested blocks.
/// Return operands are not traversed by this search.
fn contains_rumpe_stmt(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Rumpe => true,
        HirStatementKind::Perge
        | HirStatementKind::Tacet
        | HirStatementKind::Redde(_)
        | HirStatementKind::ReddeFilum(_) => false,
        HirStatementKind::Expr(expr) => contains_rumpe_expr(expr),
        HirStatementKind::Local(local) => local.init.as_ref().is_some_and(contains_rumpe_expr),
        HirStatementKind::IncDec(inc) => contains_rumpe_expr(&inc.target),
        HirStatementKind::Custodi(custodi) => custodi
            .clauses
            .iter()
            .any(|clause| contains_rumpe_expr(&clause.cond) || contains_rumpe_block(&clause.body)),
    }
}

/// Search selected block-bearing expression forms, not all expression children.
fn contains_rumpe_expr(expr: &HirExpression) -> bool {
    use radix_hir::HirExpressionKind;
    // Follow the structural bodies used by lowered control flow. Conditions,
    // scrutinees, call arguments, and other unlisted children are not searched.
    match &expr.kind {
        HirExpressionKind::Si {
            then_block,
            then_catch,
            else_block,
            ..
        } => {
            contains_rumpe_block(then_block)
                || else_block.as_ref().is_some_and(contains_rumpe_block)
                || then_catch
                    .as_ref()
                    .is_some_and(|c| contains_rumpe_block(&c.body))
        }
        HirExpressionKind::Discerne { arms, .. } => {
            arms.iter().any(|arm| contains_rumpe_expr(&arm.body))
        }
        HirExpressionKind::Loop(body)
        | HirExpressionKind::Dum(_, body)
        | HirExpressionKind::Itera { body, .. } => contains_rumpe_block(body),
        HirExpressionKind::Handled { body, catch } => {
            contains_rumpe_block(body) || contains_rumpe_block(&catch.body)
        }
        HirExpressionKind::Block(inner) => contains_rumpe_block(inner),
        // Closure bodies can contain statements, though their jumps belong to
        // a different execution scope; this syntactic search counts them too.
        HirExpressionKind::Clausura(_, _, _, body) => contains_rumpe_expr(body),
        _ => false,
    }
}

/// Exempt primitive `vacuum` and `nihil` return types from the value obligation.
/// This predicate reads the supplied arena entry directly; it does not peel
/// aliases or solve inference variables.
fn is_unit_return(ty: crate::TypeId, types: &TypeTable) -> bool {
    matches!(
        types.get(ty),
        crate::Type::Primitive(crate::Primitive::Vacuum | crate::Primitive::Nihil)
    )
}

/// Whether an expression is the literal boolean `verum` (true), used to prove
/// that a `dum verum { … }` loop never exits through its condition.
fn is_literal_true(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(true))
    )
}
