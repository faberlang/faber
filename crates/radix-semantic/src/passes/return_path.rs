//! Structural return-path checking for value-returning HIR bodies.
//!
//! Owns fallthrough diagnostics for named functions, struct methods, and
//! statement-bodied closures. Return operand typing belongs to
//! `typecheck`; match admission and coverage diagnostics belong to `exhaustive`.
//! This is a recursive HIR classification, not construction or validation of the
//! execution-shaped control-flow graph in `radix-mir-lower`.
//!
//! `analyze` borrows post-typecheck HIR, its type arena, and enum-to-variant
//! definition lists collected by `exhaustive`. IDs must belong to that analysis,
//! and known variant lists must be complete. The coordinator in
//! `crate::analyze_with_cli` invokes this after definite assignment and the
//! optional exhaustiveness check; coverage queries still run when that check is
//! disabled. No presentation or control-flow side table is required or produced.
//!
//! A terminating classification means a recognized return or divergence, not a
//! returned value: a plain tail value does not substitute for `Redde`, while a
//! throw closes its path without supplying a normal result. Conditionals inspect
//! both branches; matches require coverage and termination of an arm prefix.
//! Loops use a syntactic break search, with special treatment for the synthesized
//! exit test of a literal-true do-while. Detailed recognition limits live beside
//! the predicates below; this is not a general reachability proof.
//!
//! Generators, absent function bodies or result types, and primitive
//! `vacuum`/`nihil` results have no obligation checked here. Expression-bodied
//! closures remain with typecheck. For statement bodies the callable type
//! retains the inferred result even when the surrounding store widens it.
//! Findings accumulate as `ReturnAbsent` errors without rewriting HIR or marking
//! it validated. The coordinator retains earlier diagnostics and continues with
//! `live_tuus_cursor_escape`; only the complete analysis decides module success.
//! This pass performs no file access, process execution, or source evaluation.

use crate::passes::exhaustive::{
    combined_policy_domains, discerne_definitely_covered, policy_dispatch_definitely_covered,
    policy_domains_from_params,
};
use crate::{SemanticError, SemanticErrorKind, TypeTable};
use handroll::FxHashMap;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItem, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
    visit::{HirVisitor, walk_expr, walk_function, walk_item, walk_program},
};
use radix_lexer::Symbol;

/// Reject bodies whose normal result can fall through under the structural rules.
///
/// Supply post-typecheck `hir` and its `types`, plus the enum-definition to
/// variant-definition map produced by `exhaustive::collect_all_enum_variants`.
/// Each present variant list must be complete; an empty list describes a known
/// enum with no exposed variants, while absence leaves its variants unknown.
/// All identities must belong to the same semantic analysis. This function does
/// not infer types, validate returned operands, or require that the separate
/// exhaustiveness diagnostic pass succeeded.
///
/// Checks top-level functions and struct methods in declaration order, then
/// performs the ordinary HIR visitor walk (including entry code) for closures.
/// Closure discovery inherits that walk's omissions, such as method annotation
/// expressions. `Ok(())` means no checked body failed these structural rules,
/// not that every callable was checked or the module is valid. Inputs are
/// borrowed without mutation, and no per-node termination facts are retained.
///
/// # Errors
///
/// Returns one `ReturnAbsent` error with issue `control_flow_fallthrough` per
/// failing body, at its declaration or closure span. Declaration errors precede
/// closure errors, which follow visitor order; a nested closure can have its own
/// error as well as its enclosing body. No earlier diagnostic list is consumed.
///
/// # Panics
///
/// May panic if a visited type ID is outside `types`. Type-wrapper chains used
/// by coverage queries must terminate; recursive HIR walks have no depth limit.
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
    /// Arena for result types and match scrutinee/pattern types.
    types: &'a TypeTable,
    /// Complete known variant lists; missing keys remain unknown to coverage.
    enum_variants: &'a FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    /// Declaration findings followed by findings from the closure walk.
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
                policy_domains: Vec::new(),
                errors: &mut self.errors,
            },
            hir,
        );
    }

    /// Check declarations with ordinary function bodies, including struct methods.
    fn check_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => {
                let domains = policy_domains_from_params(&func.type_params);
                self.check_function(func, item.span, &domains);
            }
            // A method owes the same normal-return contract as a free
            // function; its body is no less able to fall off the end.
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    let domains =
                        combined_policy_domains(&strukt.type_params, &method.func.type_params);
                    self.check_function(&method.func, method.span, &domains);
                }
            }
            _ => {}
        }
    }

    /// Check the result type stored on HIR, whether authored or inferred.
    /// `None` for the result or body skips checking; only direct primitive unit
    /// types are exempt, so this helper does not normalize result aliases.
    fn check_function(
        &mut self,
        func: &HirFunction,
        span: radix_lexer::Span,
        policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    ) {
        // Generators (`@ cursor`) are excluded: their declared `→ T` is the
        // yielded type produced by `cede`, not a normal return, so they owe
        // no `redde`. Async (`@ futura`) functions still return a value through
        // `redde` (wrapped in a future), so they are checked.
        if func.field_walk_template || func.is_generator {
            return;
        }
        let Some(ret_ty) = func.ret_ty else { return };
        if is_unit_return(ret_ty, self.types) {
            return;
        }
        let Some(body) = &func.body else { return };
        if !block_terminates(
            body,
            self.types,
            self.enum_variants,
            policy_domains,
            ExitMode::Return,
        ) {
            push_missing_return(&mut self.errors, span);
        }
    }
}

/// Find statement-bodied closures without pruning nested ones.
struct ClosureReturnPathVisitor<'a> {
    /// Same arena used for named-body checking; no closure inference occurs here.
    types: &'a TypeTable,
    /// Coverage input shared with the named-body checker.
    enum_variants: &'a FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    /// Lexical stack of enclosing bounded policy domains for closures inside generic items.
    policy_domains: Vec<FxHashMap<Symbol, Vec<Symbol>>>,
    /// Appends closure findings after the existing declaration findings.
    errors: &'a mut Vec<SemanticError>,
}

impl ClosureReturnPathVisitor<'_> {
    fn merged_policy_domains(&self) -> FxHashMap<Symbol, Vec<Symbol>> {
        let mut merged = FxHashMap::default();
        for layer in &self.policy_domains {
            for (k, v) in layer {
                merged.insert(*k, v.clone());
            }
        }
        merged
    }
}

impl HirVisitor for ClosureReturnPathVisitor<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if let HirItemKind::Struct(strukt) = &item.kind {
            self.policy_domains
                .push(policy_domains_from_params(&strukt.type_params));
            walk_item(self, item);
            self.policy_domains.pop();
        } else {
            walk_item(self, item);
        }
    }

    fn visit_function(&mut self, func: &HirFunction) {
        self.policy_domains
            .push(policy_domains_from_params(&func.type_params));
        walk_function(self, func);
        self.policy_domains.pop();
    }

    /// Check statement-bodied closures and carried-state reductions,
    /// descending in every case so nested bodies are checked independently.
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Closure(_, ret, _, body) => {
                let result = (*ret).or_else(|| {
                    expr.ty.and_then(|ty| match self.types.get(ty) {
                        crate::Type::Func(sig) => Some(sig.ret),
                        _ => None,
                    })
                });
                if let Some(ret_ty) = result
                    && !is_unit_return(ret_ty, self.types)
                    && is_statement_bodied_closure(body)
                {
                    let domains = self.merged_policy_domains();
                    if !expr_terminates(
                        body,
                        self.types,
                        self.enum_variants,
                        &domains,
                        ExitMode::Return,
                    ) {
                        push_missing_return(self.errors, expr.span);
                    }
                }
            }
            HirExpressionKind::CarriedReduce { levels, nest, .. } => {
                if let Some(body) = carried_reduce_body(nest, *levels) {
                    let domains = self.merged_policy_domains();
                    if !block_terminates(
                        body,
                        self.types,
                        self.enum_variants,
                        &domains,
                        ExitMode::Carried,
                    ) {
                        self.errors.push(SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::ReductionCarryFallthrough,
                            SemanticErrorKind::ReturnAbsent,
                            expr.span,
                        ));
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Which terminating statement closes a path in the current body check.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitMode {
    /// Ordinary function, method, or statement-bodied closure: `Redde`.
    Return,
    /// Carried-state reduction body: `ReduceNext` or `ReduceStop`.
    Carried,
}

/// Descend `levels` nested loop expressions inside a `CarriedReduce` to its leaf body block.
fn carried_reduce_body(mut expr: &HirExpression, levels: usize) -> Option<&HirBlock> {
    if levels == 0 {
        return None;
    }
    let mut remaining = levels;
    loop {
        let block = match &expr.kind {
            HirExpressionKind::For { body, .. }
            | HirExpressionKind::ForLockstep { body, .. }
            | HirExpressionKind::ForRange { body, .. } => body,
            HirExpressionKind::ForFields { authored_body, .. } => authored_body,
            _ => return None,
        };
        remaining -= 1;
        if remaining == 0 {
            return Some(block);
        }
        let next = block
            .statements
            .iter()
            .rev()
            .find_map(|stmt| match &stmt.kind {
                HirStatementKind::Expr(inner) => Some(inner),
                _ => None,
            })?;
        expr = next;
    }
}

/// Use the same diagnostic facts for declarations and closures.
fn push_missing_return(errors: &mut Vec<SemanticError>, span: radix_lexer::Span) {
    errors.push(SemanticError::from_id(
        radix_diagnostics::DiagnosticId::ControlFlowFallthrough,
        SemanticErrorKind::ReturnAbsent,
        span,
    ));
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
    policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    mode: ExitMode,
) -> bool {
    // Lowering places control-flow expressions in block tails, so inspect both.
    if block
        .statements
        .iter()
        .any(|stmt| stmt_terminates(stmt, types, enum_variants, policy_domains, mode))
    {
        return true;
    }
    block
        .expr
        .as_ref()
        .is_some_and(|expr| expr_terminates(expr, types, enum_variants, policy_domains, mode))
}

/// Only a return or an expression with a recognized terminating form suffices.
/// Return operand validity is left to typecheck, including a missing operand.
fn stmt_terminates(
    stmt: &HirStatement,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    mode: ExitMode,
) -> bool {
    match &stmt.kind {
        // `redde` satisfies ordinary functions/closures; `ReduceNext`/`ReduceStop` satisfy carried bodies.
        HirStatementKind::Return(_) => mode == ExitMode::Return,
        HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => mode == ExitMode::Carried,
        // Control-flow expressions embedded as statements may terminate; other
        // expression statements (calls, assignments, projections) fall through.
        HirStatementKind::Expr(expr) => {
            expr_terminates(expr, types, enum_variants, policy_domains, mode)
        }
        // A loop jump does not supply a function result. Other statement forms,
        // including local initializers, are not analyzed for divergence here.
        _ => false,
    }
}

/// Recognize returns embedded in structured expressions and explicit divergence.
/// Unlisted forms return false even if evaluating a child could diverge. Neither
/// an expression's result type nor a callee's behavior is evidence here; a call
/// is not recognized as divergent simply because it never returns at runtime.
fn expr_terminates(
    expr: &HirExpression,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    mode: ExitMode,
) -> bool {
    match &expr.kind {
        // Recoverable throw and unrecoverable panic diverge the current path.
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        // Without an else, the false path can reach the following statement.
        // This rule inspects the two blocks, not an attached `then_catch`.
        HirExpressionKind::If {
            then_block,
            else_block,
            ..
        } => else_block.as_ref().is_some_and(|els| {
            block_terminates(then_block, types, enum_variants, policy_domains, mode)
                && block_terminates(els, types, enum_variants, policy_domains, mode)
        }),
        // Coverage alone does not establish termination. The separate arm scan
        // must also succeed; its catchall cutoff is described at the helper.
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            discerne_definitely_covered(scrutinees, arms, types, enum_variants)
                && reachable_arms_all_terminate(arms, types, enum_variants, policy_domains, mode)
        }
        HirExpressionKind::PolicyDispatch { param, arms, .. } => {
            policy_dispatch_definitely_covered(*param, arms, policy_domains, types)
                && reachable_policy_arms_all_terminate(
                    arms,
                    types,
                    enum_variants,
                    policy_domains,
                    mode,
                )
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
        HirExpressionKind::While(cond, body) => {
            is_literal_true(cond) && !contains_rumpe_block(body)
        }
        HirExpressionKind::For {
            iter, guard, body, ..
        } if radix_hir::is_unbounded_intervallum(iter) => {
            guard.is_none() && !contains_rumpe_block(body)
        }
        // Both paths are required even if the body cannot throw. This pass
        // does not prove catch reachability or infer a return from a catch's
        // tail value, so a fallthrough catch prevents this classification.
        HirExpressionKind::Handled { body, catch } => {
            block_terminates(body, types, enum_variants, policy_domains, mode)
                && block_terminates(&catch.body, types, enum_variants, policy_domains, mode)
        }
        // A nested block expression terminates iff its inner block does.
        HirExpressionKind::Block(inner) => {
            block_terminates(inner, types, enum_variants, policy_domains, mode)
        }
        _ => false,
    }
}

/// Require terminating arm bodies through the first arm with a catchall pattern.
///
/// An empty list passes this scan; the separate coverage check decides whether
/// it covers the scrutinees. The cutoff uses any catchall component, not a proof
/// that a whole multi-scrutinee pattern row shadows every following arm.
fn reachable_arms_all_terminate(
    arms: &[radix_hir::HirMatchArm],
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    mode: ExitMode,
) -> bool {
    for arm in arms {
        if !expr_terminates(&arm.body, types, enum_variants, policy_domains, mode) {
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

fn reachable_policy_arms_all_terminate(
    arms: &[radix_hir::HirPolicyDispatchArm],
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    mode: ExitMode,
) -> bool {
    for arm in arms {
        if !expr_terminates(&arm.body, types, enum_variants, policy_domains, mode) {
            return false;
        }
        if arm.pattern.is_catchall() {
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
        | HirPattern::Family { .. }
        | HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_) => false,
    }
}

/// Search the block's statements and tail for syntactically contained breaks.
///
/// This is not a jump-target or reachability analysis: a break found in a nested
/// loop, closure, or unreachable branch also prevents proving outer divergence.
/// Expression coverage is limited to the forms in `contains_rumpe_expr`.
pub(super) fn contains_rumpe_block(block: &HirBlock) -> bool {
    block.statements.iter().any(contains_rumpe_stmt)
        || block.expr.as_ref().is_some_and(|e| contains_rumpe_expr(e))
}

/// Inspect statement forms that carry evaluated expressions or nested blocks.
/// Return operands are not traversed by this search. `Perge` is not a loop exit
/// and `ReddeFilum` does not supply a normal function result or a loop break.
pub(super) fn contains_rumpe_stmt(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Break => true,
        HirStatementKind::Continue
        | HirStatementKind::Pass
        | HirStatementKind::Return(_)
        | HirStatementKind::ReturnThread(_)
        | HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => false,
        HirStatementKind::Expr(expr) => contains_rumpe_expr(expr),
        HirStatementKind::Local(local) => local.init.as_ref().is_some_and(contains_rumpe_expr),
        HirStatementKind::IncDec(inc) => contains_rumpe_expr(&inc.target),
        HirStatementKind::Guard(custodi) => custodi
            .clauses
            .iter()
            .any(|clause| contains_rumpe_expr(&clause.cond) || contains_rumpe_block(&clause.body)),
    }
}

/// Search selected block-bearing expression forms, not all expression children.
pub(super) fn contains_rumpe_expr(expr: &HirExpression) -> bool {
    use radix_hir::HirExpressionKind;
    // Follow the structural bodies used by lowered control flow. Conditions,
    // scrutinees, call arguments, and other unlisted children are not searched.
    match &expr.kind {
        HirExpressionKind::If {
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
        HirExpressionKind::Match { arms, .. } => {
            arms.iter().any(|arm| contains_rumpe_expr(&arm.body))
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            arms.iter().any(|arm| contains_rumpe_expr(&arm.body))
        }
        HirExpressionKind::Loop(body)
        | HirExpressionKind::While(_, body)
        | HirExpressionKind::For { body, .. } => contains_rumpe_block(body),
        HirExpressionKind::Handled { body, catch } => {
            contains_rumpe_block(body) || contains_rumpe_block(&catch.body)
        }
        HirExpressionKind::Block(inner) => contains_rumpe_block(inner),
        // Closure bodies can contain statements, though their jumps belong to
        // a different execution scope; this syntactic search counts them too.
        HirExpressionKind::Closure(_, _, _, body) => contains_rumpe_expr(body),
        _ => false,
    }
}

/// Exempt primitive `vacuum` and `nihil` return types from the value obligation.
/// This predicate reads the supplied arena entry directly; it does not peel
/// aliases or solve inference variables.
fn is_unit_return(ty: crate::TypeId, types: &TypeTable) -> bool {
    matches!(
        types.get(ty),
        crate::Type::Primitive(crate::Primitive::Void | crate::Primitive::None)
    )
}

/// Whether an expression is the literal boolean `verum` (true), used to prove
/// that a `dum verum { … }` loop never exits through its condition.
pub(super) fn is_literal_true(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(true))
    )
}
