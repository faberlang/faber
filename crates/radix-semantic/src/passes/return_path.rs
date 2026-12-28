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

use super::normal_exit::{ExitAnalysis, Exits};
use crate::passes::exhaustive::{combined_policy_domains, policy_domains_from_params};
use crate::{SemanticError, SemanticErrorKind, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirModule, HirStatement, HirStatementKind,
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
    analyze_with_throw_sites(hir, types, enum_variants, None)
}

pub(crate) fn analyze_with_throw_sites(
    hir: &HirModule,
    types: &TypeTable,
    enum_variants: &FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    throw_sites: Option<&FxHashSet<HirId>>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = ReturnPathChecker {
        types,
        enum_variants,
        throw_sites,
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
    throw_sites: Option<&'a FxHashSet<HirId>>,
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
                throw_sites: self.throw_sites,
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
        let analysis = ExitAnalysis::new(self.types)
            .with_coverage(self.enum_variants, policy_domains)
            .with_optional_throw_sites(self.throw_sites);
        if !ExitMode::Return.accepts(analysis.block(body)) {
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
    throw_sites: Option<&'a FxHashSet<HirId>>,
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
                    let analysis = ExitAnalysis::new(self.types)
                        .with_coverage(self.enum_variants, &domains)
                        .with_optional_throw_sites(self.throw_sites);
                    if !ExitMode::Return.accepts(analysis.expr(body)) {
                        push_missing_return(self.errors, expr.span);
                    }
                }
            }
            HirExpressionKind::CarriedReduce { levels, nest, .. } => {
                if let Some(body) = carried_reduce_body(nest, *levels) {
                    let domains = self.merged_policy_domains();
                    let analysis = ExitAnalysis::new(self.types)
                        .with_coverage(self.enum_variants, &domains)
                        .with_optional_throw_sites(self.throw_sites);
                    if !ExitMode::Carried.accepts(analysis.block(body)) {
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

/// Recognize the lowered block and handled-block closure body forms.
/// Other forms are expression bodies and are not checked by this pass.
fn is_statement_bodied_closure(body: &HirExpression) -> bool {
    matches!(
        body.kind,
        HirExpressionKind::Block(_) | HirExpressionKind::Handled { .. }
    )
}

impl ExitMode {
    fn accepts(self, exits: Exits) -> bool {
        let wrong_destination = match self {
            Self::Return => Exits::REDUCE,
            Self::Carried => Exits::RETURN,
        };
        !exits.has(
            Exits::NORMAL
                .or(Exits::LANE)
                .or(Exits::BREAK)
                .or(Exits::CONTINUE)
                .or(wrong_destination),
        ) && !exits.has_any_targeted_jump()
    }
}

/// Search `block` for breaks that can leave `target_owner` (or any break when
/// `target_owner` is `None`). Unlabeled breaks stay conservative; targeted
/// breaks match only their resolved owning expression.
pub(super) fn contains_rumpe_block_for(block: &HirBlock, target_owner: Option<HirId>) -> bool {
    block
        .statements
        .iter()
        .any(|stmt| contains_rumpe_stmt_for(stmt, target_owner))
        || block
            .expr
            .as_ref()
            .is_some_and(|e| contains_rumpe_expr_for(e, target_owner))
}

/// Inspect statement forms that carry evaluated expressions or nested blocks.
/// Return operands are not traversed by this search. `Perge` is not a loop exit
/// and `ReddeFilum` does not supply a normal function result or a loop break.
pub(super) fn contains_rumpe_stmt_for(stmt: &HirStatement, target_owner: Option<HirId>) -> bool {
    match &stmt.kind {
        HirStatementKind::Break(None) => true,
        HirStatementKind::Break(Some(target)) => match (target_owner, target.target_id) {
            (Some(owner), Some(id)) => super::normal_exit::control_target_owner(id) == owner,
            (None, Some(_)) => true,
            (_, None) => false,
        },
        HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::Return(_)
        | HirStatementKind::ReturnThread(_)
        | HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => false,
        HirStatementKind::Expr(expr) => contains_rumpe_expr_for(expr, target_owner),
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .is_some_and(|e| contains_rumpe_expr_for(e, target_owner)),
        HirStatementKind::IncDec(inc) => contains_rumpe_expr_for(&inc.target, target_owner),
        HirStatementKind::Guard(custodi) => custodi.clauses.iter().any(|clause| {
            contains_rumpe_expr_for(&clause.cond, target_owner)
                || contains_rumpe_block_for(&clause.body, target_owner)
        }),
    }
}

/// Search selected block-bearing expression forms, not all expression children.
pub(super) fn contains_rumpe_expr_for(expr: &HirExpression, target_owner: Option<HirId>) -> bool {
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
            contains_rumpe_block_for(then_block, target_owner)
                || else_block
                    .as_ref()
                    .is_some_and(|b| contains_rumpe_block_for(b, target_owner))
                || then_catch
                    .as_ref()
                    .is_some_and(|c| contains_rumpe_block_for(&c.body, target_owner))
        }
        HirExpressionKind::Match { arms, .. } => arms
            .iter()
            .any(|arm| contains_rumpe_expr_for(&arm.body, target_owner)),
        HirExpressionKind::PolicyDispatch { arms, .. } => arms
            .iter()
            .any(|arm| contains_rumpe_expr_for(&arm.body, target_owner)),
        HirExpressionKind::For { body, .. }
        | HirExpressionKind::ForLockstep { body, .. }
        | HirExpressionKind::ForRange { body, .. } => contains_rumpe_block_for(body, target_owner),
        HirExpressionKind::ForFields { steps, .. } => steps
            .iter()
            .any(|step| contains_rumpe_block_for(&step.body, target_owner)),
        HirExpressionKind::Handled { body, catch } => {
            contains_rumpe_block_for(body, target_owner)
                || contains_rumpe_block_for(&catch.body, target_owner)
        }
        HirExpressionKind::Block(inner) => contains_rumpe_block_for(inner, target_owner),
        // Closure bodies can contain statements, though their jumps belong to
        // a different execution scope; this syntactic search counts them too.
        HirExpressionKind::Closure(_, _, _, body) => contains_rumpe_expr_for(body, target_owner),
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
