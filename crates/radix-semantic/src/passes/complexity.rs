//! Advisory per-function cyclomatic complexity over HIR structure.
//!
//! A function with a body scores one plus its decision points; `DecisionPointCounter` defines the
//! counted forms and `complexity_test.rs` pins their scores. Every counted point also lands in one
//! of five [`CategoryCounts`] buckets, so an over-budget finding can rank the categories that
//! drove its score. Closure bodies contribute to the enclosing function, not separate findings.
//! All visited branches and statements count, including unreachable ones; calls do not pull in
//! callee bodies. This is a structural metric, not a CFG or performance estimate, and it does not
//! inspect target capabilities or the type arena.
//!
//! The semantic coordinator invokes `complexity` under its lint policy after the post-typecheck
//! checks, choosing separate ordinary and kernel budgets. It measures the HIR left by preceding
//! rewrites, not the original AST. Input HIR and its interner are read-only; output is an ordered
//! list of warning diagnostics, with no side table or HIR rewrite. Only a strictly exceeded budget
//! warns. Warning promotion belongs to the caller; these findings do not gate kernel admission.
//! Direct queries need only structurally valid HIR, not completed typecheck. No files are read and
//! no tools are run.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};

/// Default advisory budget for an ordinary declared function.
///
/// A score of twelve is allowed; a larger score warns. The coordinator uses this value when no
/// ordinary-function budget is configured. Calling `complexity` directly supplies its own budget.
pub const DEFAULT_COMPLEXITY_BUDGET: u32 = 12;

/// Default advisory budget for functions marked `HirFunction::is_kernel`.
///
/// Equal to the ordinary default so small numerical helpers are not warned about solely for being
/// kernels. The separate constant lets the coordinator select kernel policy independently; this is
/// not a kernel-legality or device-admission limit.
pub const DEFAULT_KERNEL_COMPLEXITY_BUDGET: u32 = DEFAULT_COMPLEXITY_BUDGET;

/// Per-category attribution of one body's decision points.
///
/// The five buckets partition every counted decision point, so they sum to the flat count the
/// score uses: branches/guards covers conditionals, matches, policy dispatch, and `custodi`
/// clauses; loops/scans covers the loop family, scans, and the fold family (a reduction's optional
/// body and identity included); logical/coalesce covers `et`/`aut`/coalesce operators; conversion
/// fallbacks covers `⊥` recovery tails on conversions; handlers covers a `cape` handler, a `capta`
/// boundary, a call `⊥ default`, and an `si`'s attached `then_catch`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CategoryCounts {
    branches_guards: u32,
    loops_scans: u32,
    logical_coalesce: u32,
    conversion_fallbacks: u32,
    handlers: u32,
}

impl CategoryCounts {
    /// The flat decision count the five buckets partition. Saturating: a bucket's own `+=` keeps
    /// the counter's ordinary-arithmetic behavior, and the sum only saturates.
    fn total(&self) -> u32 {
        self.branches_guards
            .saturating_add(self.loops_scans)
            .saturating_add(self.logical_coalesce)
            .saturating_add(self.conversion_fallbacks)
            .saturating_add(self.handlers)
    }
}

/// Return one plus the structural decision count, or `None` for a bodyless function.
///
/// An empty body scores one. Nested closures are traversed and add to this score. Unlike
/// `complexity`, this helper applies no synthetic-ID or item-kind filter and needs no interner.
/// Types are not inspected, and the input is not mutated. The body walk includes local initializers
/// and the tail expression; metadata on the function signature contributes no decision points.
///
/// # Panics
///
/// Score accumulation uses ordinary `u32` arithmetic. A body whose count or final base-point
/// addition overflows can panic with overflow checks enabled; scores are not saturated. A single
/// guard section with more clauses than fit in `u32` also panics rather than truncating its count.
#[must_use]
pub fn function_complexity(func: &HirFunction) -> Option<u32> {
    func.body
        .as_ref()
        .map(|body| 1 + decision_point_categories(body).total())
}

/// Count decisions per category without the function's base point, including the block's tail
/// expression.
fn decision_point_categories(block: &HirBlock) -> CategoryCounts {
    let mut counter = DecisionPointCounter::default();
    walk_block(&mut counter, block);
    counter.0
}

/// Structural counter whose shared HIR walk deliberately crosses closure boundaries.
///
/// Count at the parent before walking children: the construct and decisions nested in its operands
/// are separate contributions. Match arms do not each add a point. Unlisted parent forms add
/// nothing themselves but still expose decisions in their children through the shared walker.
/// Every counted point lands in exactly one [`CategoryCounts`] bucket, so the buckets sum to the
/// flat count the score uses.
#[derive(Default)]
struct DecisionPointCounter(CategoryCounts);

impl HirVisitor for DecisionPointCounter {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // Conditional: +1 each; an attached error-channel catch (`then_catch`)
            // is its own decision point on the same node.
            HirExpressionKind::If { then_catch, .. } => {
                self.0.branches_guards += 1;
                if then_catch.is_some() {
                    self.0.handlers += 1;
                }
            }
            // Match/value dispatch: +1 per match, never per arm.
            HirExpressionKind::Match { .. } | HirExpressionKind::PolicyDispatch { .. } => {
                self.0.branches_guards += 1;
            }
            // Loops, scans, and carried folds: +1 each.
            HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::MapFields { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::CarriedReduce { .. } => self.0.loops_scans += 1,
            // A reduction's optional body and identity are independent decision contributions.
            HirExpressionKind::Reduction { body, identity, .. } => {
                self.0.loops_scans += u32::from(body.is_some()) + u32::from(identity.is_some());
            }
            // Short-circuit/coalesce operators: +1 each.
            HirExpressionKind::Binary(HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce, _, _) => {
                self.0.logical_coalesce += 1;
            }
            // Error-handling forms: `cape` handler, `capta` boundary, call `⊥ default`: +1 each.
            HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
            | HirExpressionKind::CallDefault { .. } => self.0.handlers += 1,
            // Conversion recovery tails: +1 only when the `⊥` fallback is present.
            HirExpressionKind::ConversionAssign { recovery, .. }
            | HirExpressionKind::Conversion { recovery, .. } => {
                if recovery.is_some() {
                    self.0.conversion_fallbacks += 1;
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        // Guard clauses: +1 per `custodi` clause. The count saturates rather than
        // panics: it is a lint metric, and any count past u32 is already far over
        // every threshold.
        if let HirStatementKind::Guard(custodi) = &stmt.kind {
            let clauses = u32::try_from(custodi.clauses.len()).unwrap_or(u32::MAX);
            self.0.branches_guards = self.0.branches_guards.saturating_add(clauses);
        }
        walk_stmt(self, stmt);
    }
}

/// Return one warning per considered function whose score strictly exceeds its selected budget.
///
/// Supply the HIR's interner so diagnostic function names resolve in the correct symbol namespace.
/// Top-level functions with HIR-synthetic IDs are skipped; struct methods are considered without
/// that ID filter. Other item kinds, the module entry, and bodyless functions produce no findings.
/// Findings follow item order, then method order within each struct, and use declaration spans.
///
/// `budget` applies to ordinary functions and `kernel_budget` to `is_kernel` functions. A zero
/// budget warns for every considered body, including an empty one. Findings carry `function`,
/// `score`, the selected `budget`, and five category counts. The renderer ranks nonzero counts,
/// retaining category order for ties; kernel findings additionally
/// carry `kernel=true`. An empty vector means no considered body exceeded its budget, not that
/// every body was analyzed. The pass only returns warnings and never mutates input or promotes
/// them to errors.
///
/// # Panics
///
/// May panic if an over-budget function's name is outside `interner`, or if its score overflows
/// as described by `function_complexity`. No name lookup occurs for a function within budget.
#[must_use]
pub fn complexity(
    hir: &HirModule,
    interner: &Interner,
    budget: u32,
    kernel_budget: u32,
) -> Vec<SemanticError> {
    let mut findings = Vec::new();
    let mut consider = |func: &HirFunction, span: Span| {
        if let Some(categories) = func.body.as_ref().map(decision_point_categories) {
            let score = 1 + categories.total();
            let applicable = if func.is_kernel {
                kernel_budget
            } else {
                budget
            };
            if score > applicable {
                let mut finding = SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ComplexityBudgetExceeded,
                    SemanticErrorKind::Warning(WarningKind::ComplexityBudgetExceeded),
                    span,
                )
                .with_arg("function", interner.resolve(func.name))
                .with_arg("score", score.to_string())
                .with_arg("budget", applicable.to_string())
                .with_arg(
                    "complexity_branches",
                    categories.branches_guards.to_string(),
                )
                .with_arg("complexity_loops", categories.loops_scans.to_string())
                .with_arg(
                    "complexity_logical",
                    categories.logical_coalesce.to_string(),
                )
                .with_arg(
                    "complexity_conversions",
                    categories.conversion_fallbacks.to_string(),
                )
                .with_arg("complexity_handlers", categories.handlers.to_string());
                if func.is_kernel {
                    finding = finding.with_arg("kernel", "true");
                }
                findings.push(finding);
            }
        }
    };

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func)
                if !item.def_id.is_hir_synthetic() && !func.field_walk_template =>
            {
                consider(func, item.span);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    consider(&method.func, method.span);
                }
            }
            _ => {}
        }
    }

    findings
}
