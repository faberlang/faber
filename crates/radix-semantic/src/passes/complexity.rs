//! Advisory per-function cognitive complexity over HIR structure.
//!
//! A function with a body scores the nesting-weighted cognitive total defined
//! below; `complexity_test.rs` pins the construct scores. Every counted point
//! lands in one [`CategoryCounts`] bucket, so an over-budget finding can rank
//! the categories that drove its score. Closure bodies contribute to the
//! enclosing function, not separate findings. All visited branches and
//! statements count, including unreachable ones; calls do not pull in callee
//! bodies. This is a structural metric, not a CFG or performance estimate, and
//! it does not inspect target capabilities or the type arena.
//!
//! Depth starts at `0` on function-body entry. Inline value fallbacks
//! (`↦ T ⊥`, conversion-assign `⊥`, call `⊥`, coalesce) cost nothing.
//! Depth-0 early-exit guards cost nothing; the same guard nested at depth
//! `d` costs `d`. Other control structures cost `1 + depth` and walk their
//! bodies at `depth + 1`. `elif` and `else` cost `1` with no extra nesting
//! penalty. Error blocks cost `1` at depth 0 and `1 + 2 * depth` when nested.
//! Branchless closures cost nothing; branching closures cost `1 + depth`.
//! Boolean `and`/`or` chains use the Cap2 homogeneous-run rule.
//!
//! The semantic coordinator invokes `complexity` under its lint policy after
//! the post-typecheck checks, choosing separate ordinary and kernel budgets.
//! It measures the HIR left by preceding rewrites, not the original AST.
//! Input HIR and its interner are read-only; output is an ordered list of
//! warning diagnostics, with no side table or HIR rewrite. Only a strictly
//! exceeded budget warns, except that a zero budget warns for every
//! considered body. Warning promotion belongs to the caller; these findings
//! do not gate kernel admission. Direct queries need only structurally valid
//! HIR, not completed typecheck. No files are read and no tools are run.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    HirBinOp, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirMatchArm, HirModule, HirPolicyDispatchArm, HirStatement, HirStatementKind,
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

/// Per-category attribution of one body's cognitive score.
///
/// The six buckets partition every counted point, so they sum to the score.
/// `branches_guards` covers conditionals, `elif`/`else`, matches, policy
/// dispatch, and guard clauses. `nesting` covers the depth weight those
/// structures, nested guards, nested handlers, and branching closures add.
/// `loops_scans` covers the loop family, scans, maps, and body-carrying
/// reductions. `logical` covers Cap2 `and`/`or` chains. `handlers` covers
/// `do`/`catch`, `if … catch`, and `trap`. `closures` covers branching
/// closures. Inline fallbacks contribute to no bucket.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CategoryCounts {
    branches_guards: u32,
    nesting: u32,
    loops_scans: u32,
    logical: u32,
    handlers: u32,
    closures: u32,
}

impl CategoryCounts {
    /// The cognitive score the six buckets partition.
    fn total(&self) -> u32 {
        self.branches_guards
            .saturating_add(self.nesting)
            .saturating_add(self.loops_scans)
            .saturating_add(self.logical)
            .saturating_add(self.handlers)
            .saturating_add(self.closures)
    }

    fn add_branches(&mut self, amount: u32) {
        self.branches_guards = self.branches_guards.saturating_add(amount);
    }

    fn add_nesting(&mut self, amount: u32) {
        self.nesting = self.nesting.saturating_add(amount);
    }

    fn add_loops(&mut self, amount: u32) {
        self.loops_scans = self.loops_scans.saturating_add(amount);
    }

    fn add_logical(&mut self, amount: u32) {
        self.logical = self.logical.saturating_add(amount);
    }

    fn add_handlers(&mut self, amount: u32) {
        self.handlers = self.handlers.saturating_add(amount);
    }

    fn add_closures(&mut self, amount: u32) {
        self.closures = self.closures.saturating_add(amount);
    }
}

/// Return the cognitive score, or `None` for a bodyless function.
///
/// An empty body scores zero. Nested closures are traversed and add to this
/// score. Unlike `complexity`, this helper applies no synthetic-ID or
/// item-kind filter and needs no interner. Types are not inspected, and the
/// input is not mutated. The body walk includes local initializers and the
/// tail expression; metadata on the function signature contributes nothing.
#[must_use]
pub fn function_complexity(func: &HirFunction) -> Option<u32> {
    func.body.as_ref().map(cognitive_score)
}

fn cognitive_score(block: &HirBlock) -> u32 {
    let mut scorer = Scorer::default();
    scorer.visit_block(block);
    scorer.counts.total()
}

fn decision_point_categories(block: &HirBlock) -> CategoryCounts {
    let mut scorer = Scorer::default();
    scorer.visit_block(block);
    scorer.counts
}

/// Nesting-aware walker. Depth-sensitive forms visit their own children so
/// the shared walker cannot flatten a body back to the enclosing depth.
#[derive(Default)]
struct Scorer {
    depth: u32,
    counts: CategoryCounts,
}

impl Scorer {
    fn with_depth<F: FnOnce(&mut Self)>(&mut self, depth: u32, walk: F) {
        let previous = self.depth;
        self.depth = depth;
        walk(self);
        self.depth = previous;
    }

    fn nested_depth(&self) -> u32 {
        self.depth.saturating_add(1)
    }

    fn add_structure(&mut self, loops: bool) {
        if loops {
            self.counts.add_loops(1);
        } else {
            self.counts.add_branches(1);
        }
        self.counts.add_nesting(self.depth);
    }

    fn add_early_exit_guard(&mut self) {
        if self.depth > 0 {
            self.counts.add_nesting(self.depth);
        }
    }

    fn add_handler(&mut self) {
        self.counts.add_handlers(1);
        if self.depth > 0 {
            self.counts.add_nesting(self.depth.saturating_mul(2));
        }
    }

    fn score_boolean_chain(&mut self, expr: &HirExpression) {
        let mut operators = Vec::new();
        let mut leaves = Vec::new();
        flatten_boolean(expr, &mut operators, &mut leaves);
        self.counts.add_logical(cap2_cost(&operators));
        for leaf in leaves {
            self.visit_expr(leaf);
        }
    }

    fn score_if(&mut self, expr: &HirExpression) {
        let HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } = &expr.kind
        else {
            return;
        };
        self.visit_expr(cond);
        let early_exit =
            then_catch.is_none() && else_block.is_none() && block_is_flat_early_exit(then_block);
        if early_exit {
            self.add_early_exit_guard();
        } else {
            self.add_structure(false);
        }
        let body_depth = self.nested_depth();
        self.with_depth(body_depth, |scorer| scorer.visit_block(then_block));
        if let Some(catch) = then_catch {
            self.score_catch(catch);
        }
        if let Some(else_block) = else_block {
            self.score_else(else_block);
        }
    }

    fn score_elif(&mut self, expr: &HirExpression) {
        let HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } = &expr.kind
        else {
            return;
        };
        self.counts.add_branches(1);
        self.visit_expr(cond);
        let body_depth = self.nested_depth();
        self.with_depth(body_depth, |scorer| scorer.visit_block(then_block));
        if let Some(catch) = then_catch {
            self.score_catch(catch);
        }
        if let Some(else_block) = else_block {
            self.score_else(else_block);
        }
    }

    fn score_else(&mut self, else_block: &HirBlock) {
        if let Some(elif) = elif_tail(else_block) {
            self.score_elif(elif);
            return;
        }
        self.counts.add_branches(1);
        let body_depth = self.nested_depth();
        self.with_depth(body_depth, |scorer| scorer.visit_block(else_block));
    }

    fn score_catch(&mut self, catch: &HirCatch) {
        self.add_handler();
        let body_depth = self.nested_depth();
        self.with_depth(body_depth, |scorer| scorer.visit_block(&catch.body));
    }

    fn score_loop_body(&mut self, body: &HirBlock) {
        self.add_structure(true);
        let body_depth = self.nested_depth();
        self.with_depth(body_depth, |scorer| scorer.visit_block(body));
    }

    fn score_loop_expr(&mut self, body: &HirExpression) {
        self.add_structure(true);
        let body_depth = self.nested_depth();
        self.with_depth(body_depth, |scorer| scorer.visit_expr(body));
    }

    fn score_match_arms(&mut self, arms: &[HirMatchArm]) {
        self.add_structure(false);
        let arm_depth = self.nested_depth();
        self.with_depth(arm_depth, |scorer| {
            for arm in arms {
                scorer.visit_expr(&arm.body);
            }
        });
    }

    fn score_policy_arms(&mut self, arms: &[HirPolicyDispatchArm]) {
        self.add_structure(false);
        let arm_depth = self.nested_depth();
        self.with_depth(arm_depth, |scorer| {
            for arm in arms {
                scorer.visit_expr(&arm.body);
            }
        });
    }
}

impl HirVisitor for Scorer {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Binary(HirBinOp::And | HirBinOp::Or, _, _) => {
                self.score_boolean_chain(expr);
            }
            HirExpressionKind::If { .. } => self.score_if(expr),
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for scrutinee in scrutinees {
                    self.visit_expr(scrutinee);
                }
                self.score_match_arms(arms);
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                self.score_policy_arms(arms);
            }
            HirExpressionKind::For {
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                self.visit_expr(iter);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.score_loop_body(body);
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.score_loop_body(body);
            }
            HirExpressionKind::ForFields {
                source,
                guard,
                filter,
                authored_body,
                ..
            } => {
                self.visit_expr(source);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                // WHY: `steps` are typecheck clones of `authored_body`; scoring
                // both would multiply the authored loop.
                self.score_loop_body(authored_body);
            }
            HirExpressionKind::MapFields {
                source,
                additional,
                authored_body,
                ..
            } => {
                self.visit_expr(source);
                for (extra, _, _) in additional {
                    self.visit_expr(extra);
                }
                self.score_loop_body(authored_body);
            }
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    self.visit_expr(range);
                }
                self.score_loop_body(body);
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                self.visit_expr(source);
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                self.score_loop_body(body);
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                filter,
                body,
                identity,
                prelude,
                ..
            } => {
                for stmt in prelude {
                    self.visit_stmt(stmt);
                }
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                if let Some(body) = body {
                    self.score_loop_body(body);
                }
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
            }
            HirExpressionKind::Handled { body, catch } => {
                self.add_handler();
                let body_depth = self.nested_depth();
                self.with_depth(body_depth, |scorer| {
                    scorer.visit_block(body);
                    scorer.visit_block(&catch.body);
                });
            }
            HirExpressionKind::Trap(body) => {
                self.add_handler();
                let body_depth = self.nested_depth();
                self.with_depth(body_depth, |scorer| scorer.visit_block(body));
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                // Rule 1: call `⊥` is a zero-cost fallback, including the
                // implicit trap body that wraps the failable call.
                self.visit_block(body);
                self.visit_expr(default);
            }
            HirExpressionKind::Closure(_, _, _, body) => {
                if expr_contains_control_flow(body) {
                    self.counts.add_closures(1);
                    self.counts.add_nesting(self.depth);
                    let body_depth = self.nested_depth();
                    self.with_depth(body_depth, |scorer| scorer.visit_expr(body));
                } else {
                    self.visit_expr(body);
                }
            }
            HirExpressionKind::CarriedReduce { init, nest, .. } => {
                self.visit_expr(init);
                self.score_loop_expr(nest);
            }
            HirExpressionKind::CarriedReduction { init, walk, .. } => {
                self.visit_expr(init);
                self.score_loop_expr(walk);
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Guard(guard) = &stmt.kind {
            for clause in &guard.clauses {
                self.visit_expr(&clause.cond);
                if block_is_flat_early_exit(&clause.body) {
                    self.add_early_exit_guard();
                } else {
                    self.add_structure(false);
                }
                let body_depth = self.nested_depth();
                self.with_depth(body_depth, |scorer| scorer.visit_block(&clause.body));
            }
            return;
        }
        walk_stmt(self, stmt);
    }
}

/// Cap2: `+1` for the first operator, `+1` on each `and`↔`or` switch, and
/// `+1` for each operator past the second in one homogeneous run.
fn cap2_cost(operators: &[HirBinOp]) -> u32 {
    let mut cost = 0_u32;
    let mut run = 0_u32;
    let mut previous = None;
    for operator in operators {
        if previous == Some(*operator) {
            run += 1;
            if run > 2 {
                cost = cost.saturating_add(1);
            }
        } else {
            cost = cost.saturating_add(1);
            run = 1;
        }
        previous = Some(*operator);
    }
    cost
}

fn flatten_boolean<'a>(
    expr: &'a HirExpression,
    operators: &mut Vec<HirBinOp>,
    leaves: &mut Vec<&'a HirExpression>,
) {
    match &expr.kind {
        HirExpressionKind::Binary(op @ (HirBinOp::And | HirBinOp::Or), left, right) => {
            flatten_boolean(left, operators, leaves);
            operators.push(*op);
            flatten_boolean(right, operators, leaves);
        }
        _ => leaves.push(expr),
    }
}

fn elif_tail(block: &HirBlock) -> Option<&HirExpression> {
    if !block.statements.is_empty() {
        return None;
    }
    let expr = block.expr.as_deref()?;
    matches!(expr.kind, HirExpressionKind::If { .. }).then_some(expr)
}

fn block_is_flat_early_exit(block: &HirBlock) -> bool {
    if block_contains_control_flow(block) {
        return false;
    }
    block_ends_with_exit(block)
}

fn block_ends_with_exit(block: &HirBlock) -> bool {
    if let Some(stmt) = block.statements.last() {
        return statement_is_exit(stmt);
    }
    block.expr.as_deref().is_some_and(expression_is_exit)
}

fn statement_is_exit(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Return(_)
        | HirStatementKind::ReturnThread(_)
        | HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::ReduceStop => true,
        HirStatementKind::Expr(expr) => expression_is_exit(expr),
        _ => false,
    }
}

fn expression_is_exit(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => block_ends_with_exit(block),
        _ => false,
    }
}

fn block_contains_control_flow(block: &HirBlock) -> bool {
    let mut finder = ControlFlowFinder { found: false };
    finder.visit_block(block);
    finder.found
}

fn expr_contains_control_flow(expr: &HirExpression) -> bool {
    let mut finder = ControlFlowFinder { found: false };
    finder.visit_expr(expr);
    finder.found
}

struct ControlFlowFinder {
    found: bool,
}

impl HirVisitor for ControlFlowFinder {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        if is_control_flow_expr(expr) {
            self.found = true;
            return;
        }
        walk_expr(self, expr);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.found {
            return;
        }
        if matches!(stmt.kind, HirStatementKind::Guard(_)) {
            self.found = true;
            return;
        }
        walk_stmt(self, stmt);
    }
}

fn is_control_flow_expr(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::If { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. }
            | HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::MapFields { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Reduction { body: Some(_), .. }
            | HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::CarriedReduction { .. }
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
    )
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
/// `score`, the selected `budget`, and six category counts. The renderer ranks nonzero counts,
/// retaining category order for ties; kernel findings additionally
/// carry `kernel=true`. An empty vector means no considered body exceeded its budget, not that
/// every body was analyzed. The pass only returns warnings and never mutates input or promotes
/// them to errors.
///
/// # Panics
///
/// May panic if an over-budget function's name is outside `interner`. No name lookup occurs for
/// a function within budget.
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
            let score = categories.total();
            let applicable = if func.is_kernel {
                kernel_budget
            } else {
                budget
            };
            if applicable == 0 || score > applicable {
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
                .with_arg("complexity_nesting", categories.nesting.to_string())
                .with_arg("complexity_loops", categories.loops_scans.to_string())
                .with_arg("complexity_logical", categories.logical.to_string())
                .with_arg("complexity_handlers", categories.handlers.to_string())
                .with_arg("complexity_closures", categories.closures.to_string());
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
