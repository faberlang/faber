//! Read-only traversal policy for selected children of the parsed AST.
//!
//! [`Visitor`] receives borrowed syntax and separates callbacks from recursion.
//! Defaults dispatch to walkers; an override must call the matching walker to
//! retain that descent. Statement, expression, type-expression, and shaped
//! conversion carrier walkers are re-exported; the program and block walkers stay
//! crate-internal, so outside this crate their default descent is reachable
//! only through the `visit_program` and `visit_block` callbacks. No interner or
//! semantic side table is needed: identifiers are passed through, not
//! resolved, and no HIR is produced.
//!
//! This is a structural inspection surface, not an exhaustive semantic walk.
//! Program regions, annotations, trivia, and several declaration/expression
//! fields are omitted; individual walkers describe important gaps. Lists retain
//! stored order, but cross-field callback order is the implementation's order,
//! not a promise of source order, evaluation order, or scope entry/exit events.
//! Semantic consumers in `radix-semantic` must audit the syntax they depend on.
//!
//! Guarded walkers count active frames on the current thread. Excess depth calls
//! [`Visitor::on_depth_exceeded`] and prunes that descent; siblings may still be
//! visited. The default hook silently ignores the report, so consumers requiring
//! a complete answer must record failure themselves. Every recursion through a
//! guarded walker acquires a frame, so [`MAX_VISIT_DEPTH`] bounds each chain;
//! stack safety for arbitrary trees or custom callbacks is still not verified by
//! the depth limit.
//!
//! Walkers return no result or diagnostics, mutate only depth bookkeeping and
//! visitor state, and do no I/O themselves. Callback effects and panics belong
//! to the visitor. Guarded depth is restored on return or unwinding; reentrant
//! walks on the same thread share the active counter rather than starting fresh.

use std::cell::Cell;

use super::ast::{
    ArrayElement, ArrayExpr, AscribeExpr, AssignExpr, BinaryExpr, BindingPattern, BlockStmt,
    CallDefaultExpr, CallExpr, CarriedReduceExpr, CatchClause, ClassMemberKind, ClosureBody,
    ClosureExpr, ConversionExpr, ConversionTail, ConversionTarget, CopyIntoExpr, DescribeBody,
    DoStmt, ElseClause, Expr, ExprKind, FormatCallExpr, FuncDecl, GenericArgExpr,
    GenericParamDefault, GradientExpr, Ident, IfBody, ImportKind, IndexExpr, LiftExtent, MapExpr,
    MemberExpr, NonNullExpr, NonNullKind, ObjectExpr, ObjectKey, OptionalChainExpr,
    OptionalChainKind, Pattern, PatternBind, Program, RangeBoundExpr, RangeExpr, ReduceExpr,
    RouteExpr, ScanExpr, ShapeExpr, ShapedConversionExpr, SortExpr, SortKeysExpr, SpaceAxis,
    SpaceConstraint, SpaceDecl, SpaceExpr, SpaceExprKind, SpaceMethod, Stmt, StmtKind,
    SuperscriptPowerExpr, TernaryExpr, TupleExpr, TypeCheckExpr, TypeExpr, TypeExprKind, TypeParam,
    TypeParamDomain, UnaryExpr, VariantExpr,
};

/// Largest zero-based guarded entry depth accepted by the walkers.
///
/// With no active walk, the first guarded entry has depth zero. Entries through
/// this value are allowed; the next entry reports [`DepthExceeded`] without
/// entering its body. This counts guarded frames, not AST nodes: some helpers
/// add a frame and others do not. The budget limits common recursive paths but
/// is not a guarantee about available thread stack or unguarded recursion.
pub const MAX_VISIT_DEPTH: usize = 1024;

/// Depth-limit report handed to [`Visitor::on_depth_exceeded`].
///
/// The refused walker's body is not entered, but the `visit_*` callback that
/// invoked it may already have run. Parent loops can continue with siblings and
/// can report more failures. A consumer whose answer feeds compilation must
/// treat the walk as incomplete: the skipped subtree is unknown, not absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthExceeded {
    /// Zero-based active-frame depth at the refused entry, normally one past the limit.
    pub depth: usize,

    /// Configured accepted depth, currently [`MAX_VISIT_DEPTH`].
    pub limit: usize,
}

thread_local! {
    /// Count of active guarded frames on this thread, shared by reentrant walks.
    ///
    /// Thread-local state carries the limit through visitor overrides without
    /// adding a depth argument to every callback. Independent threads do not
    /// consume one another's budget.
    static VISIT_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Scoped depth increment, so early returns and callback unwinding release the frame.
struct DepthFrame;

impl DepthFrame {
    /// Enter when the current zero-based depth is at most the limit.
    ///
    /// Refusal leaves the counter unchanged and returns `None` after notifying
    /// the visitor. The guard covers the walker body, not its calling callback;
    /// an override may have inspected the node before reaching this check.
    fn enter<V: Visitor>(visitor: &mut V) -> Option<Self> {
        let depth = VISIT_DEPTH.with(Cell::get);
        // Zero is the root entry, so equality is allowed. Refusal must not
        // acquire a frame: callers return without a matching depth decrement.
        if depth > MAX_VISIT_DEPTH {
            visitor.on_depth_exceeded(DepthExceeded {
                depth,
                limit: MAX_VISIT_DEPTH,
            });
            return None;
        }
        VISIT_DEPTH.with(|cell| cell.set(depth + 1));
        Some(Self)
    }
}

impl Drop for DepthFrame {
    fn drop(&mut self) {
        VISIT_DEPTH.with(|cell| cell.set(cell.get().saturating_sub(1)));
    }
}

// ---------------------------------------------------------------------------
// Visitor
// ---------------------------------------------------------------------------

/// Callbacks for borrowed, source-shaped syntax inspection.
///
/// All defaults except identifier and depth reporting delegate to a walker.
/// Override a callback to inspect a node, then call its walker to keep the
/// default descent; omitting that call deliberately prunes or replaces it.
/// [`walk_stmt`], [`walk_expr`], and [`walk_type_expr`] are available at the crate
/// root. The program and block walkers are crate-internal: outside this crate,
/// keep their descent by calling the trait defaults [`Self::visit_program`] or
/// [`Self::visit_block`].
///
/// Callbacks may mutate visitor-owned state but cannot mutate borrowed syntax.
/// No callback resolves names or establishes semantic validity by default. An
/// analysis requiring completeness must handle [`Self::on_depth_exceeded`] and
/// account for the fields omitted by the walkers.
pub trait Visitor: Sized {
    /// Report a refused guarded entry before that walker's body executes.
    ///
    /// The default is a no-op: there is no diagnostic, returned error, or global
    /// cancellation flag. The parent can keep walking other children. Override
    /// this hook to record incompleteness, and suppress later callbacks too if
    /// the consumer requires a whole-walk stop. Avoid starting another guarded
    /// walk here: the shared counter is still over the limit and would report
    /// again. Callback panics propagate to the caller.
    fn on_depth_exceeded(&mut self, _exceeded: DepthExceeded) {}

    /// Visit a program; the default walks its statements in stored order.
    ///
    /// The optional region declaration and program-end trivia are not visited.
    fn visit_program(&mut self, program: &Program) {
        walk_program(self, program);
    }

    /// Visit a statement, defaulting to [`walk_stmt`]'s selected child coverage.
    ///
    /// The callback itself runs before the walker's depth check. Skipping the
    /// walker prunes its default children; calling it still does not traverse
    /// annotations or trivia.
    fn visit_stmt(&mut self, stmt: &Stmt) {
        walk_stmt(self, stmt);
    }

    /// Visit an expression; call [`walk_expr`] after custom logic to retain descent.
    ///
    /// A parent dispatches here even if the ensuing walker refuses entry.
    fn visit_expr(&mut self, expr: &Expr) {
        walk_expr(self, expr);
    }

    /// Visit a field map and its clauses in source order.
    fn visit_map_expr(&mut self, map: &MapExpr) {
        walk_map_expr(self, map);
    }

    /// Visit written type syntax, not a resolved semantic type.
    ///
    /// The default delegates to [`walk_type_expr`], including generic and shape
    /// syntax covered there. Omitting that call prunes those children.
    fn visit_type_expr(&mut self, ty: &TypeExpr) {
        walk_type_expr(self, ty);
    }

    /// Observe an identifier selected by a walker; the default does nothing.
    ///
    /// This leaf callback does not distinguish bindings, uses, member names, or
    /// type names, and does not resolve its symbol. Not all identifier-bearing
    /// AST fields are covered, so it is not a complete name-use index.
    fn visit_ident(&mut self, _ident: &Ident) {}

    /// Visit a block, defaulting to its statements in stored order.
    ///
    /// End trivia and brace spans are not visited. An override replaces this
    /// descent; this method does not signal semantic scope entry or exit.
    fn visit_block(&mut self, block: &BlockStmt) {
        walk_block(self, block);
    }

    /// Visit a `spatium` space declaration, defaulting to [`walk_space_decl`].
    fn visit_space_decl(&mut self, space: &SpaceDecl) {
        walk_space_decl(self, space);
    }

    /// Visit a `spatium` axis declaration, defaulting to [`walk_space_axis`].
    fn visit_space_axis(&mut self, axis: &SpaceAxis) {
        walk_space_axis(self, axis);
    }

    /// Visit a `spatium` constraint predicate, defaulting to [`walk_space_constraint`].
    fn visit_space_constraint(&mut self, constraint: &SpaceConstraint) {
        walk_space_constraint(self, constraint);
    }

    /// Visit a `spatium` expression method, defaulting to [`walk_space_method`].
    fn visit_space_method(&mut self, method: &SpaceMethod) {
        walk_space_method(self, method);
    }

    /// Visit a computational space domain algebra expression, defaulting to [`walk_space_expr`].
    fn visit_space_expr(&mut self, space: &SpaceExpr) {
        walk_space_expr(self, space);
    }
}

// ---------------------------------------------------------------------------
// Walk helpers
// ---------------------------------------------------------------------------
// Walkers recurse through callbacks so an override can prune at any covered
// node. Only statement, expression, and type-expression walkers are re-exported.

/// Dispatch each program statement to [`Visitor::visit_stmt`] in stored order.
///
/// Empty programs invoke no child callbacks. Region and end-trivia fields are
/// omitted. A refused depth entry calls the depth hook and visits no children;
/// callback effects and panics propagate as for the other walkers.
pub fn walk_program<V: Visitor>(visitor: &mut V, program: &Program) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    for stmt in &program.statements {
        visitor.visit_stmt(stmt);
    }
}

/// Continue traversal into the selected children of a statement, not the statement itself.
///
/// Child nodes are dispatched through visitor callbacks; lists retain their
/// stored order. Cross-field order is structural: for example, a variable's
/// type precedes its binding and initializer, and an entry body precedes its
/// argument binding. This is not an evaluation or lexical-scope traversal.
///
/// Annotations, trivia, and declaration modifiers are omitted. Enum declarations
/// expose only their names. Union declarations expose the declaration name, the
/// generic parameters through [`walk_type_param`], each shared field's type, name,
/// and initializer expression, and each variant's name with its payload field
/// types and names. Interface parameters
/// expose types and names, not aliases or defaults. Test suites include nested
/// setup and test bodies subject to the depth limit. Consumers needing omitted
/// fields must inspect them directly rather than infer their absence.
///
/// Returns `()` even on a depth refusal; that entry reports through
/// [`Visitor::on_depth_exceeded`] and skips its body, without cancelling siblings.
/// Callback effects and panics are not intercepted.
#[allow(clippy::too_many_lines)]
pub fn walk_stmt<V: Visitor>(visitor: &mut V, stmt: &Stmt) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match &stmt.kind {
        StmtKind::Var(decl) => {
            if let Some(ty) = &decl.ty {
                visitor.visit_type_expr(ty);
            }
            walk_binding_pattern(visitor, &decl.binding);
            if let Some(init) = &decl.init {
                visitor.visit_expr(init);
            }
        }
        StmtKind::SizeDecl(decl) => {
            visitor.visit_ident(&decl.name);
            visitor.visit_expr(&decl.init);
        }
        StmtKind::Func(decl) => walk_func_decl(visitor, decl),
        StmtKind::Class(decl) => {
            visitor.visit_ident(&decl.name);
            for param in &decl.type_params {
                walk_type_param(visitor, param);
            }
            for bound in &decl.implements {
                visitor.visit_ident(&bound.name);
                for arg in &bound.args {
                    visitor.visit_type_expr(arg);
                }
            }
            for member in &decl.members {
                match &member.kind {
                    ClassMemberKind::Field(field) => {
                        visitor.visit_type_expr(&field.ty);
                        visitor.visit_ident(&field.name);
                        if let Some(init) = &field.init {
                            visitor.visit_expr(init);
                        }
                    }
                    ClassMemberKind::ConstSize { name, init } => {
                        visitor.visit_ident(name);
                        if let Some(init) = init {
                            visitor.visit_expr(init);
                        }
                    }
                    ClassMemberKind::Method(method) => walk_func_decl(visitor, method),
                }
            }
        }
        StmtKind::Block(block) => visitor.visit_block(block),
        StmtKind::Expr(expr_stmt) => visitor.visit_expr(&expr_stmt.expr),
        StmtKind::IncDec(inc_dec) => visitor.visit_expr(&inc_dec.target),
        StmtKind::If(if_stmt) => {
            visitor.visit_expr(&if_stmt.cond);
            walk_if_body(visitor, &if_stmt.then);
            if let Some(catch) = &if_stmt.catch {
                walk_catch(visitor, catch);
            }
            if let Some(else_) = &if_stmt.else_ {
                walk_secus_clause(visitor, else_);
            }
        }
        StmtKind::For(iter_stmt) => {
            for clause in &iter_stmt.clauses {
                for source in &clause.sources {
                    visitor.visit_expr(source);
                }
            }
            for coordinates in &iter_stmt.apud {
                for coordinate in coordinates {
                    if let Some(label) = &coordinate.label {
                        visitor.visit_ident(label);
                    }
                    visitor.visit_ident(&coordinate.binding);
                }
            }
            if let Some(filum) = &iter_stmt.filum {
                visitor.visit_ident(filum);
            }
            for group in &iter_stmt.bindings {
                for binding in group {
                    walk_binding_pattern(visitor, binding);
                }
            }
            for group in &iter_stmt.conversions {
                for tail in group.iter().flatten() {
                    walk_conversio_tail(visitor, tail);
                }
            }
            if let Some(guard) = &iter_stmt.guard {
                visitor.visit_expr(&guard.cond);
            }
            if let Some(filter) = &iter_stmt.filter {
                visitor.visit_expr(filter);
            }
            walk_if_body(visitor, &iter_stmt.body);
            if let Some(catch) = &iter_stmt.catch {
                walk_catch(visitor, catch);
            }
        }
        StmtKind::Stop => {}
        StmtKind::Extract(extract_stmt) => {
            visitor.visit_expr(&extract_stmt.source);
            for field in &extract_stmt.fields {
                visitor.visit_ident(&field.name);
                if let Some(alias) = &field.alias {
                    visitor.visit_ident(alias);
                }
            }
            if let Some(rest) = &extract_stmt.is_rest {
                visitor.visit_ident(rest);
            }
        }
        StmtKind::Return(ret) => {
            if let Some(value) = &ret.value {
                visitor.visit_expr(value);
            }
        }
        StmtKind::ReturnThread(ret) => {
            if let Some(value) = &ret.value {
                visitor.visit_expr(value);
            }
        }
        StmtKind::Test(test) => visitor.visit_block(&test.body),
        StmtKind::Throw(throw) => visitor.visit_expr(&throw.value),
        StmtKind::Panic(panic) => visitor.visit_expr(&panic.value),
        StmtKind::Interface(decl) => {
            visitor.visit_ident(&decl.name);
            for param in &decl.type_params {
                walk_type_param(visitor, param);
            }
            for size in &decl.sizes {
                visitor.visit_ident(&size.name);
            }
            for method in &decl.methods {
                visitor.visit_ident(&method.name);
                for param in &method.params {
                    visitor.visit_type_expr(&param.ty);
                    visitor.visit_ident(&param.name);
                }
                if let Some(ret) = &method.ret {
                    visitor.visit_type_expr(ret);
                }
                if let Some(err) = &method.err {
                    visitor.visit_type_expr(err);
                }
            }
        }
        StmtKind::TypeAlias(decl) => {
            visitor.visit_ident(&decl.name);
            for param in &decl.type_params {
                walk_type_param(visitor, param);
            }
            visitor.visit_type_expr(&decl.ty);
        }
        StmtKind::Schema(decl) => {
            visitor.visit_ident(&decl.name);
            for column in &decl.columns {
                visitor.visit_type_expr(&column.ty);
                visitor.visit_ident(&column.name);
                if let Some(alias) = &column.source_alias {
                    visitor.visit_ident(alias);
                }
            }
        }
        StmtKind::Space(decl) => visitor.visit_space_decl(decl),
        StmtKind::Enum(decl) => visitor.visit_ident(&decl.name),
        StmtKind::Union(decl) => {
            visitor.visit_ident(&decl.name);
            for param in &decl.type_params {
                walk_type_param(visitor, param);
            }
            for shared in &decl.shared_fields {
                visitor.visit_type_expr(&shared.field.ty);
                visitor.visit_ident(&shared.field.name);
                if let Some(init) = &shared.field.init {
                    visitor.visit_expr(init);
                }
            }
            for variant in &decl.variants {
                visitor.visit_ident(&variant.name);
                for field in &variant.fields {
                    visitor.visit_type_expr(&field.ty);
                    visitor.visit_ident(&field.name);
                }
            }
        }
        StmtKind::Import(decl) => match &decl.kind {
            ImportKind::Named { name, alias, .. } => {
                visitor.visit_ident(name);
                if let Some(alias) = alias {
                    visitor.visit_ident(alias);
                }
            }
            ImportKind::Wildcard { alias } => {
                visitor.visit_ident(alias);
            }
            ImportKind::Selective { members } => {
                for member in members {
                    visitor.visit_ident(&member.name);
                    if let Some(alias) = &member.alias {
                        visitor.visit_ident(alias);
                    }
                }
            }
        },
        StmtKind::Describe(decl) => walk_describe_body(visitor, &decl.body),
        StmtKind::Switch(stmt) => {
            visitor.visit_expr(&stmt.expr);
            for case in &stmt.cases {
                for value in &case.values {
                    visitor.visit_expr(value);
                }
                walk_if_body(visitor, &case.body);
            }
            if let Some(default) = &stmt.default {
                walk_if_body(visitor, &default.body);
            }
            if let Some(catch) = &stmt.catch {
                walk_catch(visitor, catch);
            }
        }
        StmtKind::Match(stmt) => {
            for subject in &stmt.subjects {
                visitor.visit_expr(subject);
            }
            for arm in &stmt.arms {
                for pattern in &arm.patterns {
                    walk_pattern(visitor, pattern);
                }
                walk_if_body(visitor, &arm.body);
            }
            if let Some(default) = &stmt.default {
                walk_if_body(visitor, &default.body);
            }
        }
        StmtKind::Guard(stmt) => {
            for clause in &stmt.clauses {
                visitor.visit_expr(&clause.cond);
                walk_if_body(visitor, &clause.body);
            }
        }
        StmtKind::Do(stmt) => walk_fac_stmt(visitor, stmt),
        // Break, continue, and the empty statement carry only spans, so this
        // arm is a deliberate leaf rather than an omission.
        StmtKind::Break(_) | StmtKind::Continue(_) | StmtKind::Pass(_) => {}
        StmtKind::Assert(stmt) => {
            visitor.visit_expr(&stmt.cond);
            if let Some(msg) = &stmt.message {
                visitor.visit_expr(msg);
            }
        }
        StmtKind::Require(stmt) => {
            visitor.visit_expr(&stmt.cond);
            visitor.visit_expr(&stmt.error);
        }
        StmtKind::Reject(stmt) => {
            visitor.visit_expr(&stmt.cond);
            visitor.visit_expr(&stmt.error);
        }
        StmtKind::Output(stmt) => {
            for arg in &stmt.args {
                visitor.visit_expr(arg);
            }
        }
        StmtKind::Entry(stmt) => {
            walk_if_body(visitor, &stmt.body);
            if let Some(args) = &stmt.args {
                visitor.visit_ident(args);
            }
            if let Some(exitus) = &stmt.exitus {
                visitor.visit_expr(exitus);
            }
        }
        StmtKind::ReturnAwait(stmt) => visitor.visit_expr(&stmt.future),
        StmtKind::AwaitDiscard(stmt) => visitor.visit_expr(&stmt.future),
        StmtKind::YieldAwait(stmt) => visitor.visit_expr(&stmt.future),
    }
}

/// Visit suite hooks, tests, and nested suites, reporting depth exhaustion.
fn walk_describe_body<V: Visitor>(visitor: &mut V, body: &DescribeBody) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    for hook in &body.setup {
        visitor.visit_block(&hook.body);
    }
    for test in &body.tests {
        visitor.visit_block(&test.body);
    }
    for nested in &body.nested {
        walk_describe_body(visitor, &nested.body);
    }
}

/// Walk a `spatium` declaration's name, generic parameters, derived expression, axes,
/// constraints, and methods.
pub fn walk_space_decl<V: Visitor>(visitor: &mut V, decl: &SpaceDecl) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    visitor.visit_ident(&decl.name);
    for param in &decl.type_params {
        walk_type_param(visitor, param);
    }
    for param in &decl.value_params {
        visitor.visit_type_expr(&param.ty);
        visitor.visit_ident(&param.name);
    }
    if let Some(derived) = &decl.derived {
        visitor.visit_space_expr(derived);
    }
    for axis in &decl.axes {
        visitor.visit_space_axis(axis);
    }
    for constraint in &decl.constraints {
        visitor.visit_space_constraint(constraint);
    }
    for method in &decl.methods {
        visitor.visit_space_method(method);
    }
}

/// Walk a computational space domain algebra expression in source order.
pub fn walk_space_expr<V: Visitor>(visitor: &mut V, space: &SpaceExpr) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match &space.kind {
        SpaceExprKind::Named(path) => {
            for segment in path {
                visitor.visit_ident(segment);
            }
        }
        SpaceExprKind::Paren(inner) => visitor.visit_space_expr(inner),
        SpaceExprKind::Specialize { base, args } => {
            visitor.visit_space_expr(base);
            for arg in args {
                walk_generic_arg_expr(visitor, arg);
            }
        }
        SpaceExprKind::Apply { base, args } => {
            visitor.visit_space_expr(base);
            for arg in args.0.iter() {
                visitor.visit_expr(arg);
            }
        }
        SpaceExprKind::Binder {
            binder,
            domain,
            body,
            ..
        } => {
            visitor.visit_space_expr(domain);
            visitor.visit_ident(binder);
            visitor.visit_space_expr(body);
        }
        SpaceExprKind::Refine { base, refinement } => {
            visitor.visit_space_expr(base);
            for constraint in &refinement.constraints {
                visitor.visit_space_constraint(constraint);
            }
        }
        SpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | SpaceExprKind::Binary { left, right, .. }
        | SpaceExprKind::Relation { left, right } => {
            visitor.visit_space_expr(left);
            visitor.visit_space_expr(right);
        }
    }
}

/// Walk a `spatium` axis declaration's coordinate type, name, and domain expression.
pub fn walk_space_axis<V: Visitor>(visitor: &mut V, axis: &SpaceAxis) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    visitor.visit_type_expr(&axis.ty);
    visitor.visit_ident(&axis.name);
    visitor.visit_expr(&axis.domain);
}

/// Walk a `spatium` constraint's predicate expression.
pub fn walk_space_constraint<V: Visitor>(visitor: &mut V, constraint: &SpaceConstraint) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    visitor.visit_expr(&constraint.predicate);
}

/// Walk a `spatium` method's name, explicit result type, and expression body.
pub fn walk_space_method<V: Visitor>(visitor: &mut V, method: &SpaceMethod) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    visitor.visit_ident(&method.name);
    visitor.visit_type_expr(&method.ret);
    visitor.visit_expr(&method.body);
}

/// Continue traversal into the selected children of an expression.
///
/// Does not call `visit_expr` on `expr` itself. Child lists retain stored order;
/// binary operands are left then right, and calls visit the callee, generic
/// arguments, then argument values. This order does not prove runtime evaluation
/// rules. Object shorthand names, closure parameter names, argument labels,
/// and literal payloads are not
/// visited. `Finge` visits its variant path, field values, and optional cast, but
/// not the field names.
///
/// No symbols are resolved and no expressions are evaluated. A depth refusal
/// reports through [`Visitor::on_depth_exceeded`] and returns without visiting
/// children; parent traversal may continue. Callback effects and panics propagate.
#[allow(clippy::too_many_lines)]
pub fn walk_expr<V: Visitor>(visitor: &mut V, expr: &Expr) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    // The dispatch body stays frame-light: every variant with more than one
    // child callback hands its payload to an out-of-line helper, so a deep
    // chain of one expression kind costs one small dispatcher frame per
    // guarded level instead of every variant's locals together. Unoptimized
    // test builds give each function one frame for all its locals, and the
    // guarded budget times that per-level cost must fit a default thread
    // stack; the helpers below therefore also carry `#[inline(never)]`.
    match &expr.kind {
        ExprKind::Ident(ident) => visitor.visit_ident(ident),
        ExprKind::Binary(bin) => walk_binary_expr(visitor, bin),
        ExprKind::Unary(un) => walk_unary_expr(visitor, un),
        ExprKind::Ternary(tern) => walk_ternary_expr(visitor, tern),
        ExprKind::Call(call) => walk_call_expr(visitor, call),
        ExprKind::Member(member) => walk_member_expr(visitor, member),
        ExprKind::Index(index) => walk_index_expr(visitor, index),
        ExprKind::SuperscriptPower(power) => walk_superscript_power_expr(visitor, power),
        ExprKind::Gradient(gradient) => walk_gradient_expr(visitor, gradient),
        ExprKind::Assign(assign) => walk_assign_expr(visitor, assign),
        ExprKind::Array(arr) => walk_array_expr(visitor, arr),
        ExprKind::Object(obj) => walk_object_expr(visitor, obj),
        ExprKind::Closure(closure) => walk_clausura_expr(visitor, closure),
        ExprKind::Yield(cede) => visitor.visit_expr(&cede.expr),
        ExprKind::Ascribe(verte) => walk_verte_expr(visitor, verte),
        ExprKind::Conversion(conversio) => walk_conversio_expr(visitor, conversio),
        ExprKind::ShapedConversion(conversion) => walk_shaped_conversio_expr(visitor, conversion),
        ExprKind::Route(ad) => walk_ad_expr(visitor, ad),
        ExprKind::Paren(inner) => visitor.visit_expr(inner),
        ExprKind::Construct(ty) => visitor.visit_type_expr(ty),
        ExprKind::Tuple(iuncta) => walk_iuncta_expr(visitor, iuncta),
        ExprKind::Reduce(reduction) => walk_reducta_expr(visitor, reduction),
        ExprKind::CarriedReduce(reduction) => walk_carried_reducta_expr(visitor, reduction),
        ExprKind::Scan(scan) => walk_scan_expr(visitor, scan),
        ExprKind::Map(map) => visitor.visit_map_expr(map),
        ExprKind::Sort(sort) => walk_sort_expr(visitor, sort),
        ExprKind::SortKeys(sort) => walk_sort_keys_expr(visitor, sort),
        // Leaf payloads: spans, interned symbols, and literal values carry no
        // child syntax. `Empty`, `KeywordLiteral`, and `Self_` do carry
        // authored spellings, but those denote a user binding only when
        // resolution finds one (binding-wins), which syntax traversal cannot
        // decide, so they are not dispatched as identifier uses here.
        ExprKind::Empty(_)
        | ExprKind::KeywordLiteral(_)
        | ExprKind::Literal(_)
        | ExprKind::Read(_)
        | ExprKind::Self_(_)
        | ExprKind::Embed(_) => {}
        ExprKind::OptionalChain(opt) => walk_optional_chain_expr(visitor, opt),
        ExprKind::NonNull(non_null) => walk_non_null_expr(visitor, non_null),
        ExprKind::Variant(finge) => walk_finge_expr(visitor, finge),
        ExprKind::Range(intervallum) => walk_intervallum_expr(visitor, intervallum),
        ExprKind::FormatCall(scriptum) => walk_scriptum_expr(visitor, scriptum),
        ExprKind::Comptime(praefixum) => visitor.visit_block(&praefixum.body),
        ExprKind::TypeCheck(type_check) => walk_type_check_expr(visitor, type_check),
        ExprKind::CopyInto(copy) => walk_copy_into_expr(visitor, copy),
        ExprKind::Trap(trap) => visitor.visit_block(&trap.body),
        ExprKind::CallDefault(call_default) => walk_call_default_expr(visitor, call_default),
        ExprKind::Format(format) => visitor.visit_expr(&format.value),
        ExprKind::SpaceSpecialize(space) => visitor.visit_space_expr(space),
    }
}

/// Binary operands, left then right. Helper of [`walk_expr`]; it holds no
/// extra guarded frame, because the dispatching walk already acquired one.
#[inline(never)]
fn walk_binary_expr<V: Visitor>(visitor: &mut V, bin: &BinaryExpr) {
    visitor.visit_expr(&bin.lhs);
    visitor.visit_expr(&bin.rhs);
}

/// The single prefixed operand. Helper of [`walk_expr`].
#[inline(never)]
fn walk_unary_expr<V: Visitor>(visitor: &mut V, un: &UnaryExpr) {
    visitor.visit_expr(&un.operand);
}

/// Condition, then-branch, else-branch, in source order. Helper of [`walk_expr`].
#[inline(never)]
fn walk_ternary_expr<V: Visitor>(visitor: &mut V, tern: &TernaryExpr) {
    visitor.visit_expr(&tern.cond);
    visitor.visit_expr(&tern.then);
    visitor.visit_expr(&tern.else_);
}

/// Callee, generic arguments, then argument values. Helper of [`walk_expr`].
#[inline(never)]
fn walk_call_expr<V: Visitor>(visitor: &mut V, call: &CallExpr) {
    visitor.visit_expr(&call.callee);
    for arg in &call.type_args {
        walk_generic_arg_expr(visitor, arg);
    }
    for arg in &call.args {
        visitor.visit_expr(&arg.value);
    }
}

/// Object then member name. Helper of [`walk_expr`].
#[inline(never)]
fn walk_member_expr<V: Visitor>(visitor: &mut V, member: &MemberExpr) {
    visitor.visit_expr(&member.object);
    visitor.visit_ident(&member.member);
}

/// Object then index. Helper of [`walk_expr`].
#[inline(never)]
fn walk_index_expr<V: Visitor>(visitor: &mut V, index: &IndexExpr) {
    visitor.visit_expr(&index.object);
    visitor.visit_expr(&index.index);
}

/// Receiver of a postfix superscript power. Helper of [`walk_expr`].
#[inline(never)]
fn walk_superscript_power_expr<V: Visitor>(visitor: &mut V, power: &SuperscriptPowerExpr) {
    visitor.visit_expr(&power.object);
}

/// The gradient call then each selector. Helper of [`walk_expr`].
#[inline(never)]
fn walk_gradient_expr<V: Visitor>(visitor: &mut V, gradient: &GradientExpr) {
    visitor.visit_expr(&gradient.call);
    for selector in &gradient.selectors {
        visitor.visit_expr(selector);
    }
}

/// Target, value, then optional conversion recovery. Helper of [`walk_expr`].
#[inline(never)]
fn walk_assign_expr<V: Visitor>(visitor: &mut V, assign: &AssignExpr) {
    visitor.visit_expr(&assign.target);
    visitor.visit_expr(&assign.value);
    if let Some(recovery) = &assign.recovery {
        visitor.visit_expr(recovery);
    }
}

/// Every element expression in stored order; a written `_` hole carries only a
/// span, so there is no child syntax to dispatch for it. Helper of [`walk_expr`].
#[inline(never)]
fn walk_array_expr<V: Visitor>(visitor: &mut V, arr: &ArrayExpr) {
    for elem in &arr.elements {
        match elem {
            ArrayElement::Expr { expr: e, .. } | ArrayElement::Spread { expr: e, .. } => {
                visitor.visit_expr(e);
            }
            ArrayElement::Infer(_) => {}
        }
    }
}

/// Computed keys and copy sources, then present field values, in stored order.
/// Bare field names and string keys are not visited. Helper of [`walk_expr`].
#[inline(never)]
fn walk_object_expr<V: Visitor>(visitor: &mut V, obj: &ObjectExpr) {
    for field in &obj.fields {
        match &field.key {
            ObjectKey::Computed(expr) | ObjectKey::Spread(expr) => visitor.visit_expr(expr),
            ObjectKey::Ident(_) | ObjectKey::String(_) => {}
        }
        if let Some(value) = &field.value {
            visitor.visit_expr(value);
        }
        if let Some(recovery) = &field.recovery {
            visitor.visit_expr(recovery);
        }
    }
}

/// Parameter types, return and error types, then the body. Helper of [`walk_expr`].
#[inline(never)]
fn walk_clausura_expr<V: Visitor>(visitor: &mut V, closure: &ClosureExpr) {
    for param in &closure.params {
        visitor.visit_type_expr(&param.ty);
    }
    if let Some(ret) = &closure.ret {
        visitor.visit_type_expr(ret);
    }
    if let Some(err) = &closure.err {
        visitor.visit_type_expr(err);
    }
    match &closure.body {
        ClosureBody::Expr(e) => visitor.visit_expr(e),
        ClosureBody::Block(b) | ClosureBody::Then(b) => visitor.visit_block(b),
        ClosureBody::Do(fac) => walk_fac_stmt(visitor, fac),
    }
}

/// The carried expression then its target type. Helper of [`walk_expr`].
#[inline(never)]
fn walk_verte_expr<V: Visitor>(visitor: &mut V, verte: &AscribeExpr) {
    visitor.visit_expr(&verte.expr);
    visitor.visit_type_expr(&verte.ty);
}

/// The converted expression, its target, then the recovery expression when
/// one was written. Helper of [`walk_expr`].
#[inline(never)]
fn walk_conversio_expr<V: Visitor>(visitor: &mut V, conversio: &ConversionExpr) {
    visitor.visit_expr(&conversio.expr);
    let ConversionTarget::Explicit(ty) = &conversio.target;
    visitor.visit_type_expr(ty);
    if let Some(recovery) = &conversio.recovery {
        visitor.visit_expr(recovery);
    }
}

/// Walk the operand, element type, and optional recovery of a shaped conversion.
pub fn walk_shaped_conversio_expr<V: Visitor>(visitor: &mut V, conversio: &ShapedConversionExpr) {
    visitor.visit_expr(&conversio.expr);
    visitor.visit_type_expr(&conversio.target);
    if let Some(recovery) = &conversio.recovery {
        visitor.visit_expr(recovery);
    }
}

/// The head-binder conversion tail's target, then the recovery expression when
/// one was written. Helper of [`walk_stmt`].
#[inline(never)]
fn walk_conversio_tail<V: Visitor>(visitor: &mut V, tail: &ConversionTail) {
    let ConversionTarget::Explicit(ty) = &tail.target;
    visitor.visit_type_expr(ty);
    if let Some(recovery) = &tail.recovery {
        visitor.visit_expr(recovery);
    }
}

/// The opener expression when one was written. Helper of [`walk_expr`].
#[inline(never)]
fn walk_ad_expr<V: Visitor>(visitor: &mut V, ad: &RouteExpr) {
    if let Some(opener) = &ad.opener {
        visitor.visit_expr(opener);
    }
}

/// Generic argument types then the joined elements. Helper of [`walk_expr`].
#[inline(never)]
fn walk_iuncta_expr<V: Visitor>(visitor: &mut V, iuncta: &TupleExpr) {
    for ty in &iuncta.type_args {
        visitor.visit_type_expr(ty);
    }
    for expr in &iuncta.elements {
        visitor.visit_expr(expr);
    }
}

/// Source and any lockstep sources, coordinates, grouping, thread name,
/// binders, mapped body, then identity. Helper of [`walk_expr`].
#[inline(never)]
fn walk_reducta_expr<V: Visitor>(visitor: &mut V, reduction: &ReduceExpr) {
    visitor.visit_expr(&reduction.source);
    for source in &reduction.lockstep {
        visitor.visit_expr(source);
    }
    for coordinate in &reduction.apud {
        if let Some(label) = &coordinate.label {
            visitor.visit_ident(label);
        }
        visitor.visit_ident(&coordinate.binding);
    }
    if let Some(group) = &reduction.group {
        visitor.visit_expr(group);
    }
    if let Some(filum) = &reduction.filum {
        visitor.visit_ident(filum);
    }
    if let Some(binding) = &reduction.binding {
        visitor.visit_ident(binding);
    }
    if let Some(pattern) = &reduction.binding_pattern {
        walk_binding_pattern(visitor, pattern);
    }
    for binding in &reduction.lockstep_bindings {
        visitor.visit_ident(binding);
    }
    if let Some(tail) = &reduction.binding_conversion {
        walk_conversio_tail(visitor, tail);
    }
    for tail in reduction.lockstep_binding_conversions.iter().flatten() {
        walk_conversio_tail(visitor, tail);
    }
    for filter in &reduction.filters {
        visitor.visit_expr(filter);
    }
    if let Some(body) = &reduction.body {
        visitor.visit_block(body);
    }
    if let Some(identity) = &reduction.identity {
        visitor.visit_expr(identity);
    }
}

/// Loop-clause sources, coordinates, the initial value and carry name, the
/// per-clause binders, then the body. Helper of [`walk_expr`].
#[inline(never)]
fn walk_carried_reducta_expr<V: Visitor>(visitor: &mut V, reduction: &CarriedReduceExpr) {
    for clause in &reduction.clauses {
        for source in &clause.sources {
            visitor.visit_expr(source);
        }
    }
    for coordinates in &reduction.apud {
        for coordinate in coordinates {
            visitor.visit_ident(coordinate);
        }
    }
    visitor.visit_expr(&reduction.init);
    visitor.visit_ident(&reduction.carry);
    for group in &reduction.bindings {
        for binding in group {
            walk_binding_pattern(visitor, binding);
        }
    }
    for filter in &reduction.filters {
        visitor.visit_expr(filter);
    }
    visitor.visit_block(&reduction.body);
}

/// Source, coordinates, grouping, thread name, binder, then body. Helper of
/// [`walk_expr`].
#[inline(never)]
fn walk_scan_expr<V: Visitor>(visitor: &mut V, scan: &ScanExpr) {
    visitor.visit_expr(&scan.source);
    for coordinate in &scan.apud {
        visitor.visit_ident(coordinate);
    }
    if let Some(group) = &scan.group {
        visitor.visit_expr(group);
    }
    visitor.visit_ident(&scan.filum);
    visitor.visit_ident(&scan.binding);
    if let Some(tail) = &scan.binding_conversion {
        walk_conversio_tail(visitor, tail);
    }
    visitor.visit_block(&scan.body);
}

/// Walk field map sources, binders, result type, and body in authored order.
pub fn walk_map_expr<V: Visitor>(visitor: &mut V, map: &MapExpr) {
    for source in &map.sources {
        visitor.visit_expr(source);
    }
    for coordinate in map.apud.iter().flatten() {
        if let Some(label) = &coordinate.label {
            visitor.visit_ident(label);
        }
        visitor.visit_ident(&coordinate.binding);
    }
    for binding in &map.binders {
        visitor.visit_ident(binding);
    }
    if let Some(ty) = &map.conversion {
        visitor.visit_type_expr(ty);
    }
    visitor.visit_block(&map.body);
}

/// Source, optional binder, optional key body. Helper of [`walk_expr`].
#[inline(never)]
fn walk_sort_expr<V: Visitor>(visitor: &mut V, sort: &SortExpr) {
    visitor.visit_expr(&sort.source);
    if let Some(binding) = &sort.binding {
        visitor.visit_ident(binding);
    }
    if let Some(body) = &sort.body {
        visitor.visit_block(body);
    }
}

/// Source, triangle key identifiers, optional trailing observation range. Helper of [`walk_expr`].
#[inline(never)]
fn walk_sort_keys_expr<V: Visitor>(visitor: &mut V, sort: &SortKeysExpr) {
    visitor.visit_expr(&sort.source);
    for key in &sort.keys {
        visitor.visit_ident(&key.key);
    }
    if let Some(range) = &sort.range {
        visitor.visit_expr(&range.expr);
    }
}

/// The object then the chain payload's children. Helper of [`walk_expr`].
#[inline(never)]
fn walk_optional_chain_expr<V: Visitor>(visitor: &mut V, opt: &OptionalChainExpr) {
    visitor.visit_expr(&opt.object);
    match &opt.chain {
        OptionalChainKind::Member(ident) => visitor.visit_ident(ident),
        OptionalChainKind::Index(index) => visitor.visit_expr(index),
        OptionalChainKind::Call(args) => {
            for arg in args {
                visitor.visit_expr(&arg.value);
            }
        }
    }
}

/// The object then the chain payload's children. Helper of [`walk_expr`].
#[inline(never)]
fn walk_non_null_expr<V: Visitor>(visitor: &mut V, non_null: &NonNullExpr) {
    visitor.visit_expr(&non_null.object);
    match &non_null.chain {
        NonNullKind::Member(ident) => visitor.visit_ident(ident),
        NonNullKind::Index(index) => visitor.visit_expr(index),
        NonNullKind::Call(args) => {
            for arg in args {
                visitor.visit_expr(&arg.value);
            }
        }
    }
}

/// Variant path, field values, then the optional cast; field names are not
/// visited. Helper of [`walk_expr`].
#[inline(never)]
fn walk_finge_expr<V: Visitor>(visitor: &mut V, finge: &VariantExpr) {
    for segment in &finge.variant {
        visitor.visit_ident(segment);
    }
    for field in &finge.fields {
        visitor.visit_expr(&field.value);
        if let Some(recovery) = &field.recovery {
            visitor.visit_expr(recovery);
        }
    }
    if let Some(cast) = &finge.cast {
        visitor.visit_type_expr(cast);
    }
}

/// Start, end, then the step when one was written. Helper of [`walk_expr`].
#[inline(never)]
fn walk_intervallum_expr<V: Visitor>(visitor: &mut V, intervallum: &RangeExpr) {
    visitor.visit_expr(&intervallum.start);
    visitor.visit_expr(&intervallum.end);
    if let Some(step) = &intervallum.step {
        visitor.visit_expr(step);
    }
}

/// Every format argument in stored order. Helper of [`walk_expr`].
#[inline(never)]
fn walk_scriptum_expr<V: Visitor>(visitor: &mut V, scriptum: &FormatCallExpr) {
    for arg in &scriptum.args {
        visitor.visit_expr(arg);
    }
}

/// The checked expression then its type. Helper of [`walk_expr`].
#[inline(never)]
fn walk_type_check_expr<V: Visitor>(visitor: &mut V, type_check: &TypeCheckExpr) {
    visitor.visit_expr(&type_check.expr);
    visitor.visit_type_expr(&type_check.ty);
}

/// Target then value. Helper of [`walk_expr`].
#[inline(never)]
fn walk_copy_into_expr<V: Visitor>(visitor: &mut V, copy: &CopyIntoExpr) {
    visitor.visit_expr(&copy.target);
    visitor.visit_expr(&copy.value);
}

/// The call then its default value. Helper of [`walk_expr`].
#[inline(never)]
fn walk_call_default_expr<V: Visitor>(visitor: &mut V, call_default: &CallDefaultExpr) {
    visitor.visit_expr(&call_default.call);
    visitor.visit_expr(&call_default.default);
}

/// Walk introduced binding names, including rest captures, but not object property keys.
///
/// For an object field the alias is the binding when present; otherwise the
/// field name itself binds. Wildcards carry no identifier callback.
fn walk_binding_pattern<V: Visitor>(visitor: &mut V, pattern: &BindingPattern) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match pattern {
        BindingPattern::Ident(ident) => visitor.visit_ident(ident),
        BindingPattern::Wildcard(_) | BindingPattern::NameHole(_) => {}
        BindingPattern::Array {
            elements, is_rest, ..
        } => {
            for element in elements {
                walk_binding_pattern(visitor, element);
            }
            if let Some(rest) = is_rest {
                visitor.visit_ident(rest);
            }
        }
        BindingPattern::Object {
            fields, is_rest, ..
        } => {
            for field in fields {
                visitor.visit_ident(field.alias.as_ref().unwrap_or(&field.name));
            }
            if let Some(rest) = is_rest {
                visitor.visit_ident(rest);
            }
        }
    }
}

/// Continue into written type children, generic arguments, and shape expressions.
///
/// Named types visit the name before arguments; qualified types visit path
/// segments before arguments. Function types visit parameters, return, then
/// optional error type. Unions and intersections retain member order. Holes have
/// no children, and nullable/mode/form/label metadata is not visited. Types and
/// names remain unresolved; no interner or semantic type table is consulted.
///
/// A depth refusal reports through [`Visitor::on_depth_exceeded`] and returns
/// without entering the body. No completeness status is returned, and callback
/// effects and panics propagate.
pub fn walk_type_expr<V: Visitor>(visitor: &mut V, ty: &TypeExpr) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match &ty.kind {
        // Holes stand for unwritten structure; traversal must not invent a
        // type or binding callback for a child that is not present in syntax.
        TypeExprKind::Infer | TypeExprKind::UnionHole | TypeExprKind::FieldListHole => {}
        TypeExprKind::Tensor(elem, figura)
        | TypeExprKind::Sparse(elem, figura)
        | TypeExprKind::Vector(elem, figura)
        | TypeExprKind::Matrix(elem, figura) => {
            visitor.visit_type_expr(elem);
            walk_figura_expr(visitor, figura);
        }
        TypeExprKind::Atomic(elem) => visitor.visit_type_expr(elem),
        TypeExprKind::AsyncCursor(item, alternate) => {
            visitor.visit_type_expr(item);
            if let Some(alternate) = alternate {
                visitor.visit_type_expr(alternate);
            }
        }
        TypeExprKind::PromiseFailable(success, alternate) => {
            visitor.visit_type_expr(success);
            visitor.visit_type_expr(alternate);
        }
        TypeExprKind::Named(name, params) => {
            visitor.visit_ident(name);
            for param in params {
                walk_generic_arg_expr(visitor, param);
            }
        }
        TypeExprKind::Qualified(path, params) => {
            for segment in path {
                visitor.visit_ident(segment);
            }
            for param in params {
                walk_generic_arg_expr(visitor, param);
            }
        }
        TypeExprKind::Func(func) => {
            for param in &func.params {
                visitor.visit_type_expr(param);
            }
            visitor.visit_type_expr(&func.ret);
            if let Some(err) = &func.err {
                visitor.visit_type_expr(err);
            }
        }
        // Union and Intersection share one walk: both are flat member lists.
        TypeExprKind::Union(members) | TypeExprKind::Intersection(members) => {
            for m in members {
                visitor.visit_type_expr(m);
            }
        }
        TypeExprKind::ParamInt { width, .. }
        | TypeExprKind::ParamBits { width }
        | TypeExprKind::ParamWords { count: width }
        | TypeExprKind::ParamPages { count: width } => walk_figura_expr(visitor, width),
        TypeExprKind::ParamFloat { sign, exp, mant } => {
            if let Some(sign) = sign {
                walk_figura_expr(visitor, sign);
            }
            walk_figura_expr(visitor, exp);
            walk_figura_expr(visitor, mant);
        }
        TypeExprKind::ParamDecimal { width, scale } => {
            if let Some(width) = width {
                walk_figura_expr(visitor, width);
            }
            walk_figura_expr(visitor, scale);
        }
        TypeExprKind::Point(space) => visitor.visit_space_expr(space),
        TypeExprKind::Field {
            domain, element, ..
        } => {
            visitor.visit_space_expr(domain);
            visitor.visit_type_expr(element);
        }
    }
}

/// Dispatch type, size, and name arguments without resolving ambiguous names.
///
/// Range literals are leaves; only named lower/upper bounds produce callbacks,
/// in that order. This helper adds no frame of its own.
fn walk_generic_arg_expr<V: Visitor>(visitor: &mut V, arg: &GenericArgExpr) {
    match arg {
        GenericArgExpr::Type(ty) => visitor.visit_type_expr(ty),
        GenericArgExpr::Size(figura) => walk_figura_expr(visitor, figura),
        GenericArgExpr::Policy { name, .. } => visitor.visit_ident(name),
        GenericArgExpr::PolicyInfer { .. } => {}
        GenericArgExpr::Name(ident) => visitor.visit_ident(ident),
        GenericArgExpr::Range(range) => {
            for bound in [&range.lo, &range.hi] {
                if let RangeBoundExpr::Name { name, .. } | RangeBoundExpr::Affine { name, .. } =
                    bound
                {
                    visitor.visit_ident(name);
                }
            }
        }
    }
}

/// Walk identifiers nested in a size/shape expression under a depth guard.
///
/// Arithmetic constants and literal/negative lifted extents have no syntax-node
/// callback. Tuple and lifted-shape dimensions retain their stored order.
fn walk_figura_expr<V: Visitor>(visitor: &mut V, figura: &ShapeExpr) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match figura {
        ShapeExpr::Infer | ShapeExpr::Literal(_) | ShapeExpr::Range(_) => {}
        ShapeExpr::Var(ident) => visitor.visit_ident(ident),
        ShapeExpr::Proj { base, member, .. } => {
            visitor.visit_ident(base);
            visitor.visit_ident(member);
        }
        ShapeExpr::Add(value, _) | ShapeExpr::Subtract(value, _) | ShapeExpr::Divide(value, _) => {
            walk_figura_expr(visitor, value)
        }
        ShapeExpr::AddExpr(lhs, rhs) | ShapeExpr::SubtractExpr(lhs, rhs) => {
            walk_figura_expr(visitor, lhs);
            walk_figura_expr(visitor, rhs);
        }
        ShapeExpr::Lift(extent) => match &**extent {
            LiftExtent::Infer | LiftExtent::Literal(_) | LiftExtent::Negative { .. } => {}
            LiftExtent::Name(ident) => visitor.visit_ident(ident),
            LiftExtent::Proj { base, member, .. } => {
                visitor.visit_ident(base);
                visitor.visit_ident(member);
            }
            LiftExtent::Paren(term) => walk_figura_expr(visitor, term),
            LiftExtent::Shape(dims) => {
                for dim in dims {
                    walk_figura_expr(visitor, dim);
                }
            }
        },
        ShapeExpr::Tuple(dims) => {
            for dim in dims {
                walk_figura_expr(visitor, dim);
            }
        }
    }
}

/// Dispatch a block's statements in stored order without visiting its trivia.
///
/// Empty blocks invoke no child callbacks. This adds a guarded frame distinct
/// from the containing statement or expression. Refusal calls the depth hook
/// and returns; callback effects and panics propagate to the caller.
pub fn walk_block<V: Visitor>(visitor: &mut V, block: &BlockStmt) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    for stmt in &block.statements {
        visitor.visit_stmt(stmt);
    }
}

/// Preserve the appropriate block or statement callback for either body shape.
///
/// `IfBody::Then` stores the single-statement shorthand rather than a synthetic
/// block, so wrapping it would invent a block callback absent from the AST.
fn walk_if_body<V: Visitor>(visitor: &mut V, body: &IfBody) {
    match body {
        IfBody::Block(block) => visitor.visit_block(block),
        IfBody::Then(stmt) => visitor.visit_stmt(stmt),
    }
}

/// Walk a function declaration's name, generic parameters, parameter types,
/// names, aliases and defaults, return and error annotations, and body. Shared
/// by `functio` statements and `genus` methods: [`ClassMemberKind::Method`]
/// stores the same [`FuncDecl`].
fn walk_func_decl<V: Visitor>(visitor: &mut V, decl: &FuncDecl) {
    visitor.visit_ident(&decl.name);
    for type_param in &decl.type_params {
        walk_type_param(visitor, type_param);
    }
    for param in &decl.params {
        visitor.visit_type_expr(&param.ty);
        visitor.visit_ident(&param.name);
        if let Some(alias) = &param.alias {
            visitor.visit_ident(alias);
        }
        if let Some(default) = &param.default {
            visitor.visit_expr(default);
        }
    }
    if let Some(ret) = &decl.ret {
        visitor.visit_type_expr(ret);
    }
    if let Some(err) = &decl.err {
        visitor.visit_type_expr(err);
    }
    if let Some(body) = &decl.body {
        visitor.visit_block(body);
    }
}

/// Walk one generic parameter's name, optional policy domain, optional type default, and `implet` bounds.
///
/// A size default is a bare literal, so it has no child callback. Bounds visit
/// the bound name and type arguments; the parameter kind is not visited.
fn walk_type_param<V: Visitor>(visitor: &mut V, type_param: &TypeParam) {
    visitor.visit_ident(&type_param.name);
    match &type_param.domain {
        Some(TypeParamDomain::Named(ident)) => visitor.visit_ident(ident),
        Some(TypeParamDomain::Members(members)) => {
            for member in members {
                visitor.visit_ident(member);
            }
        }
        None => {}
    }
    match &type_param.default {
        Some(GenericParamDefault::Type(ty)) => visitor.visit_type_expr(ty),
        Some(GenericParamDefault::Policy(member, _)) => visitor.visit_ident(member),
        Some(GenericParamDefault::Size { .. }) | None => {}
    }
    for bound in &type_param.bounds {
        visitor.visit_ident(&bound.name);
        for arg in &bound.args {
            visitor.visit_type_expr(arg);
        }
    }
}

/// Visit a `cape` clause's binding identifier and body block.
fn walk_catch<V: Visitor>(visitor: &mut V, catch: &CatchClause) {
    visitor.visit_ident(&catch.binding);
    visitor.visit_block(&catch.body);
}

/// Walk a `fac` block: body, optional `cape` clause, and the optional postfix
/// `dum` condition. Shared by the statement form and [`ClosureBody::Do`],
/// which stores the same [`FacStmt`].
fn walk_fac_stmt<V: Visitor>(visitor: &mut V, fac: &DoStmt) {
    visitor.visit_block(&fac.body);
    if let Some(catch) = &fac.catch {
        walk_catch(visitor, catch);
    }
}

/// Walk a `secus` chain's conditions, bodies, and catches in structural order.
///
/// A `Sin` arm exposes its condition and children directly, not through a
/// `visit_stmt` callback for the nested conditional. Each clause acquires its
/// own depth frame, so a recursive `Sin` tail is bounded like any other
/// recursion: past [`MAX_VISIT_DEPTH`] links the next clause reports
/// [`DepthExceeded`] and prunes that descent.
fn walk_secus_clause<V: Visitor>(visitor: &mut V, clause: &ElseClause) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match clause {
        ElseClause::ElseIf { stmt, .. } => {
            visitor.visit_expr(&stmt.cond);
            walk_if_body(visitor, &stmt.then);
            if let Some(catch) = &stmt.catch {
                walk_catch(visitor, catch);
            }
            if let Some(else_) = &stmt.else_ {
                walk_secus_clause(visitor, else_);
            }
        }
        ElseClause::Block { body, catch, .. } => {
            visitor.visit_block(body);
            if let Some(catch) = catch {
                walk_catch(visitor, catch);
            }
        }
        ElseClause::Stmt { stmt, catch, .. } => {
            visitor.visit_stmt(stmt);
            if let Some(catch) = catch {
                walk_catch(visitor, catch);
            }
        }
    }
}

/// Walk a `discerne` pattern: identifiers, type checks, and bindings.
fn walk_pattern<V: Visitor>(visitor: &mut V, pattern: &Pattern) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match pattern {
        Pattern::Wildcard(_) | Pattern::Literal(_, _) | Pattern::NegatedLiteral(_, _) => {}
        Pattern::Or(alternatives) => {
            for alternative in alternatives {
                walk_pattern(visitor, alternative);
            }
        }
        Pattern::Ident(ident, bind) => {
            visitor.visit_ident(ident);
            if let Some(bind) = bind {
                walk_pattern_bind(visitor, bind);
            }
        }
        Pattern::Type(ty, bind) => {
            visitor.visit_type_expr(ty);
            if let Some(bind) = bind {
                walk_pattern_bind(visitor, bind);
            }
        }
        Pattern::Path(path) => {
            for segment in &path.segments {
                visitor.visit_ident(segment);
            }
            if let Some(bind) = &path.bind {
                walk_pattern_bind(visitor, bind);
            }
        }
    }
}

/// Walk pattern aliases or field-name/alias pairs under their own depth guard.
///
/// Unlike object binding patterns, these patterns expose the field name as well
/// as an optional alias. This callback stream is not restricted to introduced names.
fn walk_pattern_bind<V: Visitor>(visitor: &mut V, bind: &PatternBind) {
    let Some(_frame) = DepthFrame::enter(visitor) else {
        return;
    };
    match bind {
        PatternBind::Alias(ident) => visitor.visit_ident(ident),
        PatternBind::Bindings { bindings, .. } => {
            for field in bindings {
                visitor.visit_ident(&field.name);
                if let Some(alias) = &field.alias {
                    visitor.visit_ident(alias);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "visit_test.rs"]
mod tests;
