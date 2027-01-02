//! Structural traversal for HIR analyses and tree rewrites.
//!
//! Semantic passes, shared emission gates, and MIR item selection use these
//! hooks to inspect HIR without each maintaining its own recursive dispatch.
//! The input may be untyped or partially analyzed: traversal does not certify
//! successful semantic analysis. Nodes and lowering rules live elsewhere, in
//! this crate's node model and `radix-semantic`, respectively.
//!
//! Recursive hooks generally delegate to a matching `walk_*` function; walkers
//! invoke hooks for children, not for their own root. An override must preserve
//! that descent explicitly or call the walker to continue. Hooks may instead
//! prune a subtree, keep state, or record errors. There is no built-in error
//! channel, early-exit result, scope stack, definition deduplication, or
//! reachability analysis.
//!
//! Order is structural, not a general execution-order or lexical-scope model:
//! both branches and all pattern alternatives are visited. Definition events
//! usually precede child payloads, but item annotations precede the item event
//! and range-loop bounds precede their bindings. Walkers do not dereference
//! type arenas, interners, or analysis/presentation tables. Scalar metadata and
//! structural block ends are not child nodes; method annotations are currently
//! not traversed by the default method walkers.
//!
//! Read-only and mutable walkers expose corresponding child shapes. Mutation
//! does not rebuild IDs or repair companion facts: callers must preserve their
//! coherence or update them in the owning transformation. Walkers themselves
//! emit no diagnostics and perform no I/O; effects and failure policy belong to
//! visitor hooks. Recursive descent uses the Rust call stack without a depth
//! limit. Downstream HIR emission and HIR-to-MIR lowering still apply their own
//! semantic prerequisites and rejection gates.

use crate::nodes::{
    DefId, HirAnnotation, HirAnnotationValue, HirArrayElement, HirBlock, HirCallArg, HirCatch,
    HirExpression, HirExpressionKind, HirField, HirFunction, HirImportItem, HirItem, HirItemKind,
    HirLocal, HirMatchArm, HirMethod, HirModule, HirNonNullKind, HirObjectField, HirObjectKey,
    HirOptionalChainKind, HirParam, HirPattern, HirShapedConversion, HirShapedConversionAssign,
    HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind, HirSpaceMethod,
    HirStatement, HirStatementKind, HirTypeParam, HirVariant,
};
use radix_lexer::Symbol;

// ---------------------------------------------------------------------------
// Read-only traversal
// ---------------------------------------------------------------------------

/// Read-only hooks for structural traversal of a module or HIR subtree.
///
/// Override the narrowest hook needed. Where a public walker exists, call it
/// to descend; inline hooks such as `visit_param` must preserve their child
/// visits explicitly. Omitting descent prunes the subtree; calling the hook
/// again on the same root recurses into the override itself. Definition-only
/// hooks report their binding through `visit_def`. The default `visit_def` does
/// nothing, so an implementation with no overrides simply traverses without
/// collecting a result.
///
/// No type arena or interner is required for traversal. Analyses interpreting
/// copied IDs and symbols must use companion state from the same HIR. Hooks
/// own any diagnostics, stopping policy, scope management, and accumulated data.
pub trait HirVisitor: Sized {
    /// Visit a module; the default delegates to [`walk_program`].
    fn visit_program(&mut self, program: &HirModule) {
        walk_program(self, program);
    }

    /// Visit a declaration; the default delegates to [`walk_item`].
    fn visit_item(&mut self, item: &HirItem) {
        walk_item(self, item);
    }

    /// Visit a function payload through [`walk_function`].
    ///
    /// The enclosing item or method reports its definition; this payload hook
    /// does not report a second function definition.
    fn visit_function(&mut self, function: &HirFunction) {
        walk_function(self, function);
    }

    /// Report a generic parameter definition, including size parameters.
    ///
    /// The default does not inspect constraint or default-value metadata.
    fn visit_type_param(&mut self, type_param: &HirTypeParam) {
        self.visit_def(type_param.def_id, type_param.name);
    }

    /// Report a parameter definition, then visit its default expression if present.
    ///
    /// `None` means there is no default subtree; parameter types are arena handles.
    fn visit_param(&mut self, param: &HirParam) {
        self.visit_def(param.def_id, param.name);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    /// Visit a product-type field through [`walk_field`].
    fn visit_field(&mut self, field: &HirField) {
        walk_field(self, field);
    }

    /// Visit a product-type method through [`walk_method`].
    ///
    /// The default does not visit the method's annotation list.
    fn visit_method(&mut self, method: &HirMethod) {
        walk_method(self, method);
    }

    /// Report an enum variant definition without descending into payload types.
    ///
    /// Variant fields carry type handles, not expression subtrees.
    fn visit_variant(&mut self, variant: &HirVariant) {
        self.visit_def(variant.def_id, variant.name);
    }

    /// Report the imported binding with its local alias, or its original name.
    ///
    /// This observes the resolved `def_id`; it does not load or traverse the provider.
    fn visit_import_item(&mut self, item: &HirImportItem) {
        self.visit_def(item.def_id, item.alias.unwrap_or(item.name));
    }

    /// Visit statements and an optional tail through [`walk_block`].
    fn visit_block(&mut self, block: &HirBlock) {
        walk_block(self, block);
    }

    /// Visit the children of a statement through [`walk_stmt`].
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        walk_stmt(self, stmt);
    }

    /// Visit a local definition and its optional initializer through [`walk_local`].
    fn visit_local(&mut self, local: &HirLocal) {
        walk_local(self, local);
    }

    /// Visit an expression's owned children through [`walk_expr`].
    ///
    /// Override this hook to observe the expression itself, including leaf values.
    fn visit_expr(&mut self, expr: &HirExpression) {
        walk_expr(self, expr);
    }

    /// Visit an error-handler binding and body through [`walk_cape`].
    fn visit_cape(&mut self, cape: &HirCatch) {
        walk_cape(self, cape);
    }

    /// Visit a match arm through [`walk_casu_arm`].
    fn visit_casu_arm(&mut self, arm: &HirMatchArm) {
        walk_casu_arm(self, arm);
    }

    /// Visit pattern bindings and nested patterns through [`walk_pattern`].
    fn visit_pattern(&mut self, pattern: &HirPattern) {
        walk_pattern(self, pattern);
    }

    /// Visit a conversion/object entry through [`walk_object_field`].
    fn visit_object_field(&mut self, field: &HirObjectField) {
        walk_object_field(self, field);
    }

    /// Visit expression-valued annotation fields through [`walk_annotation`].
    fn visit_annotation(&mut self, annotation: &HirAnnotation) {
        walk_annotation(self, annotation);
    }

    /// Visit a `spatium` declaration payload through [`walk_space`].
    fn visit_space(&mut self, space: &HirSpaceDecl) {
        walk_space(self, space);
    }

    /// Visit a `spatium` axis declaration through [`walk_space_axis`].
    fn visit_space_axis(&mut self, axis: &HirSpaceAxis) {
        walk_space_axis(self, axis);
    }

    /// Visit a statically declared axis domain expression (`axis T name ∈ domain`),
    /// distinct from a runtime value bound.
    ///
    /// Defaults to [`Self::visit_expr`] so expression-wide visitors keep descending,
    /// while visitors that distinguish static domain declarations from runtime value
    /// bounds can override this hook.
    fn visit_space_axis_domain(&mut self, domain: &HirExpression) {
        self.visit_expr(domain);
    }

    /// Visit a `spatium` constraint predicate through [`walk_space_constraint`].
    fn visit_space_constraint(&mut self, constraint: &HirSpaceConstraint) {
        walk_space_constraint(self, constraint);
    }

    /// Visit a `spatium` method declaration through [`walk_space_method`].
    fn visit_space_method(&mut self, method: &HirSpaceMethod) {
        walk_space_method(self, method);
    }

    /// Visit a computational space domain algebra expression through [`walk_space_expr`].
    fn visit_space_expr(&mut self, space: &HirSpaceExpr) {
        walk_space_expr(self, space);
    }

    /// Observe a definition event with its resolved identity and interned local name.
    ///
    /// Defaults report declarations, generic/value parameters, locals, pattern
    /// and handler bindings, imported aliases, and loop bindings. Path uses are
    /// not definition events. IDs/names refer to the matching resolver/interner;
    /// no lookup is performed here. The default is a no-op.
    ///
    /// Events are not deduplicated: repeated visits and alternative patterns
    /// can report the same binding more than once. An event is not a lexical
    /// scope-entry notification, and no paired scope-exit hook is provided.
    fn visit_def(&mut self, _def_id: DefId, _name: Symbol) {}
}

/// Walk module items in vector order, then entry annotations and the optional entry block.
///
/// Entry annotations are visited even when `entry` is `None`. Empty collections
/// produce no callbacks, and `entry_args_name` is not reported as a definition.
/// This does not invoke `visit_program` on the root.
pub fn walk_program<V: HirVisitor>(visitor: &mut V, program: &HirModule) {
    for item in &program.items {
        visitor.visit_item(item);
    }
    // Entry annotations are module-owned and remain meaningful without an entry body.
    for annotation in &program.entry_annotations {
        visitor.visit_annotation(annotation);
    }
    if let Some(entry) = &program.entry {
        visitor.visit_block(entry);
    }
}

/// Walk item annotations, then its definition and kind-specific children.
///
/// Functions expose their payload; product types expose generic parameters,
/// fields, and methods; enums expose generic parameters and variants. Interface
/// methods report definitions directly and visit parameters without a method
/// hook. Type aliases expose generic parameters, constants expose their value,
/// schemas only report their definition, and imports report their bindings
/// rather than the import item's own `def_id`. No type metadata is traversed.
pub fn walk_item<V: HirVisitor>(visitor: &mut V, item: &HirItem) {
    for annotation in &item.annotations {
        visitor.visit_annotation(annotation);
    }
    match &item.kind {
        HirItemKind::Function(function) => {
            visitor.visit_def(item.def_id, function.name);
            visitor.visit_function(function);
        }
        HirItemKind::Struct(strukt) => {
            visitor.visit_def(item.def_id, strukt.name);
            for type_param in &strukt.type_params {
                visitor.visit_type_param(type_param);
            }
            for field in &strukt.fields {
                visitor.visit_field(field);
            }
            for method in &strukt.methods {
                visitor.visit_method(method);
            }
        }
        HirItemKind::Enum(enum_item) => {
            visitor.visit_def(item.def_id, enum_item.name);
            for type_param in &enum_item.type_params {
                visitor.visit_type_param(type_param);
            }
            for variant in &enum_item.variants {
                visitor.visit_variant(variant);
            }
        }
        HirItemKind::Interface(interface) => {
            visitor.visit_def(item.def_id, interface.name);
            for type_param in &interface.type_params {
                visitor.visit_type_param(type_param);
            }
            for method in &interface.methods {
                visitor.visit_def(method.def_id, method.name);
                for param in &method.params {
                    visitor.visit_param(param);
                }
            }
        }
        HirItemKind::TypeAlias(alias) => {
            visitor.visit_def(item.def_id, alias.name);
            for type_param in &alias.type_params {
                visitor.visit_type_param(type_param);
            }
        }
        HirItemKind::Schema(schema) => {
            visitor.visit_def(item.def_id, schema.name);
        }
        HirItemKind::Constant(const_item) => {
            visitor.visit_def(item.def_id, const_item.name);
            visitor.visit_expr(&const_item.value);
        }
        HirItemKind::Import(import) => {
            for item in &import.items {
                visitor.visit_import_item(item);
            }
        }
        HirItemKind::Space(space) => {
            visitor.visit_def(item.def_id, space.name);
            visitor.visit_space(space);
        }
    }
}

/// Walk a `spatium` declaration's generic parameters, derived expression, axes, constraints, and methods.
pub fn walk_space<V: HirVisitor>(visitor: &mut V, space: &HirSpaceDecl) {
    for type_param in &space.type_params {
        visitor.visit_type_param(type_param);
    }
    for param in &space.value_params {
        visitor.visit_param(param);
    }
    if let Some(derived) = &space.derived {
        visitor.visit_space_expr(derived);
    }
    for axis in &space.axes {
        visitor.visit_space_axis(axis);
    }
    for constraint in &space.constraints {
        visitor.visit_space_constraint(constraint);
    }
    for method in &space.methods {
        visitor.visit_space_method(method);
    }
}

/// Report an axis definition, then visit its annotations and statically declared domain.
pub fn walk_space_axis<V: HirVisitor>(visitor: &mut V, axis: &HirSpaceAxis) {
    visitor.visit_def(axis.def_id, axis.name);
    for annotation in &axis.annotations {
        visitor.visit_annotation(annotation);
    }
    visitor.visit_space_axis_domain(&axis.domain);
}

/// Visit a `spatium` constraint's annotations and predicate expression.
pub fn walk_space_constraint<V: HirVisitor>(visitor: &mut V, constraint: &HirSpaceConstraint) {
    for annotation in &constraint.annotations {
        visitor.visit_annotation(annotation);
    }
    visitor.visit_expr(&constraint.predicate);
}

/// Report a `spatium` method definition, then visit its annotations and body expression.
pub fn walk_space_method<V: HirVisitor>(visitor: &mut V, method: &HirSpaceMethod) {
    visitor.visit_def(method.def_id, method.name);
    for annotation in &method.annotations {
        visitor.visit_annotation(annotation);
    }
    visitor.visit_expr(&method.body);
}

/// Walk a computational space domain algebra expression in source order.
pub fn walk_space_expr<V: HirVisitor>(visitor: &mut V, space: &HirSpaceExpr) {
    match &space.kind {
        HirSpaceExprKind::Named { .. } => {}
        HirSpaceExprKind::Paren(inner) | HirSpaceExprKind::Specialize { base: inner, .. } => {
            visitor.visit_space_expr(inner);
        }
        HirSpaceExprKind::Apply { base, args } => {
            visitor.visit_space_expr(base);
            for arg in args {
                visitor.visit_expr(arg);
            }
        }
        HirSpaceExprKind::Binder {
            binder_def_id,
            binder,
            domain,
            body,
            ..
        } => {
            visitor.visit_space_expr(domain);
            visitor.visit_def(*binder_def_id, *binder);
            visitor.visit_space_expr(body);
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            visitor.visit_space_expr(base);
            for constraint in constraints {
                visitor.visit_space_constraint(constraint);
            }
        }
        HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | HirSpaceExprKind::Binary { left, right, .. }
        | HirSpaceExprKind::Relation { left, right } => {
            visitor.visit_space_expr(left);
            visitor.visit_space_expr(right);
        }
    }
}

/// Walk generic parameters, value parameters, optional CLI parameter, and optional body.
///
/// Vector order is retained. `None` for the body means no body subtree, not a
/// traversal error. Return/error types and posture flags are metadata; the
/// enclosing declaration is responsible for reporting the function definition.
pub fn walk_function<V: HirVisitor>(visitor: &mut V, function: &HirFunction) {
    for type_param in &function.type_params {
        visitor.visit_type_param(type_param);
    }
    for param in &function.params {
        visitor.visit_param(param);
    }
    if let Some(param) = &function.cli_args {
        visitor.visit_param(param);
    }
    if let Some(body) = &function.body {
        visitor.visit_block(body);
    }
}

/// Report a product field definition, then visit its initializer and annotations.
///
/// A missing initializer contributes no expression. The field type is an arena
/// handle, not a child; annotations are visited after the initializer.
pub fn walk_field<V: HirVisitor>(visitor: &mut V, field: &HirField) {
    visitor.visit_def(field.def_id, field.name);
    if let Some(init) = &field.init {
        visitor.visit_expr(init);
    }
    for annotation in &field.annotations {
        visitor.visit_annotation(annotation);
    }
}

/// Visit expression-valued annotation fields in stored field order.
///
/// Only `HirAnnotationValue::Expr` owns a subtree. Constant payloads and type or
/// symbol handles are leaves; raw authored arguments and contract IDs are not
/// traversed. Empty fields produce no callbacks.
pub fn walk_annotation<V: HirVisitor>(visitor: &mut V, annotation: &HirAnnotation) {
    for field in &annotation.fields {
        if let HirAnnotationValue::Expr(expr) = &field.value {
            visitor.visit_expr(expr);
        }
    }
}

/// Report the method definition, then visit its shared function payload.
///
/// The function payload has no separate definition event. Receiver metadata
/// and the method's annotation list are not traversed; passes that need method
/// annotation expressions must explicitly visit them in their method override.
pub fn walk_method<V: HirVisitor>(visitor: &mut V, method: &HirMethod) {
    visitor.visit_def(method.def_id, method.func.name);
    visitor.visit_function(&method.func);
}

/// Visit statements in stored order, followed by the optional tail expression.
///
/// Structural block ends are not statements and have no callback. `None` for
/// the tail adds no expression. Traversal continues after returns and breaks;
/// this order does not imply that every visited statement executes.
pub fn walk_block<V: HirVisitor>(visitor: &mut V, block: &HirBlock) {
    for stmt in &block.statements {
        visitor.visit_stmt(stmt);
    }
    if let Some(expr) = &block.expr {
        visitor.visit_expr(expr);
    }
}

/// Visit the expressions, locals, and blocks owned by a statement.
///
/// Return/thread-return values are optional; break, continue, and no-op forms
/// are leaves. Guard clauses visit each condition before its body in stored
/// order without deciding which clause executes. The root statement hook is
/// not invoked again.
pub fn walk_stmt<V: HirVisitor>(visitor: &mut V, stmt: &HirStatement) {
    match &stmt.kind {
        HirStatementKind::Local(local) => visitor.visit_local(local),
        HirStatementKind::Expr(expr) => visitor.visit_expr(expr),
        HirStatementKind::Return(value) | HirStatementKind::ReturnThread(value) => {
            if let Some(expr) = value {
                visitor.visit_expr(expr);
            }
        }
        HirStatementKind::ReduceNext(expr) => visitor.visit_expr(expr),
        HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => {}
        HirStatementKind::IncDec(inc_dec) => visitor.visit_expr(&inc_dec.target),
        HirStatementKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                visitor.visit_expr(&clause.cond);
                visitor.visit_block(&clause.body);
            }
        }
    }
}

/// Report a local definition before visiting its optional initializer.
///
/// No initializer means no expression callback. Reporting the definition first
/// supports definition collectors; it does not establish source-level scope
/// or make self-reference in an initializer legal.
pub fn walk_local<V: HirVisitor>(visitor: &mut V, local: &HirLocal) {
    visitor.visit_def(local.def_id, local.name);
    if let Some(init) = &local.init {
        visitor.visit_expr(init);
    }
}

/// Visit an expression's owned expressions, blocks, patterns, and binding events.
///
/// The root expression hook is not invoked. Operands and aggregate elements
/// generally follow stored order; callees/receivers precede arguments, and
/// conditions/scrutinees precede their branch payloads. All branches are walked,
/// including short-circuit operands, recovery expressions, and handler bodies.
/// This is traversal order, not evaluation or binding-scope validation.
///
/// Ordinary and lockstep loops report bindings before their sources, while
/// range loops visit bounds before bindings. Reductions/scans report bindings
/// before source/group/body payloads; reductions visit the primary source and
/// then lockstep sources in authored order. Sorts visit the source before bindings.
/// See the explicit arms for the interleaving required by a particular analysis.
///
/// Paths, literals, recovery `Error` nodes, and other childless forms produce
/// no child callbacks. Type arguments, resolved IDs, symbols, and inferred-array
/// placeholders are metadata, not subtrees. Visiting `Error` does not reject it.
/// Whether `expr` contains an explicit call or method-call form anywhere in its
/// subtree, including arguments and closure bodies.
///
/// This is a syntactic scan, not an effect analysis: it does not resolve callees
/// and ignores calls hidden behind named bindings or operators.
pub fn expr_contains_call(expr: &HirExpression) -> bool {
    struct CallScan {
        found: bool,
    }
    impl HirVisitor for CallScan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                &expr.kind,
                HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            ) {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = CallScan { found: false };
    scan.visit_expr(expr);
    scan.found
}

/// Whether `expr` is a value read that cannot fail or run an effect: a literal, a
/// named place, or a field of one.
///
/// A shaped cast's `⊥` default is evaluated once, before any element converts, so only
/// such a read preserves the lazy rule that a default runs only when an element fails.
/// This is a syntactic scan: an index, a conversion, an operator or a call is never a read.
pub fn expr_is_eager_safe_read(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(_) | HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _) => expr_is_eager_safe_read(base),
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
pub fn walk_expr<V: HirVisitor>(visitor: &mut V, expr: &HirExpression) {
    // Keep this exhaustive: a new HIR variant needs an explicit traversal decision.
    match &expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::ReadLine
        | HirExpressionKind::Error => {}
        HirExpressionKind::Comptime(inner) => visitor.visit_expr(inner),
        HirExpressionKind::Format { value, .. } => visitor.visit_expr(value),
        HirExpressionKind::CopyInto { target, value } => {
            visitor.visit_expr(target);
            visitor.visit_expr(value);
        }
        HirExpressionKind::SinkInto { sink, item } => {
            visitor.visit_expr(sink);
            visitor.visit_expr(item);
        }
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            visitor.visit_expr(lhs);
            visitor.visit_expr(rhs);
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            visitor.visit_expr(target);
            visitor.visit_expr(source);
            if let Some(recovery) = recovery {
                visitor.visit_expr(recovery);
            }
        }
        HirExpressionKind::Unary(_, operand)
        | HirExpressionKind::Widen { operand, .. }
        | HirExpressionKind::LegacySuspend(operand)
        | HirExpressionKind::ReturnAwait(operand)
        | HirExpressionKind::Await(operand)
        | HirExpressionKind::Yield(operand)
        | HirExpressionKind::Ref(_, operand)
        | HirExpressionKind::Deref(operand)
        | HirExpressionKind::Panic(operand)
        | HirExpressionKind::Throw(operand) => visitor.visit_expr(operand),
        HirExpressionKind::Call(callee, _, args, _) => {
            visitor.visit_expr(callee);
            walk_call_args(visitor, args);
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            visitor.visit_expr(receiver);
            walk_call_args(visitor, args);
        }
        HirExpressionKind::Field(object, _) => visitor.visit_expr(object),
        HirExpressionKind::Index(object, index) => {
            visitor.visit_expr(object);
            visitor.visit_expr(index);
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            visitor.visit_expr(call);
            for selector in selected_arguments {
                visitor.visit_expr(selector);
            }
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            visitor.visit_expr(object);
            walk_optional_chain(visitor, chain);
        }
        HirExpressionKind::NonNull(object, chain) => {
            visitor.visit_expr(object);
            walk_non_null(visitor, chain);
        }
        HirExpressionKind::Marked { expr, .. } | HirExpressionKind::TypeCheck { expr, .. } => {
            visitor.visit_expr(expr);
        }
        HirExpressionKind::Block(block) => {
            visitor.visit_block(block);
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            visitor.visit_expr(cond);
            visitor.visit_block(then_block);
            if let Some(catch) = then_catch {
                visitor.visit_cape(catch);
            }
            if let Some(else_block) = else_block {
                visitor.visit_block(else_block);
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for scrutinee in scrutinees {
                visitor.visit_expr(scrutinee);
            }
            for arm in arms {
                visitor.visit_casu_arm(arm);
            }
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            for arm in arms {
                visitor.visit_expr(&arm.body);
            }
        }
        HirExpressionKind::PolicyTest { .. } => {}
        HirExpressionKind::For {
            coordinates,
            binding: def_id,
            binding_name: name,
            filum: _,
            iter,
            guard,
            filter,
            body: block,
            ..
        } => {
            for (coordinate_def_id, coordinate_name) in coordinates {
                visitor.visit_def(*coordinate_def_id, *coordinate_name);
            }
            // The `thread lane` directive binds nothing, so it visits no def.
            visitor.visit_def(*def_id, *name);
            visitor.visit_expr(iter);
            if let Some(guard) = guard {
                visitor.visit_expr(&guard.cond);
            }
            if let Some(filter) = filter {
                visitor.visit_expr(filter);
            }
            visitor.visit_block(block);
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard,
            filter,
            body,
            ..
        } => {
            for (coordinate_def_id, coordinate_name) in coordinates {
                visitor.visit_def(*coordinate_def_id, *coordinate_name);
            }
            for (binding_def_id, binding_name) in bindings {
                visitor.visit_def(*binding_def_id, *binding_name);
            }
            for source in sources {
                visitor.visit_expr(source);
            }
            if let Some(guard) = guard {
                visitor.visit_expr(&guard.cond);
            }
            if let Some(filter) = filter {
                visitor.visit_expr(filter);
            }
            visitor.visit_block(body);
        }
        HirExpressionKind::ForFields {
            source,
            name_binding,
            name_binding_name,
            value_binding,
            value_binding_name,
            guard,
            filter,
            authored_body,
            steps,
        } => {
            visitor.visit_expr(source);
            visitor.visit_def(*name_binding, *name_binding_name);
            visitor.visit_def(*value_binding, *value_binding_name);
            if let Some(guard) = guard {
                visitor.visit_expr(&guard.cond);
            }
            if let Some(filter) = filter {
                visitor.visit_expr(filter);
            }
            visitor.visit_block(authored_body);
            for step in steps {
                visitor.visit_block(&step.body);
            }
        }
        HirExpressionKind::MapFields {
            source,
            binder,
            binder_name,
            additional,
            name_binding,
            coordinates,
            space_map: _,
            conversion: _,
            authored_body,
            steps,
        } => {
            visitor.visit_expr(source);
            for (source, _, _) in additional {
                visitor.visit_expr(source);
            }
            visitor.visit_def(*binder, *binder_name);
            for (_, def, name) in additional {
                visitor.visit_def(*def, *name);
            }
            if let Some((def, name)) = name_binding {
                visitor.visit_def(*def, *name);
            }
            for (def, name) in coordinates {
                visitor.visit_def(*def, *name);
            }
            visitor.visit_block(authored_body);
            for step in steps {
                visitor.visit_block(&step.body);
            }
        }
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            // Ranges evaluate outside the binder scope, so they walk before
            // the binder defs (leftmost-outermost order preserved).
            for range in ranges {
                visitor.visit_expr(range);
            }
            for (binding_def_id, binding_name) in bindings {
                visitor.visit_def(*binding_def_id, *binding_name);
            }
            visitor.visit_block(body);
        }
        HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum: _,
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            op: _,
            mutable: _,
        } => {
            for (id, name) in coordinates.iter().chain(walk_coordinates) {
                visitor.visit_def(*id, *name);
            }
            // The `thread lane` directive binds nothing, so it visits no def.
            if let Some((id, name)) = binding {
                visitor.visit_def(*id, *name);
            }
            if let Some((id, name)) = raw_binding {
                visitor.visit_def(*id, *name);
            }
            for extra in lockstep {
                visitor.visit_def(extra.binding.0, extra.binding.1);
                if let Some((id, name)) = extra.raw_binding {
                    visitor.visit_def(id, name);
                }
            }
            for stmt in prelude {
                visitor.visit_stmt(stmt);
            }
            visitor.visit_expr(source);
            for extra in lockstep {
                visitor.visit_expr(&extra.source);
            }
            if let Some(group) = group {
                visitor.visit_expr(group);
            }
            if let Some(filter) = filter {
                visitor.visit_expr(filter);
            }
            if let Some(body) = body {
                visitor.visit_block(body);
            }
            if let Some(identity) = identity {
                visitor.visit_expr(identity);
            }
        }
        HirExpressionKind::CarriedReduction { init, carry, walk } => {
            visitor.visit_expr(init);
            visitor.visit_def(carry.0, carry.1);
            visitor.visit_expr(walk);
        }
        HirExpressionKind::CarriedReduce {
            init, carry, nest, ..
        } => {
            visitor.visit_expr(init);
            visitor.visit_def(carry.0, carry.1);
            visitor.visit_expr(nest);
        }
        HirExpressionKind::Scan {
            source,
            coordinates,
            group,
            binding,
            body,
            ..
        } => {
            for (id, name) in coordinates {
                visitor.visit_def(*id, *name);
            }
            visitor.visit_def(binding.0, binding.1);
            visitor.visit_expr(source);
            if let Some(group) = group {
                visitor.visit_expr(group);
            }
            visitor.visit_block(body);
        }
        HirExpressionKind::Sort {
            source,
            binding,
            body,
            ..
        } => {
            visitor.visit_expr(source);
            if let Some((id, name)) = binding {
                visitor.visit_def(*id, *name);
            }
            if let Some(body) = body {
                visitor.visit_block(body);
            }
        }
        HirExpressionKind::SortKeys { source, range, .. } => {
            visitor.visit_expr(source);
            if let Some(range) = range {
                visitor.visit_expr(&range.expr);
            }
        }
        HirExpressionKind::ShapedConversion(conversion) => {
            walk_shaped_conversion(visitor, conversion)
        }
        HirExpressionKind::ShapedConversionAssign(assignment) => {
            walk_shaped_conversion_assign(visitor, assignment)
        }
        HirExpressionKind::ShapedCompare(compare) => {
            visitor.visit_expr(compare.operands.left());
            visitor.visit_expr(compare.operands.right());
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            visitor.visit_expr(start);
            visitor.visit_expr(end);
            if let Some(step) = step {
                visitor.visit_expr(step);
            }
        }
        HirExpressionKind::Array(elements) => {
            for element in elements {
                match element {
                    HirArrayElement::Expr(expr) | HirArrayElement::Spread(expr) => {
                        visitor.visit_expr(expr);
                    }
                    HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, value) in fields {
                visitor.visit_expr(value);
            }
        }
        HirExpressionKind::Tuple(elements, _) | HirExpressionKind::FormatCall(_, elements) => {
            for element in elements {
                visitor.visit_expr(element);
            }
        }
        HirExpressionKind::Assert(cond, message) => {
            visitor.visit_expr(cond);
            if let Some(message) = message {
                visitor.visit_expr(message);
            }
        }
        HirExpressionKind::Handled { body, catch } => {
            visitor.visit_block(body);
            visitor.visit_cape(catch);
        }
        HirExpressionKind::Trap(body) => {
            visitor.visit_block(body);
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            visitor.visit_block(body);
            visitor.visit_expr(default);
        }
        HirExpressionKind::Closure(params, _, _, body) => {
            for param in params {
                visitor.visit_param(param);
            }
            visitor.visit_expr(body);
        }
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            visitor.visit_expr(source);
            if let Some(entries) = entries {
                for field in entries {
                    visitor.visit_object_field(field);
                }
            }
        }
        HirExpressionKind::Conversion {
            source, recovery, ..
        } => {
            visitor.visit_expr(source);
            if let Some(recovery) = recovery {
                visitor.visit_expr(recovery);
            }
        }
        HirExpressionKind::Route { opener, .. } => {
            if let Some(opener) = opener {
                visitor.visit_expr(opener);
            }
        }
        HirExpressionKind::PointConstruct { space, fields, .. } => {
            visitor.visit_space_expr(space);
            for field in fields {
                visitor.visit_object_field(field);
            }
        }
        HirExpressionKind::SpaceSpecialize { space } => {
            visitor.visit_space_expr(space);
        }
    }
}

/// Visit the expression children of a shaped conversion carrier.
pub fn walk_shaped_conversion<V: HirVisitor>(visitor: &mut V, conversion: &HirShapedConversion) {
    visitor.visit_expr(&conversion.source);
    if let Some(recovery) = &conversion.recovery {
        visitor.visit_expr(recovery);
    }
}

/// Visit the expression children of a shaped assignment carrier.
pub fn walk_shaped_conversion_assign<V: HirVisitor>(
    visitor: &mut V,
    assignment: &HirShapedConversionAssign,
) {
    visitor.visit_expr(&assignment.target);
    visitor.visit_expr(&assignment.source);
    if let Some(recovery) = &assignment.recovery {
        visitor.visit_expr(recovery);
    }
}

/// Mutably visit the expression children of a shaped conversion carrier.
pub fn walk_shaped_conversion_mut<V: HirVisitorMut>(
    visitor: &mut V,
    conversion: &mut HirShapedConversion,
) {
    visitor.visit_expr_mut(&mut conversion.source);
    if let Some(recovery) = &mut conversion.recovery {
        visitor.visit_expr_mut(recovery);
    }
}

/// Mutably visit the expression children of a shaped assignment carrier.
pub fn walk_shaped_conversion_assign_mut<V: HirVisitorMut>(
    visitor: &mut V,
    assignment: &mut HirShapedConversionAssign,
) {
    visitor.visit_expr_mut(&mut assignment.target);
    visitor.visit_expr_mut(&mut assignment.source);
    if let Some(recovery) = &mut assignment.recovery {
        visitor.visit_expr_mut(recovery);
    }
}

/// Report an error-handler binding before visiting its body block.
///
/// Binding type metadata is not traversed, and no scope-exit event is emitted.
pub fn walk_cape<V: HirVisitor>(visitor: &mut V, cape: &HirCatch) {
    visitor.visit_def(cape.binding_def_id, cape.binding_name);
    visitor.visit_block(&cape.body);
}

/// Visit an arm's patterns in stored order, then its body expression.
///
/// Empty patterns add no callbacks. This does not decide whether an arm matches
/// or establish a lexical scope for bindings reported by its patterns.
pub fn walk_casu_arm<V: HirVisitor>(visitor: &mut V, arm: &HirMatchArm) {
    for pattern in &arm.patterns {
        visitor.visit_pattern(pattern);
    }
    visitor.visit_expr(&arm.body);
}

/// Report pattern bindings and recursively visit aliases, alternatives, and payload patterns.
///
/// Alias definitions precede their nested pattern. Type tests report an optional
/// binding but do not traverse type/candidate metadata; wildcards and literal
/// patterns are leaves. All alternatives are visited without deduplicating
/// shared binding identities or checking their consistency.
pub fn walk_pattern<V: HirVisitor>(visitor: &mut V, pattern: &HirPattern) {
    match pattern {
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
        HirPattern::Or(alternatives) => {
            for alternative in alternatives {
                visitor.visit_pattern(alternative);
            }
        }
        HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
            if let Some((def_id, name)) = binding {
                visitor.visit_def(*def_id, *name);
            }
        }
        HirPattern::Binding(def_id, name) => visitor.visit_def(*def_id, *name),
        HirPattern::Alias(def_id, name, pattern) => {
            visitor.visit_def(*def_id, *name);
            visitor.visit_pattern(pattern);
        }
        HirPattern::Variant(_, patterns) => {
            for pattern in patterns {
                visitor.visit_pattern(pattern);
            }
        }
    }
}

/// Visit computed/spread keys before an entry's optional value expression.
///
/// Identifier and string keys have no subtree. A missing value contributes no
/// callback, including entries whose expression is entirely carried by the key.
pub fn walk_object_field<V: HirVisitor>(visitor: &mut V, field: &HirObjectField) {
    match &field.key {
        HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
        HirObjectKey::Computed(expr) | HirObjectKey::Spread(expr) => visitor.visit_expr(expr),
    }
    if let Some(value) = &field.value {
        visitor.visit_expr(value);
    }
}

/// Visit only index/argument subtrees after the receiver was visited by `walk_expr`.
///
/// Member names are handles, not expressions, so member-only chains have no
/// additional child. Traversal does not model optional short-circuit execution.
fn walk_optional_chain<V: HirVisitor>(visitor: &mut V, chain: &HirOptionalChainKind) {
    match chain {
        HirOptionalChainKind::Member(_) => {}
        HirOptionalChainKind::Index(index) => visitor.visit_expr(index),
        HirOptionalChainKind::Call(args) => walk_call_args(visitor, args),
    }
}

/// Visit index/argument subtrees after the receiver, without resolving member names.
///
/// Bare-value and member-only assertions have no additional child; the assertion
/// does not perform a runtime null check while walking.
fn walk_non_null<V: HirVisitor>(visitor: &mut V, chain: &HirNonNullKind) {
    match chain {
        HirNonNullKind::Value | HirNonNullKind::Member(_) => {}
        HirNonNullKind::Index(index) => visitor.visit_expr(index),
        HirNonNullKind::Call(args) => walk_call_args(visitor, args),
    }
}

/// Visit argument expressions in stored order, ignoring call-site metadata.
///
/// Names, spread flags, and access markers do not own more HIR children. No
/// parameter matching, default insertion, or spread expansion happens here.
fn walk_call_args<V: HirVisitor>(visitor: &mut V, args: &[HirCallArg]) {
    for arg in args {
        visitor.visit_expr(&arg.expr);
    }
}

// ---------------------------------------------------------------------------
// Mutable traversal
// ---------------------------------------------------------------------------

/// Mutable hooks with the same structural coverage and order as [`HirVisitor`].
///
/// Override a hook to rewrite its node, then call its public walker where one
/// exists to descend into the resulting children. Inline hooks must preserve
/// their child visits explicitly; omitting descent prunes the subtree. Defaults
/// only traverse and do not normalize or validate HIR. `visit_def` observes
/// copied IDs/names rather than lending mutable identities.
///
/// Hooks still receive mutable node fields, so the API cannot enforce identity
/// preservation. Rewrites must preserve or deliberately repair the matching
/// resolver, type, analysis, and presentation facts. No automatic reanalysis,
/// rollback, or error propagation is provided; a failing hook can leave earlier
/// edits in place.
pub trait HirVisitorMut: Sized {
    /// Visit a mutable module through [`walk_program_mut`].
    fn visit_program_mut(&mut self, program: &mut HirModule) {
        walk_program_mut(self, program);
    }

    /// Visit a mutable declaration through [`walk_item_mut`].
    fn visit_item_mut(&mut self, item: &mut HirItem) {
        walk_item_mut(self, item);
    }

    /// Visit a mutable function payload through [`walk_function_mut`].
    ///
    /// Its enclosing item or method, not this hook, reports the function definition.
    fn visit_function_mut(&mut self, function: &mut HirFunction) {
        walk_function_mut(self, function);
    }

    /// Report the generic parameter's copied definition identity and name.
    ///
    /// The default does not traverse constraints or default-value metadata.
    fn visit_type_param_mut(&mut self, type_param: &mut HirTypeParam) {
        self.visit_def(type_param.def_id, type_param.name);
    }

    /// Report the parameter definition, then visit its mutable default expression.
    ///
    /// A missing default has no subtree; parameter types are not traversed.
    fn visit_param_mut(&mut self, param: &mut HirParam) {
        self.visit_def(param.def_id, param.name);
        if let Some(default) = &mut param.default {
            self.visit_expr_mut(default);
        }
    }

    /// Visit a mutable product-type field through [`walk_field_mut`].
    fn visit_field_mut(&mut self, field: &mut HirField) {
        walk_field_mut(self, field);
    }

    /// Visit a mutable product-type method through [`walk_method_mut`].
    ///
    /// The default does not visit the method's annotation list.
    fn visit_method_mut(&mut self, method: &mut HirMethod) {
        walk_method_mut(self, method);
    }

    /// Report the variant's copied definition identity and name.
    ///
    /// Payload fields contain type handles and are not recursively visited.
    fn visit_variant_mut(&mut self, variant: &mut HirVariant) {
        self.visit_def(variant.def_id, variant.name);
    }

    /// Report the imported binding using its alias when present.
    ///
    /// The copied identity/name hook does not rewrite imports or load their provider.
    fn visit_import_item_mut(&mut self, item: &mut HirImportItem) {
        self.visit_def(item.def_id, item.alias.unwrap_or(item.name));
    }

    /// Visit mutable statements and an optional tail through [`walk_block_mut`].
    fn visit_block_mut(&mut self, block: &mut HirBlock) {
        walk_block_mut(self, block);
    }

    /// Visit a statement's mutable children through [`walk_stmt_mut`].
    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        walk_stmt_mut(self, stmt);
    }

    /// Visit a local definition and mutable initializer through [`walk_local_mut`].
    fn visit_local_mut(&mut self, local: &mut HirLocal) {
        walk_local_mut(self, local);
    }

    /// Visit an expression's mutable children through [`walk_expr_mut`].
    ///
    /// The walker descends into the node's current kind, including edits made
    /// by this hook before delegation.
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
    }

    /// Visit a mutable error-handler binding and body through [`walk_cape_mut`].
    fn visit_cape_mut(&mut self, cape: &mut HirCatch) {
        walk_cape_mut(self, cape);
    }

    /// Visit a mutable match arm through [`walk_casu_arm_mut`].
    fn visit_casu_arm_mut(&mut self, arm: &mut HirMatchArm) {
        walk_casu_arm_mut(self, arm);
    }

    /// Visit mutable nested patterns and copied bindings through [`walk_pattern_mut`].
    fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
        walk_pattern_mut(self, pattern);
    }

    /// Visit mutable conversion/object entry children through [`walk_object_field_mut`].
    fn visit_object_field_mut(&mut self, field: &mut HirObjectField) {
        walk_object_field_mut(self, field);
    }

    /// Visit mutable expression-valued annotation fields through [`walk_annotation_mut`].
    fn visit_annotation_mut(&mut self, annotation: &mut HirAnnotation) {
        walk_annotation_mut(self, annotation);
    }

    /// Visit a mutable `spatium` declaration payload through [`walk_space_mut`].
    fn visit_space_mut(&mut self, space: &mut HirSpaceDecl) {
        walk_space_mut(self, space);
    }

    /// Visit a mutable `spatium` axis declaration through [`walk_space_axis_mut`].
    fn visit_space_axis_mut(&mut self, axis: &mut HirSpaceAxis) {
        walk_space_axis_mut(self, axis);
    }

    /// Visit a mutable statically declared axis domain expression (`axis T name ∈ domain`),
    /// distinct from a runtime value bound.
    ///
    /// Defaults to [`Self::visit_expr_mut`]; override to handle static axis domains
    /// separately from runtime value expressions.
    fn visit_space_axis_domain_mut(&mut self, domain: &mut HirExpression) {
        self.visit_expr_mut(domain);
    }

    /// Visit a mutable `spatium` constraint predicate through [`walk_space_constraint_mut`].
    fn visit_space_constraint_mut(&mut self, constraint: &mut HirSpaceConstraint) {
        walk_space_constraint_mut(self, constraint);
    }

    /// Visit a mutable `spatium` method declaration through [`walk_space_method_mut`].
    fn visit_space_method_mut(&mut self, method: &mut HirSpaceMethod) {
        walk_space_method_mut(self, method);
    }

    /// Visit a mutable space domain algebra expression through [`walk_space_expr_mut`].
    fn visit_space_expr_mut(&mut self, space: &mut HirSpaceExpr) {
        walk_space_expr_mut(self, space);
    }

    /// Observe a copied definition identity/name with the same events as [`HirVisitor`].
    ///
    /// The default does nothing. Copies discourage rewriting identity through
    /// this hook: changes would require coordinated resolver/typecheck updates.
    /// Node hooks can still mutate fields, so coherence remains the caller's
    /// responsibility. Events are neither deduplicated nor paired with scope exits.
    fn visit_def(&mut self, _def_id: DefId, _name: Symbol) {}
}

/// Visit mutable items, entry annotations, and the optional entry block in that order.
///
/// Matches [`walk_program`], including annotations without an entry body and no
/// definition event for `entry_args_name`. Only hooks mutate; no side tables
/// are updated.
pub fn walk_program_mut<V: HirVisitorMut>(visitor: &mut V, program: &mut HirModule) {
    for item in &mut program.items {
        visitor.visit_item_mut(item);
    }
    // Keep the same annotation coverage even for declaration-only modules.
    for annotation in &mut program.entry_annotations {
        visitor.visit_annotation_mut(annotation);
    }
    if let Some(entry) = &mut program.entry {
        visitor.visit_block_mut(entry);
    }
}

/// Visit mutable item annotations and declaration children in [`walk_item`] order.
///
/// Definition hooks receive copied identities/names. Interface signatures use
/// direct definition and parameter callbacks, not product-method hooks; type
/// metadata is not traversed. Hooks own repairs to facts invalidated by edits.
pub fn walk_item_mut<V: HirVisitorMut>(visitor: &mut V, item: &mut HirItem) {
    for annotation in &mut item.annotations {
        visitor.visit_annotation_mut(annotation);
    }
    match &mut item.kind {
        HirItemKind::Function(function) => {
            visitor.visit_def(item.def_id, function.name);
            visitor.visit_function_mut(function);
        }
        HirItemKind::Struct(strukt) => {
            visitor.visit_def(item.def_id, strukt.name);
            for type_param in &mut strukt.type_params {
                visitor.visit_type_param_mut(type_param);
            }
            for field in &mut strukt.fields {
                visitor.visit_field_mut(field);
            }
            for method in &mut strukt.methods {
                visitor.visit_method_mut(method);
            }
        }
        HirItemKind::Enum(enum_item) => {
            visitor.visit_def(item.def_id, enum_item.name);
            for type_param in &mut enum_item.type_params {
                visitor.visit_type_param_mut(type_param);
            }
            for variant in &mut enum_item.variants {
                visitor.visit_variant_mut(variant);
            }
        }
        HirItemKind::Interface(interface) => {
            visitor.visit_def(item.def_id, interface.name);
            for type_param in &mut interface.type_params {
                visitor.visit_type_param_mut(type_param);
            }
            for method in &mut interface.methods {
                visitor.visit_def(method.def_id, method.name);
                for param in &mut method.params {
                    visitor.visit_param_mut(param);
                }
            }
        }
        HirItemKind::TypeAlias(alias) => {
            visitor.visit_def(item.def_id, alias.name);
            for type_param in &mut alias.type_params {
                visitor.visit_type_param_mut(type_param);
            }
        }
        HirItemKind::Schema(schema) => {
            visitor.visit_def(item.def_id, schema.name);
        }
        HirItemKind::Constant(const_item) => {
            visitor.visit_def(item.def_id, const_item.name);
            visitor.visit_expr_mut(&mut const_item.value);
        }
        HirItemKind::Import(import) => {
            for item in &mut import.items {
                visitor.visit_import_item_mut(item);
            }
        }
        HirItemKind::Space(space) => {
            visitor.visit_def(item.def_id, space.name);
            visitor.visit_space_mut(space);
        }
    }
}

/// Walk a mutable `spatium` declaration's generic parameters, derived expression, axes, constraints, and methods.
pub fn walk_space_mut<V: HirVisitorMut>(visitor: &mut V, space: &mut HirSpaceDecl) {
    for type_param in &mut space.type_params {
        visitor.visit_type_param_mut(type_param);
    }
    for param in &mut space.value_params {
        visitor.visit_param_mut(param);
    }
    if let Some(derived) = &mut space.derived {
        visitor.visit_space_expr_mut(derived);
    }
    for axis in &mut space.axes {
        visitor.visit_space_axis_mut(axis);
    }
    for constraint in &mut space.constraints {
        visitor.visit_space_constraint_mut(constraint);
    }
    for method in &mut space.methods {
        visitor.visit_space_method_mut(method);
    }
}

/// Report an axis definition, then visit its mutable annotations and statically declared domain.
pub fn walk_space_axis_mut<V: HirVisitorMut>(visitor: &mut V, axis: &mut HirSpaceAxis) {
    visitor.visit_def(axis.def_id, axis.name);
    for annotation in &mut axis.annotations {
        visitor.visit_annotation_mut(annotation);
    }
    visitor.visit_space_axis_domain_mut(&mut axis.domain);
}

/// Visit a mutable `spatium` constraint's annotations and predicate expression.
pub fn walk_space_constraint_mut<V: HirVisitorMut>(
    visitor: &mut V,
    constraint: &mut HirSpaceConstraint,
) {
    for annotation in &mut constraint.annotations {
        visitor.visit_annotation_mut(annotation);
    }
    visitor.visit_expr_mut(&mut constraint.predicate);
}

/// Report a `spatium` method definition, then visit its mutable annotations and body expression.
pub fn walk_space_method_mut<V: HirVisitorMut>(visitor: &mut V, method: &mut HirSpaceMethod) {
    visitor.visit_def(method.def_id, method.name);
    for annotation in &mut method.annotations {
        visitor.visit_annotation_mut(annotation);
    }
    visitor.visit_expr_mut(&mut method.body);
}

/// Walk a mutable space domain algebra expression in source order.
pub fn walk_space_expr_mut<V: HirVisitorMut>(visitor: &mut V, space: &mut HirSpaceExpr) {
    match &mut space.kind {
        HirSpaceExprKind::Named { .. } => {}
        HirSpaceExprKind::Paren(inner) | HirSpaceExprKind::Specialize { base: inner, .. } => {
            visitor.visit_space_expr_mut(inner);
        }
        HirSpaceExprKind::Apply { base, args } => {
            visitor.visit_space_expr_mut(base);
            for arg in args {
                visitor.visit_expr_mut(arg);
            }
        }
        HirSpaceExprKind::Binder { domain, body, .. } => {
            visitor.visit_space_expr_mut(domain);
            visitor.visit_space_expr_mut(body);
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            visitor.visit_space_expr_mut(base);
            for constraint in constraints {
                visitor.visit_space_constraint_mut(constraint);
            }
        }
        HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | HirSpaceExprKind::Binary { left, right, .. }
        | HirSpaceExprKind::Relation { left, right } => {
            visitor.visit_space_expr_mut(left);
            visitor.visit_space_expr_mut(right);
        }
    }
}

/// Visit mutable generic/value parameters, optional CLI parameter, and optional body.
///
/// Matches [`walk_function`]; absent options have no child and this walker does
/// not report the enclosing function definition or inspect return/error types.
pub fn walk_function_mut<V: HirVisitorMut>(visitor: &mut V, function: &mut HirFunction) {
    for type_param in &mut function.type_params {
        visitor.visit_type_param_mut(type_param);
    }
    for param in &mut function.params {
        visitor.visit_param_mut(param);
    }
    if let Some(param) = &mut function.cli_args {
        visitor.visit_param_mut(param);
    }
    if let Some(body) = &mut function.body {
        visitor.visit_block_mut(body);
    }
}

/// Report a field definition, then visit its mutable initializer and annotations.
///
/// Matches [`walk_field`]. A missing initializer contributes no child, and the
/// field's type handle is not traversed.
pub fn walk_field_mut<V: HirVisitorMut>(visitor: &mut V, field: &mut HirField) {
    visitor.visit_def(field.def_id, field.name);
    if let Some(init) = &mut field.init {
        visitor.visit_expr_mut(init);
    }
    for annotation in &mut field.annotations {
        visitor.visit_annotation_mut(annotation);
    }
}

/// Visit mutable expression-valued annotation fields in stored order.
///
/// Matches [`walk_annotation`]: constants, handles, raw authored arguments, and
/// contract IDs are not recursively traversed. Hooks must keep changed payloads
/// coherent with any retained semantic or presentation facts.
pub fn walk_annotation_mut<V: HirVisitorMut>(visitor: &mut V, annotation: &mut HirAnnotation) {
    for field in &mut annotation.fields {
        if let HirAnnotationValue::Expr(expr) = &mut field.value {
            visitor.visit_expr_mut(expr);
        }
    }
}

/// Report a copied method definition, then visit its mutable function payload.
///
/// Matches [`walk_method`], including its omission of receiver metadata and
/// method annotations. An override needing annotation expressions must visit
/// them explicitly.
pub fn walk_method_mut<V: HirVisitorMut>(visitor: &mut V, method: &mut HirMethod) {
    visitor.visit_def(method.def_id, method.func.name);
    visitor.visit_function_mut(&mut method.func);
}

/// Visit mutable statements in order, then the optional tail expression.
///
/// Matches [`walk_block`]: structural ends are not statement callbacks and
/// traversal does not stop after control transfers. No tail means no tail hook.
pub fn walk_block_mut<V: HirVisitorMut>(visitor: &mut V, block: &mut HirBlock) {
    for stmt in &mut block.statements {
        visitor.visit_stmt_mut(stmt);
    }
    if let Some(expr) = &mut block.expr {
        visitor.visit_expr_mut(expr);
    }
}

/// Visit mutable statement children with the coverage and order of [`walk_stmt`].
///
/// Absent return values and childless control statements add no callbacks.
/// Guard conditions precede their bodies; no reachability check is performed.
pub fn walk_stmt_mut<V: HirVisitorMut>(visitor: &mut V, stmt: &mut HirStatement) {
    match &mut stmt.kind {
        HirStatementKind::Local(local) => visitor.visit_local_mut(local),
        HirStatementKind::Expr(expr) => visitor.visit_expr_mut(expr),
        HirStatementKind::Return(value) | HirStatementKind::ReturnThread(value) => {
            if let Some(expr) = value {
                visitor.visit_expr_mut(expr);
            }
        }
        HirStatementKind::ReduceNext(expr) => visitor.visit_expr_mut(expr),
        HirStatementKind::Break(_)
        | HirStatementKind::Continue(_)
        | HirStatementKind::Pass
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => {}
        HirStatementKind::IncDec(inc_dec) => visitor.visit_expr_mut(&mut inc_dec.target),
        HirStatementKind::Guard(custodi) => {
            for clause in &mut custodi.clauses {
                visitor.visit_expr_mut(&mut clause.cond);
                visitor.visit_block_mut(&mut clause.body);
            }
        }
    }
}

/// Report a copied local definition before visiting its mutable initializer.
///
/// Matches [`walk_local`]. A missing initializer is valid and adds no callback;
/// this order is not a lexical-scope or self-reference check.
pub fn walk_local_mut<V: HirVisitorMut>(visitor: &mut V, local: &mut HirLocal) {
    visitor.visit_def(local.def_id, local.name);
    if let Some(init) = &mut local.init {
        visitor.visit_expr_mut(init);
    }
}

/// Visit mutable expression children and copied binding events in [`walk_expr`] order.
///
/// The root hook is not invoked again. Traversal follows the node's current
/// kind, visits all branch/recovery payloads, and does not reject `Error` leaves.
/// Leaf metadata and arena handles are not recursively visited. Hooks must
/// preserve IDs and companion facts or arrange their coordinated replacement.
#[allow(clippy::too_many_lines)]
pub fn walk_expr_mut<V: HirVisitorMut>(visitor: &mut V, expr: &mut HirExpression) {
    // An explicit match keeps mutable child coverage reviewable beside `walk_expr`.
    match &mut expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::ReadLine
        | HirExpressionKind::Error => {}
        HirExpressionKind::Comptime(inner) => visitor.visit_expr_mut(inner),
        HirExpressionKind::Format { value, .. } => visitor.visit_expr_mut(value),
        HirExpressionKind::CopyInto { target, value } => {
            visitor.visit_expr_mut(target);
            visitor.visit_expr_mut(value);
        }
        HirExpressionKind::SinkInto { sink, item } => {
            visitor.visit_expr_mut(sink);
            visitor.visit_expr_mut(item);
        }
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            visitor.visit_expr_mut(lhs);
            visitor.visit_expr_mut(rhs);
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            visitor.visit_expr_mut(target);
            visitor.visit_expr_mut(source);
            if let Some(recovery) = recovery {
                visitor.visit_expr_mut(recovery);
            }
        }
        HirExpressionKind::Unary(_, operand)
        | HirExpressionKind::Widen { operand, .. }
        | HirExpressionKind::LegacySuspend(operand)
        | HirExpressionKind::ReturnAwait(operand)
        | HirExpressionKind::Await(operand)
        | HirExpressionKind::Yield(operand)
        | HirExpressionKind::Ref(_, operand)
        | HirExpressionKind::Deref(operand)
        | HirExpressionKind::Panic(operand)
        | HirExpressionKind::Throw(operand) => visitor.visit_expr_mut(operand),
        HirExpressionKind::Call(callee, _, args, _) => {
            visitor.visit_expr_mut(callee);
            walk_call_args_mut(visitor, args);
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            visitor.visit_expr_mut(receiver);
            walk_call_args_mut(visitor, args);
        }
        HirExpressionKind::Field(object, _) => visitor.visit_expr_mut(object),
        HirExpressionKind::Index(object, index) => {
            visitor.visit_expr_mut(object);
            visitor.visit_expr_mut(index);
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            visitor.visit_expr_mut(object);
            walk_optional_chain_mut(visitor, chain);
        }
        HirExpressionKind::NonNull(object, chain) => {
            visitor.visit_expr_mut(object);
            walk_non_null_mut(visitor, chain);
        }
        HirExpressionKind::Marked { expr, .. } | HirExpressionKind::TypeCheck { expr, .. } => {
            visitor.visit_expr_mut(expr);
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            visitor.visit_expr_mut(call);
            for selector in selected_arguments {
                visitor.visit_expr_mut(selector);
            }
        }
        HirExpressionKind::Block(block) => {
            visitor.visit_block_mut(block);
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            visitor.visit_expr_mut(cond);
            visitor.visit_block_mut(then_block);
            if let Some(catch) = then_catch {
                visitor.visit_cape_mut(catch);
            }
            if let Some(else_block) = else_block {
                visitor.visit_block_mut(else_block);
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for scrutinee in scrutinees {
                visitor.visit_expr_mut(scrutinee);
            }
            for arm in arms {
                visitor.visit_casu_arm_mut(arm);
            }
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            for arm in arms {
                visitor.visit_expr_mut(&mut arm.body);
            }
        }
        HirExpressionKind::PolicyTest { .. } => {}
        HirExpressionKind::For {
            coordinates,
            binding: def_id,
            binding_name: name,
            filum: _,
            iter,
            guard,
            filter,
            body: block,
            ..
        } => {
            for (coordinate_def_id, coordinate_name) in coordinates {
                visitor.visit_def(*coordinate_def_id, *coordinate_name);
            }
            // The `thread lane` directive binds nothing, so it visits no def.
            visitor.visit_def(*def_id, *name);
            visitor.visit_expr_mut(iter);
            if let Some(guard) = guard {
                visitor.visit_expr_mut(&mut guard.cond);
            }
            if let Some(filter) = filter {
                visitor.visit_expr_mut(filter);
            }
            visitor.visit_block_mut(block);
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard,
            filter,
            body,
            ..
        } => {
            for (coordinate_def_id, coordinate_name) in coordinates {
                visitor.visit_def(*coordinate_def_id, *coordinate_name);
            }
            for (binding_def_id, binding_name) in bindings {
                visitor.visit_def(*binding_def_id, *binding_name);
            }
            for source in sources {
                visitor.visit_expr_mut(source);
            }
            if let Some(guard) = guard {
                visitor.visit_expr_mut(&mut guard.cond);
            }
            if let Some(filter) = filter {
                visitor.visit_expr_mut(filter);
            }
            visitor.visit_block_mut(body);
        }
        HirExpressionKind::ForFields {
            source,
            name_binding,
            name_binding_name,
            value_binding,
            value_binding_name,
            guard,
            filter,
            authored_body,
            steps,
        } => {
            visitor.visit_expr_mut(source);
            visitor.visit_def(*name_binding, *name_binding_name);
            visitor.visit_def(*value_binding, *value_binding_name);
            if let Some(guard) = guard {
                visitor.visit_expr_mut(&mut guard.cond);
            }
            if let Some(filter) = filter {
                visitor.visit_expr_mut(filter);
            }
            visitor.visit_block_mut(authored_body);
            for step in steps {
                visitor.visit_block_mut(&mut step.body);
            }
        }
        HirExpressionKind::MapFields {
            source,
            binder,
            binder_name,
            additional,
            name_binding,
            coordinates,
            space_map: _,
            conversion: _,
            authored_body,
            steps,
        } => {
            visitor.visit_expr_mut(source);
            for (source, _, _) in additional.iter_mut() {
                visitor.visit_expr_mut(source);
            }
            visitor.visit_def(*binder, *binder_name);
            for (_, def, name) in additional {
                visitor.visit_def(*def, *name);
            }
            if let Some((def, name)) = name_binding {
                visitor.visit_def(*def, *name);
            }
            for (def, name) in coordinates {
                visitor.visit_def(*def, *name);
            }
            visitor.visit_block_mut(authored_body);
            for step in steps {
                visitor.visit_block_mut(&mut step.body);
            }
        }
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            // Ranges evaluate outside the binder scope, so they walk before
            // the binder defs (leftmost-outermost order preserved).
            for range in ranges {
                visitor.visit_expr_mut(range);
            }
            for (binding_def_id, binding_name) in bindings {
                visitor.visit_def(*binding_def_id, *binding_name);
            }
            visitor.visit_block_mut(body);
        }
        HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum: _,
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            op: _,
            mutable: _,
        } => {
            for (id, name) in coordinates.iter().chain(walk_coordinates.iter()) {
                visitor.visit_def(*id, *name);
            }
            // The `thread lane` directive binds nothing, so it visits no def.
            if let Some((id, name)) = binding {
                visitor.visit_def(*id, *name);
            }
            if let Some((id, name)) = raw_binding {
                visitor.visit_def(*id, *name);
            }
            for extra in lockstep.iter() {
                visitor.visit_def(extra.binding.0, extra.binding.1);
                if let Some((id, name)) = extra.raw_binding {
                    visitor.visit_def(id, name);
                }
            }
            for stmt in prelude.iter_mut() {
                visitor.visit_stmt_mut(stmt);
            }
            visitor.visit_expr_mut(source);
            for extra in lockstep.iter_mut() {
                visitor.visit_expr_mut(&mut extra.source);
            }
            if let Some(group) = group {
                visitor.visit_expr_mut(group);
            }
            if let Some(filter) = filter {
                visitor.visit_expr_mut(filter);
            }
            if let Some(body) = body {
                visitor.visit_block_mut(body);
            }
            if let Some(identity) = identity {
                visitor.visit_expr_mut(identity);
            }
        }
        HirExpressionKind::CarriedReduction { init, carry, walk } => {
            visitor.visit_expr_mut(init);
            visitor.visit_def(carry.0, carry.1);
            visitor.visit_expr_mut(walk);
        }
        HirExpressionKind::CarriedReduce {
            init, carry, nest, ..
        } => {
            visitor.visit_expr_mut(init);
            visitor.visit_def(carry.0, carry.1);
            visitor.visit_expr_mut(nest);
        }
        HirExpressionKind::Scan {
            source,
            coordinates,
            group,
            binding,
            body,
            ..
        } => {
            for (id, name) in coordinates {
                visitor.visit_def(*id, *name);
            }
            visitor.visit_def(binding.0, binding.1);
            visitor.visit_expr_mut(source);
            if let Some(group) = group {
                visitor.visit_expr_mut(group);
            }
            visitor.visit_block_mut(body);
        }
        HirExpressionKind::Sort {
            source,
            binding,
            body,
            ..
        } => {
            visitor.visit_expr_mut(source);
            if let Some((id, name)) = binding {
                visitor.visit_def(*id, *name);
            }
            if let Some(body) = body {
                visitor.visit_block_mut(body);
            }
        }
        HirExpressionKind::SortKeys { source, range, .. } => {
            visitor.visit_expr_mut(source);
            if let Some(range) = range {
                visitor.visit_expr_mut(&mut range.expr);
            }
        }
        HirExpressionKind::ShapedConversion(conversion) => {
            walk_shaped_conversion_mut(visitor, conversion)
        }
        HirExpressionKind::ShapedConversionAssign(assignment) => {
            walk_shaped_conversion_assign_mut(visitor, assignment)
        }
        HirExpressionKind::ShapedCompare(compare) => {
            let (left, right) = compare.operands.both_mut();
            visitor.visit_expr_mut(left);
            visitor.visit_expr_mut(right);
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            visitor.visit_expr_mut(start);
            visitor.visit_expr_mut(end);
            if let Some(step) = step {
                visitor.visit_expr_mut(step);
            }
        }
        HirExpressionKind::Array(elements) => {
            for element in elements {
                match element {
                    HirArrayElement::Expr(expr) | HirArrayElement::Spread(expr) => {
                        visitor.visit_expr_mut(expr);
                    }
                    HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, value) in fields {
                visitor.visit_expr_mut(value);
            }
        }
        HirExpressionKind::Tuple(elements, _) | HirExpressionKind::FormatCall(_, elements) => {
            for element in elements {
                visitor.visit_expr_mut(element);
            }
        }
        HirExpressionKind::Assert(cond, message) => {
            visitor.visit_expr_mut(cond);
            if let Some(message) = message {
                visitor.visit_expr_mut(message);
            }
        }
        HirExpressionKind::Handled { body, catch } => {
            visitor.visit_block_mut(body);
            visitor.visit_cape_mut(catch);
        }
        HirExpressionKind::Trap(body) => {
            visitor.visit_block_mut(body);
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            visitor.visit_block_mut(body);
            visitor.visit_expr_mut(default);
        }
        HirExpressionKind::Closure(params, _, _, body) => {
            for param in params {
                visitor.visit_param_mut(param);
            }
            visitor.visit_expr_mut(body);
        }
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            visitor.visit_expr_mut(source);
            if let Some(entries) = entries {
                for field in entries {
                    visitor.visit_object_field_mut(field);
                }
            }
        }
        HirExpressionKind::Conversion {
            source, recovery, ..
        } => {
            visitor.visit_expr_mut(source);
            if let Some(recovery) = recovery {
                visitor.visit_expr_mut(recovery);
            }
        }
        HirExpressionKind::Route { opener, .. } => {
            if let Some(opener) = opener {
                visitor.visit_expr_mut(opener);
            }
        }
        HirExpressionKind::PointConstruct { space, fields, .. } => {
            visitor.visit_space_expr_mut(space);
            for field in fields {
                visitor.visit_object_field_mut(field);
            }
        }
        HirExpressionKind::SpaceSpecialize { space } => {
            visitor.visit_space_expr_mut(space);
        }
    }
}

/// Report a copied handler binding before visiting its mutable body.
///
/// Matches [`walk_cape`]; binding type metadata is not traversed and there is
/// no paired scope-exit notification.
pub fn walk_cape_mut<V: HirVisitorMut>(visitor: &mut V, cape: &mut HirCatch) {
    visitor.visit_def(cape.binding_def_id, cape.binding_name);
    visitor.visit_block_mut(&mut cape.body);
}

/// Visit mutable patterns in stored order, then the mutable arm body.
///
/// Matches [`walk_casu_arm`]. Empty patterns add no callbacks; binding scope
/// and match reachability remain the consumer's responsibility.
pub fn walk_casu_arm_mut<V: HirVisitorMut>(visitor: &mut V, arm: &mut HirMatchArm) {
    for pattern in &mut arm.patterns {
        visitor.visit_pattern_mut(pattern);
    }
    visitor.visit_expr_mut(&mut arm.body);
}

/// Visit mutable nested patterns and copied definitions in [`walk_pattern`] order.
///
/// All alternatives are visited without deduplication. Optional type-test
/// bindings may be absent; type/candidate metadata and literal values have no
/// recursive hook. Edits are not checked for binding consistency.
pub fn walk_pattern_mut<V: HirVisitorMut>(visitor: &mut V, pattern: &mut HirPattern) {
    match pattern {
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
        HirPattern::Or(alternatives) => {
            for alternative in alternatives {
                visitor.visit_pattern_mut(alternative);
            }
        }
        HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
            if let Some((def_id, name)) = binding {
                visitor.visit_def(*def_id, *name);
            }
        }
        HirPattern::Binding(def_id, name) => visitor.visit_def(*def_id, *name),
        HirPattern::Alias(def_id, name, pattern) => {
            visitor.visit_def(*def_id, *name);
            visitor.visit_pattern_mut(pattern);
        }
        HirPattern::Variant(_, patterns) => {
            for pattern in patterns {
                visitor.visit_pattern_mut(pattern);
            }
        }
    }
}

/// Visit mutable computed/spread keys before the optional mutable value.
///
/// Matches [`walk_object_field`]. Identifier/string keys and absent values add
/// no child callback; this does not rewrite key symbols through an interner.
pub fn walk_object_field_mut<V: HirVisitorMut>(visitor: &mut V, field: &mut HirObjectField) {
    match &mut field.key {
        HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
        HirObjectKey::Computed(expr) | HirObjectKey::Spread(expr) => visitor.visit_expr_mut(expr),
    }
    if let Some(value) = &mut field.value {
        visitor.visit_expr_mut(value);
    }
}

/// Visit mutable chain indices/arguments after the receiver, as in `walk_optional_chain`.
///
/// Keeping member-only chains childless avoids treating interned names as HIR.
fn walk_optional_chain_mut<V: HirVisitorMut>(visitor: &mut V, chain: &mut HirOptionalChainKind) {
    match chain {
        HirOptionalChainKind::Member(_) => {}
        HirOptionalChainKind::Index(index) => visitor.visit_expr_mut(index),
        HirOptionalChainKind::Call(args) => walk_call_args_mut(visitor, args),
    }
}

/// Visit mutable assertion indices/arguments after the receiver, as in `walk_non_null`.
///
/// Value/member-only assertions contain no further expression to rewrite.
fn walk_non_null_mut<V: HirVisitorMut>(visitor: &mut V, chain: &mut HirNonNullKind) {
    match chain {
        HirNonNullKind::Value | HirNonNullKind::Member(_) => {}
        HirNonNullKind::Index(index) => visitor.visit_expr_mut(index),
        HirNonNullKind::Call(args) => walk_call_args_mut(visitor, args),
    }
}

/// Visit mutable argument expressions without expanding spread or default arguments.
///
/// Matches `walk_call_args`; names and access markers remain call-site metadata.
fn walk_call_args_mut<V: HirVisitorMut>(visitor: &mut V, args: &mut [HirCallArg]) {
    for arg in args {
        visitor.visit_expr_mut(&mut arg.expr);
    }
}

#[cfg(test)]
#[path = "visit_test.rs"]
mod tests;
