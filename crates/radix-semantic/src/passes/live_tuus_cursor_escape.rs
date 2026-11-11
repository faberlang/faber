//! Context-sensitive admission of directly recognized live `tuus` cursors.
//!
//! After typechecking, `analyze` reads HIR with its matching resolver, type
//! arena, and interner. The `live_tuus_cursor` queries recognize canonical
//! `tuus<T>.cursor()` calls and collect directly initialized local `DefId`s;
//! this module checks their uses, not cursor construction or runtime validity.
//! The provenance map is module-wide and transient, not a lexical liveness or
//! transitive alias analysis. Missing builtin/type facts can prevent recognition,
//! so this pass does not replace typecheck or certify arbitrary wrapped values.
//!
//! Direct calls are admitted in local-initializer and `Itera` source contexts;
//! bound cursor paths are admitted only in the latter. Other recognized uses
//! accumulate `TypeMismatch` errors with context-specific issue arguments.
//! Assignment checks may add whole-expression errors as well as child errors;
//! findings are not deduplicated. The coordinator accumulates these refusals
//! before linting and output qualification. Inputs remain unchanged, no side
//! table is exported, and no files, processes, or runtime cursors are created.

use crate::live_tuus_cursor::{collect_live_tuus_cursor_locals, tuus_cursor_method_payload};
use crate::{Resolver, SemanticError, SemanticErrorKind, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirConversioTarget, HirExpression, HirExpressionKind,
    HirLocal, HirModule, HirObjectField, HirStatement, HirStatementKind,
};
use radix_lexer::Interner;

const ISSUE_CALL_ARG: &str = "live_tuus_cursor_call_arg";
const ISSUE_RETURN: &str = "live_tuus_cursor_return";
const ISSUE_STRUCT: &str = "live_tuus_cursor_struct";
const ISSUE_REASSIGN: &str = "live_tuus_cursor_reassign";
const ISSUE_COPY: &str = "live_tuus_cursor_copy";
const ISSUE_CONVERSION: &str = "live_tuus_cursor_conversio";
const ISSUE_DIRECT_INITIALIZER: &str = "live_tuus_cursor_direct_initializer";
const ISSUE_VALUE: &str = "live_tuus_cursor_value";

/// Reject unsupported uses of direct `tuus.cursor()` calls and their bound locals.
///
/// All inputs must describe one lowered/typechecked module with valid IDs and
/// canonical method spellings. Recognition uses the resolver's builtin `tuus`
/// identity and the receiver's exact applied type shape; aliases/access wrappers
/// are not normalized by the provenance query. A missing builtin disables direct
/// recognition and yields no collected cursor locals, not an analysis error.
///
/// The check is structural, including unreachable subtrees. Context overrides
/// distinguish local initialization, iteration sources, calls, returns, stores,
/// aggregate elements, and conversion sources; default walker descent inherits
/// the current context rather than establishing a general dataflow proof.
/// `Ok(())` means no recognized use was refused, not that typing or all possible
/// cursor-escape analyses succeeded. No input or persistent provenance table is changed.
///
/// # Errors
///
/// Returns all accumulated `TypeMismatch` findings for recognized unsupported
/// contexts, copying/reassigning bound cursors, and storing cursors in aggregates.
/// Each carries a `live_tuus_cursor_*` issue and offending span; overlapping or
/// duplicate findings can occur when both a store and its children are checked.
///
/// # Panics
///
/// Panics if a traversed type ID or resolved method symbol is out of bounds.
pub fn analyze(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    let tuus_def_id = crate::builtins::frame_types::tuus_def_id(resolver);
    let live_locals = collect_live_tuus_cursor_locals(
        hir,
        tuus_def_id,
        &|symbol| interner.resolve(symbol),
        types,
    );

    let mut checker = LiveTuusCursorEscapeChecker {
        tuus_def_id,
        live_locals,
        interner,
        types,
        errors: Vec::new(),
        context_stack: vec![EscapeContext::Value],
    };
    checker.visit_program(hir);
    if checker.errors.is_empty() {
        Ok(())
    } else {
        Err(checker.errors)
    }
}

/// Provenance and inherited use context for one read-only module traversal.
struct LiveTuusCursorEscapeChecker<'a> {
    /// Registered builtin identity; `None` disables direct-call recognition.
    tuus_def_id: Option<DefId>,
    /// Direct local bindings mapped to payload types, not cursor wrapper types.
    /// Only key membership is needed by this checker; the map does not expire.
    live_locals: FxHashMap<DefId, TypeId>,
    interner: &'a Interner,
    types: &'a TypeTable,
    errors: Vec<SemanticError>,
    /// Innermost override wins; traversal starts with ordinary value context.
    context_stack: Vec<EscapeContext>,
}

impl LiveTuusCursorEscapeChecker<'_> {
    /// Resolve canonical method identity with the input module's interner.
    fn resolve_symbol(&self, symbol: radix_lexer::Symbol) -> &str {
        self.interner.resolve(symbol)
    }

    /// Treat an empty stack defensively as a value use, which grants no exception.
    fn current_context(&self) -> EscapeContext {
        *self.context_stack.last().unwrap_or(&EscapeContext::Value)
    }

    fn push_context(&mut self, context: EscapeContext) {
        self.context_stack.push(context);
    }

    fn pop_context(&mut self) {
        self.context_stack.pop();
    }

    /// Restore the enclosing context after a child traversal on normal return.
    fn with_context<F>(&mut self, context: EscapeContext, visit: F)
    where
        F: FnOnce(&mut Self),
    {
        self.push_context(context);
        visit(self);
        self.pop_context();
    }

    /// Reuse the shared exact-shape recognizer rather than matching spelling alone.
    fn is_tuus_cursor_method(&self, expr: &HirExpression) -> bool {
        tuus_cursor_method_payload(
            expr,
            self.tuus_def_id,
            |symbol| self.resolve_symbol(symbol),
            self.types,
        )
        .is_some()
    }

    /// Only a direct path into the precollected map is a bound-cursor match.
    fn is_live_local_path(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Path(def_id) = &expr.kind else {
            return false;
        };
        self.live_locals.contains_key(def_id)
    }

    /// Check the inherited use before descending, without pruning rejected subtrees.
    fn check_expr_escape(&mut self, expr: &HirExpression) {
        let context = self.current_context();

        if self.is_tuus_cursor_method(expr) {
            if !matches!(
                context,
                EscapeContext::LocalInit | EscapeContext::IteraSource
            ) {
                self.error(Self::issue_for_tuus_cursor_escape(context), expr.span);
            }
            return;
        }

        if self.is_live_local_path(expr) && !matches!(context, EscapeContext::IteraSource) {
            self.error(Self::issue_for_bound_cursor_escape(context), expr.span);
        }
    }

    /// Unclassified direct-call uses get the direct-initializer refusal identity.
    fn issue_for_tuus_cursor_escape(context: EscapeContext) -> &'static str {
        match context {
            EscapeContext::CallArg => ISSUE_CALL_ARG,
            EscapeContext::Return => ISSUE_RETURN,
            EscapeContext::StructField => ISSUE_STRUCT,
            EscapeContext::Conversio => ISSUE_CONVERSION,
            _ => ISSUE_DIRECT_INITIALIZER,
        }
    }

    /// Bound paths distinguish copying/storage contexts from ordinary value extraction.
    fn issue_for_bound_cursor_escape(context: EscapeContext) -> &'static str {
        match context {
            EscapeContext::CallArg => ISSUE_CALL_ARG,
            EscapeContext::Return => ISSUE_RETURN,
            EscapeContext::StructField | EscapeContext::AggregateElement => ISSUE_STRUCT,
            EscapeContext::Conversio => ISSUE_CONVERSION,
            EscapeContext::AssignTarget => ISSUE_REASSIGN,
            _ => ISSUE_VALUE,
        }
    }

    /// Keep one structured finding per witness; callers may receive overlapping spans.
    fn error(&mut self, issue: &str, span: radix_lexer::Span) {
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::TypeMismatch, span)
                .with_arg("issue", issue),
        );
    }
}

impl HirVisitor for LiveTuusCursorEscapeChecker<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            self.visit_stmt(stmt);
        }
        // A block tail yields a value even when its enclosing expression was
        // an iteration source or initializer; do not inherit that exception.
        if let Some(expr) = &block.expr {
            self.with_context(EscapeContext::Value, |checker| checker.visit_expr(expr));
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => self.visit_local(local),
            HirStatementKind::Expr(expr) => {
                self.with_context(EscapeContext::Stmt, |checker| checker.visit_expr(expr));
            }
            HirStatementKind::Redde(expr) => {
                if let Some(value) = expr {
                    self.with_context(EscapeContext::Return, |checker| checker.visit_expr(value));
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_local(&mut self, local: &HirLocal) {
        // Binding a cursor path is a copy, not a new direct cursor constructor.
        // Continue checking so the unsupported value use also remains visible.
        if let Some(init) = &local.init {
            if self.is_live_local_path(init) {
                self.error(ISSUE_COPY, init.span);
            }
            self.with_context(EscapeContext::LocalInit, |checker| checker.visit_expr(init));
        }
    }

    fn visit_object_field(&mut self, field: &HirObjectField) {
        if let Some(value) = &field.value {
            self.with_context(EscapeContext::StructField, |checker| {
                checker.visit_expr(value);
            });
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.check_expr_escape(expr);

        match &expr.kind {
            HirExpressionKind::Assign(target, value) => {
                if self.is_live_local_path(target) {
                    self.error(ISSUE_REASSIGN, expr.span);
                }
                if self.is_live_local_path(value) || self.is_tuus_cursor_method(value) {
                    if matches!(target.kind, HirExpressionKind::Path(_))
                        && !self.is_live_local_path(target)
                    {
                        self.error(ISSUE_COPY, expr.span);
                    } else if !matches!(target.kind, HirExpressionKind::Path(_)) {
                        self.error(ISSUE_STRUCT, expr.span);
                    }
                }
                self.with_context(EscapeContext::AssignTarget, |checker| {
                    checker.visit_expr(target);
                });
                self.with_context(EscapeContext::Value, |checker| checker.visit_expr(value));
            }
            // `↤` stores through the target place like ordinary assignment: a
            // live-cursor destination is a reassignment, and a live-cursor or
            // `tuus.cursor()` source copied into a non-path place is an escape.
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                ..
            } => {
                if self.is_live_local_path(target) {
                    self.error(ISSUE_REASSIGN, expr.span);
                }
                if self.is_live_local_path(source) || self.is_tuus_cursor_method(source) {
                    if matches!(target.kind, HirExpressionKind::Path(_))
                        && !self.is_live_local_path(target)
                    {
                        self.error(ISSUE_COPY, expr.span);
                    } else if !matches!(target.kind, HirExpressionKind::Path(_)) {
                        self.error(ISSUE_STRUCT, expr.span);
                    }
                }
                self.with_context(EscapeContext::AssignTarget, |checker| {
                    checker.visit_expr(target);
                });
                self.with_context(EscapeContext::Value, |checker| checker.visit_expr(source));
                if let Some(recovery) = recovery {
                    self.with_context(EscapeContext::Value, |checker| checker.visit_expr(recovery));
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.visit_expr(callee);
                for arg in args {
                    self.with_context(EscapeContext::CallArg, |checker| {
                        checker.visit_expr(&arg.expr);
                    });
                }
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.visit_expr(receiver);
                for arg in args {
                    self.with_context(EscapeContext::CallArg, |checker| {
                        checker.visit_expr(&arg.expr);
                    });
                }
            }
            HirExpressionKind::Itera {
                binding: def_id,
                binding_name: name,
                iter,
                body: block,
                ..
            } => {
                self.visit_def(*def_id, *name);
                // The exception belongs to the source, never the loop body.
                self.with_context(EscapeContext::IteraSource, |checker| {
                    checker.visit_expr(iter);
                });
                self.visit_block(block);
            }
            HirExpressionKind::Conversio {
                source,
                target,
                recovery,
                ..
            } => {
                self.with_context(EscapeContext::Conversio, |checker| {
                    checker.visit_expr(source);
                });
                if let HirConversioTarget::Intervallum(operand) = target {
                    self.visit_expr(operand);
                }
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, value) in fields {
                    self.with_context(EscapeContext::StructField, |checker| {
                        checker.visit_expr(value);
                    });
                }
            }
            HirExpressionKind::Verte {
                source, entries, ..
            } => {
                self.visit_expr(source);
                if let Some(entries) = entries {
                    for field in entries {
                        self.visit_object_field(field);
                    }
                }
            }
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    match element {
                        HirArrayElement::Expr(element) | HirArrayElement::Spread(element) => {
                            self.with_context(EscapeContext::AggregateElement, |checker| {
                                checker.visit_expr(element);
                            });
                        }
                        HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for element in elements {
                    self.with_context(EscapeContext::AggregateElement, |checker| {
                        checker.visit_expr(element);
                    });
                }
            }
            HirExpressionKind::Scribe(_, elements) | HirExpressionKind::Scriptum(_, elements) => {
                let child_context = match self.current_context() {
                    EscapeContext::Stmt => EscapeContext::Stmt,
                    _ => EscapeContext::Value,
                };
                for element in elements {
                    self.with_context(child_context, |checker| checker.visit_expr(element));
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Use categories select diagnostics and the two explicit admission exceptions.
/// Default walker branches inherit the current category; this is not a CFG state.
#[derive(Clone, Copy)]
enum EscapeContext {
    /// Ordinary value use, including block tails and store right-hand sides.
    Value,
    /// An expression evaluated for effect; it grants no cursor-use exception.
    Stmt,
    /// The operand of an ordinary `Redde` statement.
    Return,
    /// A value argument to a function or method call, excluding its receiver.
    CallArg,
    /// A store destination; bound cursor names cannot be reassigned.
    AssignTarget,
    /// An explicitly initialized struct or conversion-object field.
    StructField,
    /// The source operand of an explicit conversion.
    Conversio,
    /// The source of an `Itera` expression; iteration-kind validity belongs to typing.
    IteraSource,
    /// A local initializer, where a direct cursor call is allowed but a bound path is not.
    LocalInit,
    /// Array/tuple elements, including spreads, that would embed a cursor value.
    AggregateElement,
}
