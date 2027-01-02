//! Executable-statement normalization from resolved syntax to pre-typecheck HIR.
//!
//! This module owns statement dispatch, declaration fan-out, and the structured
//! control-flow shapes used by `passes/typecheck`. Expression, pattern, type,
//! compile-time-initializer, and item lowering live in the sibling `expr`,
//! `pattern`, `types`, `insere`, and `decl` modules. Program partitioning,
//! lexical blocks, trivia attachment, and the shared [`Lowerer`] live in `super`.
//!
//! Inputs are `radix_syntax` statements and a lowerer borrowing the resolver,
//! type table, and interner from the same front-end run. Item identities must
//! already be resolved; local lookup uses the lowerer's scope stack first.
//! Callers must open a local scope before lowering declarations: binding with
//! no open scope does nothing. `lower_stmt` returns one `HirStatement`, whereas
//! `lower_stmt_expanded` returns an ordered run for destructuring and `ex`.
//! Such a run can be empty; callers retain responsibility for attaching trivia
//! to its first statement or diagnosing a comment without an owner.
//!
//! New HIR nodes and synthetic bindings use the lowerer's separate `HirId` and
//! `DefId` counters. Synthesized expressions here have `ty: None`; authored
//! local annotations are lowered into the shared type table, not inferred.
//! Besides scopes and diagnostics, lowering updates presentation witnesses,
//! resolver tuple-label rows, annotated-local types, list-element labels, and
//! the set of locals admissible in type extents. Presentation records refer
//! to this run's node and definition IDs and must travel with its HIR.
//!
//! Spans explicitly supplied by syntax are retained. Other synthesized spans
//! and unlocated diagnostics use `current_span`: `lower_stmt` sets it on entry,
//! expansion-only paths may inherit it, and nested lowering may change it.
//! These entry points do not restore the previous span or roll back bindings,
//! allocated IDs, side-table entries, or diagnostics after a lowering error.
//!
//! Most flow is expression-shaped (`Si`, loops, `Discerne`, and `Handled`);
//! returns, loop transfers, postfix mutations, and `Custodi` have statement
//! kinds. Unsupported forms usually add a named `LowerError` and a recovery
//! node; some paths retain partial patterns or return no statements instead.
//! A recovery tree is not proof of successful analysis. The coordinator in
//! `crate::analyze_with_cli` stops before typecheck on lowering errors; type
//! compatibility, exhaustiveness, effects, and target legality belong later.
//! This phase only constructs data and collects diagnostics: it performs no
//! file access, launches no processes, and executes none of the represented
//! printing, throwing, awaiting, or compile-time operations.

use super::{BodyFrame, HirBlock, HirExpression, HirStatement, HirStatementKind, Lowerer, pattern};
use crate::SemanticErrorKind;
use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_hir::{HirExpressionKind, HirLiteral, HirMatchArm, HirPattern};
use radix_lexer::Span;
use radix_syntax::{Stmt, StmtKind};

/// Borrowed `apud` coordinate input for [`IteraLowerInput`].
pub(super) enum IteraApudInput<'a> {
    /// Data traversal head (`itera`), admitting optional `axis: pos` labels.
    Labeled(&'a [Vec<radix_syntax::CoordinateBinding>]),
    /// Carried reduction head, positional identifiers only.
    Unlabeled(&'a [Vec<radix_syntax::Ident>]),
}

impl<'a> IteraApudInput<'a> {
    fn first_labeled(&self) -> Vec<(Option<&'a radix_syntax::Ident>, &'a radix_syntax::Ident)> {
        match self {
            Self::Labeled(groups) => groups
                .first()
                .into_iter()
                .flatten()
                .map(|item| (item.label.as_ref(), &item.binding))
                .collect(),
            Self::Unlabeled(groups) => groups
                .first()
                .into_iter()
                .flatten()
                .map(|ident| (None, ident))
                .collect(),
        }
    }

    fn all_bindings(&self) -> Vec<(Option<&'a radix_syntax::Ident>, &'a radix_syntax::Ident)> {
        match self {
            Self::Labeled(groups) => groups
                .iter()
                .flatten()
                .map(|item| (item.label.as_ref(), &item.binding))
                .collect(),
            Self::Unlabeled(groups) => groups.iter().flatten().map(|ident| (None, ident)).collect(),
        }
    }
}

/// Borrowed iteration head and body shared by `itera` statements and carried reductions.
pub(super) struct IteraLowerInput<'a> {
    pub clauses: &'a [radix_syntax::ForClause],
    pub bindings: &'a [Vec<radix_syntax::BindingPattern>],
    pub conversions: &'a [Vec<Option<radix_syntax::ConversionTail>>],
    pub apud: IteraApudInput<'a>,
    pub filum: Option<&'a radix_syntax::Ident>,
    pub mutability: radix_syntax::AstMutability,
    pub guard: Option<&'a radix_syntax::ForGuard>,
    pub filters: &'a [radix_syntax::Expr],
    pub body: IteraBodyRef<'a>,
    pub catch: Option<&'a radix_syntax::CatchClause>,
    /// Present only when lowering a carried reduction head: `(carry_def_id, carry_name)`.
    pub carried: Option<(radix_hir::DefId, radix_lexer::Symbol)>,
}

/// Borrowed body surface for [`IteraLowerInput`].
pub(super) enum IteraBodyRef<'a> {
    IfBody(&'a radix_syntax::IfBody),
    Block(&'a radix_syntax::BlockStmt),
}

/// Allocate an untyped `Error` expression at `span` without emitting a diagnostic.
///
/// Callers normally record the reason separately. The node fills a required
/// expression slot so construction can continue; it does not certify that an
/// error was reported, and must not be treated as executable fallback code.
fn error_expr(lowerer: &mut Lowerer, span: Span) -> HirExpression {
    HirExpression {
        id: lowerer.next_hir_id(),
        kind: HirExpressionKind::Error,
        ty: None,
        span,
    }
}

/// Source span of a binding pattern for diagnostics.
fn binding_pattern_span(pattern: &radix_syntax::BindingPattern) -> Span {
    match pattern {
        radix_syntax::BindingPattern::Ident(ident) => ident.span,
        radix_syntax::BindingPattern::Wildcard(span)
        | radix_syntax::BindingPattern::NameHole(span)
        | radix_syntax::BindingPattern::Array { span, .. }
        | radix_syntax::BindingPattern::Object { span, .. } => *span,
    }
}

/// Extract position-aligned tuple labels from a direct `lista<iuncta<...>>` annotation.
///
/// Recognition uses canonical spellings and does not resolve aliases or qualified
/// types. Outer `None` means the annotation did not have that shape; an inner
/// `None` is an unlabeled tuple position. `Some` can contain an empty or entirely
/// unlabeled vector. Annotation symbols must belong to `interner`.
fn list_element_labels(
    ty: &radix_syntax::TypeExpr,
    interner: &radix_lexer::Interner,
) -> Option<Vec<Option<radix_lexer::Symbol>>> {
    let radix_syntax::TypeExprKind::Named(_, params) = &ty.kind else {
        return None;
    };
    if ty.builtin_head != Some(radix_syntax::SyntaxBuiltinTypeHead::List) || params.len() != 1 {
        return None;
    }
    let radix_syntax::GenericArgExpr::Type(element) = &params[0] else {
        return None;
    };
    crate::tuple_labels::from_type_expr(element, interner)
}

/// Whether any binder inside `pattern` — element, field, alias, or rest —
/// names `name`. Used to keep the synthesized loop-element local of a pattern
/// binder from shadowing a name the authored pattern itself binds.
fn binding_pattern_has_name(
    pattern: &radix_syntax::BindingPattern,
    name: radix_lexer::Symbol,
) -> bool {
    match pattern {
        radix_syntax::BindingPattern::Ident(ident) => ident.name == name,
        radix_syntax::BindingPattern::Wildcard(_) | radix_syntax::BindingPattern::NameHole(_) => {
            false
        }
        radix_syntax::BindingPattern::Array {
            elements, is_rest, ..
        } => {
            elements
                .iter()
                .any(|element| binding_pattern_has_name(element, name))
                || is_rest.as_ref().is_some_and(|rest| rest.name == name)
        }
        radix_syntax::BindingPattern::Object {
            fields, is_rest, ..
        } => {
            fields
                .iter()
                .any(|field| field.alias.as_ref().unwrap_or(&field.name).name == name)
                || is_rest.as_ref().is_some_and(|rest| rest.name == name)
        }
    }
}

/// Lower one resolved executable statement into exactly one HIR statement.
///
/// `stmt` must use the lowerer's interner and resolver context. A caller that
/// wants bindings to remain visible must already have opened their local scope.
/// This entry point allocates the statement ID and captures `stmt.span` before
/// lowering children; child lowering may leave a different `current_span` behind.
/// It mutates scopes, arenas, diagnostics, and presentation as described above,
/// but does not attach the source statement's leading trivia.
///
/// Use [`lower_stmt_expanded`] for array/object declarations and `ex`: those
/// forms cannot be represented by this one-statement interface. Local `ty: None`
/// means no explicit annotation; `init: None` preserves an absent initializer.
/// Synthesized expression types remain unset for typechecking.
///
/// # Errors
/// Structural failures are accumulated as `LowerError`s on `lowerer`, not
/// returned as a `Result`. Missed expansions and unhandled statement kinds yield
/// an error expression; delegated helpers can retain partially lowered shapes.
/// An empty `custodi` also yields an error expression, but adds no diagnostic.
/// Type compatibility and control-transfer legality are not established here.
///
/// # Panics
/// Assumes parser-established structure. In particular, an `itera` routed to
/// single-source lowering must have a source: a manually constructed tree with
/// none panics when that helper indexes it. Symbols must be valid for the shared
/// interner; invalid symbol indices can also panic in delegated lowering.
pub fn lower_stmt(lowerer: &mut Lowerer, stmt: &Stmt) -> HirStatement {
    let id = lowerer.next_hir_id();
    let span = stmt.span;
    lowerer.current_span = span;

    let kind = match &stmt.kind {
        StmtKind::Var(decl) => lowerer.lower_var_stmt(decl),
        StmtKind::SizeDecl(decl) => {
            let def_id = lowerer.next_def_id();
            if decl.is_static {
                lowerer
                    .presentation
                    .decls
                    .mark(def_id, radix_hir::HirDefMarkKind::CompileTimeLocal);
            }
            if lowerer.interner.resolve(decl.name.name) != "?" {
                lowerer.bind_local(decl.name.name, def_id);
            }
            // Declared sizes are already size terms. Unlike ordinary scalar
            // values, they do not need an explicit lift in annotation extents.
            lowerer.figura_extent_admissible_locals.insert(def_id);
            lowerer.size_witness_locals.insert(def_id);
            let init = if decl.is_static {
                lowerer.lower_compile_time_initializer(&decl.init)
            } else {
                lowerer.lower_expr(&decl.init)
            };
            // A size witness is write-once, so a literal initializer fixes the
            // snapshot whether the declaration is `const size` or `let size`.
            if let radix_syntax::ExprKind::Literal(
                radix_syntax::Literal::Int(value) | radix_syntax::Literal::IntText { value, .. },
            ) = &decl.init.kind
            {
                lowerer.record_local_static_size(decl.name.name, *value);
            }
            HirStatementKind::Local(radix_hir::HirLocal {
                def_id,
                name: decl.name.name,
                ty: None,
                init: Some(init),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: if decl.is_static {
                    radix_hir::HirLocalSize::Static
                } else {
                    radix_hir::HirLocalSize::Runtime
                },
            })
        }
        StmtKind::Expr(expr) => lowerer.lower_expr_stmt(expr),
        StmtKind::IncDec(inc_dec) => lowerer.lower_inc_dec_stmt(inc_dec),
        StmtKind::If(if_stmt) => lowerer.lower_si(if_stmt),
        StmtKind::For(iter_stmt) => lowerer.lower_itera(iter_stmt),
        StmtKind::Guard(custodi_stmt) => lowerer.lower_custodi(custodi_stmt),
        StmtKind::Do(fac_stmt) => lowerer.lower_fac(fac_stmt),
        StmtKind::Return(ret) => lowerer.lower_redde(ret),
        StmtKind::ReturnThread(ret) => {
            let value = ret.value.as_deref().map(|value| lowerer.lower_expr(value));
            HirStatementKind::ReturnThread(value)
        }
        StmtKind::Break(rumpe) => lowerer.lower_rumpe(rumpe),
        StmtKind::Continue(perge) => lowerer.lower_perge(perge),
        StmtKind::Throw(iace_stmt) => lowerer.lower_iace(iace_stmt),
        StmtKind::Panic(mori_stmt) => lowerer.lower_mori(mori_stmt),
        StmtKind::Pass(_) => HirStatementKind::Pass,
        StmtKind::Stop => lowerer.lower_siste(span),
        // `reddet f` returns the awaited future; `exspecta f` awaits it to
        // completion and discards the value, so it stays a plain expression.
        StmtKind::ReturnAwait(stmt) => {
            let future = lowerer.lower_expr(&stmt.future);
            HirStatementKind::Return(Some(HirExpression {
                id: lowerer.next_hir_id(),
                kind: HirExpressionKind::ReturnAwait(Box::new(future)),
                ty: None,
                span,
            }))
        }
        StmtKind::AwaitDiscard(stmt) => {
            let future = lowerer.lower_expr(&stmt.future);
            HirStatementKind::Expr(HirExpression {
                id: lowerer.next_hir_id(),
                kind: HirExpressionKind::Await(Box::new(future)),
                ty: None,
                span,
            })
        }
        StmtKind::Assert(adfirma_stmt) => lowerer.lower_adfirma(adfirma_stmt),
        StmtKind::Require(require_stmt) => lowerer.lower_require(require_stmt),
        StmtKind::Reject(reject_stmt) => lowerer.lower_reject(reject_stmt),
        StmtKind::Output(scribe_stmt) => lowerer.lower_scribe(scribe_stmt),
        StmtKind::Entry(incipit_stmt) => lowerer.lower_incipit_stmt(incipit_stmt),
        StmtKind::Extract(ex_stmt) => lowerer.lower_ex(ex_stmt),
        StmtKind::Switch(elige_stmt) => lowerer.lower_elige(elige_stmt),
        StmtKind::Match(discerne_stmt) => lowerer.lower_discerne(discerne_stmt),
        // A braced statement sequence keeps block shape in HIR: it lowers as
        // a scoped block expression instead of splicing its statements.
        StmtKind::Block(block) => {
            let block = lowerer.lower_block(block);
            HirStatementKind::Expr(HirExpression {
                id: lowerer.next_hir_id(),
                kind: HirExpressionKind::Block(block),
                ty: None,
                span,
            })
        }
        // Item-shaped statements that reached executable lowering, and
        // statement kinds this pass does not cover: refuse rather than guess
        // a shape for them.
        _ => {
            lowerer.error(radix_diagnostics::DiagnosticId::UnhandledStatementKind);
            HirStatementKind::Expr(error_expr(lowerer, span))
        }
    };

    HirStatement { id, kind, span }
}

/// Lower a statement into the ordered HIR run that replaces it in a block.
///
/// Array/object declarations and `ex` expand into subject temporaries and
/// projection locals; every other kind is forwarded to [`lower_stmt`]. Preserve
/// this order: a hoisted initializer must precede the locals that read it. Names
/// are entered into the currently open scope, without a new scope around the run.
/// Companion arenas, symbols, and syntax must satisfy `lower_stmt`'s contract.
///
/// No trivia is attached here. Block and single-statement-body callers pass the
/// whole run to `attach_stmt_trivia`, which attaches leading trivia to its first
/// statement or diagnoses an ownerless comment. Empty output is not an error
/// indicator: a missing destructuring initializer diagnoses and returns empty,
/// but an empty object pattern or extraction over an unhoisted place can also
/// produce no statements without a lowering diagnostic.
///
/// # Errors
/// Diagnostics accumulate on `lowerer`; failures do not undo earlier mutations.
/// Expansion-only paths do not set `current_span` to `stmt.span`, so helpers
/// without an explicit diagnostic span use the inherited fallback span.
///
/// # Panics
/// Forwarded statements have the same parser-shape and interner requirements
/// as `lower_stmt`, including its nonempty single-source `itera` requirement.
pub fn lower_stmt_expanded(lowerer: &mut Lowerer, stmt: &Stmt) -> Vec<HirStatement> {
    match &stmt.kind {
        StmtKind::Var(decl)
            if matches!(&decl.binding, radix_syntax::BindingPattern::Array { .. }) =>
        {
            lowerer.lower_array_destructure_stmt(decl)
        }
        StmtKind::Var(decl)
            if matches!(&decl.binding, radix_syntax::BindingPattern::Object { .. }) =>
        {
            lowerer.lower_object_destructure_stmt(decl)
        }
        StmtKind::Extract(stmt) => lowerer.lower_ex_stmt(stmt),
        StmtKind::YieldAwait(stmt) => lowerer.lower_yield_await_stmt(stmt),
        _ => vec![lower_stmt(lowerer, stmt)],
    }
}

/// Collect root-to-leaf symbols from a nested member expression
/// (`a.b.c` becomes `[a, b, c]`). Returns `None` when the root is not an
/// identifier or an intermediate object is not another plain member access;
/// calls, indexing, and optional-chain nodes are not accepted as variant paths.
/// This only recognizes syntax: it does not resolve or validate qualifiers.
fn member_segments(member: &radix_syntax::MemberExpr) -> Option<Vec<radix_lexer::Symbol>> {
    let mut segments = Vec::new();
    segments.push(member.member.name);
    let mut object = member.object.as_ref();
    loop {
        match &object.kind {
            radix_syntax::ExprKind::Ident(ident) => {
                segments.push(ident.name);
                break;
            }
            radix_syntax::ExprKind::Member(inner) => {
                segments.push(inner.member.name);
                object = inner.object.as_ref();
            }
            _ => return None,
        }
    }
    segments.reverse();
    Some(segments)
}

impl Lowerer<'_> {
    /// Expand an array-pattern declaration. The initializer is required: a
    /// missing one records `array_destructuring_initializer` and yields no
    /// statements. The await flag is forwarded to the subject hoist.
    fn lower_array_destructure_stmt(&mut self, decl: &radix_syntax::VarDecl) -> Vec<HirStatement> {
        let Some(init) = &decl.init else {
            self.error(radix_diagnostics::DiagnosticId::ArrayDestructuringInitializer);
            return Vec::new();
        };

        self.lower_array_destructure_pattern(&decl.binding, init, decl.mutability, decl.is_await())
    }

    /// Expand one flat array binding pattern over `init` in authored position order.
    ///
    /// Returns empty without a diagnostic if `pattern` is not an array. Otherwise
    /// identifiers become constant-index reads, holes consume positions without
    /// bindings, and a rest binder calls the reader-pack spelling of `omissa` with
    /// the total authored position count, discharged through the `⊥` empty-tail
    /// default (the generated read carries its own recovery, so no handler is
    /// required). Mutability applies to projection locals; an awaited subject is
    /// hoisted to one immutable await-local first.
    ///
    /// Nested array/object patterns emit `nested_*_destructuring` and are skipped;
    /// other positions still expand. If no statements were produced, a plain
    /// expression statement retains the initializer. In particular, holes-only
    /// patterns use that path unless awaited. `record_destructure` stores
    /// the authored pattern, await flag, and ordered statement IDs for re-emission.
    ///
    /// Also used by `itera` pattern binders with an already-bound synthetic element
    /// as `init` and `is_await: false`; the loop supplies the element each iteration.
    pub(super) fn lower_array_destructure_pattern(
        &mut self,
        pattern: &radix_syntax::BindingPattern,
        init: &radix_syntax::Expr,
        mutability: radix_syntax::AstMutability,
        is_await: bool,
    ) -> Vec<HirStatement> {
        let (elements, rest, span) = match pattern {
            radix_syntax::BindingPattern::Array {
                elements,
                is_rest: rest,
                span,
            } => (elements, rest, *span),
            _ => return Vec::new(),
        };
        let mutable = mutability == radix_syntax::AstMutability::Mutable;
        // A non-awaited holes-only pattern evaluates its initializer once in
        // an expression statement; awaiting still requires a subject local.
        let binds = rest.is_some()
            || elements.iter().any(|element| {
                !matches!(
                    element,
                    radix_syntax::BindingPattern::Wildcard(_)
                        | radix_syntax::BindingPattern::NameHole(_)
                )
            });
        let (mut out, hoisted_subject) = if binds || is_await {
            self.destructure_subject(init, is_await, span)
        } else {
            (Vec::new(), None)
        };
        let hoisted = hoisted_subject.is_some();
        let subject = hoisted_subject.as_ref().unwrap_or(init);
        let mut authored = Vec::with_capacity(elements.len());

        for (idx, pattern) in elements.iter().enumerate() {
            match pattern {
                radix_syntax::BindingPattern::Ident(ident) => {
                    authored.push(Some(ident.name));
                    let def_id = self.next_def_id();
                    self.bind_local(ident.name, def_id);
                    let index_expr = HirExpression {
                        id: self.next_hir_id(),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(idx as u64)),
                        ty: None,
                        span: ident.span,
                    };
                    let init_expr = HirExpression {
                        id: self.next_hir_id(),
                        kind: HirExpressionKind::Index(
                            Box::new(self.lower_expr(subject)),
                            Box::new(index_expr),
                        ),
                        ty: None,
                        span: ident.span,
                    };
                    out.push(self.destructured_local(def_id, ident.name, init_expr, mutable));
                }
                radix_syntax::BindingPattern::Wildcard(_)
                | radix_syntax::BindingPattern::NameHole(_) => authored.push(None),
                radix_syntax::BindingPattern::Array { .. } => {
                    self.error(radix_diagnostics::DiagnosticId::NestedArrayDestructuring);
                }
                radix_syntax::BindingPattern::Object { .. } => {
                    self.error(radix_diagnostics::DiagnosticId::NestedObjectDestructuring);
                }
            }
        }

        // The rest binding is the tail after every authored position (holes
        // included), not the whole subject: `omissa(n)` drops the first `n`.
        if let Some(rest_ident) = rest {
            let def_id = self.next_def_id();
            self.bind_local(rest_ident.name, def_id);
            let count = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Literal(HirLiteral::Int(elements.len() as u64)),
                ty: None,
                span: rest_ident.span,
            };
            let tail_call = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::MethodCall(
                    Box::new(self.lower_expr(subject)),
                    self.intrinsic_surface_symbol("omissa"),
                    Vec::new(),
                    vec![radix_hir::HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: count,
                        span: rest_ident.span,
                    }],
                    None,
                ),
                ty: None,
                span: rest_ident.span,
            };
            // The `omissa` row is failable on the authored `drop` surface, and
            // a pattern binder cannot carry a handler. The generated read
            // discharges its own alternate exit with an empty-tail default: a
            // subject shorter than the authored positions binds the empty tail,
            // which is what the bare op did before the row reported.
            let tail = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::CallDefault {
                    body: Box::new(radix_hir::HirBlock::simple(
                        Vec::new(),
                        Some(Box::new(tail_call)),
                        rest_ident.span,
                    )),
                    default: Box::new(HirExpression {
                        id: self.next_hir_id(),
                        kind: HirExpressionKind::Array(Vec::new()),
                        ty: None,
                        span: rest_ident.span,
                    }),
                    err_ty: None,
                },
                ty: None,
                span: rest_ident.span,
            };
            out.push(self.destructured_local(def_id, rest_ident.name, tail, mutable));
        }

        if out.is_empty() {
            out.push(HirStatement {
                id: self.next_hir_id(),
                kind: HirStatementKind::Expr(self.lower_expr(init)),
                span,
            });
        }

        self.record_destructure(
            &out,
            hoisted,
            radix_hir::HirDestructurePattern::Array {
                elements: authored,
                rest: rest.as_ref().map(|ident| ident.name),
            },
            mutable,
            is_await,
        );
        out
    }

    /// Choose a shared subject for a destructuring or extraction expansion.
    ///
    /// Non-awaited identifiers, `ego`, parentheses around places, and member
    /// chains rooted at places are reused as syntax and lowered again at each
    /// projection. Avoiding a temporary for these reads avoids introducing an
    /// additional owning local. Calls, literals, other computations, and every
    /// awaited initializer instead become one hidden immutable local before any
    /// projection bindings are installed, so their computation appears only once.
    ///
    /// Returns `(empty, None)` for a reusable place: the caller must read `init`.
    /// Otherwise returns one subject-local statement and `Some` synthetic syntax
    /// naming it; the caller must emit that statement before using the replacement.
    /// The hidden local carries `is_await`; projection locals must not await again.
    /// Its generated name uses its synthetic `DefId`, without a collision lookup.
    fn destructure_subject(
        &mut self,
        init: &radix_syntax::Expr,
        is_await: bool,
        span: Span,
    ) -> (Vec<HirStatement>, Option<radix_syntax::Expr>) {
        if !is_await && is_pure_place(init) {
            return (Vec::new(), None);
        }
        let def_id = self.next_def_id();
        let name = self.interner.intern(&format!("__destructura_{}", def_id.0));
        let init_expr = self.lower_expr(init);
        self.bind_local(name, def_id);
        let local = HirStatement {
            id: self.next_hir_id(),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id,
                name,
                ty: None,
                init: Some(init_expr),
                mutable: false,
                is_await,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        };
        // The subject is a synthesized identifier node; its parser-local id
        // is a sentinel because no parser ever produced this node.
        let subject = radix_syntax::Expr {
            id: u32::MAX,
            kind: radix_syntax::ExprKind::Ident(radix_syntax::Ident { name, span }),
            span,
        };
        (vec![local], Some(subject))
    }

    /// Expand `cede exspecta future` (operator ruling 2026-12-04) into the
    /// two-statement run the existing await pipeline already owns: one hidden
    /// immutable await local resolves the promise (inheriting the async-context,
    /// promise-type, and failable alternate-exit checks of every await
    /// binding), and a `cede` of that local's path yields the resolved payload.
    /// The yielded path refers directly to the synthetic definition; it must not
    /// enter the authored name lookup scope.
    fn lower_yield_await_stmt(&mut self, stmt: &radix_syntax::YieldAwaitStmt) -> Vec<HirStatement> {
        let span = stmt.span;
        let def_id = self.next_def_id();
        self.presentation
            .decls
            .mark(def_id, radix_hir::HirDefMarkKind::YieldAwait);
        let mut candidate = format!("__yield_await_{}", def_id.0);
        while self.interner.lookup(&candidate).is_some() {
            candidate.push('_');
        }
        let name = self.interner.intern(&candidate);
        let init = self.lower_expr(&stmt.future);
        let local = HirStatement {
            id: self.next_hir_id(),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id,
                name,
                ty: None,
                init: Some(init),
                mutable: false,
                is_await: true,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        };
        let path = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Path(def_id),
            ty: None,
            span: stmt.future.span,
        };
        let yield_expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Yield(Box::new(path)),
            ty: None,
            span,
        };
        let yield_stmt = HirStatement {
            id: self.next_hir_id(),
            kind: HirStatementKind::Expr(yield_expr),
            span,
        };
        vec![local, yield_stmt]
    }

    /// Intern the active reader pack's spelling of a canonical intrinsic name.
    ///
    /// Synthesized method calls must pass through the same spelling resolution
    /// as authored calls during typecheck. With no pack, or no mapping in that
    /// pack, the canonical spelling is interned unchanged. This does not validate
    /// that `canonical` names an intrinsic; callers supply a known catalog name.
    /// The returned symbol belongs to this lowerer's interner.
    pub(super) fn intrinsic_surface_symbol(&mut self, canonical: &str) -> radix_lexer::Symbol {
        let surface = self
            .locale_pack
            .map_or(canonical, |pack| pack.intrinsic_surface(canonical))
            .to_owned();
        self.interner.intern(&surface)
    }

    /// Build one initialized projection local using an already-allocated binding.
    ///
    /// The caller must bind `name` to `def_id` in the intended scope. No annotation
    /// or local-type row is added here; typecheck infers the projection's type.
    /// The statement inherits `init.span`, gets a fresh HIR ID, and is never
    /// awaited: any required await belongs to the subject-local statement.
    fn destructured_local(
        &mut self,
        def_id: radix_hir::DefId,
        name: radix_lexer::Symbol,
        init: HirExpression,
        mutable: bool,
    ) -> HirStatement {
        let span = init.span;
        HirStatement {
            id: self.next_hir_id(),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id,
                name,
                ty: None,
                init: Some(init),
                mutable,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        }
    }

    /// Record an authored destructuring pattern over its ordered replacement run.
    ///
    /// `hoisted` says the first statement is the hidden subject local rather than
    /// a projection. The caller supplies that fact, the original await/mutability
    /// flags, and exactly the contiguous run that re-emission should replace.
    /// This records IDs, not copies of HIR, and validates none of those assumptions.
    /// An empty run is ignored because it provides no statement anchor.
    fn record_destructure(
        &mut self,
        out: &[HirStatement],
        hoisted: bool,
        pattern: radix_hir::HirDestructurePattern,
        mutable: bool,
        is_await: bool,
    ) {
        if out.is_empty() {
            return;
        }
        self.presentation
            .bindings
            .destructures
            .push(radix_hir::HirDestructureBinding {
                stmt_ids: out.iter().map(|stmt| stmt.id).collect(),
                hoisted,
                pattern,
                mutable,
                is_await,
            });
    }

    /// Expand an object-pattern declaration. The initializer is required: a
    /// missing one records `object_destructuring_initializer` and yields no
    /// statements. Like the array path, it forwards the AST's await flag.
    fn lower_object_destructure_stmt(&mut self, decl: &radix_syntax::VarDecl) -> Vec<HirStatement> {
        let Some(init) = &decl.init else {
            self.error(radix_diagnostics::DiagnosticId::ObjectDestructuringInitializer);
            return Vec::new();
        };

        self.lower_object_destructure_pattern(&decl.binding, init, decl.mutability, decl.is_await())
    }

    /// Expand an object binding pattern into field locals and an optional remainder.
    ///
    /// A non-object pattern returns empty without a diagnostic. Tuple labels are
    /// looked up on the original subject before any hoist: a labeled tuple uses
    /// constant indices, an unknown label diagnoses `unknown_tuple_element_label`
    /// and supplies an error initializer, and rest rebuilds a tuple of all unbound
    /// positions (including unlabeled ones). The resulting tuple has no label row.
    ///
    /// Without a tuple-label row, fields use ordinary `Field` reads. Record rest
    /// uses `lower_record_rest_initializer` when the original subject has a known
    /// annotated record type; otherwise it reads the whole subject unchanged.
    /// Field aliases affect binding names, not source field selection. The run is
    /// recorded by `record_destructure` for re-emission; an empty pattern produces
    /// only a hoist if the subject needs one, and no statements otherwise.
    ///
    /// Also used for `itera` object binders over the synthetic loop-element local.
    /// `is_await` is carried by any subject hoist, never by the field projections.
    fn lower_object_destructure_pattern(
        &mut self,
        pattern: &radix_syntax::BindingPattern,
        init: &radix_syntax::Expr,
        mutability: radix_syntax::AstMutability,
        is_await: bool,
    ) -> Vec<HirStatement> {
        let radix_syntax::BindingPattern::Object {
            fields,
            is_rest: rest,
            span,
        } = pattern
        else {
            return Vec::new();
        };

        // `objectPattern` is also the named face of an `iuncta` tuple. The
        // resolver's side table is keyed by the subject binding, so ordinary
        // genus/record destructuring keeps the existing Field lowering path.
        let tuple_labels = self.tuple_labels_for_subject(init);
        let mut bound_positions = tuple_labels
            .as_ref()
            .map(|labels| vec![false; labels.len()]);
        let mutable = mutability == radix_syntax::AstMutability::Mutable;
        let (mut out, hoisted_subject) = self.destructure_subject(init, is_await, *span);
        let hoisted = hoisted_subject.is_some();
        let subject = hoisted_subject.as_ref().unwrap_or(init);

        for field in fields {
            let name = field
                .alias
                .as_ref()
                .map_or(field.name.name, |ident| ident.name);
            let def_id = self.next_def_id();
            self.bind_local(name, def_id);
            let init_expr = if let Some(labels) = tuple_labels.as_ref() {
                if let Some(position) = crate::tuple_labels::position_of(labels, field.name.name) {
                    if let Some(bound) = bound_positions.as_mut() {
                        bound[position] = true;
                    }
                    self.lower_tuple_destructure_index(subject, position, field.name.span)
                } else {
                    self.current_span = field.name.span;
                    self.error(
                        radix_diagnostics::DiagnosticId::SemanticUnknownTupleElementLabel008,
                    );
                    error_expr(self, field.name.span)
                }
            } else {
                HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Field(
                        Box::new(self.lower_expr(subject)),
                        field.name.name,
                    ),
                    ty: None,
                    span: field.name.span,
                }
            };
            out.push(self.destructured_local(def_id, name, init_expr, mutable));
        }

        if let Some(rest_ident) = rest {
            // Tuple rest retains every unbound position, even an unlabeled one;
            // record rest needs a known source type to construct a smaller value.
            let init_expr = if let Some(labels) = tuple_labels.as_ref() {
                let elements = labels
                    .iter()
                    .enumerate()
                    .filter(|(position, _)| {
                        bound_positions
                            .as_ref()
                            .is_none_or(|bound| !bound[*position])
                    })
                    .map(|(position, _)| {
                        self.lower_tuple_destructure_index(subject, position, rest_ident.span)
                    })
                    .collect();
                HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Tuple(elements, None),
                    ty: None,
                    span: rest_ident.span,
                }
            } else {
                self.lower_record_rest_initializer(init, subject, fields, rest_ident.span)
                    .unwrap_or_else(|| self.lower_expr(subject))
            };
            let def_id = self.next_def_id();
            self.bind_local(rest_ident.name, def_id);
            out.push(self.destructured_local(def_id, rest_ident.name, init_expr, mutable));
        }

        self.record_destructure(
            &out,
            hoisted,
            radix_hir::HirDestructurePattern::Object {
                fields: fields
                    .iter()
                    .map(|field| {
                        (
                            field.name.name,
                            field.alias.as_ref().map(|alias| alias.name),
                        )
                    })
                    .collect(),
                rest: rest.as_ref().map(|ident| ident.name),
            },
            mutable,
            is_await,
        );
        out
    }

    /// Build a record-rest constructor from the subject's explicit local or
    /// callable result type. `subject` is the possibly hoisted expression used
    /// for reads, so a call is evaluated once. Aliases and applied classes are
    /// peeled to their underlying nominal shape; generic class field types are
    /// substituted with the applied type arguments.
    ///
    /// On success, source field names listed in `fields` are excluded regardless
    /// of alias names. Remaining nominal fields retain declaration order and
    /// are initialized by projections in an untyped `Verte` node.
    /// Even an empty remainder constructs an empty record rather than asking the
    /// caller to fall back to the whole subject. Field visibility is checked by
    /// the ordinary typechecker on each synthesized projection.
    fn lower_record_rest_initializer(
        &mut self,
        initializer: &radix_syntax::Expr,
        subject: &radix_syntax::Expr,
        fields: &[radix_syntax::ExtractField],
        span: Span,
    ) -> Option<HirExpression> {
        let source_ty = self.destructure_source_type(initializer)?;
        let mut remaining = self.destructure_source_fields(source_ty)?;
        let excluded: Vec<_> = fields.iter().map(|field| field.name.name).collect();
        remaining.retain(|(name, _)| !excluded.contains(name));
        let target = self.types.record(remaining.iter().copied());
        let mut entries = Vec::with_capacity(remaining.len());
        for (name, _) in remaining {
            let value = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Field(Box::new(self.lower_expr(subject)), name),
                ty: None,
                span,
            };
            entries.push(radix_hir::HirObjectField {
                key: radix_hir::HirObjectKey::Ident(name),
                value: Some(value),
            });
        }
        // The conversion node's source is the empty tuple: the projected
        // entries carry every field value of the remainder.
        let source = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Tuple(Vec::new(), None),
            ty: None,
            span,
        };
        Some(HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Ascribe {
                source: Box::new(source),
                target,
                entries: Some(entries),
            },
            ty: None,
            span,
        })
    }

    /// Find a known type for a destructuring subject. Identifier declarations
    /// use their explicit local type; a direct free-function call uses the
    /// resolver's declared return type. Other inferred expression types remain
    /// unavailable at this lowering stage.
    fn destructure_source_type(&self, expr: &radix_syntax::Expr) -> Option<crate::TypeId> {
        match &expr.kind {
            radix_syntax::ExprKind::Ident(ident) => {
                let def = self.lookup_name(ident.name)?;
                self.local_types
                    .get(&def)
                    .copied()
                    .or_else(|| self.resolver.get_symbol(def).and_then(|symbol| symbol.ty))
            }
            radix_syntax::ExprKind::Paren(inner) => self.destructure_source_type(inner),
            radix_syntax::ExprKind::Call(call) => {
                let radix_syntax::ExprKind::Ident(callee) = &call.callee.kind else {
                    return None;
                };
                let def = self.lookup_name(callee.name)?;
                self.destructure_callable_returns
                    .get(&def)
                    .copied()
                    .or_else(|| {
                        let ty = self.resolver.get_symbol(def)?.ty?;
                        match self.types.get(ty) {
                            crate::Type::Func(signature) => Some(signature.ret),
                            _ => None,
                        }
                    })
            }
            _ => None,
        }
    }

    /// Resolve the readable field shape carried by a structural record or
    /// nominal class type, including aliases and applied generic classes.
    fn destructure_source_fields(
        &mut self,
        source_ty: crate::TypeId,
    ) -> Option<Vec<(radix_lexer::Symbol, crate::TypeId)>> {
        let mut current = source_ty;
        let mut applied_args = None;
        loop {
            match self.types.get(current).clone() {
                crate::Type::Alias(_, inner) => current = inner,
                crate::Type::Applied(base, args) => {
                    applied_args = Some(args);
                    current = base;
                }
                crate::Type::Record(fields) => {
                    // Structural type identity does not retain construction order.
                    let mut fields: Vec<_> = fields.into_iter().collect();
                    fields.sort_by_key(|(name, _)| name.0);
                    return Some(fields);
                }
                crate::Type::Struct(def_id) => {
                    let shape = self.destructure_struct_shape(def_id)?;
                    let substitutions: handroll::FxHashMap<_, _> = applied_args
                        .unwrap_or_default()
                        .into_iter()
                        .zip(shape.type_params.iter())
                        .filter_map(|(arg, (name, kind))| match (arg, kind) {
                            (
                                radix_types::AppliedArg::Type(ty),
                                radix_syntax::GenericParamKind::Type,
                            ) => Some((*name, ty)),
                            _ => None,
                        })
                        .collect();
                    return Some(
                        shape
                            .fields
                            .into_iter()
                            .map(|(name, ty)| {
                                let ty = if substitutions.is_empty() {
                                    ty
                                } else {
                                    crate::index::substitute_alias_params(
                                        self.types,
                                        ty,
                                        &substitutions,
                                    )
                                };
                                (name, ty)
                            })
                            .collect(),
                    );
                }
                _ => return None,
            }
        }
    }

    /// Read local or imported class field metadata in the current type arena.
    fn destructure_struct_shape(
        &self,
        def_id: radix_hir::DefId,
    ) -> Option<super::DestructureStructShape> {
        if let Some(shape) = self.destructure_struct_shapes.get(&def_id) {
            return Some(shape.clone());
        }
        let (imported_def, fields, _, type_params) = self
            .resolver
            .imported_file_structs()
            .into_iter()
            .find(|(candidate, _, _, _)| *candidate == def_id)?;
        let kinds = self
            .resolver
            .generic_param_kinds(imported_def)
            .unwrap_or_default();
        Some(super::DestructureStructShape {
            fields: fields
                .into_iter()
                .filter(|field| field.modifier != Some(radix_syntax::FieldModifier::Const))
                .map(|field| (field.name, field.ty))
                .collect(),
            type_params: type_params
                .into_iter()
                .enumerate()
                .map(|(index, name)| {
                    (
                        name,
                        kinds
                            .get(index)
                            .copied()
                            .unwrap_or(radix_syntax::GenericParamKind::Type),
                    )
                })
                .collect(),
        })
    }

    /// Clone the position-aligned tuple-label row for a destructuring subject.
    ///
    /// Parentheses are peeled recursively. Binding subjects look up the resolver's
    /// recorded row; direct `iuncta<…>` constructor expressions recover their outer
    /// labels through `crate::tuple_labels::from_tuple_expr`. `None` means no
    /// tuple-label metadata is available, so callers use record-field reads. `Some`
    /// can be empty or all unlabeled. This does not inspect inferred semantic types.
    fn tuple_labels_for_subject(
        &self,
        expr: &radix_syntax::Expr,
    ) -> Option<Vec<Option<radix_lexer::Symbol>>> {
        match &expr.kind {
            radix_syntax::ExprKind::Ident(ident) => self
                .lookup_name(ident.name)
                .and_then(|def_id| self.resolver.tuple_element_labels(def_id))
                .map(ToOwned::to_owned),
            radix_syntax::ExprKind::Paren(inner) => self.tuple_labels_for_subject(inner),
            radix_syntax::ExprKind::Tuple(_) => crate::tuple_labels::from_tuple_expr(expr),
            _ => None,
        }
    }

    /// Lower a tuple destructuring read with the same constant-index HIR shape
    /// used by positional destructuring and `.label` member access.
    fn lower_tuple_destructure_index(
        &mut self,
        init: &radix_syntax::Expr,
        position: usize,
        span: Span,
    ) -> HirExpression {
        let index = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Int(position as u64)),
            ty: None,
            span,
        };
        HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Index(Box::new(self.lower_expr(init)), Box::new(index)),
            ty: None,
            span,
        }
    }

    /// Expand `ex` extraction into source-field locals and an optional remainder record.
    ///
    /// Field order and aliases are preserved. Nominal/record rest uses the same
    /// remaining-field constructor as object-pattern rest when the source type is
    /// known; otherwise it reads the whole source as before. Non-place sources
    /// are hoisted once by `destructure_subject`; places are re-lowered per use.
    /// All resulting bindings have the extraction's mutability and no explicit type.
    /// No destructuring witness is recorded because this is not a binding pattern.
    /// If there are no field/rest binders, only a necessary subject hoist remains.
    fn lower_ex_stmt(&mut self, stmt: &radix_syntax::ExtractStmt) -> Vec<HirStatement> {
        let mut out = Vec::new();
        let mutable = stmt.mutability == radix_syntax::AstMutability::Mutable;
        let (hoisted, hoisted_subject) = self.destructure_subject(&stmt.source, false, stmt.span);
        out.extend(hoisted);
        let subject = hoisted_subject.as_ref().unwrap_or(&stmt.source);

        for field in &stmt.fields {
            let name = field
                .alias
                .as_ref()
                .map_or(field.name.name, |ident| ident.name);
            let def_id = self.next_def_id();
            self.bind_local(name, def_id);
            let init = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Field(Box::new(self.lower_expr(subject)), field.name.name),
                ty: None,
                span: field.name.span,
            };
            out.push(self.destructured_local(def_id, name, init, mutable));
        }

        if let Some(rest) = &stmt.is_rest {
            let init = self
                .lower_record_rest_initializer(&stmt.source, subject, &stmt.fields, rest.span)
                .unwrap_or_else(|| self.lower_expr(subject));
            let def_id = self.next_def_id();
            self.bind_local(rest.name, def_id);
            let local = radix_hir::HirLocal {
                def_id,
                name: rest.name,
                ty: None,
                init: Some(init),
                mutable: stmt.mutability == radix_syntax::AstMutability::Mutable,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            };
            out.push(HirStatement {
                id: self.next_hir_id(),
                kind: HirStatementKind::Local(local),
                span: rest.span,
            });
        }
        out
    }

    /// Lower an identifier or discard declaration after pattern expansion.
    ///
    /// An identifier gets a fresh definition, recorded await-assignment/compile-time
    /// presentation flags, annotation-derived tuple/list labels, and an entry in the
    /// current scope before its annotation and initializer lower. Explicit types
    /// populate `local_types`; absent annotations and initializers stay `None`.
    /// Compile-time identifier initializers enter `lower_compile_time_initializer`,
    /// which tracks embed legality and recognizes whole-initializer `praefixum`.
    ///
    /// A wildcard or name hole creates no local: its initializer becomes an expression statement
    /// and its annotation/mutability/await spelling is stored in a discard witness keyed by that
    /// expression's ID. A missing initializer supplies an error expression without a diagnostic
    /// here. Array/object bindings diagnose missed expansion and also return an error expression.
    fn lower_var_stmt(&mut self, decl: &radix_syntax::VarDecl) -> HirStatementKind {
        match &decl.binding {
            radix_syntax::BindingPattern::Ident(ident) => {
                let def_id = self.next_def_id();
                if matches!(
                    decl.await_form,
                    Some(radix_syntax::AwaitBindingForm::Assignment)
                ) {
                    self.presentation
                        .decls
                        .mark(def_id, radix_hir::HirDefMarkKind::AwaitAssignment);
                }
                if decl.compile_time {
                    self.presentation
                        .decls
                        .mark(def_id, radix_hir::HirDefMarkKind::CompileTimeLocal);
                }
                if let Some(ty) = &decl.ty {
                    crate::tuple_labels::record_from_var_decl(
                        self.resolver,
                        self.interner,
                        def_id,
                        decl,
                    );
                    if let Some(labels) = list_element_labels(ty, self.interner) {
                        self.list_element_labels.insert(def_id, labels);
                    }
                }
                self.bind_local(ident.name, def_id);
                let allow_scalar_copy =
                    decl.ty
                        .as_ref()
                        .is_some_and(|ty| matches!(ty.mode, Some(radix_syntax::TypeMode::Copy)))
                        && decl.init.as_ref().is_some_and(|init| {
                            matches!(init.kind, radix_syntax::ExprKind::Index(_))
                        });
                let ty = decl.ty.as_ref().map(|ty| {
                    let site = radix_hir::HirTypeSite {
                        owner: radix_hir::HirOwnerRef::Def(def_id),
                        slot: radix_hir::HirTypeSlot::Declared,
                    };
                    if allow_scalar_copy {
                        self.lower_authored_local_type(site, ty, true)
                    } else {
                        self.lower_authored_type(site, ty, false, false)
                    }
                });
                if let Some(ty) = ty {
                    self.local_types.insert(def_id, ty);
                }
                // Integer-list annotations permit whole-shape value references;
                // ordinary scalar locals still require a size lift in extents.
                if ty.is_some_and(|ty| radix_types::is_integer_index_vector(self.types, ty)) {
                    self.figura_extent_admissible_locals.insert(def_id);
                }
                let init = decl.init.as_ref().map(|expr| {
                    // Compile-time context admits embeds and a whole-initializer
                    // build-time block; evaluation itself is not done in this pass.
                    if decl.compile_time {
                        self.lower_compile_time_initializer(expr)
                    } else {
                        self.lower_expr(expr)
                    }
                });
                HirStatementKind::Local(radix_hir::HirLocal {
                    def_id,
                    name: ident.name,
                    ty,
                    init,
                    mutable: decl.mutability == radix_syntax::AstMutability::Mutable,
                    is_await: decl.is_await(),
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                })
            }
            radix_syntax::BindingPattern::Wildcard(span)
            | radix_syntax::BindingPattern::NameHole(span) => {
                let init = match decl.init.as_ref() {
                    Some(expr) => self.lower_expr(expr),
                    None => error_expr(self, *span),
                };
                let await_form = match decl.await_form {
                    None => radix_hir::HirDiscardAwait::Sync,
                    Some(radix_syntax::AwaitBindingForm::Assignment) => {
                        radix_hir::HirDiscardAwait::Assignment
                    }
                    Some(radix_syntax::AwaitBindingForm::Arrow) => {
                        radix_hir::HirDiscardAwait::Arrow
                    }
                };
                // Awaited name-hole bindings (`sit T ? ↢ future` / `sit T ? ← exspecta future`)
                // keep an explicit `Await` node in HIR so post-typecheck analyses, MIR lowering,
                // and every target backend see the await boundary without reading presentation.
                let expr = if await_form.is_await() {
                    let expr_span = init.span;
                    HirExpression {
                        id: self.next_hir_id(),
                        kind: HirExpressionKind::Await(Box::new(init)),
                        ty: None,
                        span: expr_span,
                    }
                } else {
                    init
                };
                // Surface fidelity: a name-hole-bound declaration is a discard
                // binding (`sit T ? ← expr`), not a bare effect call. The
                // lowered statement keeps no `HirLocal`, so the authored
                // declaration facts ride the presentation sidecar keyed by
                // the lowered statement expression id.
                let ty = decl.ty.as_ref().map(|ty| {
                    self.lower_authored_type(
                        radix_hir::HirTypeSite {
                            owner: radix_hir::HirOwnerRef::Hir(expr.id),
                            slot: radix_hir::HirTypeSlot::DiscardBinding,
                        },
                        ty,
                        false,
                        false,
                    )
                });
                self.presentation
                    .bindings
                    .discards
                    .push(radix_hir::HirDiscardBinding {
                        expr_id: expr.id,
                        ty,
                        mutable: decl.mutability == radix_syntax::AstMutability::Mutable,
                        await_form,
                    });
                HirStatementKind::Expr(expr)
            }
            radix_syntax::BindingPattern::Array { span, .. } => {
                self.error(radix_diagnostics::DiagnosticId::ArrayDestructuringNotExpanded);
                HirStatementKind::Expr(error_expr(self, *span))
            }
            radix_syntax::BindingPattern::Object { span, .. } => {
                self.error(radix_diagnostics::DiagnosticId::ObjectDestructuringNotExpanded);
                HirStatementKind::Expr(error_expr(self, *span))
            }
        }
    }

    /// Lower an expression statement without changing its evaluation shape.
    fn lower_expr_stmt(&mut self, expr: &radix_syntax::ExprStmt) -> HirStatementKind {
        let expr_hir = self.lower_expr(&expr.expr);
        HirStatementKind::Expr(expr_hir)
    }

    /// Lower postfix `↑` / `↓` into the HIR increment/decrement statement. The
    /// target lowers unchanged; whether it names a mutable `numerus` place is a
    /// typecheck law, not a lowering one.
    fn lower_inc_dec_stmt(&mut self, inc_dec: &radix_syntax::IncDecStmt) -> HirStatementKind {
        let target = self.lower_expr(&inc_dec.target);
        let op = match inc_dec.op {
            radix_syntax::IncDecOp::Inc => radix_hir::HirIncDecOp::Inc,
            radix_syntax::IncDecOp::Dec => radix_hir::HirIncDecOp::Dec,
        };
        HirStatementKind::IncDec(radix_hir::HirIncDec { target, op })
    }

    /// Lower `si` as an expression statement.
    fn lower_si(&mut self, if_stmt: &radix_syntax::IfStmt) -> HirStatementKind {
        let expr = self.lower_si_expr(if_stmt);
        HirStatementKind::Expr(expr)
    }

    /// Choose a synthetic loop-element name not bound by the authored pattern.
    ///
    /// Candidates `__itera_element_N` are interned until no pattern identifier,
    /// effective field alias, or rest binder matches. This prevents the projections
    /// from shadowing their own synthetic subject. The search restarts at zero on
    /// each call and does not check enclosing scopes or coordinate/lane names;
    /// it is pattern-local collision avoidance, not a globally unique-name allocator.
    pub(super) fn fresh_itera_binding_name(
        &mut self,
        pattern: &radix_syntax::BindingPattern,
    ) -> radix_lexer::Symbol {
        let mut suffix = 0_u32;
        loop {
            let candidate_text = format!("__itera_element_{suffix}");
            let candidate = self.interner.intern(&candidate_text);
            if !binding_pattern_has_name(pattern, candidate) {
                return candidate;
            }
            suffix += 1;
        }
    }

    /// Lower a head-binder conversion tail into the authored name's local.
    ///
    /// Called while only the hidden binder and earlier names are in scope: the
    /// tail's target, hint, and recovery lower first, then the authored name
    /// gets its own definition and is scope-bound. The returned local
    /// initializes it with the conversion over the hidden binder's path; the
    /// caller splices it at the top of the clause's own body.
    pub(super) fn lower_itera_conversio_tail(
        &mut self,
        authored: &radix_syntax::Ident,
        hidden: radix_hir::DefId,
        tail: &radix_syntax::ConversionTail,
        mutable: bool,
    ) -> (HirStatement, radix_hir::DefId) {
        let span = tail.span;
        let source = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Path(hidden),
            ty: None,
            span,
        };
        let conversion_id = self.next_hir_id();
        let kind = self.lower_conversion_parts(
            source,
            Some(conversion_id),
            &tail.target,
            tail.via.as_ref(),
            tail.recovery.as_deref(),
        );
        let def_id = self.next_def_id();
        self.bind_local(authored.name, def_id);
        (
            HirStatement {
                id: self.next_hir_id(),
                kind: HirStatementKind::Local(radix_hir::HirLocal {
                    def_id,
                    name: authored.name,
                    ty: None,
                    init: Some(HirExpression {
                        id: conversion_id,
                        kind,
                        ty: None,
                        span,
                    }),
                    mutable,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span,
            },
            def_id,
        )
    }

    /// Copy a directly named iterable's annotated element labels to its loop binding.
    ///
    /// Only a bare identifier with a `list_element_labels` row is recognized;
    /// parentheses, computed sources, and inferred list types are not inspected.
    /// Missing lookup or metadata is a no-op. The row in the resolver lets object
    /// binders project tuple positions rather than record fields, without waiting
    /// for typecheck. The caller supplies the synthetic element's definition ID.
    fn record_itera_element_labels(
        &mut self,
        iterable: &radix_syntax::Expr,
        binding: radix_hir::DefId,
    ) {
        let radix_syntax::ExprKind::Ident(ident) = &iterable.kind else {
            return;
        };
        let Some(def_id) = self.lookup_name(ident.name) else {
            return;
        };
        let Some(labels) = self.list_element_labels.get(&def_id) else {
            return;
        };
        self.resolver
            .record_tuple_element_labels(binding, labels.clone());
    }

    /// Select an iteration HIR shape and lower a single-source loop when applicable.
    ///
    /// A single clause lowers on the established paths: `ex` source series and
    /// `et`-joined range heads use the lockstep node, while a unary `ab` keeps
    /// the ordinary range node. Comma-separated single-source clauses lower
    /// outermost-first as nested `Itera` nodes; one optional lane identity is
    /// shared across that nest. A malformed multi-binder range still reaches
    /// its existing arity checker, and an authored `cape` wraps the completed
    /// loop rather than its body on each iteration.
    ///
    /// Parser output has at least one source and binder. An absent binder or
    /// top-level wildcard diagnoses `itera_binder_pattern_unsupported` and returns
    /// an error expression; an absent source on this path panics at the index
    /// access instead. Source/binder counts, iterable typing, coordinate rules,
    /// and body legality otherwise remain downstream checks.
    /// Combine repeatable `si <cond>` filter guards into one `&&` expression.
    pub(super) fn lower_filter_chain(
        &mut self,
        filters: &[radix_syntax::Expr],
    ) -> Option<HirExpression> {
        let mut iter = filters.iter();
        let first = iter.next()?;
        let mut combined = self.lower_expr(first);
        for next in iter {
            let rhs = self.lower_expr(next);
            let span = combined.span.merge(rhs.span);
            combined = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Binary(
                    radix_hir::HirBinOp::And,
                    Box::new(combined),
                    Box::new(rhs),
                ),
                ty: None,
                span,
            };
        }
        Some(combined)
    }

    /// Lower an `itera` or carried-reduction leaf body, wrapping it in `si <filters>`
    /// when filter guards are present and pushing the appropriate control-flow frame.
    fn lower_itera_body_with_filters(&mut self, input: &IteraLowerInput<'_>) -> HirBlock {
        if let Some((carry_def, carry_name)) = input.carried {
            self.push_scope();
            self.bind_local(carry_name, carry_def);
            self.body_frames.push(BodyFrame::Carried);
            let cond = self.lower_filter_chain(input.filters);
            let lowered = match input.body {
                IteraBodyRef::IfBody(body) => self.lower_ergo_body(body),
                IteraBodyRef::Block(block) => self.lower_block(block),
            };
            self.body_frames.pop();
            self.pop_scope();
            let Some(cond) = cond else {
                return lowered;
            };
            let span = lowered.span;
            // A false filter element keeps the incoming carried state and
            // advances to the next iteration without running the authored body.
            let skip_stmt = HirStatement {
                id: self.next_hir_id(),
                kind: HirStatementKind::ReduceNext(HirExpression {
                    id: self.next_hir_id(),
                    kind: HirExpressionKind::Path(carry_def),
                    ty: None,
                    span,
                }),
                span,
            };
            let if_expr = HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::If {
                    cond: Box::new(cond),
                    then_block: lowered,
                    then_catch: None,
                    else_block: Some(HirBlock::simple(vec![skip_stmt], None, span)),
                },
                ty: None,
                span,
            };
            let stmt = HirStatement {
                id: self.next_hir_id(),
                kind: HirStatementKind::Expr(if_expr),
                span,
            };
            return HirBlock::simple(vec![stmt], None, span);
        }

        let frame = if input.filum.is_some() {
            BodyFrame::Thread
        } else {
            BodyFrame::Loop
        };
        let cond = self.lower_filter_chain(input.filters);
        self.body_frames.push(frame);
        let lowered = match input.body {
            IteraBodyRef::IfBody(body) => self.lower_ergo_body(body),
            IteraBodyRef::Block(block) => self.lower_block(block),
        };
        self.body_frames.pop();
        let Some(cond) = cond else {
            return lowered;
        };
        let span = lowered.span;
        let if_expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::If {
                cond: Box::new(cond),
                then_block: lowered,
                then_catch: None,
                else_block: None,
            },
            ty: None,
            span,
        };
        let stmt = HirStatement {
            id: self.next_hir_id(),
            kind: HirStatementKind::Expr(if_expr),
            span,
        };
        HirBlock::simple(vec![stmt], None, span)
    }

    /// Lower an `itera` or carried-reduction leaf body, returning first-class
    /// `(guard, filter)` guards for `for` loops while preserving carried-reduction
    /// `ReduceNext` filter wrapping.
    fn lower_itera_leaf(
        &mut self,
        input: &IteraLowerInput<'_>,
    ) -> (
        Option<radix_hir::HirLoopGuard>,
        Option<Box<HirExpression>>,
        HirBlock,
    ) {
        if input.carried.is_some() {
            return (None, None, self.lower_itera_body_with_filters(input));
        }
        let frame = if input.filum.is_some() {
            BodyFrame::Thread
        } else {
            BodyFrame::Loop
        };
        let guard = input
            .guard
            .filter(|_| input.clauses.len() <= 1 && input.filum.is_none())
            .map(|guard| {
                let polarity = match guard.polarity {
                    radix_syntax::ForGuardPolarity::While => radix_hir::HirLoopGuardPolarity::While,
                    radix_syntax::ForGuardPolarity::Until => radix_hir::HirLoopGuardPolarity::Until,
                };
                radix_hir::HirLoopGuard {
                    polarity,
                    cond: Box::new(self.lower_expr(&guard.cond)),
                }
            });
        let filter = self.lower_filter_chain(input.filters).map(Box::new);
        self.body_frames.push(frame);
        let lowered = match input.body {
            IteraBodyRef::IfBody(body) => self.lower_ergo_body(body),
            IteraBodyRef::Block(block) => self.lower_block(block),
        };
        self.body_frames.pop();
        (guard, filter, lowered)
    }

    fn lower_itera(&mut self, iter_stmt: &radix_syntax::ForStmt) -> HirStatementKind {
        let input = IteraLowerInput {
            clauses: &iter_stmt.clauses,
            bindings: &iter_stmt.bindings,
            conversions: &iter_stmt.conversions,
            apud: IteraApudInput::Labeled(&iter_stmt.apud),
            filum: iter_stmt.filum.as_ref(),
            mutability: iter_stmt.mutability,
            guard: iter_stmt.guard.as_ref(),
            filters: iter_stmt.filter.as_slice(),
            body: IteraBodyRef::IfBody(&iter_stmt.body),
            catch: iter_stmt.catch.as_ref(),
            carried: None,
        };
        HirStatementKind::Expr(self.lower_itera_input_expr(&input, self.current_span))
    }

    pub(super) fn lower_itera_input_expr(
        &mut self,
        iter_stmt: &IteraLowerInput<'_>,
        span: Span,
    ) -> HirExpression {
        let prev_span = self.current_span;
        self.current_span = span;
        let result = self.lower_itera_input_inner(iter_stmt);
        self.current_span = prev_span;
        result
    }

    fn mint_filum(&mut self, dir: &radix_syntax::Ident) -> radix_hir::HirFilum {
        let mode = if self.interner.resolve(dir.name) == "group" {
            radix_hir::HirFilumMode::Group
        } else {
            radix_hir::HirFilumMode::Lane
        };
        radix_hir::HirFilum {
            mode,
            domain: self.next_lane_domain(),
        }
    }

    fn lower_itera_input_inner(&mut self, iter_stmt: &IteraLowerInput<'_>) -> HirExpression {
        let conversions_match = iter_stmt.carried.is_some()
            || (iter_stmt.conversions.len() == iter_stmt.bindings.len()
                && iter_stmt
                    .conversions
                    .iter()
                    .zip(iter_stmt.bindings)
                    .all(|(tails, group)| tails.len() == group.len()));
        if iter_stmt.clauses.is_empty()
            || iter_stmt.bindings.len() != iter_stmt.clauses.len()
            || !conversions_match
        {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ForLoopBinderClauseShapeMismatch,
                Vec::new(),
                self.current_span,
            );
            return error_expr(self, self.current_span);
        }
        if let Some(guard) = iter_stmt.guard {
            if iter_stmt.clauses.len() > 1 {
                let diag = match guard.polarity {
                    radix_syntax::ForGuardPolarity::While => {
                        radix_diagnostics::DiagnosticId::ForLoopWhileMultiHeadRefused
                    }
                    radix_syntax::ForGuardPolarity::Until => {
                        radix_diagnostics::DiagnosticId::ForLoopUntilMultiHeadRefused
                    }
                };
                self.error_with_args_at(diag, Vec::new(), guard.cond.span);
            }
            if iter_stmt.filum.is_some() {
                let diag = match guard.polarity {
                    radix_syntax::ForGuardPolarity::While => {
                        radix_diagnostics::DiagnosticId::ForLoopWhileThreadRefused
                    }
                    radix_syntax::ForGuardPolarity::Until => {
                        radix_diagnostics::DiagnosticId::ForLoopUntilThreadRefused
                    }
                };
                self.error_with_args_at(diag, Vec::new(), guard.cond.span);
            }
        }
        if iter_stmt.clauses.len() > 1 {
            // A head with commas is a nest, not a product: recursively lower its
            // clauses from outermost to innermost while keeping each outer
            // binder scope open for inner sources and the final body. Any `apud`
            // list belongs to the whole head and is split across clauses in
            // typecheck once every iterable's rank is known. Record any outer
            // bindings shadowed by the head coordinates so typecheck can restore
            // them if an inner source names a coordinate owned by itself or a
            // later clause.
            let lane = iter_stmt.filum.map(|dir| self.mint_filum(dir));
            let span = self.current_span;
            let mut shadowed_outer = super::FxHashMap::default();
            let all_apud = iter_stmt.apud.all_bindings();
            if let Some((label, _)) = all_apud.iter().find(|(label, _)| label.is_some())
                && let Some(label) = label
            {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::LabeledApudIncompleteOrMixed,
                    Vec::new(),
                    label.span,
                );
            }
            let flat_coords: Vec<(radix_hir::DefId, radix_lexer::Symbol)> = all_apud
                .into_iter()
                .map(|(_, ident)| {
                    let def_id = self.next_def_id();
                    if let Some(outer_def) = self.lookup_name(ident.name) {
                        shadowed_outer.insert(def_id, outer_def);
                    }
                    (def_id, ident.name)
                })
                .collect();
            let expr = self.lower_nested_itera_clause(iter_stmt, 0, span, lane, &flat_coords);
            if !flat_coords.is_empty()
                && matches!(
                    expr.kind,
                    HirExpressionKind::For { .. } | HirExpressionKind::ForLockstep { .. }
                )
            {
                self.comma_head_coords.insert(
                    expr.id,
                    super::CommaHeadCoordMeta {
                        clause_count: iter_stmt.clauses.len(),
                        shadowed_outer,
                    },
                );
            }
            return self.with_optional_catch(iter_stmt.catch, expr);
        }
        let clause = &iter_stmt.clauses[0];
        let bindings = &iter_stmt.bindings[0];
        // Ex series and joined `ab` range heads use the lockstep typecheck node;
        // a unary range clause keeps the product node, whose arity checker owns
        // its malformed multi-binder shape.
        if clause.sources.len() > 1 || bindings.len() > 1 {
            if matches!(clause.mode, radix_syntax::ForMode::Range) && clause.sources.len() == 1 {
                return self.lower_range_product_itera(iter_stmt);
            }
            return self.lower_lockstep_itera(iter_stmt);
        }
        let mode = match clause.mode {
            radix_syntax::ForMode::From => radix_hir::HirForMode::From,
            radix_syntax::ForMode::Ref => radix_hir::HirForMode::Ref,
            radix_syntax::ForMode::Range => radix_hir::HirForMode::Range,
        };

        let binding = self.next_def_id();
        let iter = self.lower_expr(&clause.sources[0]);
        let Some(first_binding) = bindings.first() else {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ForLoopBinderClauseShapeMismatch,
                Vec::new(),
                iter.span,
            );
            return error_expr(self, iter.span);
        };
        let binding_span = binding_pattern_span(first_binding);
        // A named binder's conversion tail hides the element under a synthetic
        // name and rebinds the authored name through a leading local; binders
        // that cannot carry a tail ignore the slot (the parser refuses them).
        let tail = iter_stmt
            .conversions
            .first()
            .and_then(|group| group.first())
            .and_then(|tail| tail.as_ref())
            .filter(|_| matches!(first_binding, radix_syntax::BindingPattern::Ident(_)));
        let binding_name = match first_binding {
            radix_syntax::BindingPattern::Ident(ident) => {
                if tail.is_some() {
                    self.fresh_itera_binding_name(first_binding)
                } else {
                    ident.name
                }
            }
            radix_syntax::BindingPattern::NameHole(_)
            | radix_syntax::BindingPattern::Array { .. }
            | radix_syntax::BindingPattern::Object { .. } => {
                self.fresh_itera_binding_name(first_binding)
            }
            radix_syntax::BindingPattern::Wildcard(_) => {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::ForLoopBinderPatternUnsupported,
                    Vec::new(),
                    binding_span,
                );
                return error_expr(self, binding_span);
            }
        };
        // Synthesized identifier node for the element binding; the parser id
        // is a sentinel because lowering, not the parser, built this node.
        let binding_expr = radix_syntax::Expr {
            id: u32::MAX,
            kind: radix_syntax::ExprKind::Ident(radix_syntax::Ident {
                name: binding_name,
                span: binding_span,
            }),
            span: binding_span,
        };

        let (
            coordinate_bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            conversion,
            labeled_coords,
        ) = enter_itera_scope(
            self,
            iter_stmt,
            clause,
            IteraElement {
                pattern: first_binding,
                name: binding_name,
                def: binding,
                syntax: &binding_expr,
                tail,
            },
        );
        let expr_id = self.next_hir_id();
        for pending in labeled_coords {
            self.presentation
                .loops
                .labeled_coordinates
                .push(radix_hir::HirLabeledCoordinate {
                    expr: expr_id,
                    slot: pending.slot,
                    stmt_id: Some(pending.stmt_id),
                    label_local: pending.label_local,
                    label: pending.label,
                    position_local: pending.position_local,
                });
        }
        let expr = HirExpression {
            id: expr_id,
            kind: HirExpressionKind::For {
                mode,
                coordinates: coordinate_bindings,
                filum: iter_stmt.filum.map(|dir| self.mint_filum(dir)),
                binding,
                binding_name,
                binding_ty: None,
                iter: Box::new(iter),
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable: iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
            },
            ty: None,
            span: self.current_span,
        };

        self.record_itera_conversions(expr.id, conversion.into_iter());
        self.with_optional_catch(iter_stmt.catch, expr)
    }

    /// Lower one clause of a comma-separated head, retaining its scope while
    /// lowering the next clause and threading the one shared lane domain id.
    /// The leaf is the authored body; every preceding clause receives the next
    /// loop as its body, so the leftmost clause is outermost. The shared lane
    /// domain binds nothing; a lockstep clause carries it as its one axis,
    /// while a malformed `IteraRange` clause still refuses it.
    fn lower_nested_itera_clause(
        &mut self,
        iter_stmt: &IteraLowerInput<'_>,
        index: usize,
        span: Span,
        lane: Option<radix_hir::HirFilum>,
        head_coords: &[(radix_hir::DefId, radix_lexer::Symbol)],
    ) -> HirExpression {
        let clause = &iter_stmt.clauses[index];
        let Some(bindings) = iter_stmt.bindings.get(index) else {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ForLoopBinderClauseShapeMismatch,
                Vec::new(),
                self.current_span,
            );
            return error_expr(self, self.current_span);
        };
        if clause.sources.is_empty() || bindings.is_empty() {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ForLoopBinderClauseShapeMismatch,
                Vec::new(),
                self.current_span,
            );
            return error_expr(self, self.current_span);
        }
        // The full flat `apud` list is carried on clause 0 until typecheck splits
        // it across every clause once iterable ranks are known. Binding the head
        // coordinates in clause 0's scope (before clause element binders) keeps
        // outer coordinates visible to inner clause sources while typecheck
        // rewrites or rejects any forward reference to unclaimed coordinates.
        let coordinate_bindings = if index == 0 {
            head_coords.to_vec()
        } else {
            Vec::new()
        };
        let next_body = |lowerer: &mut Lowerer<'_>| {
            if index + 1 == iter_stmt.clauses.len() {
                lowerer.lower_itera_leaf(iter_stmt)
            } else {
                let nested = lowerer.lower_nested_itera_clause(
                    iter_stmt,
                    index + 1,
                    span,
                    lane,
                    head_coords,
                );
                (
                    None,
                    None,
                    HirBlock::simple(
                        vec![HirStatement {
                            id: lowerer.next_hir_id(),
                            kind: HirStatementKind::Expr(nested),
                            span,
                        }],
                        None,
                        span,
                    ),
                )
            }
        };

        // A single source/binder uses the ordinary Itera node, including its
        // existing destructuring behavior. Ranges with malformed binder arity
        // retain the IteraRange shape so typecheck can issue its named arity
        // diagnostic; same-clause `ex` series remain one lockstep walk.
        let ordinary = clause.sources.len() == 1 && bindings.len() == 1;
        if ordinary {
            let first_binding = &bindings[0];
            let binding_span = binding_pattern_span(first_binding);
            let tail = iter_stmt
                .conversions
                .get(index)
                .and_then(|group| group.first())
                .and_then(|tail| tail.as_ref())
                .filter(|_| matches!(first_binding, radix_syntax::BindingPattern::Ident(_)));
            let binding_name = match first_binding {
                radix_syntax::BindingPattern::Ident(ident) => {
                    if tail.is_some() {
                        self.fresh_itera_binding_name(first_binding)
                    } else {
                        ident.name
                    }
                }
                radix_syntax::BindingPattern::NameHole(_)
                | radix_syntax::BindingPattern::Array { .. }
                | radix_syntax::BindingPattern::Object { .. } => {
                    self.fresh_itera_binding_name(first_binding)
                }
                radix_syntax::BindingPattern::Wildcard(_) => {
                    self.error_with_args_at(
                        radix_diagnostics::DiagnosticId::ForLoopBinderPatternUnsupported,
                        Vec::new(),
                        binding_span,
                    );
                    return error_expr(self, binding_span);
                }
            };
            let binding = self.next_def_id();
            let iter = self.lower_expr(&clause.sources[0]);
            let binding_expr = radix_syntax::Expr {
                id: u32::MAX,
                kind: radix_syntax::ExprKind::Ident(radix_syntax::Ident {
                    name: binding_name,
                    span: binding_span,
                }),
                span: binding_span,
            };
            self.push_scope();
            if index == 0 {
                for &(def_id, name) in head_coords {
                    self.bind_local(name, def_id);
                }
            }
            if tail.is_none() && !matches!(first_binding, radix_syntax::BindingPattern::NameHole(_))
            {
                self.bind_local(binding_name, binding);
            }
            if matches!(first_binding, radix_syntax::BindingPattern::Object { .. }) {
                self.record_itera_element_labels(&clause.sources[0], binding);
            }
            // A named binder's tail lowers with the hidden binder (and earlier
            // names) in scope, then rebinds the authored name through a local
            // spliced before the nested loop below.
            let tail_local = match (tail, first_binding) {
                (Some(tail), radix_syntax::BindingPattern::Ident(ident)) => {
                    let mutable = iter_stmt.mutability == radix_syntax::AstMutability::Mutable;
                    Some(
                        self.lower_itera_conversio_tail(ident, binding, tail, mutable)
                            .0,
                    )
                }
                _ => None,
            };
            let pattern_locals = match first_binding {
                radix_syntax::BindingPattern::Array { .. } => self.lower_array_destructure_pattern(
                    first_binding,
                    &binding_expr,
                    iter_stmt.mutability,
                    false,
                ),
                radix_syntax::BindingPattern::Object { .. } => self
                    .lower_object_destructure_pattern(
                        first_binding,
                        &binding_expr,
                        iter_stmt.mutability,
                        false,
                    ),
                radix_syntax::BindingPattern::Ident(_)
                | radix_syntax::BindingPattern::Wildcard(_)
                | radix_syntax::BindingPattern::NameHole(_) => Vec::new(),
            };
            let conversion = tail_local.as_ref().map(|local| (binding, local.id));
            let (guard, filter, mut body) = next_body(self);
            let mut head_locals = pattern_locals;
            head_locals.extend(tail_local);
            let guard_prelude_len = head_locals.len();
            body.statements.splice(0..0, head_locals);
            self.pop_scope();
            let mode = match clause.mode {
                radix_syntax::ForMode::From => radix_hir::HirForMode::From,
                radix_syntax::ForMode::Ref => radix_hir::HirForMode::Ref,
                radix_syntax::ForMode::Range => radix_hir::HirForMode::Range,
            };
            let id = self.next_hir_id();
            self.record_itera_conversions(id, conversion.into_iter());
            return HirExpression {
                id,
                kind: HirExpressionKind::For {
                    mode,
                    coordinates: coordinate_bindings,
                    filum: lane,
                    binding,
                    binding_name,
                    binding_ty: None,
                    iter: Box::new(iter),
                    guard_prelude_len,
                    guard,
                    filter,
                    body,
                    mutable: iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
                },
                ty: None,
                span,
            };
        }

        // A single-source range clause keeps the product-shaped walk, including
        // its existing malformed multi-binder arity check. Joined range sources
        // lower like `ex` series below: the lockstep node retains them for the
        // typecheck's aligned-walk scope and length laws.
        if matches!(clause.mode, radix_syntax::ForMode::Range) && clause.sources.len() == 1 {
            if let Some(lane_ident) = iter_stmt.filum.as_ref().filter(|_| lane.is_some()) {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::ForLoopLaneRequiresSingleSource,
                    Vec::new(),
                    lane_ident.span,
                );
                return error_expr(self, self.current_span);
            }
            let Some(lowered_bindings) = self.lower_itera_name_bindings(
                bindings,
                iter_stmt
                    .conversions
                    .get(index)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                radix_diagnostics::DiagnosticId::ForLoopBinderPatternUnsupported,
            ) else {
                return error_expr(self, self.current_span);
            };
            let ranges = clause
                .sources
                .iter()
                .map(|source| self.lower_expr(source))
                .collect();
            self.push_scope();
            if index == 0 {
                for &(def_id, name) in head_coords {
                    self.bind_local(name, def_id);
                }
            }
            let (locals, conversions) = self.bind_itera_series(
                bindings,
                &lowered_bindings,
                iter_stmt
                    .conversions
                    .get(index)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
            );
            let (_, _, mut body) = next_body(self);
            body.statements.splice(0..0, locals);
            self.pop_scope();
            let id = self.next_hir_id();
            self.record_itera_conversions(id, conversions);
            return HirExpression {
                id,
                kind: HirExpressionKind::ForRange {
                    ranges,
                    bindings: lowered_bindings,
                    body,
                    mutable: iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
                },
                ty: None,
                span,
            };
        }

        // A lockstep clause is one axis of the whole-head lane: it carries the
        // head's shared lane domain and fetches every source at one coordinate.
        let Some(lowered_bindings) = self.lower_itera_name_bindings(
            bindings,
            iter_stmt
                .conversions
                .get(index)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            radix_diagnostics::DiagnosticId::ForLoopLockstepBinderPatternUnsupported,
        ) else {
            return error_expr(self, self.current_span);
        };
        let sources = clause
            .sources
            .iter()
            .map(|source| self.lower_expr(source))
            .collect();
        self.push_scope();
        if index == 0 {
            for &(def_id, name) in head_coords {
                self.bind_local(name, def_id);
            }
        }
        let (locals, conversions) = self.bind_itera_series(
            bindings,
            &lowered_bindings,
            iter_stmt
                .conversions
                .get(index)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
        );
        let (guard, filter, mut body) = next_body(self);
        let guard_prelude_len = locals.len();
        body.statements.splice(0..0, locals);
        self.pop_scope();
        let id = self.next_hir_id();
        self.record_itera_conversions(id, conversions);
        HirExpression {
            id,
            kind: HirExpressionKind::ForLockstep {
                sources,
                coordinates: coordinate_bindings,
                bindings: lowered_bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable: iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
                thread: lane,
            },
            ty: None,
            span,
        }
    }

    /// Lower a lockstep series with ordered source, coordinate, and element lists.
    ///
    /// Pattern/wildcard binders diagnose `itera_lockstep_binder_pattern_unsupported`
    /// and return an error expression before lowering sources or the body. This
    /// node carries only name bindings, not per-binder patterns; a declared
    /// `filum` clause rides along as the loop's lane metadata.
    ///
    /// Sources lower in the enclosing scope, before coordinates and elements are
    /// bound in the temporary body scope, as for nested lockstep clauses. The
    /// scope is popped before an optional catch wraps the whole loop. Count
    /// equality and coordinate cardinality are left to typecheck; this helper
    /// neither truncates nor pads mismatched lists.
    fn lower_lockstep_itera(&mut self, iter_stmt: &IteraLowerInput<'_>) -> HirExpression {
        // A standalone threaded lockstep mints its own lane domain: the
        // clause is the whole head and so its one axis.
        let thread = iter_stmt.filum.map(|dir| self.mint_filum(dir));
        let clause = &iter_stmt.clauses[0];
        let Some(bindings) = self.lower_itera_name_bindings(
            &iter_stmt.bindings[0],
            iter_stmt
                .conversions
                .first()
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            radix_diagnostics::DiagnosticId::ForLoopLockstepBinderPatternUnsupported,
        ) else {
            return error_expr(self, self.current_span);
        };

        let sources = clause
            .sources
            .iter()
            .map(|source| self.lower_expr(source))
            .collect();
        self.push_scope();
        let first_apud = iter_stmt.apud.first_labeled();
        if let Some((Some(label), _)) = first_apud.iter().find(|(label, _)| label.is_some()) {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::LabeledApudRequiresSpace,
                Vec::new(),
                label.span,
            );
        }
        let coordinate_bindings = first_apud
            .into_iter()
            .map(|(_, ident)| {
                let def_id = self.next_def_id();
                self.bind_local(ident.name, def_id);
                (def_id, ident.name)
            })
            .collect();
        let (locals, conversions) = self.bind_itera_series(
            &iter_stmt.bindings[0],
            &bindings,
            iter_stmt
                .conversions
                .first()
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
        );
        let (guard, filter, mut body) = self.lower_itera_leaf(iter_stmt);
        let guard_prelude_len = locals.len();
        body.statements.splice(0..0, locals);
        self.pop_scope();
        let expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::ForLockstep {
                sources,
                coordinates: coordinate_bindings,
                bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable: iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
                thread,
            },
            ty: None,
            span: self.current_span,
        };

        self.record_itera_conversions(expr.id, conversions);
        self.with_optional_catch(iter_stmt.catch, expr)
    }

    fn fresh_itera_conversio_names(
        &mut self,
        group: &[radix_syntax::BindingPattern],
    ) -> Vec<radix_lexer::Symbol> {
        let mut names = Vec::with_capacity(group.len());
        let mut suffix = 0_u32;
        while names.len() < group.len() {
            let candidate = self.interner.intern(&format!("__itera_element_{suffix}"));
            suffix += 1;
            if !group
                .iter()
                .any(|pattern| binding_pattern_has_name(pattern, candidate))
            {
                names.push(candidate);
            }
        }
        names
    }

    fn record_itera_conversions(
        &mut self,
        expr: radix_hir::HirId,
        conversions: impl IntoIterator<Item = (radix_hir::DefId, radix_hir::HirId)>,
    ) {
        self.presentation
            .loops
            .converted_binders
            .extend(conversions.into_iter().map(|(binder, local_stmt)| {
                radix_hir::HirConvertedBinder {
                    expr,
                    binder,
                    local_stmt,
                }
            }));
    }

    fn bind_itera_series(
        &mut self,
        authored: &[radix_syntax::BindingPattern],
        bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
        conversions: &[Option<radix_syntax::ConversionTail>],
        mutable: bool,
    ) -> (Vec<HirStatement>, Vec<(radix_hir::DefId, radix_hir::HirId)>) {
        let mut locals = Vec::new();
        let mut witnesses = Vec::new();
        for (index, (pattern, &(def, name))) in authored.iter().zip(bindings).enumerate() {
            if let radix_syntax::BindingPattern::Ident(ident) = pattern {
                if let Some(tail) = conversions.get(index).and_then(Option::as_ref) {
                    let local = self.lower_itera_conversio_tail(ident, def, tail, mutable).0;
                    witnesses.push((def, local.id));
                    locals.push(local);
                } else {
                    self.bind_local(name, def);
                }
            }
        }
        (locals, witnesses)
    }

    /// Allocate, but do not scope-bind, an ordered name-only binder series.
    fn lower_itera_name_bindings(
        &mut self,
        source_bindings: &[radix_syntax::BindingPattern],
        conversions: &[Option<radix_syntax::ConversionTail>],
        unsupported_id: radix_diagnostics::DiagnosticId,
    ) -> Option<Vec<(radix_hir::DefId, radix_lexer::Symbol)>> {
        let names = self.fresh_itera_conversio_names(source_bindings);
        let mut bindings = Vec::new();
        for (index, binding) in source_bindings.iter().enumerate() {
            let (def_id, name) = match binding {
                radix_syntax::BindingPattern::Ident(ident) => (
                    self.next_def_id(),
                    if conversions.get(index).is_some_and(Option::is_some) {
                        names[index]
                    } else {
                        ident.name
                    },
                ),
                radix_syntax::BindingPattern::NameHole(_) => (self.next_def_id(), names[index]),
                _ => {
                    self.error_with_args_at(
                        unsupported_id,
                        Vec::new(),
                        binding_pattern_span(binding),
                    );
                    return None;
                }
            };
            bindings.push((def_id, name));
        }
        Some(bindings)
    }

    /// Lower a Cartesian `itera ab` range product with name-only binders.
    ///
    /// Ranges lower before the binder scope opens, preserving outer references
    /// when an extent name is shadowed by a loop binder. Only the body sees the new
    /// bindings. This differs from lockstep source lookup; range-product count and
    /// extent restrictions are checked downstream on the retained lists.
    ///
    /// The node has neither coordinates nor lane metadata. Any `apud` clause
    /// diagnoses `itera_apud_requires_ex`, any `filum` clause diagnoses
    /// `itera_thread_requires_single_source`, and non-name binders also diagnose;
    /// each of these paths returns an error expression without lowering the body.
    /// After the body scope is popped, an optional catch wraps the complete loop.
    fn lower_range_product_itera(&mut self, iter_stmt: &IteraLowerInput<'_>) -> HirExpression {
        if let Some((_, coordinate)) = iter_stmt.apud.all_bindings().into_iter().next() {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ForLoopCoordRequiresSource,
                Vec::new(),
                coordinate.span,
            );
            return error_expr(self, self.current_span);
        }
        // The range-product node carries no lane-binder metadata; a declared
        // `filum` clause declines whole instead of silently dropping it.
        if let Some(lane) = iter_stmt.filum {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ForLoopLaneRequiresSingleSource,
                Vec::new(),
                lane.span,
            );
            return error_expr(self, self.current_span);
        }
        let source_bindings = &iter_stmt.bindings[0];
        let Some(bindings) = self.lower_itera_name_bindings(
            source_bindings,
            iter_stmt
                .conversions
                .first()
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            radix_diagnostics::DiagnosticId::ForLoopBinderPatternUnsupported,
        ) else {
            return error_expr(self, self.current_span);
        };

        let ranges = iter_stmt.clauses[0]
            .sources
            .iter()
            .map(|source| self.lower_expr(source))
            .collect();

        self.push_scope();
        let (locals, conversions) = self.bind_itera_series(
            source_bindings,
            &bindings,
            iter_stmt
                .conversions
                .first()
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
        );
        let mut body = self.lower_itera_body_with_filters(iter_stmt);
        body.statements.splice(0..0, locals);
        self.pop_scope();
        let expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                mutable: iter_stmt.mutability == radix_syntax::AstMutability::Mutable,
            },
            ty: None,
            span: self.current_span,
        };

        self.record_itera_conversions(expr.id, conversions);
        self.with_optional_catch(iter_stmt.catch, expr)
    }

    /// Lower `redde` against the innermost control-flow frame.
    ///
    /// Inside a carried reduction body, a valued `redde v` becomes `ReduceNext(v)`
    /// and a bare `redde` is refused as `reducta_carry_bare_return`. A return
    /// owned by a sort key body converts a bracketed value into a tuple key.
    /// Nested closures, term bodies, and thread loops retain ordinary `Redde`.
    fn lower_redde(&mut self, ret: &radix_syntax::ReturnStmt) -> HirStatementKind {
        let mut sort_key = false;
        for frame in self.body_frames.iter().rev() {
            match frame {
                BodyFrame::Loop | BodyFrame::Breakable => {}
                BodyFrame::Carried => {
                    return match &ret.value {
                        Some(expr) => HirStatementKind::ReduceNext(self.lower_expr(expr)),
                        None => {
                            self.push_error(
                                radix_diagnostics::DiagnosticId::ReductionCarryBareReturn,
                                SemanticErrorKind::TypeMismatch,
                                Vec::new(),
                                self.current_span,
                            );
                            HirStatementKind::Pass
                        }
                    };
                }
                BodyFrame::SortKey => {
                    sort_key = true;
                    break;
                }
                BodyFrame::Closure | BodyFrame::TermBody | BodyFrame::Thread => break,
            }
        }
        let value = ret.value.as_ref().map(|e| {
            if sort_key {
                self.lower_sort_key_value(e)
            } else {
                self.lower_expr(e)
            }
        });
        HirStatementKind::Return(value)
    }

    /// Lower `siste` (`stop`) against the active control-flow frames.
    fn lower_siste(&mut self, span: Span) -> HirStatementKind {
        for frame in self.body_frames.iter().rev() {
            match frame {
                BodyFrame::Loop | BodyFrame::Breakable => {}
                BodyFrame::Carried => return HirStatementKind::ReduceStop,
                BodyFrame::Closure | BodyFrame::TermBody | BodyFrame::SortKey => {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::ReductionStopInClosure,
                        SemanticErrorKind::TypeMismatch,
                        Vec::new(),
                        span,
                    );
                    return HirStatementKind::Pass;
                }
                BodyFrame::Thread => {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::ReductionStopInLane,
                        SemanticErrorKind::TypeMismatch,
                        Vec::new(),
                        span,
                    );
                    return HirStatementKind::Pass;
                }
            }
        }
        self.push_error(
            radix_diagnostics::DiagnosticId::ReductionStopOutsideCarried,
            SemanticErrorKind::TypeMismatch,
            Vec::new(),
            span,
        );
        HirStatementKind::Pass
    }

    /// Lower a targeted `rumpe apud [...]` / `perge apud [...]` coordinate list.
    fn lower_control_target(
        &mut self,
        coords: &[radix_syntax::Ident],
    ) -> Option<radix_hir::HirControlTarget> {
        let mut coordinates = Vec::with_capacity(coords.len());
        let mut missing = false;
        for ident in coords {
            if let Some(def_id) = self.lookup_name(ident.name) {
                coordinates.push((def_id, ident.name));
            } else {
                self.push_error(
                    radix_diagnostics::DiagnosticId::TargetedControlUnknownCoordinate,
                    SemanticErrorKind::TypeMismatch,
                    Vec::new(),
                    ident.span,
                );
                missing = true;
            }
        }
        if missing {
            None
        } else {
            Some(radix_hir::HirControlTarget {
                coordinates,
                target_id: None,
            })
        }
    }

    /// Lower `rumpe` (`break`), refusing bare breaks that target a carried reduction.
    fn lower_rumpe(&mut self, stmt: &radix_syntax::BreakStmt) -> HirStatementKind {
        if let Some(coords) = &stmt.target {
            return match self.lower_control_target(coords) {
                Some(target) => HirStatementKind::Break(Some(target)),
                None => HirStatementKind::Pass,
            };
        }
        let span = stmt.span;
        for frame in self.body_frames.iter().rev() {
            match frame {
                BodyFrame::Loop
                | BodyFrame::Breakable
                | BodyFrame::Carried
                | BodyFrame::Thread
                | BodyFrame::Closure
                | BodyFrame::SortKey => break,
                BodyFrame::TermBody => {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::BreakOutsideBreakable,
                        SemanticErrorKind::TypeMismatch,
                        Vec::new(),
                        span,
                    );
                    return HirStatementKind::Pass;
                }
            }
        }
        if matches!(self.body_frames.last(), Some(BodyFrame::Carried)) {
            self.push_error(
                radix_diagnostics::DiagnosticId::ReductionCarryBreakRefused,
                SemanticErrorKind::TypeMismatch,
                Vec::new(),
                span,
            );
            return HirStatementKind::Pass;
        }
        HirStatementKind::Break(None)
    }

    /// Lower `perge` (`continue`), refusing bare continues that target a carried reduction.
    fn lower_perge(&mut self, stmt: &radix_syntax::ContinueStmt) -> HirStatementKind {
        if let Some(coords) = &stmt.target {
            return match self.lower_control_target(coords) {
                Some(target) => HirStatementKind::Continue(Some(target)),
                None => HirStatementKind::Pass,
            };
        }
        let span = stmt.span;
        for frame in self.body_frames.iter().rev() {
            match frame {
                BodyFrame::Breakable => {}
                BodyFrame::Loop | BodyFrame::Thread => return HirStatementKind::Continue(None),
                BodyFrame::Carried => {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::ReductionCarryContinueRefused,
                        SemanticErrorKind::TypeMismatch,
                        Vec::new(),
                        span,
                    );
                    return HirStatementKind::Pass;
                }
                BodyFrame::TermBody => {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::ContinueOutsideLoop,
                        SemanticErrorKind::TypeMismatch,
                        Vec::new(),
                        span,
                    );
                    return HirStatementKind::Pass;
                }
                BodyFrame::Closure | BodyFrame::SortKey => break,
            }
        }
        HirStatementKind::Continue(None)
    }

    /// Lower recoverable `iace` as a throw expression statement.
    fn lower_iace(&mut self, stmt: &radix_syntax::ThrowStmt) -> HirStatementKind {
        let value = self.lower_expr(&stmt.value);
        HirStatementKind::Expr(HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Throw(Box::new(value)),
            ty: None,
            span: self.current_span,
        })
    }

    /// Lower unrecoverable `mori` as a panic expression statement.
    fn lower_mori(&mut self, stmt: &radix_syntax::PanicStmt) -> HirStatementKind {
        let value = self.lower_expr(&stmt.value);
        HirStatementKind::Expr(HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Panic(Box::new(value)),
            ty: None,
            span: self.current_span,
        })
    }

    /// Lower `adfirma` with its optional message in the assertion expression.
    /// A missing message stays `None`; condition typing and failure behavior are
    /// checked or implemented later, not by evaluating the assertion here.
    fn lower_adfirma(&mut self, stmt: &radix_syntax::AssertStmt) -> HirStatementKind {
        let cond = self.lower_expr(&stmt.cond);
        HirStatementKind::Expr(HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Assert(
                Box::new(cond),
                stmt.message
                    .as_ref()
                    .map(|message| Box::new(self.lower_expr(message))),
            ),
            ty: None,
            span: self.current_span,
        })
    }

    /// Lower `requirit` as the recoverable-guard desugar `si non (cond) { iace err }`.
    ///
    /// The throw enters the enclosing function's `⇥ E` channel; a `⇥`-less
    /// function is rejected downstream by the same `iace` channel check. This
    /// mirrors `adfirma`'s shape with a recoverable, catchable payload.
    fn lower_require(&mut self, stmt: &radix_syntax::RequireStmt) -> HirStatementKind {
        self.lower_guard_desugar(&stmt.cond, &stmt.error, true)
    }

    /// Lower `reice` as the reject-guard desugar `si (cond) { iace err }` — the
    /// boolean opposite of `requirit`: it fails when the condition holds.
    fn lower_reject(&mut self, stmt: &radix_syntax::RejectStmt) -> HirStatementKind {
        self.lower_guard_desugar(&stmt.cond, &stmt.error, false)
    }

    /// Build the shared conditional-throw shape for `requirit` and `reice`.
    ///
    /// `negate` selects failure on false rather than true. Both source expressions
    /// are lowered once, but the error payload remains inside the taken branch's
    /// `Throw`, so runtime evaluation is conditional. The synthetic `Si` has no
    /// else arm or local catch. Its own expression ID is recorded as a `GuardIf` mark
    /// so re-emission can distinguish a guard from an authored conditional.
    fn lower_guard_desugar(
        &mut self,
        cond: &radix_syntax::Expr,
        error: &radix_syntax::Expr,
        negate: bool,
    ) -> HirStatementKind {
        let cond = self.lower_expr(cond);
        let error = self.lower_expr(error);
        let cond = if negate {
            HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Unary(radix_hir::HirUnOp::Not, Box::new(cond)),
                ty: None,
                span: self.current_span,
            }
        } else {
            cond
        };
        let throw_stmt = HirStatement {
            id: self.next_hir_id(),
            kind: HirStatementKind::Expr(HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Throw(Box::new(error)),
                ty: None,
                span: self.current_span,
            }),
            span: self.current_span,
        };
        let then_block = HirBlock::simple(vec![throw_stmt], None, self.current_span);
        let guard_id = self.next_hir_id();
        self.presentation
            .exprs
            .mark(guard_id, radix_hir::HirExprMarkKind::GuardIf);
        HirStatementKind::Expr(HirExpression {
            id: guard_id,
            kind: HirExpressionKind::If {
                cond: Box::new(cond),
                then_block,
                then_catch: None,
                else_block: None,
            },
            ty: None,
            span: self.current_span,
        })
    }

    /// Preserve the output stream, line ending, and argument order in the sink rewrite.
    ///
    /// The W0064 replacement carries two forms because the keyword's grouping is
    /// decided from typed arguments: two or three arguments starting with a string literal
    /// group regardless of type; otherwise all types must support grouped
    /// display (`replacement`), or each argument is written separately (`each`).
    fn lower_scribe(&mut self, stmt: &radix_syntax::OutputStmt) -> HirStatementKind {
        let span = self.current_span;
        let (sink, newline) = match stmt.kind {
            radix_syntax::OutputKind::Write => ("out", ""),
            radix_syntax::OutputKind::Print => ("out", "\\n"),
            radix_syntax::OutputKind::Debug | radix_syntax::OutputKind::Warn => ("err", "\\n"),
        };
        let slots = vec!["§"; stmt.args.len()].join(" ");
        let args = vec!["…"; stmt.args.len()].join(", ");
        let replacement = format!("console.{sink} ⇇ \"{slots}{newline}\"({args})");
        let each = format!("console.{sink} ⇇ \"§{newline}\"(…)");
        self.push_error(
            radix_diagnostics::DiagnosticId::IoFormDeprecated,
            SemanticErrorKind::Warning(crate::WarningKind::IoFormDeprecated),
            vec![
                DiagnosticArg::new("replacement", replacement),
                DiagnosticArg::new("each", each),
            ],
            self.current_span,
        );
        let args = stmt.args.iter().map(|arg| self.lower_expr(arg)).collect();
        // FABER-2-SUNSET: use the caller's format operation and normal sink typing. A caller
        // without the hidden console contract gets the same unbound-name error as a line read.
        let Some(receiver) = self.deprecated_io_receiver(span) else {
            self.current_span = span;
            self.error(radix_diagnostics::DiagnosticId::UndefinedName);
            return HirStatementKind::Expr(HirExpression {
                id: self.next_hir_id(),
                kind: HirExpressionKind::Error,
                ty: None,
                span,
            });
        };
        let target = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Field(Box::new(receiver), self.interner.intern(sink)),
            ty: None,
            span,
        };
        self.interner.intern("§");
        self.interner.intern("§\n");
        let template = self.interner.intern(&format!(
            "{slots}{}",
            if newline.is_empty() { "" } else { "\n" }
        ));
        let value = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::FormatCall(template, args),
            ty: None,
            span,
        };
        let stmt_id = self.next_hir_id();
        // `warn` and `debug` lower to the same stderr sink; only this mark
        // remembers which keyword was authored, so re-emission can restore it.
        if matches!(stmt.kind, radix_syntax::OutputKind::Debug) {
            self.presentation
                .exprs
                .mark(stmt_id, radix_hir::HirExprMarkKind::DeprecatedDebugOutput);
        }
        HirStatementKind::Expr(HirExpression {
            id: stmt_id,
            kind: HirExpressionKind::CopyInto {
                target: Box::new(target),
                value: Box::new(value),
            },
            ty: None,
            span,
        })
    }

    /// Lower a statement-position `incipit` body as a block expression.
    ///
    /// Top-level entry extraction and module async metadata belong to
    /// `Lowerer::lower_program`; this path does not set `HirModule::entry` or
    /// retain a separate async flag. An optional argument name gets an entry-local
    /// definition, visible while lowering the body and `exitus`. Its declaration
    /// is inserted first, with the CLI-contract type or default text-list type and
    /// `init: None, runtime_provided: true`: runtime entry setup supplies its value.
    /// With no argument name, no local is synthesized. Optional `exitus` becomes
    /// the block's tail value; the temporary entry scope is then removed.
    fn lower_incipit_stmt(&mut self, stmt: &radix_syntax::EntryStmt) -> HirStatementKind {
        self.push_scope();
        let mut args_binding = None;
        if let Some(args) = &stmt.args {
            let def_id = self.next_def_id();
            self.bind_local(args.name, def_id);
            args_binding = Some((args.name, args.span, def_id));
        }
        let mut block = self.lower_ergo_body(&stmt.body);
        if let Some((name, span, def_id)) = args_binding {
            // Entry arguments are source-visible locals, whether they are the
            // default text array or a package CLI record.
            block.statements.insert(
                0,
                HirStatement {
                    id: self.next_hir_id(),
                    kind: HirStatementKind::Local(radix_hir::HirLocal {
                        def_id,
                        name,
                        ty: Some(self.incipit_args_type()),
                        init: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: true,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                    }),
                    span,
                },
            );
        }
        // `exitus` supplies the block result; making it an effect statement
        // would discard the entry's authored exit value.
        if let Some(exitus) = &stmt.exitus {
            let exitus_expr = self.lower_expr(exitus);
            block.expr = Some(Box::new(exitus_expr));
        }
        self.pop_scope();
        HirStatementKind::Expr(HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Block(block),
            ty: None,
            span: self.current_span,
        })
    }

    /// Fallback for `ex` reaching single-statement lowering. Expansion is
    /// owned by [`lower_stmt_expanded`], so an `ex` here means the fan-out
    /// step was skipped; record `ex_destructuring_not_expanded` and recover
    /// with an error expression.
    fn lower_ex(&mut self, _stmt: &radix_syntax::ExtractStmt) -> HirStatementKind {
        self.error(radix_diagnostics::DiagnosticId::OwnDestructuringNotExpanded);
        HirStatementKind::Expr(error_expr(self, self.current_span))
    }

    /// Lower ordered `custodi` clauses without rewriting their exit behavior.
    ///
    /// Each clause retains its condition, normalized body block, and source span
    /// in a dedicated statement kind for downstream control-flow analysis. An
    /// empty clause list produces an error expression without a diagnostic here;
    /// parser-produced sections are expected to have at least one clause.
    fn lower_custodi(&mut self, stmt: &radix_syntax::GuardStmt) -> HirStatementKind {
        // The grammar requires at least one clause; an empty clause list is a
        // malformed tree, recovered as an error expression with no separate
        // diagnostic because no source shape produces it.
        if stmt.clauses.is_empty() {
            return HirStatementKind::Expr(error_expr(self, self.current_span));
        }

        let clauses = stmt
            .clauses
            .iter()
            .map(|clause| radix_hir::HirGuardClause {
                cond: self.lower_expr(&clause.cond),
                body: self.lower_ergo_body(&clause.body),
                span: clause.span,
            })
            .collect();

        HirStatementKind::Guard(radix_hir::HirGuard { clauses })
    }

    /// Put the block/loop/handler expression built by `lower_fac_expr` in statement position.
    fn lower_fac(&mut self, stmt: &radix_syntax::DoStmt) -> HirStatementKind {
        let expr = self.lower_fac_expr(stmt);
        HirStatementKind::Expr(expr)
    }

    /// Normalize `elige` to single-subject `Discerne` with ordered case arms.
    ///
    /// Case values become literal or payload-free variant patterns; an authored
    /// default adds the final wildcard arm, and no default adds no such arm.
    /// `exhaustive: false` preserves the absence of an `omnia` request rather than
    /// certifying coverage. The inner match expression's ID is recorded before
    /// optional catch wrapping, allowing re-emission to restore `elige` instead
    /// of spelling a structurally equivalent `discerne`.
    fn lower_elige(&mut self, elige_stmt: &radix_syntax::SwitchStmt) -> HirStatementKind {
        let scrutinee = self.lower_expr(&elige_stmt.expr);
        let mut arms = Vec::new();

        for case in &elige_stmt.cases {
            let mut patterns: Vec<_> = case
                .values
                .iter()
                .map(|value| self.lower_elige_case_pattern(value, case.span))
                .collect();
            let pattern = if patterns.len() == 1 {
                patterns.remove(0)
            } else {
                HirPattern::Or(patterns)
            };

            let block = self.lower_ergo_body(&case.body);
            let body = self.expr_from_block(block, case.span);
            arms.push(HirMatchArm {
                patterns: vec![pattern],
                body,
                span: case.span,
            });
        }

        if let Some(default) = &elige_stmt.default {
            let block = self.lower_ergo_body(&default.body);
            let body = self.expr_from_block(block, default.span);
            arms.push(HirMatchArm {
                patterns: vec![HirPattern::Wildcard],
                body,
                span: default.span,
            });
        }

        let expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Match {
                scrutinees: vec![scrutinee],
                arms,
                exhaustive: false,
            },
            ty: None,
            span: self.current_span,
        };

        // Surface fidelity: authored `elige` re-sugars with the `elige`
        // vocabulary (`switch`/`default` under `en`), never `discerne`/`casu _`.
        // Record the `Discerne` node's own id: a trailing `cape` wraps the
        // expression in a fresh node, but emission matches the inner id.
        self.presentation
            .exprs
            .mark(expr.id, radix_hir::HirExprMarkKind::SwitchExpression);
        let expr = self.with_optional_catch(elige_stmt.catch.as_ref(), expr);

        HirStatementKind::Expr(expr)
    }

    /// Lower one `elige` case to a literal or payload-free variant pattern.
    ///
    /// Literal conversion is shared with pattern lowering, including grouping
    /// around literals and negation directly over numeric literals. Names and
    /// member paths must resolve to variants; multi-segment qualifiers are
    /// validated before suffix lookup, and accepted qualified paths are retained
    /// for presentation. Two-segment members
    /// try a namespace-file variant, then a known enum child; other unresolved
    /// member shapes fall back to bare lookup of the final member name.
    ///
    /// Unsupported value shapes and failed variant resolution diagnose and return
    /// a wildcard placeholder, not an executable default case. The surrounding
    /// analysis must respect those diagnostics before consuming this match.
    fn lower_elige_case_pattern(
        &mut self,
        value: &radix_syntax::Expr,
        span: radix_lexer::Span,
    ) -> HirPattern {
        match &value.kind {
            // Grouped literal and variant patterns can use the same lowering
            // as their ungrouped counterparts; other expressions still need
            // ordered value-comparison lowering.
            radix_syntax::ExprKind::Paren(inner) => {
                let mut unwrapped = inner.as_ref();
                while let radix_syntax::ExprKind::Paren(nested) = &unwrapped.kind {
                    unwrapped = nested;
                }
                if self.is_elige_pattern_value(value) {
                    self.lower_elige_case_pattern(unwrapped, span)
                } else {
                    self.current_span = span;
                    self.error(radix_diagnostics::DiagnosticId::SwitchCaseValueShape);
                    HirPattern::Wildcard
                }
            }
            radix_syntax::ExprKind::Literal(lit) => pattern::lower_literal(self, lit, span),
            radix_syntax::ExprKind::KeywordLiteral(keyword) => {
                pattern::lower_literal(self, &keyword.literal, span)
            }
            // `casu -1` / `casu -∞`: a minus directly over a number literal
            // stays a literal pattern; `lower_negated_literal` rejects a
            // non-number operand.
            radix_syntax::ExprKind::Unary(unary)
                if unary.op == radix_syntax::UnOp::Neg
                    && let Some(lit) = unary.operand.kind.literal() =>
            {
                pattern::lower_negated_literal(self, lit, span)
            }
            radix_syntax::ExprKind::Ident(ident) => {
                self.lower_elige_variant_pattern(ident.name, span)
            }
            radix_syntax::ExprKind::Member(member) => {
                // A member chain with leading path segments must resolve the
                // leading path as a real qualifier before the penultimate
                // segment can name the parent enum/union — `casu missing.A.X
                // { }` must never silently bind the local `A.X` through the
                // bare-name fallback.
                if let Some(segments) = member_segments(member) {
                    if segments.len() >= 3 {
                        match self.resolver.qualified_variant_path(&segments) {
                            crate::QualifiedVariantPathLookup::Variant(def_id) => {
                                self.record_variant_path(def_id, &segments);
                                return HirPattern::Variant(def_id, Vec::new());
                            }
                            crate::QualifiedVariantPathLookup::UnknownVariant
                            | crate::QualifiedVariantPathLookup::NotQualified => {
                                self.current_span = span;
                                self.error(radix_diagnostics::DiagnosticId::LowerUnknownVariant);
                                return HirPattern::Wildcard;
                            }
                        }
                    }
                    if segments.len() == 2
                        && let Some((def_id, _)) = self
                            .resolver
                            .namespace_file_variant(segments[0], segments[1])
                    {
                        self.record_variant_path(def_id, &segments);
                        return HirPattern::Variant(def_id, Vec::new());
                    }
                }
                // Qualified `casu A.X`: resolve the suffix against A's union
                // when A is a known union/enum; otherwise fall back to the
                // bare-name path (single-union behavior preserved).
                if let radix_syntax::ExprKind::Ident(base) = &member.object.kind
                    && let Some(base_def) = self.lookup_name(base.name)
                    && self
                        .resolver
                        .get_symbol(base_def)
                        .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Enum)
                {
                    if let Some(variant_def) =
                        self.resolver.variant_child(base_def, member.member.name)
                    {
                        if let Some(segments) = member_segments(member) {
                            self.record_variant_path(variant_def, &segments);
                        }
                        return HirPattern::Variant(variant_def, Vec::new());
                    }
                    self.current_span = span;
                    self.error(radix_diagnostics::DiagnosticId::SwitchCaseValueShape);
                    return HirPattern::Wildcard;
                }
                self.lower_elige_variant_pattern(member.member.name, span)
            }
            _ => {
                self.current_span = span;
                self.error(radix_diagnostics::DiagnosticId::SwitchCaseValueShape);
                HirPattern::Wildcard
            }
        }
    }

    /// Identify values routed through the existing switch-pattern lowering.
    /// A true result does not imply that variant resolution or typing succeeds.
    /// Grouped members and keyword literals require the same resolution checks
    /// as the grouped-pattern path, rather than guessing from their spelling.
    fn is_elige_pattern_value(&self, value: &radix_syntax::Expr) -> bool {
        let mut unwrapped = value;
        let mut grouped = false;
        while let radix_syntax::ExprKind::Paren(inner) = &unwrapped.kind {
            grouped = true;
            unwrapped = inner;
        }
        if !grouped {
            return match &unwrapped.kind {
                radix_syntax::ExprKind::Literal(_)
                | radix_syntax::ExprKind::KeywordLiteral(_)
                | radix_syntax::ExprKind::Ident(_)
                | radix_syntax::ExprKind::Member(_) => true,
                radix_syntax::ExprKind::Unary(unary) => {
                    unary.op == radix_syntax::UnOp::Neg && unary.operand.kind.literal().is_some()
                }
                _ => false,
            };
        }
        match &unwrapped.kind {
            radix_syntax::ExprKind::Literal(_) | radix_syntax::ExprKind::Ident(_) => true,
            radix_syntax::ExprKind::Member(member) => {
                member_segments(member).is_some_and(|segments| match segments.as_slice() {
                    [namespace, variant] => {
                        self.resolver
                            .namespace_file_variant(*namespace, *variant)
                            .is_some()
                            || self.lookup_name(*namespace).is_some_and(|def| {
                                self.resolver
                                    .get_symbol(def)
                                    .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Enum)
                            })
                    }
                    [_, _, _, ..] => matches!(
                        self.resolver.qualified_variant_path(&segments),
                        crate::QualifiedVariantPathLookup::Variant(_)
                    ),
                    _ => false,
                })
            }
            radix_syntax::ExprKind::KeywordLiteral(_) => {
                self.resolver.shadowed_builtin(unwrapped.id).is_none()
            }
            radix_syntax::ExprKind::Unary(unary) => {
                unary.op == radix_syntax::UnOp::Neg
                    && match &unary.operand.kind {
                        radix_syntax::ExprKind::Literal(_) => true,
                        radix_syntax::ExprKind::KeywordLiteral(_) => {
                            self.resolver.shadowed_builtin(unary.operand.id).is_none()
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// Resolve one bare variant name (`casu rubrum`) to a variant pattern.
    /// The name must resolve — as a local binding or through the resolver's
    /// bare-variant lookup — to a symbol of variant kind; anything else,
    /// including an ambiguous bare name, declines with
    /// `elige_case_value_shape` and a wildcard pattern so the arm keeps a
    /// well-formed shape for later passes.
    fn lower_elige_variant_pattern(&mut self, name: radix_lexer::Symbol, span: Span) -> HirPattern {
        let Some(def_id) =
            self.lookup_name(name)
                .or_else(|| match self.resolver.lookup_variant_bare(name) {
                    crate::BareVariantLookup::Single(def_id) => Some(def_id),
                    crate::BareVariantLookup::Ambiguous { .. } | crate::BareVariantLookup::None => {
                        None
                    }
                })
        else {
            self.current_span = span;
            self.error(radix_diagnostics::DiagnosticId::SwitchCaseValueShape);
            return HirPattern::Wildcard;
        };
        if matches!(
            self.resolver.get_symbol(def_id).map(|symbol| symbol.kind),
            Some(crate::SymbolKind::Variant)
        ) {
            HirPattern::Variant(def_id, Vec::new())
        } else {
            self.current_span = span;
            self.error(radix_diagnostics::DiagnosticId::SwitchCaseValueShape);
            HirPattern::Wildcard
        }
    }

    /// Lower multi-subject `discerne` while isolating explicit pattern-arm bindings.
    ///
    /// Subjects lower in the enclosing scope before any patterns. Each explicit
    /// arm gets a temporary scope for `pattern::lower_pattern` and its body; that
    /// scope is removed before the next arm. A default has one wildcard per
    /// scrutinee. Bodies remain block expressions, and the authored `omnia` flag
    /// is preserved as `exhaustive`, not computed as a proof here.
    ///
    /// A missing subject diagnoses and installs one error scrutinee. Missing arm
    /// patterns diagnose and install one wildcard; other pattern-count mismatches
    /// diagnose without padding or discarding patterns. Thus even the recovered
    /// node can have unequal subject/pattern counts and is not analysis-ready.
    fn lower_discerne(&mut self, discerne_stmt: &radix_syntax::MatchStmt) -> HirStatementKind {
        if let [subject] = discerne_stmt.subjects.as_slice()
            && let radix_syntax::ExprKind::Ident(ident) = &subject.kind
            && self.is_policy_param(ident.name)
        {
            return self.lower_policy_discerne(ident, discerne_stmt);
        }

        let scrutinees = match discerne_stmt.subjects.as_slice() {
            // A subject-less `discerne` is malformed; one error scrutinee
            // keeps the node shape so arms still lower.
            [] => {
                self.error(radix_diagnostics::DiagnosticId::MatchSubjectRequired);
                vec![error_expr(self, self.current_span)]
            }
            many => many.iter().map(|expr| self.lower_expr(expr)).collect(),
        };

        let mut arms = Vec::new();
        for arm in &discerne_stmt.arms {
            self.current_span = arm.span;
            self.push_scope();

            // Pattern lowering may bind names, so each arm receives its own
            // scope before the arm body is lowered.
            let patterns = match arm.patterns.as_slice() {
                [] => {
                    self.error(radix_diagnostics::DiagnosticId::MatchCasePatternRequired);
                    vec![HirPattern::Wildcard]
                }
                many => {
                    let lowered: Vec<_> = many
                        .iter()
                        .map(|pattern| pattern::lower_pattern(self, pattern))
                        .collect();
                    // Report the count mismatch but keep the lowered
                    // patterns: the node stays analyzable and the diagnostic
                    // already names the arm.
                    if lowered.len() != scrutinees.len() {
                        self.error(radix_diagnostics::DiagnosticId::MatchPatternCount);
                    }
                    lowered
                }
            };

            let block = self.lower_ergo_body(&arm.body);
            let body = self.expr_from_block(block, arm.span);
            arms.push(HirMatchArm {
                patterns,
                body,
                span: arm.span,
            });
            self.pop_scope();
        }

        if let Some(default) = &discerne_stmt.default {
            let block = self.lower_ergo_body(&default.body);
            let body = self.expr_from_block(block, default.span);
            // The default arm matches every subject: one wildcard per
            // scrutinee, at least one so the malformed zero-subject node
            // still carries a matching arm.
            arms.push(HirMatchArm {
                patterns: (0..scrutinees.len().max(1))
                    .map(|_| HirPattern::Wildcard)
                    .collect(),
                body,
                span: default.span,
            });
        }

        let expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Match {
                scrutinees,
                arms,
                exhaustive: discerne_stmt.exhaustive,
            },
            ty: None,
            span: self.current_span,
        };
        if discerne_stmt.default.is_some() {
            self.presentation
                .exprs
                .mark(expr.id, radix_hir::HirExprMarkKind::MatchDefault);
        }

        HirStatementKind::Expr(expr)
    }

    /// Lower a compile-time policy dispatch (`discerne P { casu a { ... } ceterum { ... } }`).
    ///
    /// Arm patterns must be bare policy member identifiers, wildcards (`_`), or
    /// `aut`/`or` combinations thereof; qualified paths, literals, and bindings are
    /// rejected with `SEM011:policy_dispatch_pattern_invalid`. Domain membership and
    /// exhaustiveness are verified at definition time by typecheck and `exhaustive`.
    fn lower_policy_discerne(
        &mut self,
        param_ident: &radix_syntax::Ident,
        discerne_stmt: &radix_syntax::MatchStmt,
    ) -> HirStatementKind {
        let mut arms = Vec::with_capacity(
            discerne_stmt.arms.len() + usize::from(discerne_stmt.default.is_some()),
        );
        for arm in &discerne_stmt.arms {
            self.current_span = arm.span;
            self.push_scope();
            let pattern = match arm.patterns.as_slice() {
                [] => {
                    self.error(DiagnosticId::MatchCasePatternRequired);
                    radix_hir::HirPolicyPattern::Wildcard
                }
                [single] => self.lower_policy_pattern(single, arm.span),
                [first, ..] => {
                    self.error(DiagnosticId::MatchPatternCount);
                    self.lower_policy_pattern(first, arm.span)
                }
            };
            let block = self.lower_ergo_body(&arm.body);
            let body = self.expr_from_block(block, arm.span);
            arms.push(radix_hir::HirPolicyDispatchArm {
                pattern,
                is_default: false,
                body,
                span: arm.span,
            });
            self.pop_scope();
        }
        if let Some(default) = &discerne_stmt.default {
            self.push_scope();
            let block = self.lower_ergo_body(&default.body);
            let body = self.expr_from_block(block, default.span);
            arms.push(radix_hir::HirPolicyDispatchArm {
                pattern: radix_hir::HirPolicyPattern::Wildcard,
                is_default: true,
                body,
                span: default.span,
            });
            self.pop_scope();
        }
        let expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::PolicyDispatch {
                param: param_ident.name,
                param_span: param_ident.span,
                arms,
                exhaustive: discerne_stmt.exhaustive,
            },
            ty: None,
            span: self.current_span,
        };
        HirStatementKind::Expr(expr)
    }

    fn lower_policy_pattern(
        &mut self,
        pattern: &radix_syntax::Pattern,
        arm_span: Span,
    ) -> radix_hir::HirPolicyPattern {
        match pattern {
            radix_syntax::Pattern::Wildcard(_) => radix_hir::HirPolicyPattern::Wildcard,
            radix_syntax::Pattern::Ident(ident, None) => {
                radix_hir::HirPolicyPattern::Member(ident.name)
            }
            radix_syntax::Pattern::Type(ty, None)
                if matches!(
                    &ty.kind,
                    radix_syntax::TypeExprKind::Named(_, args) if args.is_empty()
                ) =>
            {
                let radix_syntax::TypeExprKind::Named(ident, _) = &ty.kind else {
                    return radix_hir::HirPolicyPattern::Wildcard;
                };
                radix_hir::HirPolicyPattern::Member(ident.name)
            }
            radix_syntax::Pattern::Or(alternatives) => radix_hir::HirPolicyPattern::Or(
                alternatives
                    .iter()
                    .map(|alt| self.lower_policy_pattern(alt, arm_span))
                    .collect(),
            ),
            _ => {
                self.push_error(
                    DiagnosticId::PolicyDispatchPatternInvalid,
                    SemanticErrorKind::OperandTypesInvalid,
                    Vec::new(),
                    arm_span,
                );
                radix_hir::HirPolicyPattern::Wildcard
            }
        }
    }

    /// Build a `Si` expression shared by statement `si` and nested `sin si` arms.
    ///
    /// The optional `cape` is attached to the then arm, not wrapped around the
    /// entire conditional: the `secus` chain lowers separately as the else block.
    /// Missing handler/else syntax stays `None`. Braced bodies open lexical scopes
    /// through `lower_block`; compact bodies use `lower_ergo_body`'s statement path.
    /// This constructs an untyped conditional and does not check the condition.
    fn lower_si_expr(&mut self, if_stmt: &radix_syntax::IfStmt) -> HirExpression {
        let cond = self.lower_expr(&if_stmt.cond);
        let then_block = self.lower_ergo_body(&if_stmt.then);
        let then_catch = if_stmt
            .catch
            .as_ref()
            .map(|catch| Box::new(self.lower_cape_clause(catch)));
        let else_block = if_stmt
            .else_
            .as_ref()
            .map(|secus| self.lower_secus_clause(secus));

        HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::If {
                cond: Box::new(cond),
                then_block,
                then_catch,
                else_block,
            },
            ty: None,
            span: self.current_span,
        }
    }

    /// Normalize one `secus` arm to the enclosing conditional's else block.
    ///
    /// A nested `sin` becomes a conditional tail expression, preserving the
    /// right-nested chain. Braced arms use `lower_block` and its local scope;
    /// compact arms expand statements in the existing scope and attach their
    /// trivia once to the run. Branch-link comments have a distinct presentation owner so the
    /// formatter can place them before `sin`/`secus`, not inside the branch body. An optional
    /// `cape` wraps the complete arm block in a handled tail expression.
    fn lower_secus_clause(&mut self, clause: &radix_syntax::ElseClause) -> HirBlock {
        match clause {
            radix_syntax::ElseClause::ElseIf {
                stmt,
                leading_trivia,
            } => {
                let expr = self.lower_si_expr(stmt);
                self.attach_continuation_trivia(leading_trivia, Some(expr.id), stmt.cond.span);
                self.block_from_expr(expr)
            }
            radix_syntax::ElseClause::Block {
                body,
                catch,
                leading_trivia,
            } => {
                let mut block = self.lower_block(body);
                if let Some(catch) = catch {
                    let cape = self.lower_cape_clause(catch);
                    let expr = self.handled_block_expr(block, cape, body.span);
                    block = self.block_from_expr(expr);
                }
                let owner = block
                    .expr
                    .as_ref()
                    .map(|expr| expr.id)
                    .or_else(|| block.statements.first().map(|stmt| stmt.id));
                self.attach_continuation_trivia(leading_trivia, owner, body.span);
                block
            }
            radix_syntax::ElseClause::Stmt {
                stmt,
                catch,
                leading_trivia,
            } => {
                let lowered = lower_stmt_expanded(self, stmt);
                self.attach_stmt_trivia(stmt, &lowered);
                let mut block = HirBlock::simple(lowered, None, stmt.span);
                if let Some(catch) = catch {
                    let cape = self.lower_cape_clause(catch);
                    let expr = self.handled_block_expr(block, cape, stmt.span);
                    block = self.block_from_expr(expr);
                }
                let owner = block
                    .expr
                    .as_ref()
                    .map(|expr| expr.id)
                    .or_else(|| block.statements.first().map(|stmt| stmt.id));
                self.attach_continuation_trivia(leading_trivia, owner, stmt.span);
                block
            }
        }
    }

    /// Attach comments at a branch continuation to a branch-specific HIR owner.
    ///
    /// Newline-only trivia is deliberately ignored: continuations stay attached regardless of
    /// authored spacing. A branch has either its nested conditional expression or its first
    /// rendered body node as owner. Empty commented branches have
    /// no stable render slot and are diagnosed rather than silently losing the comment.
    fn attach_continuation_trivia(
        &mut self,
        source: &[radix_syntax::Trivia],
        owner: Option<radix_hir::HirId>,
        span: Span,
    ) {
        let trivia = Self::hir_trivia(source);
        if !trivia
            .iter()
            .any(|item| matches!(item, radix_hir::HirTrivia::CommentLine { .. }))
        {
            return;
        }
        let Some(owner) = owner else {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::CommentWithoutOwner,
                Vec::new(),
                span,
            );
            return;
        };
        self.register_attachment(
            radix_hir::HirTriviaOwnerKind::Continuation,
            Some(radix_hir::HirOwnerRef::Hir(owner)),
            trivia,
        );
    }

    /// Lift a lowered dispatch-arm block into an untyped expression at `span`.
    /// The wrapper gets a fresh ID while retaining the block's statements, tail,
    /// breakability, and structural end; it does not reopen a lowering scope.
    fn expr_from_block(&mut self, block: HirBlock, span: Span) -> HirExpression {
        HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Block(block),
            ty: None,
            span,
        }
    }

    /// Put an already-lowered expression in a synthetic block's tail slot.
    ///
    /// Used by conditionals and handled bodies when HIR requires a block. The
    /// expression and its ID are moved unchanged; there are no effect statements,
    /// no new HIR ID, and no authored structural end or breakable marker. The block
    /// takes `current_span`, not necessarily `expr.span`. No scope or trivia owner
    /// is created, and no diagnostics are emitted by this wrapper.
    pub(super) fn block_from_expr(&mut self, expr: HirExpression) -> HirBlock {
        HirBlock::simple(Vec::new(), Some(Box::new(expr)), self.current_span)
    }

    /// Lower a `cape` with a fresh binding visible only inside its handler body.
    ///
    /// A temporary scope encloses `lower_block` so the handler name survives the
    /// body's nested lexical scope but cannot leak into the protected expression
    /// or following code. `binding_ty: None` defers the caught error type to
    /// typecheck. The handler retains `catch.span` and any body diagnostics.
    fn lower_cape_clause(&mut self, catch: &radix_syntax::CatchClause) -> radix_hir::HirCatch {
        self.push_scope();
        let catch_def_id = self.next_def_id();
        self.bind_local(catch.binding.name, catch_def_id);
        let body = self.lower_block(&catch.body);
        self.pop_scope();
        let trivia = Self::hir_trivia(&catch.leading_trivia);
        if trivia
            .iter()
            .any(|item| matches!(item, radix_hir::HirTrivia::CommentLine { .. }))
        {
            self.register_attachment(
                radix_hir::HirTriviaOwnerKind::Continuation,
                Some(radix_hir::HirOwnerRef::Def(catch_def_id)),
                trivia,
            );
        }
        radix_hir::HirCatch {
            binding_def_id: catch_def_id,
            binding_name: catch.binding.name,
            binding_ty: None,
            body,
            span: catch.span,
        }
    }

    /// Lift an expression to a block tail and pair it with an already-lowered catch.
    /// The outer handled node takes `current_span` at this call, which can have
    /// changed while lowering the handler; the original body keeps its own span.
    fn handled_expr(&mut self, body: HirExpression, catch: radix_hir::HirCatch) -> HirExpression {
        let span = self.current_span;
        let body = self.block_from_expr(body);
        self.handled_block_expr(body, catch, span)
    }

    /// Optionally attach a catch to a completed loop or dispatch expression.
    /// `None` returns the expression unchanged, including its ID. `Some` lowers
    /// the handler in a separate scope, then wraps the whole expression in a new
    /// `Handled` node; the inner ID remains usable by presentation witnesses.
    fn with_optional_catch(
        &mut self,
        catch: Option<&radix_syntax::CatchClause>,
        expr: HirExpression,
    ) -> HirExpression {
        if let Some(catch) = catch {
            let cape = self.lower_cape_clause(catch);
            self.handled_expr(expr, cape)
        } else {
            expr
        }
    }

    /// Pair a lowered block and catch in a fresh, untyped `Handled` expression.
    /// The caller supplies the wrapper span. Binding/type compatibility is not
    /// checked here: this only records the handler boundary that downstream
    /// analysis and execution use for recoverable errors from the body.
    fn handled_block_expr(
        &mut self,
        body: HirBlock,
        catch: radix_hir::HirCatch,
        span: Span,
    ) -> HirExpression {
        HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Handled {
                body,
                catch: Box::new(catch),
            },
            ty: None,
            span,
        }
    }

    /// Lower a fac block and its optional handler.
    pub(super) fn lower_fac_expr(&mut self, stmt: &radix_syntax::DoStmt) -> HirExpression {
        self.body_frames.push(BodyFrame::Breakable);
        let mut block = self.lower_block(&stmt.body);
        self.body_frames.pop();
        block.discipline = stmt.discipline;
        block.breakable = Some(match stmt.modifier {
            radix_syntax::DoModifier::All => radix_hir::HirBreakableKind::DoAll,
            radix_syntax::DoModifier::Batch => radix_hir::HirBreakableKind::DoBatch,
            radix_syntax::DoModifier::Device => radix_hir::HirBreakableKind::DoDevice,
            radix_syntax::DoModifier::Eligible => radix_hir::HirBreakableKind::DoEligible,
            radix_syntax::DoModifier::None => radix_hir::HirBreakableKind::Do,
        });
        let expr = HirExpression {
            id: self.next_hir_id(),
            kind: HirExpressionKind::Block(block),
            ty: None,
            span: self.current_span,
        };

        if let Some(catch) = &stmt.catch {
            let cape = self.lower_cape_clause(catch);
            self.handled_expr(expr, cape)
        } else {
            expr
        }
    }
}

/// Facts returned from single-source loop-head lowering in source order.
///
/// The coordinate list is empty without `apud`. Definition IDs and symbols
/// belong to this lowerer's run. The block contains any destructuring
/// projections before the authored body statements; all temporary lowering
/// scopes have been popped before it is returned.
struct PendingLabeledCoordinate {
    slot: u32,
    stmt_id: radix_hir::HirId,
    label_local: radix_hir::DefId,
    label: radix_lexer::Symbol,
    position_local: radix_hir::DefId,
}

type IteraScopeResult = (
    Vec<(radix_hir::DefId, radix_lexer::Symbol)>,
    usize,
    Option<radix_hir::HirLoopGuard>,
    Option<Box<HirExpression>>,
    HirBlock,
    Option<(radix_hir::DefId, radix_hir::HirId)>,
    Vec<PendingLabeledCoordinate>,
);

/// The lowered element binding [`enter_itera_scope` installs]: its pattern,
/// chosen (possibly hidden) name, definition, synthetic identifier syntax
/// referring to that name, and the binder's optional conversion tail.
struct IteraElement<'a> {
    pattern: &'a radix_syntax::BindingPattern,
    name: radix_lexer::Symbol,
    def: radix_hir::DefId,
    syntax: &'a radix_syntax::Expr,
    tail: Option<&'a radix_syntax::ConversionTail>,
}

/// Lower a single-source loop body under its coordinate, lane, and element bindings.
///
/// The caller supplies the chosen element name/ID and synthetic syntax referring
/// to that name. `clause.sources` must be nonempty, and a top-level wildcard
/// must already have been rejected. Coordinates bind first, then the element;
/// the `thread lane` directive is carried as node data and binds nothing.
/// Object binders may copy the iterable's annotation
/// labels onto that element before projecting it.
///
/// Array/object projections bind their names before the authored body is lowered
/// and are prepended to its statements, so they run anew for each loop element.
/// Identifier binders need no projection statements because `Itera` binds them
/// directly. The lane is retained as node metadata, not an emitted `HirLocal`;
/// target-specific interpretation belongs to later lowering. The loop-head scope
/// is removed on return, while IDs, label rows, and presentation records remain.
fn enter_itera_scope(
    lowerer: &mut Lowerer,
    iter_stmt: &IteraLowerInput<'_>,
    clause: &radix_syntax::ForClause,
    element: IteraElement<'_>,
) -> IteraScopeResult {
    let IteraElement {
        pattern: first_binding,
        name: binding_name,
        def: binding,
        syntax: binding_expr,
        tail,
    } = element;
    lowerer.push_scope();
    let mut coordinate_bindings = Vec::new();
    let mut pending_labels = Vec::new();
    for (slot, (label, ident)) in iter_stmt.apud.first_labeled().into_iter().enumerate() {
        let pos_def = lowerer.next_def_id();
        lowerer.bind_local(ident.name, pos_def);
        coordinate_bindings.push((pos_def, ident.name));
        if let Some(label_ident) = label {
            let label_def = lowerer.next_def_id();
            lowerer.bind_local(label_ident.name, label_def);
            pending_labels.push((slot, label_def, label_ident.name, label_ident.span, pos_def));
        }
    }
    // The `filum` word is a directive, not a binding: it enters no scope. The
    // lane-domain id minted by the caller is carried as node data only.
    if tail.is_none() && !matches!(first_binding, radix_syntax::BindingPattern::NameHole(_)) {
        lowerer.bind_local(binding_name, binding);
    }
    if matches!(first_binding, radix_syntax::BindingPattern::Object { .. }) {
        lowerer.record_itera_element_labels(&clause.sources[0], binding);
    }
    let pattern_locals = match first_binding {
        radix_syntax::BindingPattern::Array { .. } => lowerer.lower_array_destructure_pattern(
            first_binding,
            binding_expr,
            iter_stmt.mutability,
            false,
        ),
        radix_syntax::BindingPattern::Object { .. } => lowerer.lower_object_destructure_pattern(
            first_binding,
            binding_expr,
            iter_stmt.mutability,
            false,
        ),
        radix_syntax::BindingPattern::Ident(_)
        | radix_syntax::BindingPattern::Wildcard(_)
        | radix_syntax::BindingPattern::NameHole(_) => Vec::new(),
    };
    let tail_local = match (tail, first_binding) {
        (Some(tail), radix_syntax::BindingPattern::Ident(ident)) => {
            let mutable = iter_stmt.mutability == radix_syntax::AstMutability::Mutable;
            Some(
                lowerer
                    .lower_itera_conversio_tail(ident, binding, tail, mutable)
                    .0,
            )
        }
        _ => None,
    };
    let conversion = tail_local.as_ref().map(|local| (binding, local.id));
    let (guard, filter, mut body) = lowerer.lower_itera_leaf(iter_stmt);
    let mut head_locals = pattern_locals;
    head_locals.extend(tail_local);
    let mut labeled_coords = Vec::with_capacity(pending_labels.len());
    for (slot, label_def, label_name, label_span, pos_def) in pending_labels {
        let subject_id = lowerer.next_hir_id();
        let field_id = lowerer.next_hir_id();
        let stmt_id = lowerer.next_hir_id();
        head_locals.push(HirStatement {
            id: stmt_id,
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id: label_def,
                name: label_name,
                ty: None,
                init: Some(HirExpression {
                    id: field_id,
                    kind: HirExpressionKind::Field(
                        Box::new(HirExpression {
                            id: subject_id,
                            kind: HirExpressionKind::Path(binding),
                            ty: None,
                            span: label_span,
                        }),
                        label_name,
                    ),
                    ty: None,
                    span: label_span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: label_span,
        });
        labeled_coords.push(PendingLabeledCoordinate {
            slot: u32::try_from(slot).unwrap_or(u32::MAX),
            stmt_id,
            label_local: label_def,
            label: label_name,
            position_local: pos_def,
        });
    }
    let guard_prelude_len = head_locals.len();
    body.statements.splice(0..0, head_locals);
    lowerer.pop_scope();
    (
        coordinate_bindings,
        guard_prelude_len,
        guard,
        filter,
        body,
        conversion,
        labeled_coords,
    )
}

/// Classify places whose syntax may be reused without hoisting a computation.
///
/// Identifiers, `ego`, recursively parenthesized places, and plain member chains
/// rooted at either are accepted. Calls, indexing, and optional chains are not.
/// This is a syntactic predicate, not type or alias analysis: it does not resolve
/// names, establish ownership, or ensure that later bindings cannot shadow them.
fn is_pure_place(expr: &radix_syntax::Expr) -> bool {
    match &expr.kind {
        radix_syntax::ExprKind::Ident(_) | radix_syntax::ExprKind::Self_(_) => true,
        radix_syntax::ExprKind::Paren(inner) => is_pure_place(inner),
        radix_syntax::ExprKind::Member(member) => is_pure_place(&member.object),
        _ => false,
    }
}
