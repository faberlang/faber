//! Lowering for compile-time initializers and build-time file embeds
//! (`insere "path"`).
//!
//! Two surfaces live here because one legality rule joins them: an
//! `insere "path"` embed is admitted only inside a compile-time initializer
//! tree, and a `praefixum { … }` build-time block only as the whole of one.
//! The initializer surface itself is shared by every `=` position — a
//! module-level constant, a block `=` local, and a genus field default —
//! which is why declaration lowering (`lower/decl.rs`) and statement
//! lowering (`lower/stmt.rs`) both route initializers through
//! `lower_compile_time_initializer` instead of the plain expression path.
//!
//! An embed outside that context is a recoverable diagnostic
//! (`insere_outside_constant`) plus an `Error` node, never an abort: the rest
//! of the tree keeps lowering so later passes can report more. A legal embed
//! lowers to a typeless `Insere` node carrying only the authored path symbol;
//! typecheck types it from the slot it fills (`passes/typecheck/insere.rs`),
//! and the `insere_fold` pass then replaces it with the file's literal, so no
//! `Insere` node survives into backends. The node id is also recorded in the
//! presentation sidecar (`insere_exprs`) with the same path: that record is
//! how Faber re-emission prints the authored embed instead of the folded
//! bytes.

use super::Lowerer;
use crate::SemanticErrorKind;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirInsere};
use radix_syntax::{Expr, ExprKind, InsereExpr};

impl Lowerer<'_> {
    /// Lower the initializer of a compile-time binding: a module constant, a
    /// block-level `=` local, or a genus field default.
    ///
    /// Entering an initializer increments the compile-time depth that admits
    /// `insere` embeds anywhere inside it, and leaving restores it. The depth
    /// is a counter rather than a flag because initializers nest: a
    /// `praefixum` body containing its own `=` constants re-enters this
    /// function while the outer initializer is still open.
    ///
    /// A `praefixum { … }` body is the one form that does not go through the
    /// ordinary expression path: it is legal only as the whole initializer and
    /// lowers to `Praefixum(Block)` for the driver's build-time evaluation.
    /// Every other occurrence of `praefixum` reaches expression lowering,
    /// which rejects it there.
    pub(super) fn lower_compile_time_initializer(&mut self, init: &Expr) -> HirExpression {
        self.compile_time_depth += 1;
        let lowered = match &init.kind {
            ExprKind::Praefixum(praefixum) => {
                self.current_span = init.span;
                let id = self.next_hir_id();
                let kind = self.lower_praefixum(praefixum, init.span);
                HirExpression {
                    id,
                    kind,
                    ty: None,
                    span: init.span,
                }
            }
            _ => self.lower_expr(init),
        };
        self.compile_time_depth -= 1;
        lowered
    }

    /// Lower `insere "path"` once the parser has claimed the embed form.
    ///
    /// `id` is the node id the caller allocated for the embed expression and
    /// `span` is that expression's span. At compile-time depth zero the embed
    /// is refused: the `insere_outside_constant` issue is recorded with the
    /// authored path text and the returned kind is `Error`, so the enclosing
    /// expression still lowers. At any deeper depth the authored path symbol
    /// is recorded in the presentation `insere_exprs` table against `id` —
    /// the re-emitter's anchor for the authored spelling — and the node
    /// carries the same symbol untyped; the slot's type and the file's bytes
    /// belong to typecheck and the fold pass.
    pub(super) fn lower_insere(
        &mut self,
        insere: &InsereExpr,
        id: HirId,
        span: radix_lexer::Span,
    ) -> HirExpressionKind {
        if self.compile_time_depth == 0 {
            let path = self.interner.resolve(insere.path).to_owned();
            self.push_error(
                SemanticErrorKind::InsereInvalid,
                vec![
                    DiagnosticArg::new("issue", "insere_outside_constant"),
                    DiagnosticArg::new("path", path),
                ],
                span,
            );
            return HirExpressionKind::Error;
        }
        self.presentation.insere_exprs.push(HirInsere {
            expr: id,
            path: insere.path,
        });
        HirExpressionKind::Insere(insere.path)
    }
}
