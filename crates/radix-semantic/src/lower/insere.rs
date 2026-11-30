//! Admission of compile-time initializer trees and authored file embeds.
//!
//! Declaration and statement lowering call `lower_compile_time_initializer` for module
//! constants, compile-time locals, and genus field defaults. Its nesting counter admits
//! `insere "path"` throughout the initializer tree; only an initializer whose root is
//! `ExprKind::Praefixum` takes the build-time-block path. Ordinary expression lowering
//! rejects `praefixum` in every other position. This is a context check, not a check that
//! the initializer can actually be evaluated at compile time.
//!
//! The input AST and path symbols must belong to the lowerer's interner. An admitted
//! embed produces an untyped `Insere` expression kind and an `insere_exprs` presentation
//! record keyed by the caller's `HirId`. Outside an initializer it instead records
//! `InsereInvalid` / `insere_outside_constant` and returns `Error`, with no path witness.
//! Lowering continues so other syntax can be diagnosed; the semantic coordinator stops
//! before typecheck if lowering reported errors.
//!
//! No file is opened and no build-time code is executed here. Expected-type admission
//! lives in `passes/typecheck/insere.rs`; after successful typecheck, `passes/insere_fold.rs`
//! consumes driver-supplied file contents and replaces embeds with literals or error
//! nodes. It preserves the expression ID so Faber re-emission can recover the authored
//! path from the sidecar rather than print the folded contents.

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
    /// which rejects it there. The returned expression has `ty: None`; its span
    /// is the initializer's span, and its IDs come from this lowering run.
    /// Depth is restored on normal return, including diagnostic recovery.
    ///
    /// # Errors
    ///
    /// Nested lowering appends diagnostics to the lowerer and may return recovery
    /// expressions. This function does not prove constant evaluability or perform
    /// file access; it only establishes the initializer context.
    pub(super) fn lower_compile_time_initializer(&mut self, init: &Expr) -> HirExpression {
        self.compile_time_depth += 1;
        let lowered = match &init.kind {
            ExprKind::Praefixum(praefixum) => {
                // Bypass ordinary expression rejection only at the initializer root;
                // the block's children still use normal expression lowering.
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
    /// belong to typecheck and the fold pass. The caller must wrap this kind in
    /// an expression with the same `id` and `span`, and `insere.path` must belong
    /// to the shared interner. Neither existence nor safety of that path is
    /// checked here.
    ///
    /// # Errors
    ///
    /// At depth zero, appends `InsereInvalid` with issue `insere_outside_constant`
    /// and returns `Error`. Otherwise returns `Insere`, without reading a file.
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
        self.presentation.exprs.push_insere(HirInsere {
            expr: id,
            path: insere.path,
        });
        HirExpressionKind::Insere(insere.path)
    }
}
