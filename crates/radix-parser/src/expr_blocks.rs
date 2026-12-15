//! Block-bearing expression parsers (`praefixum`, `insere`, `capta`).

use super::*;
use radix_syntax::{ComptimeExpr, EmbedExpr, Expr, ExprKind, TrapExpr};

impl Parser {
    /// Parse `praefixum { … }` as a block-bearing build-time initializer node.
    ///
    /// A parenthesized operand is rejected with `praefixum_expression_form_retired`.
    /// The block is retained for later analysis, not executed during parsing.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   praefixum-expr := `praefixum` block
    /// ```
    pub(super) fn parse_comptime_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Praefixum)?;
        if self.check(&TokenKind::LParen) {
            return Err(self.invalid_expression_error(DiagnosticId::ComptimeExpressionFormRetired));
        }
        let body = self.parse_block()?;

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Comptime(ComptimeExpr { body }),
            span,
        })
    }

    /// Consume the already-matched keyword and string in `insere "path"`.
    ///
    /// The caller supplies the second token's interned `path`; this infallible
    /// helper trusts that lookahead and records its source span. It does not
    /// access the filesystem or validate embed placement; later analysis does.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   insere-expr := `insere` STRING
    /// ```
    pub(super) fn parse_embed_expr(&mut self, path: Symbol) -> Expr {
        let start = self.current_span();
        self.advance();
        let path_span = self.current_span();
        self.advance();
        Expr {
            id: self.next_id(),
            kind: ExprKind::Embed(EmbedExpr { path, path_span }),
            span: start.merge(path_span),
        }
    }

    /// Parse `capta { ... }`, the capture-boundary expression.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   trap-expr := `capta` block
    /// ```
    ///
    /// `parse_block` owns both braces. The body is preserved for later semantic
    /// capture/exit analysis; this helper attaches no `cape` clause or `dum` tail.
    /// Those continuations are parsed with `fac`, not as part of this node.
    pub(super) fn parse_trap_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Capta)?;
        let body = self.parse_block()?;
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Trap(Box::new(TrapExpr { body, span })),
            span,
        })
    }
}
