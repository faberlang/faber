//! Normalize decimal-typed integer expression literals after successful typechecking.
//!
//! Typecheck owns decimal inference and range validation. This pass reads those types and rewrites
//! `Int` expressions in decimal slots to `FloatText`, interning the exact integer value as text so
//! later folding, HIR consumers, and MIR lowering do not receive an integer literal with a decimal
//! type. The coordinator calls it only on the successful typecheck path, after embedded-source
//! folding and before optional float folding. This is a representation repair at that boundary,
//! not another inference rule or a change to the literal's analyzed numeric width.
//!
//! HIR expression IDs, spans, and types are preserved; only the literal kind and interner may
//! change. Newly interned text belongs to the module's existing interner and must travel with the
//! rewritten HIR. Untyped and non-decimal expressions are left alone. This pass has no diagnostics,
//! file access, or tool execution; it trusts typecheck rather than repeating its numeric checks.

use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral, HirModule};
use radix_lexer::Interner;
use radix_types::{Primitive, Type, TypeId, TypeTable};

/// Replace decimal-typed `Int` expression literals with exact base-ten `FloatText` spellings.
///
/// Call with successfully typechecked HIR, its type arena, and its mutable interner. Aliases are
/// followed when recognizing a decimal width; references and other wrappers are not. Missing types,
/// non-`Int` literals (including `BigInt`), and patterns are not rewritten. The text is the
/// unsigned integer payload's value, not the authored spelling; an enclosing negation remains a
/// separate expression. The cached `f64` value may be approximate, while the interned text
/// preserves the exact digits. Repeating the pass makes no further changes once all eligible `Int`
/// nodes are replaced. The exact spelling is not scaled or rounded through `f64`; it contains
/// base-ten integer digits, with no decimal point or exponent.
///
/// # Panics
///
/// An eligible `Int` node's type and all traversed alias targets must be valid in `types`; arena
/// lookup can panic on invalid handles. Alias chains must terminate, as no cycle detection occurs.
pub fn respell(hir: &mut HirModule, types: &TypeTable, interner: &mut Interner) {
    let mut pass = Respell { types, interner };
    pass.visit_program_mut(hir);
}

/// Borrowed arenas for a whole-module mutable expression walk; no independent type inference.
struct Respell<'a> {
    types: &'a TypeTable,
    interner: &'a mut Interner,
}

impl Respell<'_> {
    /// Follow aliases to a decimal `Number` width; require valid, non-cyclic arena references.
    fn is_decimal(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Decimal) => return true,
                Type::SizedNumeric(Primitive::Int, width) => return width.is_decimal(),
                _ => return false,
            }
        }
    }
}

impl HirVisitorMut for Respell<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Postorder also reaches integer leaves beneath unary negation without folding their sign.
        walk_expr_mut(self, expr);
        let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind else {
            return;
        };
        if !expr.ty.is_some_and(|ty| self.is_decimal(ty)) {
            return;
        }
        // Decimal consumers use the exact base-ten text, independent of the authored radix or
        // separators. Going through the float cache for this text would lose large integer digits.
        expr.kind = HirExpressionKind::Literal(HirLiteral::FloatText {
            value: radix_types::Magnus::from_u64(*value).to_f64(),
            text: self.interner.intern(&value.to_string()),
            atom: None,
        });
    }
}
