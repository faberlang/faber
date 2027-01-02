//! Printer binding strengths and operator spellings for HIR-to-Faber emission.
//!
//! `expr::write_expr_prec` supplies HIR operators and uses these numeric levels to decide
//! grouping: lower levels bind less tightly, and a child at or below the requested parent
//! level is normally parenthesized. Left-associative binary tiers relax that threshold for
//! the left child only. These are printer levels, not a second parser or semantic validator.
//!
//! Precedence follows the form actually printed: witnessed method-call sugar is postfix even
//! when its HIR is an operator or block. Word operators use the supplied `KeywordSurface`;
//! glyphs are fixed. All helpers return values without diagnostics or external side effects.
//! Assignment glyph selection lives in `expr`, while accepted operator syntax lives in the parser.

use crate::state::ExprWitnessFlags;
use crate::surface::KeywordSurface;
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirUnOp};
use radix_lexer::TokenKind;

impl super::FaberCodegen<'_> {
    /// Return the binding strength used by the pretty-printer.
    ///
    /// Lower numbers bind more weakly. The expression writer parenthesizes a
    /// child at or below the requested parent level (except at root level zero). This
    /// considers installed presentation witnesses for numeric twins and axis sugar, not
    /// just the semantic HIR kind. Residual forms default to the postfix level, 14.
    pub(super) fn expr_precedence(&self, expr: &HirExpression) -> u8 {
        match &expr.kind {
            // A numeric twin re-emits as a postfix method call, whatever the
            // desugared node (assignment, operator, or hoisted block).
            HirExpressionKind::Assign(..)
            | HirExpressionKind::Binary(..)
            | HirExpressionKind::Unary(..)
                if self.numeric_twin_call(expr).is_some() =>
            {
                14
            }
            HirExpressionKind::Block(..) if self.hoisted_numeric_twin(expr).is_some() => 14,
            // An authored axis-reduction call re-emits as a postfix method
            // call, whatever the expansion node (`Reduction` for `sum`, the
            // outer `Div` for `media`). The printed form is itself postfix
            // (`t.sum(axis 0)`), so a further postfix owner (`.flatten()`, an
            // index) must leave it bare: grouping it would print
            // `(t.sum(axis 0)).flatten()`, which reads as a call when it
            // heads an output statement (`scribe (…)` is the retired
            // `print(x)` form) and fails re-analysis. 14 is the postfix level
            // the numeric-twin arm above uses; only a prec-13 owner changes.
            HirExpressionKind::Binary(..)
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::Scan { .. }
                if self.axis_sugar_call(expr).is_some() =>
            {
                14
            }
            // Authored or compact-promoted math-prefix calls print as unary words (`sin x`),
            // rather than as postfix method calls. Canonical mode always emits
            // the whitespace-invariant method form (`x.sin()`).
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if self.emits_math_prefix(expr.id, receiver, *name, type_args, args) =>
            {
                12
            }
            // Radical glyphs (`√ x`, `∛ x`, `∜ x`) print as unary prefix operators.
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if self.emits_radical_glyph(expr.id, receiver, *name, type_args, args) =>
            {
                12
            }
            // Extrema are method twins semantically but print at the additive tier.
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if self.emits_extrema_glyph(expr.id, receiver, *name, type_args, args) =>
            {
                10
            }
            // Inclusion glyphs are method twins semantically but print at the comparison tier.
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if self.emits_inclusion_glyph(expr.id, receiver, *name, type_args, args) =>
            {
                5
            }
            HirExpressionKind::Assign(_, _)
            | HirExpressionKind::ShapedConversionAssign(_)
            | HirExpressionKind::ConversionAssign { .. } => 1,
            // `⇇` sits between assignment and the ternary level: the target
            // and value are complete ternaries (parser locks it just above
            // assignment), so it shares the Si/Conversio level.
            //
            // `scan via … ex <source>` and `ordinata via … ex <source>` end in
            // an open tail (the source): a following operator or postfix
            // member would be absorbed into that tail. Parenthesize them as an
            // operand of anything tighter than the ternary level.
            HirExpressionKind::If { .. }
            | HirExpressionKind::ShapedConversion(_)
            | HirExpressionKind::CallDefault { .. }
            | HirExpressionKind::CopyInto { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Sort { .. }
            | HirExpressionKind::SortKeys { .. } => 2,
            // Open-tailed closures (`∴ expr` or `ergo stmt`) absorb trailing tokens unless grouped.
            HirExpressionKind::Closure(_, _, _, body)
                if self.closure_has_open_tail(expr.id, body) =>
            {
                2
            }
            // Explicit conversions bind tighter than shifts and comparisons, but looser
            // than addition. Equal strength to shifts conservatively groups that tier.
            HirExpressionKind::Conversion { .. } => 9,
            // Whole-shape comparisons print either as comparison-tier glyphs
            // (`⊏`/`⊑`/`⊐`/`⊒`, prec 5) or as postfix methods (`.below(…)`, prec 14).
            HirExpressionKind::ShapedCompare(compare) => {
                if !self.format_style.is_preserve()
                    || self
                        .presentation
                        .expr_surface
                        .has_flag(expr.id, ExprWitnessFlags::GLYPH)
                    || matches!(
                        compare.operands,
                        radix_types::shaped_compare::ShapedCompareOperands::ScalarShape { .. }
                    )
                {
                    5
                } else {
                    14
                }
            }
            // A reduction's source is one operand or a written range, and a
            // braced body ends it, so an operator after it applies to its result.
            // A bodyless reduction or compact `∴ expr` has an open tail: a following
            // range step or operator can be consumed by the inner reduction.
            HirExpressionKind::Reduction { body, identity, .. } => {
                if body.is_none()
                    || (!self.format_style.is_canonical()
                        && identity.is_none()
                        && body
                            .as_ref()
                            .and_then(|block| self.ergo_return_expr(block))
                            .is_some())
                {
                    2
                } else {
                    13
                }
            }
            HirExpressionKind::Binary(op, _, _) => {
                if self.string_concat_template(expr).is_some() {
                    14
                } else {
                    self.binop_precedence(*op)
                }
            }
            // TypeCheck (`expr est <type>`) behaves like Is (precedence 4):
            // both are relational-style checks spelled with `est`.
            HirExpressionKind::TypeCheck { .. } | HirExpressionKind::PolicyTest { .. } => 4,
            // `¶` sits between comparison and bitwise-or. Sharing the
            // comparison level only adds parentheses where a comparison
            // operand is a format — still the same parse — and keeps a
            // nested format parenthesized (no chaining).
            HirExpressionKind::Format { .. } => 5,
            HirExpressionKind::Unary(_, _)
            | HirExpressionKind::Ref(_, _)
            | HirExpressionKind::Deref(_) => 12,
            // `∷` ascription is postfix, but the target type greedily consumes
            // a trailing member/type-argument tail (`f32.power(x)` parses as
            // one qualified type), so a Verte receiver of a postfix member or
            // call form must regroup. A carried-state reduction always ends in
            // a braced body, so trailing binary operators apply to its result
            // while postfix chains stay parenthesized. 13 keeps every postfix
            // *owner* (method/field/index/call receiver, parent_prec 13)
            // parenthesizing both while leaving them tight against binary forms.
            HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Range { .. } => 13,
            HirExpressionKind::PointConstruct { fields, .. }
                if fields
                    .iter()
                    .any(|field| matches!(field.key, radix_hir::HirObjectKey::Spread(_))) =>
            {
                13
            }
            // Postfix (call/method/field/index/optional/nonnull/readline)
            // and residual forms share precedence 14.
            _ => 14,
        }
    }

    /// Canonical Faber spelling for unary operators.
    ///
    /// All unary prefix operators are locale-invariant. Logical negation (`¬`) and
    /// bitwise negation (`∼`) include a trailing token-boundary space; arithmetic
    /// negation returns only `-`. The caller writes the operand.
    pub(super) fn unop_to_faber(&self, op: HirUnOp, _surface: &impl KeywordSurface) -> String {
        match op {
            HirUnOp::Neg => "-".to_owned(),
            HirUnOp::Not => "¬ ".to_owned(),
            // Keep a token boundary after the prefix glyph.
            HirUnOp::BitNot => "∼ ".to_owned(),
        }
    }

    /// Return the printer level for a binary operator, from logical-or (2) to coalescing (12).
    ///
    /// Comparison and equality families have separate levels; associativity is supplied by
    /// `binop_left_associative`, not encoded in this number. All HIR binary variants are covered.
    pub(super) fn binop_precedence(&self, op: HirBinOp) -> u8 {
        match op {
            HirBinOp::Or => 2,
            HirBinOp::And => 3,
            HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Is
            | HirBinOp::IsNot => 4,
            HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::InRange
            | HirBinOp::Between
            | HirBinOp::NotInRange
            | HirBinOp::NotBetween
            | HirBinOp::Contains
            | HirBinOp::NotContains => 5,
            HirBinOp::BitOr => 6,
            HirBinOp::BitXor => 7,
            HirBinOp::BitAnd => 8,
            HirBinOp::Shl | HirBinOp::Shr => 9,
            HirBinOp::Add | HirBinOp::Sub => 10,
            HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::TrueDiv
            | HirBinOp::Mod
            | HirBinOp::Dot
            | HirBinOp::Cross
            | HirBinOp::TensorProduct
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv => 11,
            // Local nullable elimination: tighter than arithmetic.
            HirBinOp::Coalesce => 12,
        }
    }

    /// Canonical Faber spelling for binary operators.
    ///
    /// Strict and non-strict equality variants map to the same glyphs here; no distinct
    /// spelling is reconstructed. Logical, coalescing, and type-test words localize through
    /// the reader surface. Membership families share locale-invariant `∈`/`∉` glyphs.
    /// The result has no surrounding spaces; the expression writer owns infix spacing.
    pub(super) fn binop_to_faber(&self, op: HirBinOp, surface: &impl KeywordSurface) -> String {
        match op {
            HirBinOp::Add => "+".to_owned(),
            HirBinOp::Sub => "-".to_owned(),
            HirBinOp::Mul => "*".to_owned(),
            HirBinOp::Div => "/".to_owned(),
            HirBinOp::TrueDiv => "÷".to_owned(),
            HirBinOp::Mod => "%".to_owned(),
            HirBinOp::Dot => "⋅".to_owned(),
            HirBinOp::Cross => "×".to_owned(),
            HirBinOp::TensorProduct => "⊗".to_owned(),
            HirBinOp::Hadamard => "⊙".to_owned(),
            HirBinOp::HadamardDiv => "⊘".to_owned(),
            HirBinOp::Eq | HirBinOp::StrictEq => "≡".to_owned(),
            HirBinOp::ApproxEq => "≅".to_owned(),
            HirBinOp::ApproxNotEq => "≇".to_owned(),
            HirBinOp::FuzzyEq => "≈".to_owned(),
            HirBinOp::FuzzyNotEq => "≉".to_owned(),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => "≢".to_owned(),
            HirBinOp::Lt => "≺".to_owned(),
            HirBinOp::Gt => "≻".to_owned(),
            HirBinOp::LtEq => "≼".to_owned(),
            HirBinOp::GtEq => "≽".to_owned(),
            HirBinOp::And => surface.keyword(TokenKind::Et).to_owned(),
            HirBinOp::Or => surface.keyword(TokenKind::Aut).to_owned(),
            HirBinOp::Coalesce => "⁇".to_owned(),
            HirBinOp::BitAnd => "∧".to_owned(),
            HirBinOp::BitOr => "∨".to_owned(),
            HirBinOp::BitXor => "⊻".to_owned(),
            HirBinOp::Shl => "⇐".to_owned(),
            HirBinOp::Shr => "⇒".to_owned(),
            HirBinOp::Is => "⊨".to_owned(),
            HirBinOp::IsNot => "⊭".to_owned(),
            // Normalize both HIR membership families to the same glyph surface rather
            // than trying to recover which source alias produced the operator.
            HirBinOp::InRange | HirBinOp::Between => "∈".to_owned(),
            HirBinOp::NotInRange | HirBinOp::NotBetween => "∉".to_owned(),
            HirBinOp::Contains => "∋".to_owned(),
            HirBinOp::NotContains => "∌".to_owned(),
        }
    }
}

/// Whether the parser folds this operator's tier left to right, so a
/// same-precedence left operand re-parses to the same tree without parens
/// (`a + b - c` is `(a + b) - c`, `a * b / c` is `(a * b) / c`). Only the
/// right operand needs the equal-precedence parenthesis, so the tree shape is
/// kept. The comparison tiers do not chain and keep their parens.
pub(super) fn binop_left_associative(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::TrueDiv
            | HirBinOp::Mod
            | HirBinOp::Dot
            | HirBinOp::Cross
            | HirBinOp::TensorProduct
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::Shl
            | HirBinOp::Shr
            | HirBinOp::And
            | HirBinOp::Or
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
    )
}
