//! Post-typecheck folding of literal-only binary-float arithmetic in HIR.
//!
//! This pass owns the execution-oriented rewrite, not type inference, module-constant evaluation,
//! or source preservation. Callers supply HIR with its matching `TypeTable` and `Interner` after
//! successful typechecking; aliases and final expression types determine the rounding width.
//! The semantic coordinator gates the rewrite with `PassConfig::folds_literal_floats`, and the
//! module driver's qualification path can apply it to an analyzed artifact before execution.
//! Those callers, not `fold` itself, exclude source-preserving targets and honor their opt-outs.
//!
//! Float-typed trees of literals, binary `+ - * / % ÷`, and unary negation are read as exact
//! rationals and rounded once, nearest-even, to `f16`, `bf16`, `f32`, `f64`, or `float[S, E, M]`.
//! `FloatText` uses its decimal payload; an existing `Float` contributes its stored binary value
//! exactly. A lone narrow-float `FloatText` literal (outside exact comparison operands, which
//! read their literals unrounded) also rounds once directly from its decimal payload to its
//! destination width so it never double-rounds through `f64`; unary negation around one literal
//! keeps its `-` wrapper while folding the inner magnitude literal, preserving `-0.0`.
//! A separate checked `i128` evaluator handles integer-literal arithmetic under a float-typed
//! root, preserving integer division/remainder before converting once. Decimal slots are not
//! folded here. `rounded_tree`, used by `statica`, exposes only the rational-tree path.
//!
//! Successful rewrites produce a `Float` literal, or negation of a positive-magnitude literal,
//! retaining the root's ID, type, and span. A synthesized negative operand reuses a removed
//! child's ID. Exact zero loses its arithmetic sign; negative nonzero values that underflow
//! can still produce negative zero. The interner and type arena remain unchanged; no new
//! presentation facts or semantic side tables are produced.
//!
//! Unsupported trees, zero divisors, exact-arithmetic limits, and non-finite rounded results
//! silently decline. A declined root is still walked, so eligible child trees can fold; this
//! is not a guarantee that the entire declined subtree retains its original shape. No
//! diagnostics, files, or processes are involved. `statica` owns named constant evaluation;
//! later HIR/MIR consumers read the resulting literal rather than repeating this fold.

use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirModule, HirUnOp};
use radix_lexer::Interner;
use radix_types::big_literal::parse_big_literal;
use radix_types::exact_rational::ExactRational;
use radix_types::{Magnus, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Fold every literal-only float expression in `hir` to one literal.
///
/// The caller must supply successfully typechecked HIR with its own arenas and
/// decide whether execution-oriented rewriting is allowed. This function does
/// not consult configuration: source-preserving callers must omit it themselves.
/// Only expression kinds change; root identities, types, and spans are preserved,
/// and no symbols are interned. Unsupported roots are walked for foldable children.
/// No diagnostics are returned; a second call can simply revisit the result.
///
/// The rational reader behind `rounded_tree` is also used by `statica`; the
/// whole-module visitor additionally has the integer-expression fallback.
///
/// # Panics
///
/// May panic if a visited type or literal symbol is out of bounds in its arena.
pub fn fold(hir: &mut HirModule, types: &TypeTable, interner: &Interner) {
    let mut pass = Fold {
        reader: ExactReader { types, interner },
    };
    pass.visit_program_mut(hir);
}

/// The maximal literal-only float tree rooted at `expr`, rounded once at the
/// tree's own float width, with slot widths from `types` and literal spellings
/// from `interner`.
///
/// Requires the expression's own type/symbol arenas. Unlike `fold`, this helper
/// does not try the integer evaluator and never descends to fold smaller trees.
/// Returns a finite result widened exactly to `f64`, or `None` for a missing or
/// non-float type, unsupported form, zero divisor, arithmetic cap, non-finite
/// rounding, or a unary negation without binary operators (so `-0.0` keeps its
/// sign when the caller evaluates the negation over the rounded inner literal).
/// A lone narrow-float `FloatText` rounds once directly from its decimal text.
/// Neither the expression nor any companion table is changed.
pub(crate) fn rounded_tree(
    expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<f64> {
    ExactReader { types, interner }.rounded(expr)
}

/// Evaluate a float expression tree with resolved constant leaves directly at
/// `width` using exact rational arithmetic. Returns a result widened to `f64`,
/// or `None` for unsupported trees, rational-budget exhaustion, NaN, or
/// infinity unless `allow_infinite` is set. Preserves negative zero.
pub(crate) fn exact_rounded_for_width(
    expr: &HirExpression,
    width: NumericWidth,
    interner: &Interner,
    allow_infinite: bool,
    resolve_leaf: &impl Fn(&HirExpression) -> Option<f64>,
) -> Option<f64> {
    fn eval_exact(
        expr: &HirExpression,
        interner: &Interner,
        operators: &mut usize,
        resolve_leaf: &impl Fn(&HirExpression) -> Option<f64>,
    ) -> Option<ExactRational> {
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Float(value)) => ExactRational::from_f64(*value),
            HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) => {
                ExactRational::from_decimal_text(interner.resolve(*text))
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                Some(eval_exact(inner, interner, operators, resolve_leaf)?.neg())
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let lhs = eval_exact(lhs, interner, operators, resolve_leaf)?;
                let rhs = eval_exact(rhs, interner, operators, resolve_leaf)?;
                *operators += 1;
                match op {
                    HirBinOp::Add => lhs.add(&rhs),
                    HirBinOp::Sub => lhs.sub(&rhs),
                    HirBinOp::Mul => lhs.mul(&rhs),
                    HirBinOp::Div | HirBinOp::TrueDiv => lhs.div(&rhs),
                    HirBinOp::Mod => lhs.rem_floor(&rhs),
                    _ => None,
                }
            }
            HirExpressionKind::Path(_) | HirExpressionKind::Field(..) => {
                ExactRational::from_f64(resolve_leaf(expr)?)
            }
            _ => None,
        }
    }

    fn zero_negation_odd(
        expr: &HirExpression,
        interner: &Interner,
        resolve_leaf: &impl Fn(&HirExpression) -> Option<f64>,
    ) -> bool {
        match &expr.kind {
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                !zero_negation_odd(inner, interner, resolve_leaf)
            }
            HirExpressionKind::Literal(HirLiteral::Float(v)) => v.is_sign_negative(),
            HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) => {
                interner.resolve(*text).starts_with('-')
            }
            HirExpressionKind::Path(_) | HirExpressionKind::Field(..) => {
                resolve_leaf(expr).is_some_and(f64::is_sign_negative)
            }
            _ => false,
        }
    }

    let mut operators = 0;
    let exact = eval_exact(expr, interner, &mut operators, resolve_leaf)?;
    let rounded = exact.round_to_width(width)?;
    if !rounded.is_finite() && !(allow_infinite && rounded.is_infinite()) {
        return None;
    }
    if operators == 0 && rounded == 0.0 && zero_negation_odd(expr, interner, resolve_leaf) {
        return Some(-0.0);
    }
    Some(rounded)
}

/// Exact-rational reader for literal-only float trees: the type table names
/// each slot's float width, the interner resolves decimal literal text into
/// an exact rational.
struct ExactReader<'a> {
    types: &'a TypeTable,
    interner: &'a Interner,
}

impl ExactReader<'_> {
    /// The float width of `ty`, `None` for any other type. Aliases, access
    /// markers, option wrappers, and policy/ranged float cells are peeled, and
    /// the unadorned `fractus` is `f64`.
    fn float_width(&self, mut ty: TypeId) -> Option<NumericWidth> {
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Primitive(Primitive::Float) => return Some(NumericWidth::F64),
                Type::SizedNumeric(Primitive::Float, width)
                | Type::PolicyFloat(_, width)
                | Type::RangedFloat { width, .. }
                    if width.is_float() =>
                {
                    return Some(*width);
                }
                _ => return None,
            }
        }
    }

    /// Round a lone narrow-float `FloatText` literal directly from its authored
    /// decimal text to its analyzed binary float width without intermediate `f64`
    /// rounding. `f64` slots already carry a single decimal-to-`f64` parse.
    fn rounded_lone_float_text(&self, expr: &HirExpression) -> Option<f64> {
        let HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) = &expr.kind else {
            return None;
        };
        let width = self.float_width(expr.ty?)?;
        if width == NumericWidth::F64 {
            return None;
        }
        let raw = self.interner.resolve(*text);
        let exact = ExactRational::from_decimal_text(raw)?;
        let rounded = exact.round_to_width(width)?;
        if !rounded.is_finite() {
            return None;
        }
        if rounded == 0.0 && raw.starts_with('-') {
            return Some(-0.0);
        }
        Some(rounded)
    }

    /// Exact value of a literal-only float tree; `operators` counts the
    /// operators met, so the caller can refuse a lone literal. `None` when
    /// any node is not foldable. Each visited node must be float-typed, even an
    /// integer literal leaf. `FloatText` uses authored decimal text without an
    /// intermediate float rounding; `Float` has only its stored `f64` value.
    /// Only binary nodes increment the count, and a failed read may leave a
    /// partial count; callers inspect it only after a successful read.
    fn exact(&self, expr: &HirExpression, operators: &mut usize) -> Option<ExactRational> {
        self.float_width(expr.ty?)?;
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => {
                Some(ExactRational::from_integer(Magnus::from_u64(*value)))
            }
            HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => {
                Some(ExactRational::from_integer(parse_big_literal(digits)?))
            }
            HirExpressionKind::Literal(HirLiteral::Float(value)) => ExactRational::from_f64(*value),
            HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) => {
                ExactRational::from_decimal_text(self.interner.resolve(*text))
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                Some(self.exact(inner, operators)?.neg())
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let lhs = self.exact(lhs, operators)?;
                let rhs = self.exact(rhs, operators)?;
                *operators += 1;
                match op {
                    HirBinOp::Add => lhs.add(&rhs),
                    HirBinOp::Sub => lhs.sub(&rhs),
                    HirBinOp::Mul => lhs.mul(&rhs),
                    // `/` and `÷` are one operation on rationals; a zero
                    // divisor fails in `div` and leaves the expression to
                    // run time, NaN and all.
                    HirBinOp::Div | HirBinOp::TrueDiv => lhs.div(&rhs),
                    // `%` floors in this domain, as integer `%` does.
                    HirBinOp::Mod => lhs.rem_floor(&rhs),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The maximal literal-only float tree rooted at `expr`, rounded once at
    /// the tree's own float width. `None` under the conditions documented on
    /// `rounded_tree`.
    fn rounded(&self, expr: &HirExpression) -> Option<f64> {
        if let Some(rounded) = self.rounded_lone_float_text(expr) {
            return Some(rounded);
        }
        let width = self.float_width(expr.ty?)?;
        let mut operators = 0;
        let exact = self.exact(expr, &mut operators)?;
        if operators == 0 {
            return None;
        }
        let rounded = exact.round_to_width(width)?;
        rounded.is_finite().then_some(rounded)
    }
}

/// Tries a whole tree before its children so intermediate nodes do not round
/// before the maximal eligible expression. Uses the rational reader first,
/// then the bounded integer evaluator when rational reading fails.
struct Fold<'a> {
    reader: ExactReader<'a>,
}

impl Fold<'_> {
    /// The literal `expr` folds to, or `None` when it does not fold.
    ///
    /// A lone narrow-float `FloatText` rounds directly from its decimal text so
    /// it never double-rounds through `f64`. A negation around one literal keeps
    /// its `-` wrapper (preserving `-0.0` and parser shape) while `walk_expr_mut`
    /// folds the inner magnitude literal directly. A negative multi-op result is
    /// rebuilt as `-` over a positive literal so re-emission and every later pass
    /// see the same negative-literal shape.
    fn folded(&self, expr: &HirExpression) -> Option<HirExpressionKind> {
        if let Some(rounded) = self.reader.rounded_lone_float_text(expr) {
            return Some(HirExpressionKind::Literal(HirLiteral::Float(rounded)));
        }
        let (HirExpressionKind::Binary(..) | HirExpressionKind::Unary(HirUnOp::Neg, _)) =
            &expr.kind
        else {
            return None;
        };
        let width = self.reader.float_width(expr.ty?)?;
        let mut operators = 0;
        let rounded = if let Some(exact) = self.reader.exact(expr, &mut operators) {
            if operators == 0 {
                // A negation around one literal is the parser's own shape
                // for a negative literal, not a fold.
                return None;
            }
            exact.round_to_width(width)?
        } else {
            // Not a float-literal tree: an integer constant expression into
            // a float slot folds through the integer operators instead.
            let value = integer_constant(expr)?;
            ExactRational::from_integer(Magnus::from_i128(value)).round_to_width(width)?
        };
        // A non-finite rounded value stays run time's: ∞ from a genuine
        // overflow is not folded into a literal.
        if !rounded.is_finite() {
            return None;
        }
        let magnitude = HirLiteral::Float(rounded.abs());
        if !rounded.is_sign_negative() {
            return Some(HirExpressionKind::Literal(magnitude));
        }
        // `-x` keeps the shape the parser gives a negative literal; the
        // operand reuses the id of a node the fold removed.
        let id = match &expr.kind {
            HirExpressionKind::Binary(_, lhs, _) => lhs.id,
            HirExpressionKind::Unary(_, inner) => inner.id,
            _ => return None,
        };
        let operand = HirExpression {
            id,
            kind: HirExpressionKind::Literal(magnitude),
            ty: expr.ty,
            span: expr.span,
        };
        Some(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(operand)))
    }
}

/// The exact value of an integer constant expression: integer literals
/// joined by the integer operators, `/` and `%` flooring. This reader uses
/// expression shape rather than consulting node types; the caller first checks
/// the root's float width. It accepts `Int`, not `BigInt` or floating leaves.
/// Returns `None` for unsupported shapes, zero divisors, checked overflow, or
/// rejected shifts. Left shifts require a count below 127 and a reversible
/// result; right counts must fit `u32` and are clamped to 127 for sign extension.
/// No intermediate narrowing to an authored integer width occurs.
fn integer_constant(expr: &HirExpression) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => integer_constant(inner)?.checked_neg(),
        HirExpressionKind::Unary(HirUnOp::BitNot, inner) => Some(!integer_constant(inner)?),
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let (lhs, rhs) = (integer_constant(lhs)?, integer_constant(rhs)?);
            match op {
                HirBinOp::Add => lhs.checked_add(rhs),
                HirBinOp::Sub => lhs.checked_sub(rhs),
                HirBinOp::Mul => lhs.checked_mul(rhs),
                HirBinOp::Div => {
                    // Rust's `/` truncates toward zero; the language's
                    // integer division floors, so a sign mismatch adjusts.
                    let quotient = lhs.checked_div(rhs)?;
                    let remainder = lhs.checked_rem(rhs)?;
                    Some(if remainder != 0 && (remainder < 0) != (rhs < 0) {
                        quotient - 1
                    } else {
                        quotient
                    })
                }
                HirBinOp::Mod => {
                    // Likewise `%`: the remainder takes the divisor's sign.
                    let remainder = lhs.checked_rem(rhs)?;
                    Some(if remainder != 0 && (remainder < 0) != (rhs < 0) {
                        remainder + rhs
                    } else {
                        remainder
                    })
                }
                HirBinOp::BitAnd => Some(lhs & rhs),
                HirBinOp::BitOr => Some(lhs | rhs),
                HirBinOp::BitXor => Some(lhs ^ rhs),
                // A shift that loses bits `checked_shl` cannot see is caught
                // by shifting back and comparing; a huge count is a bad
                // shift, not a fold.
                HirBinOp::Shl => {
                    let count = u32::try_from(rhs).ok().filter(|count| *count < 127)?;
                    let shifted = lhs.checked_shl(count)?;
                    (shifted >> count == lhs).then_some(shifted)
                }
                HirBinOp::Shr => Some(lhs >> u32::try_from(rhs).ok()?.min(127)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `expr` is a lone (or simply negated) float literal that an exact
/// comparison reads unrounded rather than storing into its peer's narrow width.
fn is_lone_float_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Float(_) | HirLiteral::FloatText { .. }) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => matches!(
            inner.kind,
            HirExpressionKind::Literal(HirLiteral::Float(_) | HirLiteral::FloatText { .. })
        ),
        _ => false,
    }
}

impl HirVisitorMut for Fold<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let Some(kind) = self.folded(expr) {
            // Stop at the maximal successful fold: revisiting synthesized children
            // would lose the distinction between authored and folded literal shape.
            expr.kind = kind;
            return;
        }
        if let HirExpressionKind::Binary(
            HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq,
            lhs,
            rhs,
        ) = &mut expr.kind
        {
            // A comparison stores nothing: a lone (or simply negated) float literal
            // that took a narrow peer's contextual type must keep its exact f64
            // value rather than rounding to the peer's cell width.
            if !is_lone_float_literal(lhs) {
                self.visit_expr_mut(lhs);
            }
            if !is_lone_float_literal(rhs) {
                self.visit_expr_mut(rhs);
            }
            return;
        }
        walk_expr_mut(self, expr);
    }
}

#[cfg(test)]
#[path = "float_literal_fold_test.rs"]
mod tests;
