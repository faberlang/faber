//! Decimal-carrier parsing and HIR classification shared by source emitters.
//!
//! `d64` uses a signed 64-bit carrier at scale eight. Parsing computes with checked
//! `i128` intermediates and round-half-even rescaling, then checks the stored range.
//! The HIR probes borrow expressions and the matching type arena; they classify
//! arithmetic and branch tails without evaluating, rewriting, or typechecking them.
//! Caller-supplied binding lookup recovers declared path types when needed.
//!
//! `Option` helpers decline absent types, nondecimal forms, unsupported widths, or
//! unrepresentable values as documented below. The quotient helper also has a
//! signed-division overflow precondition. No helper emits diagnostics, accesses
//! files, or mutates the input arenas. Emitters own exact-expression evaluation
//! and store placement; `radix-hir::tails` owns branch-tail enumeration.

use radix_hir::{DefId, HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirUnOp};
use radix_lexer::{Interner, Symbol};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

#[cfg(test)]
#[path = "decimal_test.rs"]
mod tests;

/// Return the integer scale factor for a decimal width (`d64` is `10^8`).
///
/// Returns `None` for a nondecimal width or a power that does not fit `i128`.
#[must_use]
pub fn decimal_scale_factor(width: NumericWidth) -> Option<i128> {
    width
        .decimal_scale()
        .and_then(|digits| 10_i128.checked_pow(digits))
}

/// Compute a nonnegative d64 carrier's square root, rounded to the nearest
/// carrier unit (ties to even). Negative inputs have no real square root.
/// This is an arithmetic building block; callers still own domain diagnostics.
#[must_use]
pub fn d64_sqrt_carrier(carrier: i64) -> Option<i64> {
    radix_runtime_contract::decimal::sqrt_d64_carrier(carrier)
}

/// Carrier integer type spelling for a decimal width.
///
/// d64 rides `i64`; other widths return `None`.
#[must_use]
pub fn decimal_carrier_rust_type(width: NumericWidth) -> Option<&'static str> {
    match width {
        NumericWidth::D64 => Some("i64"),
        _ => None,
    }
}

/// Find a sized `numerus` decimal width after alias/access-marker peeling.
///
/// Views of the same payload must use the same carrier; an access marker must
/// not accidentally select nondecimal emission. The ID must belong to `types`.
fn decimal_width_of_type(ty: TypeId, types: &TypeTable) -> Option<NumericWidth> {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Primitive(Primitive::Decimal) => Some(NumericWidth::D64),
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
        _ => None,
    }
}

/// Return the peeled decimal width of `expr` in its matching arena.
///
/// `None` means no HIR type or a type other than sized decimal `numerus`.
#[must_use]
pub fn decimal_expr_width(expr: &HirExpression, types: &TypeTable) -> Option<NumericWidth> {
    expr.ty.and_then(|ty| decimal_width_of_type(ty, types))
}

/// Select an operand's decimal width for `+`, `-`, `*`, `/`, `÷`, or `%`.
///
/// Prefer the left decimal width, then the right. Returns `None` for another
/// operator or when neither operand is typed decimal. This does not check that
/// two widths agree or validate the result type; callers rely on analyzed HIR.
/// `÷` is included because decimal operands retain decimal division.
#[must_use]
pub fn decimal_binop_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> Option<NumericWidth> {
    if !matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::TrueDiv
            | HirBinOp::Mod
    ) {
        return None;
    }
    let lhs_decimal = decimal_expr_width(lhs, types);
    let rhs_decimal = decimal_expr_width(rhs, types);
    lhs_decimal.or(rhs_decimal)
}

/// Return a decimal `FloatText` literal's interned payload symbol and width.
///
/// Returns `None` for another expression shape, a missing type, or a nondecimal
/// type. The symbol belongs to the expression's interner, not to `types`; this
/// probe does not resolve text, parse digits, or check the carrier range.
#[must_use]
pub fn decimal_literal_payload(
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<(Symbol, NumericWidth)> {
    let HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) = &expr.kind else {
        return None;
    };
    let width = expr.ty.and_then(|ty| decimal_width_of_type(ty, types))?;
    Some((*text, width))
}

/// Resolve a decimal source width, preferring a path binding's declared type.
///
/// `binding_type` must return IDs in `types` and is called only for paths.
/// A returned binding type takes precedence even if nondecimal; only a missing
/// binding type falls back to `expr.ty`. Returns `None` if the chosen type is
/// missing or nondecimal.
#[must_use]
pub fn decimal_source_width<F>(
    expr: &HirExpression,
    types: &TypeTable,
    binding_type: F,
) -> Option<NumericWidth>
where
    F: Fn(DefId) -> Option<TypeId>,
{
    let ty = if let HirExpressionKind::Path(def_id) = &expr.kind {
        binding_type(*def_id).or(expr.ty)
    } else {
        expr.ty
    }?;
    decimal_width_of_type(ty, types)
}

/// Round a signed quotient to the nearest integer, choosing even at a midpoint.
///
/// Integer division truncates toward zero, so the remainder determines whether
/// to move away from zero. Returns `None` for a zero denominator or checked
/// overflow while comparing/adjusting the rounded quotient. The caller must
/// separately exclude the signed-division overflow pair.
///
/// # Panics
///
/// Panics for `i128::MIN / -1`: the initial division is not checked.
#[must_use]
pub fn round_half_even_quotient(numerator: i128, denominator: i128) -> Option<i128> {
    if denominator == 0 {
        return None;
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder == 0 {
        return Some(quotient);
    }

    let remainder_abs = remainder.unsigned_abs();
    let denominator_abs = denominator.unsigned_abs();
    let twice_remainder = remainder_abs.checked_mul(2)?;
    let rounds = twice_remainder > denominator_abs
        || (twice_remainder == denominator_abs && quotient % 2 != 0);
    if !rounds {
        return Some(quotient);
    }

    let step = if (numerator < 0) == (denominator < 0) {
        1
    } else {
        -1
    };
    quotient.checked_add(step)
}

/// Parse cleaned decimal text into a stored carrier using round-half-even.
///
/// Accepts an optional sign, fractional digits, and a decimal exponent, such as
/// `4.2`, `1e-3`, `42`, or `-0.5`; no whitespace or separator cleanup is done.
/// Returns `None` for malformed text, a nondecimal width, checked intermediate
/// overflow, or a carrier outside the supported signed range. A negative shift
/// whose power of ten exceeds `i128` returns zero directly. Parsing the positive
/// mantissa is delegated to `radix_types::numeric_width::decimal_text_to_scaled`.
#[must_use]
pub fn decimal_text_to_carrier(text: &str, width: NumericWidth) -> Option<i64> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (mantissa, exponent) = radix_types::numeric_width::decimal_text_to_scaled(digits)?;
    let mantissa = if negative { -mantissa } else { mantissa };
    let scale_digits = width.decimal_scale()?;
    let shift = exponent.checked_add(i32::try_from(scale_digits).ok()?)?;
    let carrier = if shift >= 0 {
        let factor = 10_i128.checked_pow(u32::try_from(shift).ok()?)?;
        mantissa.checked_mul(factor)?
    } else {
        let power = shift.checked_neg()?;
        let Some(divisor) = 10_i128.checked_pow(u32::try_from(power).ok()?) else {
            // The parsed mantissa fits i128, so a decimal denominator beyond
            // i128 cannot produce a non-zero rounded carrier.
            return Some(0);
        };
        round_half_even_quotient(mantissa, divisor)?
    };
    carrier_in_width(carrier, width)
}

/// Narrow a carrier to the signed stored range of `width`.
///
/// Returns the `i64` value for an in-range `D64` carrier, otherwise `None`.
/// No rescaling is performed; all other widths are unsupported here.
#[must_use]
pub fn carrier_in_width(carrier: i128, width: NumericWidth) -> Option<i64> {
    let (lo, hi) = width.decimal_carrier_range()?;
    if (lo..=hi).contains(&carrier) {
        i64::try_from(carrier).ok()
    } else {
        None
    }
}

/// Fraction digits of a stored `d64` (the scale every store node rounds to).
pub const STORED_SCALE: u32 = 8;

/// Borrowed expression shape for an emitter's exact decimal evaluation.
///
/// The classifier distinguishes arithmetic from already-stored leaves so an
/// emitter can defer rounding until a store. This enum carries neither computed
/// values nor scales; a leaf may also be an integer joining decimal arithmetic.
/// Evaluation, range checking, and store rounding remain the consumer's work.
pub enum ExactDecimal<'a> {
    /// `lhs op rhs` with `op` one of `+ - * / ÷ %`.
    Binary(HirBinOp, &'a HirExpression, &'a HirExpression),
    /// `-operand`.
    Neg(&'a HirExpression),
    /// Any other expression: a stored carrier (or an integer operand).
    Leaf(&'a HirExpression),
}

/// Classify a typed decimal binary arithmetic or unary negation expression.
///
/// Only the expression's own decimal type enables decomposition. All other
/// shapes, including missing/nondecimal types and branch expressions, are
/// `Leaf`. Returned operands borrow the input; no evaluation or recursive
/// validation is performed.
#[must_use]
pub fn exact_decimal<'a>(expr: &'a HirExpression, types: &TypeTable) -> ExactDecimal<'a> {
    if decimal_expr_width(expr, types).is_some() {
        match &expr.kind {
            HirExpressionKind::Binary(
                op @ (HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Mod),
                lhs,
                rhs,
            ) => return ExactDecimal::Binary(*op, lhs, rhs),
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => return ExactDecimal::Neg(operand),
            _ => {}
        }
    }
    ExactDecimal::Leaf(expr)
}

/// Receiver and argument of a decimal extremum method call (`minimus`,
/// `maximus`) with the selection direction (true for `minimus`).
///
/// `None` for every other shape: a non-method call, a different method name,
/// spread or multiple arguments, or a nondecimal receiver. The name is resolved
/// through the caller's interner; resolution assumes a coherent input module.
#[must_use]
pub fn decimal_extremum_operands<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<(&'a HirExpression, &'a HirExpression, bool)> {
    if let HirExpressionKind::MethodCall(receiver, name, _, args, _) = &expr.kind
        && let [arg] = args.as_slice()
        && !arg.spread
        && decimal_expr_width(receiver, types).is_some()
    {
        let is_minimum =
            match radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(*name)) {
                Some(radix_intrinsics::IntrinsicId::Minimum) => true,
                Some(radix_intrinsics::IntrinsicId::Maximum) => false,
                _ => return None,
            };
        return Some((receiver, &arg.expr, is_minimum));
    }
    None
}

/// Whether `expr` can evaluate to an unrounded decimal intermediate: decimal
/// `+ - * / ÷ %` or unary `-`, a decimal extremum selecting one such operand,
/// a decimal `sqrt`/`abs` over one, or a branch expression whose tails carry
/// one. Mirrors the store-analysis gate in `radix-semantic`; `÷` over decimal
/// operands shares its rule.
fn carries_exact_decimal(expr: &HirExpression, types: &TypeTable, interner: &Interner) -> bool {
    if !matches!(exact_decimal(expr, types), ExactDecimal::Leaf(_)) {
        return true;
    }
    if let Some((receiver, arg, _)) = decimal_extremum_operands(expr, types, interner) {
        return carries_exact_decimal(receiver, types, interner)
            || carries_exact_decimal(arg, types, interner);
    }
    if let HirExpressionKind::MethodCall(receiver, name, _, args, _) = &expr.kind
        && args.is_empty()
        && decimal_expr_width(receiver, types).is_some()
        && matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(*name)),
            Some(radix_intrinsics::IntrinsicId::Sqrt | radix_intrinsics::IntrinsicId::Abs)
        )
    {
        return carries_exact_decimal(receiver, types, interner);
    }
    radix_hir::tails::branch_tails(expr)
        .into_iter()
        .any(|tail| carries_exact_decimal(tail, types, interner))
}

/// Whether `expr` is decimal arithmetic whose exact value has not been stored.
#[must_use]
pub fn is_decimal_computation(
    expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> bool {
    carries_exact_decimal(expr, types, interner)
}

/// Whether a decimal-typed branch expression has an exact-arithmetic tail.
///
/// Uses [`radix_hir::tails::branch_tails`] and recursively follows nested branch
/// tails; extremum tails count through their operands. Returns false for
/// nondecimal or untyped expressions, no branch tails, or tails carrying only
/// stored leaves. This shares the structural tail enumeration with analysis; it
/// does not itself establish store placement.
#[must_use]
pub fn yields_exact_decimal_tail(
    expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> bool {
    decimal_expr_width(expr, types).is_some()
        && radix_hir::tails::branch_tails(expr)
            .into_iter()
            .any(|tail| carries_exact_decimal(tail, types, interner))
}

/// Scale digits for an already-stored leaf used in decimal arithmetic.
///
/// Returns the typed decimal width's scale (eight for `d64`), or zero for every
/// other case, including missing types. Callers must ensure such a nondecimal
/// leaf is a legal integer operand; this is not an integer-type check.
#[must_use]
pub fn decimal_leaf_scale(expr: &HirExpression, types: &TypeTable) -> u32 {
    decimal_expr_width(expr, types)
        .and_then(NumericWidth::decimal_scale)
        .unwrap_or(0)
}
