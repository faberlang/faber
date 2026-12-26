//! Exact integer emission for the TypeScript backend.
//!
//! The carrier for 64-bit integer cells is split: values within ±(2^53 - 1)
//! are JavaScript `number`s, and larger exact results are `bigint`s. Runtime
//! helpers use a number fast path whenever it remains exact and promote before
//! a result could round. Stores apply the slot policy: trapping range-checks,
//! wrapping reduces, and saturating clamps.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    EXACT_ABS, EXACT_ADD, EXACT_AND, EXACT_CHK_LITERAL, EXACT_CLAMP, EXACT_CMP,
    EXACT_CMP_FLOAT_INT, EXACT_CMP_INT_FLOAT, EXACT_DIV, EXACT_FLOAT_REM, EXACT_MOD, EXACT_MUL,
    EXACT_NEG, EXACT_NOT, EXACT_OR, EXACT_SHL, EXACT_SHR, EXACT_STORE, EXACT_SUB, EXACT_TRUE_DIV,
    EXACT_TRUE_DIV_F32, EXACT_WRAP, EXACT_XOR, INF_ABS, INF_TRUE_DIV, RuntimeItem,
};
use radix_hir::{HirStoreKind, HirStoreSite};

/// The store-site witness for a store that is not a `HirStoreSite` node: a
/// `↦` word conversion, an increment, a carrier narrowing. It carries no text
/// (the position phrase is written by the caller).
fn carrier_exit_site() -> HirStoreSite {
    HirStoreSite {
        kind: HirStoreKind::Assignment,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    }
}

/// The largest integer in the consecutive safe-integer range: 2^53 − 1.
pub(super) const MAX_SAFE: i64 = 9_007_199_254_740_991;

/// Overflow policy of an integer slot or expression type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Policy {
    Trapping,
    Wrapping,
    Saturating,
}

/// The integer shape of a type: its width and policy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IntShape {
    pub(super) width: NumericWidth,
    pub(super) policy: Policy,
    /// The inclusive ends of a static ranged cell, intersected with the width
    /// at `bounds()`; `None` for a plain width or word.
    pub(super) range: Option<(i128, i128)>,
}

impl IntShape {
    /// Inclusive bounds of the declared integer width, narrowed to a ranged
    /// cell's ends when the slot carries a static range. An inferred width
    /// past `i128` reports the `i128` ends; a store writes its exact ends
    /// through [`Self::bounds_js`].
    pub(super) fn bounds(self) -> (i128, i128) {
        let (width_lo, width_hi) = self.width.integer_range().unwrap_or_else(|| {
            let lo = if self.width.is_signed_int() {
                i128::MIN
            } else {
                0
            };
            (lo, i128::MAX)
        });
        match self.range {
            Some((lo, hi)) => (lo.max(width_lo), hi.min(width_hi)),
            None => (width_lo, width_hi),
        }
    }

    /// The cell name a trapping store spells: the width marker when the range
    /// is the whole width, else `trapping<W, lo‥hi+1>` (half-open spelling).
    pub(super) fn trap_name(self) -> String {
        let (lo, hi) = self.bounds();
        if self.range.is_none() || self.width.integer_range() == Some((lo, hi)) {
            self.width.faber_marker().into_owned()
        } else {
            let word = match self.policy {
                Policy::Trapping => "trapping",
                Policy::Wrapping => "wrapping",
                Policy::Saturating => "saturating",
            };
            format!("{word}<{}, {}‥{}>", self.width.faber_marker(), lo, hi + 1)
        }
    }

    /// Both inclusive ends as literals on the slot's own carrier.
    pub(super) fn bounds_js(self) -> (String, String) {
        if self.range.is_none()
            && self.width.integer_range().is_none()
            && let Some((lo, hi)) = self.width.integer_bounds_magnus()
        {
            return (format!("{lo}n"), format!("{hi}n"));
        }
        let (lo, hi) = self.bounds();
        (self.bound_js(lo), self.bound_js(hi))
    }

    pub(super) fn bound_js(self, value: i128) -> String {
        if types::is_bigint_word(self.width) {
            format!("{value}n")
        } else {
            value.to_string()
        }
    }
}

pub(super) fn is_wide_integer(expr: &HirExpression, types: &TypeTable) -> bool {
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind {
        return is_chain_operand(types, expr)
            && (coalesce_arm_wide(types, lhs) || coalesce_arm_wide(types, rhs));
    }
    int_shape(types, expr).is_some_and(|shape| types::is_bigint_word(shape.width))
}

/// Whether a `coalesce` arm may produce a 64-bit split-carrier integer once
/// `none` is removed.
fn coalesce_arm_wide(types: &TypeTable, expr: &HirExpression) -> bool {
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind {
        return coalesce_arm_wide(types, lhs) || coalesce_arm_wide(types, rhs);
    }
    if int_shape(types, expr).is_some_and(|shape| types::is_bigint_word(shape.width)) {
        return true;
    }
    let Some(ty) = expr.ty else {
        return false;
    };
    let inner = types.nullable_inner(ty).unwrap_or(ty);
    shape_of_type_id(types, inner).is_some_and(|shape| types::is_bigint_word(shape.width))
}

/// Whether `expr` is an exact integer arithmetic expression whose own result
/// can leave `[-2^63, 2^64 - 1]`. Such nodes compute on JS `bigint` via the
/// `inf` helpers until division, comparison, or a final checked store.
pub(super) fn is_wide_exact_expr(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    if codegen.in_wrapping_store_value() {
        return false;
    }
    let types = codegen.types;
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) if is_exact_binary(types, expr, *op, lhs, rhs) => {
            radix_codegen_shared::exact_int_envelope::analyze_exact_int_envelope(expr, types)
                .value_may_exceed_exact_64_cap()
        }
        HirExpressionKind::Unary(op, operand) if is_exact_unary(types, expr, *op, operand) => {
            radix_codegen_shared::exact_int_envelope::analyze_exact_int_envelope(expr, types)
                .value_may_exceed_exact_64_cap()
        }
        _ => false,
    }
}

fn is_float_value(expr: &HirExpression, types: &TypeTable) -> bool {
    matches!(
        expr.ty.map(|ty| peel(types.get(ty), types)),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    ) || matches!(
        expr.kind,
        HirExpressionKind::Literal(HirLiteral::Infinity | HirLiteral::NaN | HirLiteral::Float(_))
    )
}

fn comparison_tail(op: HirBinOp) -> Option<&'static str> {
    Some(match op {
        HirBinOp::Lt => "< 0",
        HirBinOp::Gt => "> 0",
        HirBinOp::LtEq => "<= 0",
        HirBinOp::GtEq => ">= 0",
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "=== 0",
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!== 0",
        _ => return None,
    })
}

fn try_generate_wide_comparison(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        return Ok(false);
    }
    let types = codegen.types;
    let lhs_wide = is_wide_integer(lhs, types) || is_wide_exact_expr(codegen, lhs);
    let rhs_wide = is_wide_integer(rhs, types) || is_wide_exact_expr(codegen, rhs);
    if is_chain_operand(types, lhs) && is_chain_operand(types, rhs) && (lhs_wide || rhs_wide) {
        let Some(tail) = comparison_tail(op) else {
            return Ok(false);
        };
        writer.write(&format!("({}(", codegen.runtime_helper(&EXACT_CMP)));
        generate_integer_value(codegen, lhs, writer)?;
        writer.write(", ");
        generate_integer_value(codegen, rhs, writer)?;
        writer.write(&format!(") {tail})"));
        return Ok(true);
    }
    let (first, second, helper, integer_first) = if lhs_wide && is_float_value(rhs, types) {
        (lhs, rhs, &EXACT_CMP_INT_FLOAT, true)
    } else if is_float_value(lhs, types) && rhs_wide {
        (lhs, rhs, &EXACT_CMP_FLOAT_INT, false)
    } else {
        return Ok(false);
    };
    let Some(tail) = comparison_tail(op) else {
        return Ok(false);
    };
    let is_not_equal = tail == "!== 0";
    writer.write(if is_not_equal {
        "((__c) => __c === null || __c !== 0)("
    } else {
        "((__c) => __c !== null && __c "
    });
    if !is_not_equal {
        writer.write(tail);
        writer.write(")(");
    }
    writer.write(&format!("{}(", codegen.runtime_helper(helper)));
    if integer_first {
        generate_integer_value(codegen, first, writer)?;
        writer.write(", ");
        generate_expr(codegen, second, writer)?;
    } else {
        generate_expr(codegen, first, writer)?;
        writer.write(", ");
        generate_integer_value(codegen, second, writer)?;
    }
    writer.write("))");
    Ok(true)
}

pub(super) fn peel<'a>(mut ty: &'a Type, types: &'a TypeTable) -> &'a Type {
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = ty {
        ty = types.get(*inner);
    }
    // N7e: a float cell (ranged or unranged) reads as the bare float of its width.
    if let Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } = ty {
        return super::bare_float_type(*width);
    }
    ty
}

fn type_shape(ty: &Type) -> Option<IntShape> {
    let (width, policy) = match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            (NumericWidth::I64, Policy::Trapping)
        }
        Type::Primitive(Primitive::Unsigned) => (NumericWidth::U64, Policy::Trapping),
        Type::SizedNumeric(Primitive::Int | Primitive::Signed | Primitive::Unsigned, width) => {
            (*width, Policy::Trapping)
        }
        Type::ModularWord(width) => (*width, Policy::Wrapping),
        Type::SaturatingWord(width) => (*width, Policy::Saturating),
        _ => return None,
    };
    width.is_fixed_int().then_some(IntShape {
        width,
        policy,
        range: None,
    })
}

pub(super) fn shape_of_type_id(types: &TypeTable, ty: TypeId) -> Option<IntShape> {
    if let Some((policy, width, lo, hi)) = types.ranged_int_parts(ty) {
        if width.integer_range().is_none() {
            return None;
        }
        let policy = match policy {
            radix_types::IntPolicy::Trapping => Policy::Trapping,
            radix_types::IntPolicy::Wrapping => Policy::Wrapping,
            radix_types::IntPolicy::Saturating => Policy::Saturating,
        };
        return Some(IntShape {
            width,
            policy,
            range: Some((lo, hi)),
        });
    }
    type_shape(peel(types.get(ty), types))
}

fn int_shape(types: &TypeTable, expr: &HirExpression) -> Option<IntShape> {
    expr.ty.and_then(|ty| shape_of_type_id(types, ty))
}

/// An operand on the plain `number` integer carrier: a trapping integer, or a
/// bare integer literal the checker left untyped.
pub(crate) fn is_int_operand(types: &TypeTable, expr: &HirExpression) -> bool {
    match expr.ty {
        Some(_) => int_shape(types, expr).is_some_and(|shape| shape.policy == Policy::Trapping),
        None => matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))),
    }
}

/// A cell read supplies an integer value, not a policy for the next operation.
/// Both word families stay exact until an explicit store/conversion node.
///
/// `acc coalesce 0` is an integer even when `acc` is `int ∪ none`: the
/// non-null fallback removes `none`, so the value may enter arithmetic.
/// The nullable binding itself stays out — it can still be `null`, as can a
/// coalesce whose fallback is still nullable or non-integer.
pub(super) fn is_chain_operand(types: &TypeTable, expr: &HirExpression) -> bool {
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind {
        return coalesce_arm_integer(types, lhs) && is_chain_operand(types, rhs);
    }
    is_int_operand(types, expr) || int_shape(types, expr).is_some()
}

/// An arm of `coalesce`: a real integer, or the same integer behind `none`.
fn coalesce_arm_integer(types: &TypeTable, expr: &HirExpression) -> bool {
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind {
        return coalesce_arm_integer(types, lhs) && coalesce_arm_integer(types, rhs);
    }
    if is_chain_operand(types, expr) {
        return true;
    }
    let Some(ty) = expr.ty else {
        return false;
    };
    let inner = types.nullable_inner(ty).unwrap_or(ty);
    shape_of_type_id(types, inner).is_some()
}

pub(super) fn exact_fn(op: HirBinOp) -> Option<&'static RuntimeItem> {
    Some(match op {
        HirBinOp::Add => &EXACT_ADD,
        HirBinOp::Sub => &EXACT_SUB,
        HirBinOp::Mul => &EXACT_MUL,
        HirBinOp::Div => &EXACT_DIV,
        HirBinOp::Mod => &EXACT_MOD,
        HirBinOp::Shl => &EXACT_SHL,
        HirBinOp::Shr => &EXACT_SHR,
        HirBinOp::BitAnd => &EXACT_AND,
        HirBinOp::BitOr => &EXACT_OR,
        HirBinOp::BitXor => &EXACT_XOR,
        _ => return None,
    })
}

/// Whether `expr` carries a plain `wrapping<u64>` value: its own type is the
/// modular u64 word, or an operand of its arithmetic syntax is. Follows
/// arithmetic syntax, never calls or conversions that introduce a new value.
fn has_wrapping_u64_origin(types: &TypeTable, expr: &HirExpression) -> bool {
    if expr.ty.is_some_and(|ty| {
        matches!(
            peel(types.get(ty), types),
            Type::ModularWord(NumericWidth::U64)
        )
    }) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) => {
            has_wrapping_u64_origin(types, lhs) || has_wrapping_u64_origin(types, rhs)
        }
        HirExpressionKind::Unary(_, operand) => has_wrapping_u64_origin(types, operand),
        _ => false,
    }
}

/// Whether `lhs op rhs` is a plain-result sum or difference over a
/// `wrapping<u64>` operand. The runner keeps such a `+`/`-` exact past 64
/// bits instead of reducing it in the word ring, so its value reaches
/// print, comparison and division unchanged; only a destination store applies
/// a width. A wrapping destination is not a plain-result consumer: word-ring
/// `+`/`-` nodes (typed `Policy::Wrapping`) reduce in `modulus.*`, and nodes
/// read exactly inside a wrapping store use the split-carrier helpers.
fn is_plain_wrapping_u64_sum(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let types = codegen.types;
    !codegen.in_wrapping_store_value()
        && int_shape(types, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && matches!(op, HirBinOp::Add | HirBinOp::Sub)
        && is_chain_operand(types, lhs)
        && is_chain_operand(types, rhs)
        && (has_wrapping_u64_origin(types, lhs) || has_wrapping_u64_origin(types, rhs))
}

/// Saturating exact interval of one wrapping-word-origin arithmetic tree, the
/// same static interval the checker's range rule joins for the value. `None`
/// for trees whose interval this cannot join (a leaf that is not a word path
/// or integer literal, a zero-crossing divisor).
fn wrapping_origin_interval(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<(i128, i128)> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            Some((i128::from(*value), i128::from(*value)))
        }
        HirExpressionKind::Path(_) => {
            let shape = int_shape(codegen.types, expr)?;
            if shape.policy == Policy::Trapping {
                return None;
            }
            Some(shape.bounds())
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            let (lo, hi) = wrapping_origin_interval(codegen, operand)?;
            Some((hi.checked_neg()?, lo.checked_neg()?))
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if matches!(
                *op,
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            ) =>
        {
            let (al, ah) = wrapping_origin_interval(codegen, lhs)?;
            let (bl, bh) = wrapping_origin_interval(codegen, rhs)?;
            match op {
                HirBinOp::Add => Some((al.checked_add(bl)?, ah.checked_add(bh)?)),
                HirBinOp::Sub => Some((al.checked_sub(bh)?, ah.checked_sub(bl)?)),
                HirBinOp::Mul => {
                    let corners = [
                        al.checked_mul(bl)?,
                        al.checked_mul(bh)?,
                        ah.checked_mul(bl)?,
                        ah.checked_mul(bh)?,
                    ];
                    Some((
                        corners.iter().copied().min()?,
                        corners.iter().copied().max()?,
                    ))
                }
                HirBinOp::Div if bl > 0 => {
                    let corners = [al / bl, al / bh, ah / bl, ah / bh];
                    Some((
                        corners.iter().copied().min()?,
                        corners.iter().copied().max()?,
                    ))
                }
                // Floor remainder over a positive divisor stays within
                // `0 .. divisor - 1` when the dividend is nonnegative and
                // within `-(divisor - 1) .. divisor - 1` otherwise.
                HirBinOp::Mod if bl > 0 => {
                    let bound = bh.checked_sub(1)?;
                    let lo = if al < 0 { -bound } else { 0 };
                    Some((lo, bound))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The store shape a wrapping-`u64`-origin tree checks against: an inferred
/// plain slot whose source interval fits `u64` but not `i64` stores the
/// range-rule carrier `u64` (the value's own nonnegative envelope), so a
/// quotient like `2^63` that exceeds bare `int` but fits `u64` lands exactly.
/// Every other slot keeps its declared shape.
fn wrapping_origin_u64_shape(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    shape: IntShape,
) -> Option<IntShape> {
    if shape.width != NumericWidth::I64 || shape.policy != Policy::Trapping {
        return None;
    }
    let (lo, hi) = wrapping_origin_interval(codegen, source)?;
    let (slot_lo, slot_hi) = shape.bounds();
    if (lo >= slot_lo && hi <= slot_hi) || lo < 0 || hi > i128::from(u64::MAX) {
        return None;
    }
    Some(IntShape {
        width: NumericWidth::U64,
        policy: Policy::Trapping,
        range: None,
    })
}

fn write_exact_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&codegen.runtime_helper(exact_fn(op).unwrap_or(&EXACT_ADD)));
    writer.write("(");
    generate_operand(codegen, lhs, writer)?;
    writer.write(", ");
    generate_operand(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether `expr = lhs op rhs` is an exact integer operation: the checker
/// typed it as a trapping integer and both operands are integers.
pub(crate) fn is_exact_binary(
    types: &TypeTable,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    exact_fn(op).is_some()
        && int_shape(types, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_chain_operand(types, lhs)
        && is_chain_operand(types, rhs)
}

/// The exact integer method twins with no operator: `absolutum` and
/// `potentia`. The checker types the call with its range (`|i8|` is `u8`, `xⁿ`
/// its interval); the helper computes
/// the value exactly and only traps if it cannot be represented without
/// rounding in the TypeScript number carrier.
pub(crate) fn exact_method_fn(
    types: &TypeTable,
    method: &str,
    expr: &HirExpression,
) -> Option<&'static RuntimeItem> {
    let HirExpressionKind::MethodCall(receiver, _, _, args, _) = &expr.kind else {
        return None;
    };
    let name = match (
        radix_intrinsics::IntrinsicId::from_canonical_key(method),
        args.len(),
    ) {
        (Some(radix_intrinsics::IntrinsicId::Abs), 0) => &EXACT_ABS,
        _ => return None,
    };
    (int_shape(types, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_chain_operand(types, receiver)
        && args.iter().all(|arg| is_chain_operand(types, &arg.expr)))
    .then_some(name)
}

/// Whether `expr = op operand` is an exact integer `-x` or `∼x`. A negated
/// literal stays a plain constant.
pub(crate) fn is_exact_unary(
    types: &TypeTable,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
) -> bool {
    matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
        && !(op == HirUnOp::Neg
            && matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_))))
        && int_shape(types, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_chain_operand(types, operand)
}

/// Whether a value is a target-native (`ignotum`) binding. A foreign value at
/// a scalar door crosses through a real coercion (`Number`/`String`/
/// `Boolean`), never a cast of `unknown`.
pub(crate) fn is_ignotum_value(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            peel(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Unknown)
        )
    })
}

/// Whether a `Conversio { implicit }` node stores an integer or a foreign value
/// into an integer slot (the slot's policy applies).
fn implicit_store_applies(codegen: &TsCodegen<'_>, source: &HirExpression, target: TypeId) -> bool {
    shape_of_type_id(codegen.types, target).is_some_and(|shape| {
        is_chain_operand(codegen.types, source)
            || is_ignotum_value(codegen, source)
            || (shape.policy == Policy::Wrapping
                && checked_wrapping_product(codegen, source).is_some())
    })
}

/// Whether `÷` has integer operands (ruling 23).
fn is_int_true_division(
    types: &TypeTable,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    op == HirBinOp::TrueDiv && is_chain_operand(types, lhs) && is_chain_operand(types, rhs)
}

/// Emit the value of an unstored wrapping operator tree on its native carrier.
/// A Conversio node is deliberately a leaf: a real store or conversion still
/// applies its target policy before its value reaches the outer consumer.
pub(super) fn generate_integer_value(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if write_widened_chain(codegen, expr, writer)? {
        return Ok(());
    }
    let Some(shape) =
        int_shape(codegen.types, expr).filter(|shape| shape.policy == Policy::Wrapping)
    else {
        return generate_expr(codegen, expr, writer);
    };
    let big = types::is_bigint_word(shape.width);
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if exact_fn(*op).is_some()
                && is_chain_operand(codegen.types, lhs)
                && is_chain_operand(codegen.types, rhs) =>
        {
            if big {
                super::inf::write_integer_binary(codegen, *op, lhs, rhs, writer)?;
            } else {
                writer.write(&format!(
                    "{}(",
                    codegen.runtime_helper(exact_fn(*op).unwrap_or(&EXACT_ADD))
                ));
                generate_operand(codegen, lhs, writer)?;
                writer.write(", ");
                generate_operand(codegen, rhs, writer)?;
                writer.write(")");
            }
        }
        HirExpressionKind::Unary(op, operand)
            if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                && is_chain_operand(codegen.types, operand) =>
        {
            if big {
                writer.write(if *op == HirUnOp::Neg { "(-" } else { "(~" });
                super::inf::write_widen(codegen, operand, writer)?;
            } else {
                writer.write(&format!(
                    "{}(",
                    codegen.runtime_helper(if *op == HirUnOp::Neg {
                        &EXACT_NEG
                    } else {
                        &EXACT_NOT
                    })
                ));
                generate_operand(codegen, operand, writer)?;
            }
            writer.write(")");
        }
        _ => return generate_expr(codegen, expr, writer),
    }
    Ok(())
}

/// A widened product and all integer operations that consume it stay exact
/// until a conversion or store, which is deliberately a leaf here.
fn has_widened_product(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    if widened_product(codegen, expr).is_some() {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if exact_fn(*op).is_some()
                && is_chain_operand(codegen.types, lhs)
                && is_chain_operand(codegen.types, rhs) =>
        {
            has_widened_product(codegen, lhs) || has_widened_product(codegen, rhs)
        }
        HirExpressionKind::Unary(op, operand)
            if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                && is_chain_operand(codegen.types, operand) =>
        {
            has_widened_product(codegen, operand)
        }
        _ => false,
    }
}

fn write_widened_chain(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !has_widened_product(codegen, expr) {
        return Ok(false);
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            super::inf::write_integer_binary(codegen, *op, lhs, rhs, writer)
        }
        HirExpressionKind::Unary(op, operand) => {
            writer.write(if *op == HirUnOp::Neg { "(-" } else { "(~" });
            super::inf::write_widen(codegen, operand, writer)?;
            writer.write(")");
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Whether `expr = lhs % rhs` is a float remainder (F9 ruling 29): the floor
/// remainder through `exact.floatRem`, never JS's truncating `%`.
fn is_float_rem(types: &TypeTable, expr: &HirExpression, op: HirBinOp) -> bool {
    op == HirBinOp::Mod
        && matches!(
            expr.ty.map(|ty| peel(types.get(ty), types)),
            Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
        )
}

/// Whether an exact integer tree can produce a value outside the consecutive
/// safe-integer range even though its own type is narrow: a left shift grows
/// its operand far past the operand range, and every operator over operands on
/// the exact carrier carries that growth to its result. Such a node keeps its
/// exact `bigint` value; narrowing it with `Number(..)` would round it, and a
/// wrapping store would then trap on the non-safe `number` instead of reducing
/// the exact value modulo the word width.
pub(super) fn grows_past_safe(types: &TypeTable, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Shl, lhs, rhs) => {
            is_chain_operand(types, lhs) && is_chain_operand(types, rhs)
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if exact_fn(*op).is_some()
                && is_chain_operand(types, lhs)
                && is_chain_operand(types, rhs) =>
        {
            grows_past_safe(types, lhs) || grows_past_safe(types, rhs)
        }
        HirExpressionKind::Unary(op, operand)
            if matches!(op, HirUnOp::Neg | HirUnOp::BitNot) && is_chain_operand(types, operand) =>
        {
            grows_past_safe(types, operand)
        }
        _ => false,
    }
}

/// Emit an exact integer operation: helper calls over `number` operands.
/// Returns `false` when `expr` is not an exact operation.
pub(crate) fn try_generate_exact(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let narrow = int_shape(codegen.types, expr)
        .is_some_and(|shape| !types::is_bigint_word(shape.width))
        && !grows_past_safe(codegen.types, expr)
        && !is_wide_exact_expr(codegen, expr)
        && matches!(
            expr.kind,
            HirExpressionKind::Binary(..)
                | HirExpressionKind::Unary(..)
                | HirExpressionKind::MethodCall(..)
        );
    if !narrow {
        return try_generate_exact_value(codegen, expr, writer);
    }
    let mut value = CodeWriter::new();
    if !try_generate_exact_value(codegen, expr, &mut value)? {
        return Ok(false);
    }
    writer.write("Number(");
    writer.write(&value.finish());
    writer.write(")");
    Ok(true)
}

fn try_generate_exact_value(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let types = codegen.types;
    if !int_shape(types, expr).is_some_and(|shape| shape.policy == Policy::Wrapping)
        && write_widened_chain(codegen, expr, writer)?
    {
        return Ok(true);
    }
    if super::inf::try_generate_inf(codegen, expr, writer)? {
        return Ok(true);
    }
    if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
        && try_generate_wide_comparison(codegen, *op, lhs, rhs, writer)?
    {
        return Ok(true);
    }
    // Exact integer expressions whose intermediate envelope exceeds [-2^63, 2^64 - 1]
    // compute on JS `bigint` until division or store.
    if is_wide_exact_expr(codegen, expr) {
        match &expr.kind {
            HirExpressionKind::Binary(op, lhs, rhs) => {
                return super::inf::write_integer_binary(codegen, *op, lhs, rhs, writer);
            }
            HirExpressionKind::Unary(op, operand) => {
                writer.write(if *op == HirUnOp::Neg { "(-" } else { "(~" });
                super::inf::write_widen(codegen, operand, writer)?;
                writer.write(")");
                return Ok(true);
            }
            _ => {}
        }
    }
    // A plain-result sum or difference over a `wrapping<u64>` operand keeps its
    // exact value past 64 bits; its destination store applies the width.
    if let HirExpressionKind::Binary(op @ (HirBinOp::Add | HirBinOp::Sub), lhs, rhs) = &expr.kind
        && is_plain_wrapping_u64_sum(codegen, expr, *op, lhs, rhs)
    {
        return super::inf::write_integer_binary(codegen, *op, lhs, rhs, writer);
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) if is_exact_binary(types, expr, *op, lhs, rhs) => {
            write_exact_binary(codegen, *op, lhs, rhs, writer)?;
        }
        // A sum whose result is still `int ∪ none` (a carried reduction's
        // `acc coalesce 0`) has no trapping shape, so the exact row above
        // misses it and `+` sees `number | bigint` against `number`.
        HirExpressionKind::Binary(op, lhs, rhs)
            if exact_fn(*op).is_some()
                && int_shape(types, expr).is_none()
                && !is_float_value(expr, types)
                && is_chain_operand(types, lhs)
                && is_chain_operand(types, rhs) =>
        {
            write_exact_binary(codegen, *op, lhs, rhs, writer)?;
        }
        HirExpressionKind::Binary(HirBinOp::Mod, lhs, rhs)
            if is_float_rem(types, expr, HirBinOp::Mod) =>
        {
            let f32 = matches!(
                expr.ty.map(|ty| peel(types.get(ty), types)),
                Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32))
            );
            let rem = codegen.runtime_helper(&EXACT_FLOAT_REM);
            writer.write(&if f32 {
                format!("Math.fround({rem}(")
            } else {
                format!("{rem}(")
            });
            generate_operand(codegen, lhs, writer)?;
            writer.write(", ");
            generate_operand(codegen, rhs, writer)?;
            writer.write(if f32 { "))" } else { ")" });
        }
        HirExpressionKind::Binary(op, lhs, rhs) if is_int_true_division(types, *op, lhs, rhs) => {
            let f32 = matches!(
                expr.ty.map(|ty| peel(types.get(ty), types)),
                Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32))
            );
            if is_wide_exact_expr(codegen, lhs) || is_wide_exact_expr(codegen, rhs) {
                let helper = codegen.runtime_helper(&INF_TRUE_DIV);
                writer.write(&if f32 {
                    format!("Math.fround({helper}(")
                } else {
                    format!("{helper}(")
                });
                super::inf::write_widen(codegen, lhs, writer)?;
                writer.write(", ");
                super::inf::write_widen(codegen, rhs, writer)?;
                writer.write(if f32 { "))" } else { ")" });
                return Ok(true);
            }
            writer.write(&format!(
                "{}(",
                codegen.runtime_helper(if f32 {
                    &EXACT_TRUE_DIV_F32
                } else {
                    &EXACT_TRUE_DIV
                })
            ));
            generate_operand(codegen, lhs, writer)?;
            writer.write(", ");
            generate_operand(codegen, rhs, writer)?;
            writer.write(")");
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if exact_method_fn(types, codegen.resolve_symbol(*method), expr).is_some() =>
        {
            let method_item =
                exact_method_fn(types, codegen.resolve_symbol(*method), expr).unwrap_or(&EXACT_ABS);
            if method_item == &EXACT_ABS && is_wide_exact_expr(codegen, receiver) {
                writer.write(&format!("{}(", codegen.runtime_helper(&INF_ABS)));
                super::inf::write_widen(codegen, receiver, writer)?;
                writer.write(")");
                return Ok(true);
            }
            writer.write(&codegen.runtime_helper(method_item));
            writer.write("(");
            generate_operand(codegen, receiver, writer)?;
            for arg in args {
                writer.write(", ");
                generate_operand(codegen, &arg.expr, writer)?;
            }
            writer.write(")");
        }
        HirExpressionKind::Unary(op, operand)
            if is_exact_unary(types, expr, *op, operand)
                || (matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                    && !(*op == HirUnOp::Neg
                        && matches!(
                            operand.kind,
                            HirExpressionKind::Literal(HirLiteral::Int(_))
                        ))
                    && int_shape(types, expr).is_none()
                    && !is_float_value(expr, types)
                    && is_chain_operand(types, operand)) =>
        {
            writer.write(&format!(
                "{}(",
                codegen.runtime_helper(if *op == HirUnOp::Neg {
                    &EXACT_NEG
                } else {
                    &EXACT_NOT
                })
            ));
            generate_operand(codegen, operand, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if implicit_store_applies(codegen, source, *target) => {
            generate_implicit_store(codegen, source, *target, site, writer)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Preserve an out-of-carrier literal's exact source magnitude in the trap.
pub(super) fn write_literal_overflow(codegen: &TsCodegen<'_>, value: u64, writer: &mut CodeWriter) {
    writer.write(&codegen.runtime_helper(&EXACT_CHK_LITERAL));
    writer.write(&format!("({}) as never", js_string(&value.to_string())));
}

/// One operand of an exact operation. Large literals are emitted as `BigInt`
/// when their typed cell admits the full 64-bit value.
fn generate_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind
        && *value > MAX_SAFE as u64
        && !expr.ty.is_some_and(|ty| {
            types::is_dynamic_integer_type(peel(codegen.types.get(ty), codegen.types))
        })
    {
        write_literal_overflow(codegen, *value, writer);
        return Ok(());
    }
    generate_integer_value(codegen, expr, writer)
}

fn word_bits(width: NumericWidth) -> u32 {
    match width {
        NumericWidth::I8 | NumericWidth::U8 => 8,
        NumericWidth::I16 | NumericWidth::U16 => 16,
        NumericWidth::I32 | NumericWidth::U32 => 32,
        _ => 64,
    }
}

pub(super) fn js_string(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn store_kind_phrase(kind: HirStoreKind) -> &'static str {
    match kind {
        HirStoreKind::Declaration => "declaration",
        HirStoreKind::Assignment => "assignment",
        HirStoreKind::Argument => "argument",
        HirStoreKind::ParameterDefault => "parameter default",
        HirStoreKind::Return => "return",
        HirStoreKind::Yield => "yield",
        HirStoreKind::Throw => "throw",
        HirStoreKind::Field => "field",
        HirStoreKind::Element => "collection element",
        HirStoreKind::TuplePosition => "tuple position",
        HirStoreKind::ConversionDefault => "conversion default",
        HirStoreKind::AwaitBinding => "await-binding",
    }
}

/// The position phrase and inferred-slot note of a store trap message.
pub(super) fn store_text(
    codegen: &TsCodegen<'_>,
    site: &HirStoreSite,
    ty: &str,
) -> (String, String) {
    let slot = site
        .slot
        .map(|slot| codegen.resolve_symbol(slot).to_owned());
    let position = match (site.kind, &slot) {
        (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
        (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
        (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
        (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
        (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
        (kind, _) => store_kind_phrase(kind).to_owned(),
    };
    let extra = site.inferred_origin().map_or_else(String::new, |origin| {
        let name = slot.as_deref().unwrap_or("the slot");
        format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
    });
    (position, extra)
}

/// Whether a `Conversio { implicit }` node lands a decimal in a `d64` slot.
pub(crate) fn decimal_store_applies(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    radix_codegen_shared::decimal::decimal_expr_width(source, codegen.types).is_some()
        && radix_types::numeric_width::effective_width(codegen.types, target)
            .is_some_and(NumericWidth::is_decimal)
}

/// The implicit decimal store node (D11.7): the exact value rounds half-even
/// to scale 8 and traps outside the `d64` carrier.
pub(crate) fn generate_decimal_store(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (position, extra) = store_text(codegen, site, "d64");
    write_decimal_stored(codegen, source, &position, &extra, writer)
}

/// The width of a `trapping<W>` float cell, looking through aliases.
pub(crate) fn trapping_float_cell(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<NumericWidth> {
    let mut ty = ty;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::PolicyFloat(radix_types::FloatPolicy::Trapping, width) => Some(*width),
        _ => None,
    }
}

/// The width of a saturating float cell, looking through aliases.
pub(crate) fn saturating_float_cell(
    codegen: &TsCodegen<'_>,
    mut ty: TypeId,
) -> Option<NumericWidth> {
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::PolicyFloat(radix_types::FloatPolicy::Saturating, width) => Some(*width),
        _ => None,
    }
}

/// Round a saturating value to its carrier width before applying the policy.
pub(crate) fn saturating_float_rounded(codegen: &TsCodegen<'_>, width: NumericWidth) -> String {
    use radix_codegen_shared::runtime_api::{
        FLOAT_BF16_BITS_TO_F32, FLOAT_F16_BITS_TO_F32, FLOAT_F64_TO_BF16_BITS,
        FLOAT_F64_TO_F16_BITS,
    };
    match width {
        NumericWidth::F16 => format!(
            "{}({}(__s))",
            codegen.runtime_helper(&FLOAT_F16_BITS_TO_F32),
            codegen.runtime_helper(&FLOAT_F64_TO_F16_BITS)
        ),
        NumericWidth::BF16 => format!(
            "{}({}(__s))",
            codegen.runtime_helper(&FLOAT_BF16_BITS_TO_F32),
            codegen.runtime_helper(&FLOAT_F64_TO_BF16_BITS)
        ),
        _ => float_cell_rounded(width).to_owned(),
    }
}

/// Clamp the already rounded `__r` to the finite endpoints of the cell.
pub(crate) fn saturating_float_clamp(width: NumericWidth) -> String {
    let Some(format) = width.float_format() else {
        return "NaN".to_owned();
    };
    format!(
        "Math.min({}, Math.max({}, __r))",
        format.max_finite(),
        format.min_finite()
    )
}

/// The JS test that `__r` does not fit a `trapping<W>` cell (N7e D1): NaN or
/// infinite for `f32` (after rounding) and `f64`; for `f16` and `bf16`, NaN or
/// a magnitude at or past the tie that rounds to infinity in the format.
/// Inline, so a float-only program pulls no helper block.
pub(crate) fn float_cell_fault(width: NumericWidth) -> String {
    let tie = match width {
        NumericWidth::F16 => 65_520.0,
        NumericWidth::BF16 => 2f64.powi(128) - 2f64.powi(119),
        _ => return "!Number.isFinite(__r)".to_owned(),
    };
    format!("(Number.isNaN(__r) || Math.abs(__r) >= {tie:e})")
}

/// The value of `__s` as the cell's width holds it, for the check.
pub(crate) fn float_cell_rounded(width: NumericWidth) -> &'static str {
    if width == NumericWidth::F32 {
        "Math.fround(__s)"
    } else {
        "__s"
    }
}

/// Whether a type, after removing aliases, refs and float-cell policy, is a
/// float value type.
fn is_float_type(ty: &Type, types: &TypeTable) -> bool {
    matches!(
        peel(ty, types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    )
}

/// Whether a `Conversio { implicit }` node stores a float (or an untyped
/// numeric literal) into a policy float cell: the one place the cell is
/// checked (N7e D1). A foreign value enters every float cell here so its
/// coercion is `Number(...)`, including cells that have no trapping policy.
pub(crate) fn float_store_applies(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    let target_type = codegen.types.get(target);
    let target_is_float = is_float_type(target_type, codegen.types);
    let foreign_source = is_ignotum_value(codegen, source);
    target_is_float
        && (foreign_source
            || ((trapping_float_cell(codegen, target).is_some()
                || saturating_float_cell(codegen, target).is_some()
                || super::ranged_float::cell(codegen, target).is_some())
                && (match source.ty {
                    Some(ty) => is_float_type(codegen.types.get(ty), codegen.types),
                    None => matches!(
                        source.kind,
                        HirExpressionKind::Literal(
                            HirLiteral::Int(_)
                                | HirLiteral::Infinity
                                | HirLiteral::NaN
                                | HirLiteral::Float(_),
                        )
                    ),
                })))
}

/// The implicit float store node: a NaN or infinite value throws naming
/// value, type and slot, with the runner's text (`inf does not fit in `f32`
/// (declaration of `u`)`). The value is stored as the bare float it is.
pub(crate) fn generate_float_store(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(cell) = super::ranged_float::cell(codegen, target) {
        let display = cell.display();
        let (position, extra) = store_text(codegen, site, &display);
        let position_suffix = format!(" ({position}){extra}");
        return super::ranged_float::write_store_wrapper(
            codegen,
            cell,
            &position_suffix,
            |writer| write_store_value(codegen, source, writer),
            writer,
        );
    }
    if let Some(width) = saturating_float_cell(codegen, target) {
        let (position, extra) = store_text(codegen, site, width.rust_type());
        let message = js_string(&format!(
            "NaN does not fit in `saturating<{}>` ({position}){extra}",
            width.rust_type()
        ));
        writer.write(&format!(
            "((__s: number): number => {{ const __r = {}; if (Number.isNaN(__r)) {{ throw __faberRaise({message},70,false); }} return {}; }})(",
            saturating_float_rounded(codegen, width),
            saturating_float_clamp(width)
        ));
        write_store_value(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    let Some(width) = trapping_float_cell(codegen, target) else {
        if is_float_type(codegen.types.get(target), codegen.types)
            && is_ignotum_value(codegen, source)
        {
            return write_store_value(codegen, source, writer);
        }
        return Err(CodegenError {
            message: "implicit store target is not a trapping float cell".to_owned(),
            args: Vec::new(),
        });
    };
    let (position, extra) = store_text(codegen, site, width.rust_type());
    let tail = js_string(&format!(
        " does not fit in `{}` ({position}){extra}",
        width.rust_type()
    ));
    writer.write(&format!(
        "((__s: number): number => {{ const __r = {}; if ({}) {{ throw __faberRaise((Number.isFinite(__r) ? String(__r) : Number.isNaN(__r) ? \"NaN\" : __r > 0 ? \"inf\" : \"-inf\") + {tail},70,false); }} return __s; }})(",
        float_cell_rounded(width),
        float_cell_fault(width)
    ));
    write_store_value(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

pub(crate) fn write_tensor_element_store(
    codegen: &TsCodegen<'_>,
    source_elem: Option<TypeId>,
    target_elem: TypeId,
    writer: &mut CodeWriter,
) -> bool {
    let Some(source_shape) = source_elem.and_then(|ty| shape_of_type_id(codegen.types, ty)) else {
        return false;
    };
    let Some(target_shape) = shape_of_type_id(codegen.types, target_elem) else {
        return false;
    };
    if target_shape.policy != Policy::Trapping {
        return false;
    }

    let (source_lo, source_hi) = source_shape.bounds();
    let (lo, hi) = target_shape.bounds();
    if source_lo >= lo && source_hi <= hi {
        return false;
    }

    let site = carrier_exit_site();
    writer.write(&format!(
        "{}(",
        codegen.runtime_store_helper(&EXACT_STORE, &site)
    ));
    writer.write("value");
    writer.write(&format!(
        ", {}, {}, {}, {}, {})",
        target_shape.bound_js(lo),
        target_shape.bound_js(hi),
        js_string(&target_shape.trap_name()),
        js_string("tensor element conversion"),
        js_string("")
    ));
    true
}

/// A foreign (`ignotum`) value crosses a scalar door through a real
/// `Number(...)` coercion; the surrounding cell policy applies to the coerced
/// value. Other sources keep their own emission.
fn write_store_value(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_ignotum_value(codegen, source) {
        writer.write("Number(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_expr(codegen, source, writer)
}

/// An implicit store source on the integer carrier: a foreign value coerces
/// through `Number(...)`; every other source keeps the exact operand emission.
fn write_integer_store_source(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_ignotum_value(codegen, source) {
        writer.write("Number(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_operand(codegen, source, writer)
}

/// Emit `source` reduced into a ranged wrapping cell's `[lo, hi]` ring:
/// `lo + euclideanMod(source - lo, hi - lo + 1)`, in the exact `bigint`
/// domain so a wide source keeps its magnitude. An empty intersection
/// traps under every policy.
pub(super) fn write_ranged_wrap_store(
    shape: IntShape,
    source: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lo, hi) = shape.bounds();
    let span = hi.checked_sub(lo).and_then(|d| d.checked_add(1));
    match span {
        Some(span) if span > 0 => {
            let ret = if types::is_bigint_word(shape.width) {
                "(__r >= -9007199254740991n && __r <= 9007199254740991n ? Number(__r) : __r)"
            } else {
                "Number(__r)"
            };
            writer.write(&format!(
                "((__v: number | bigint) => {{ const __b = typeof __v === \"bigint\" ? __v : BigInt(__v); const __lo = {lo}n; const __span = {span}n; const __r = __lo + (((__b - __lo) % __span) + __span) % __span; return {ret}; }})("
            ));
            source(writer)?;
            writer.write(")");
        }
        _ => {
            let message = js_string(&format!(" does not fit in `{}`", shape.trap_name()));
            writer.write(&format!(
                "((__v: number | bigint): never => {{ throw __faberRaise(String(__v) + {message},70,false); }})("
            ));
            source(writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

/// Operators that commute with `wrapping<W>` modular reduction (`mod 2^W`).
/// Division, remainder, and shifts do not commute with reduction and are
/// terminal leaves so their operands still obey their own carrier rules.
pub(super) fn is_wrapping_commuting_op(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
    )
}

/// Whether an unstored integer operator tree must be computed on `bigint`
/// before a wrapping store reduces it: some exact integers exceed the
/// consecutive safe-integer range, and a BigInt-carried word can exceed the
/// exact `number` representation entirely. The ether holds the exact value
/// until the store reduces it.
pub(super) fn needs_wide(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    fn walk(
        codegen: &TsCodegen<'_>,
        expr: &HirExpression,
        grows: &mut bool,
        ops: &mut bool,
    ) -> bool {
        let types = codegen.types;
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(_)) => true,
            HirExpressionKind::Binary(op, lhs, rhs)
                if is_wrapping_commuting_op(*op)
                    && is_chain_operand(types, lhs)
                    && is_chain_operand(types, rhs) =>
            {
                *ops = true;
                *grows |= *op == HirBinOp::Mul;
                walk(codegen, lhs, grows, ops) && walk(codegen, rhs, grows, ops)
            }
            HirExpressionKind::Unary(op, operand)
                if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                    && is_chain_operand(types, operand) =>
            {
                *ops = true;
                walk(codegen, operand, grows, ops)
            }
            _ => match int_shape(types, expr) {
                Some(shape) => {
                    *grows |= types::is_bigint_word(shape.width);
                    true
                }
                None => false,
            },
        }
    }
    let (mut grows, mut ops) = (false, false);
    walk(codegen, expr, &mut grows, &mut ops) && ops && grows
}

/// An inferred wide product over bounded (`<= 64`-bit) operands feeding a
/// narrow wrapping store. The multiplication's own carrier is the unbounded
/// exact one, so the product stays exact until the store reduces it. A tree
/// the store may reduce itself (a pure commuting word ring, or a product with
/// a wide operand) keeps that route instead.
fn checked_wrapping_product<'a>(
    codegen: &TsCodegen<'_>,
    source: &'a HirExpression,
) -> Option<(&'a HirExpression, &'a HirExpression)> {
    let (lhs, rhs) = if let Some(product) = widened_product(codegen, source) {
        product
    } else {
        let HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) = &source.kind else {
            return None;
        };
        let inferred_u128 = source.ty.is_some_and(|ty| {
            matches!(
                peel(codegen.types.get(ty), codegen.types),
                Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(128))
            )
        });
        if !inferred_u128
            || !bounded_product_operand(codegen.types, lhs)
            || !bounded_product_operand(codegen.types, rhs)
        {
            return None;
        }
        (lhs.as_ref(), rhs.as_ref())
    };
    // A collapsed HIR `int` can hide an already-widened product in an
    // operand. Its value is not a bounded 64-bit input to this multiply.
    (!has_widened_product(codegen, lhs) && !has_widened_product(codegen, rhs)).then_some((lhs, rhs))
}

/// An inferred product of two bounded (`<= 64`-bit) operands, carried by the
/// collapsed plain-integer type. The checker widens such a product past its
/// operands' own width, so its exact value can exceed the 64-bit envelope; a
/// store or conversion applies its own narrowing.
fn widened_product<'a>(
    codegen: &TsCodegen<'_>,
    source: &'a HirExpression,
) -> Option<(&'a HirExpression, &'a HirExpression)> {
    let HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) = &source.kind else {
        return None;
    };
    let widened = source.ty.is_some_and(|ty| {
        matches!(
            peel(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::U64)
        )
    });
    (widened
        && bounded_product_operand(codegen.types, lhs)
        && bounded_product_operand(codegen.types, rhs))
    .then_some((lhs, rhs))
}

/// The exact product of two bounded operands. A ranged operand keeps its
/// product inside `[-2^63, 2^64 - 1]`: past it the product traps before the
/// store can reduce it.
fn write_checked_product(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ranged = [lhs, rhs].into_iter().any(|operand| {
        operand
            .ty
            .is_some_and(|ty| codegen.types.ranged_int_parts(ty).is_some())
    });
    if ranged {
        writer.write(
            "((__p: number | bigint) => { if (__p < -9223372036854775808n || __p > 18446744073709551615n) throw __faberRaise(\"integer overflow\",70,false); return __p; })(",
        );
    }
    writer.write(&format!("{}(", codegen.runtime_helper(&EXACT_MUL)));
    generate_operand(codegen, lhs, writer)?;
    writer.write(", ");
    generate_operand(codegen, rhs, writer)?;
    writer.write(if ranged { "))" } else { ")" });
    Ok(())
}

/// A fixed-width operand the exact product may read: a literal, or an integer
/// whose width fits the 64-bit exact carrier. A wider operand keeps its own
/// wide route.
fn bounded_product_operand(types: &TypeTable, expr: &HirExpression) -> bool {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) {
        return true;
    }
    int_shape(types, expr)
        .and_then(|shape| shape.width.int_bit_width())
        .is_some_and(|bits| bits <= 64)
}

/// The implicit store node (ruling 17b): the source value lands in the slot
/// under the slot's policy. Trapping checks the range and throws the runner's
/// `implicit_store_out_of_range` text, `wrapping<W>` reduces, `saturating<W>`
/// clamps.
fn generate_implicit_store(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A store site owns its own policy: a call argument, an element or a field
    // reached inside another store's value tree is a plain result of its own,
    // not part of the enclosing wrapping store's exact input.
    let enclosing = codegen.replace_in_wrapping_store_value(false);
    let result = write_implicit_store_value(codegen, source, target, site, writer);
    codegen.replace_in_wrapping_store_value(enclosing);
    result
}

/// Emit one store site's value and narrowing under the enclosing codegen
/// state; [`generate_implicit_store`] owns the wrapping-store scope.
fn write_implicit_store_value(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut shape = shape_of_type_id(codegen.types, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    // An untyped `let _` declaration follows its initializer's range-rule
    // carrier: a wrapping-`u64`-origin tree whose interval fits `u64` but not
    // `i64` stores the `u64` value its consumer expects, not signed `int`.
    if site.kind == HirStoreKind::Declaration
        && site.inferred_from.is_some()
        && has_wrapping_u64_origin(codegen.types, source)
        && let Some(promoted) = wrapping_origin_u64_shape(codegen, source, shape)
    {
        shape = promoted;
    }
    match shape.policy {
        Policy::Trapping => {
            let (lo, hi) = shape.bounds_js();
            let (position, extra) = store_text(codegen, site, shape.width.rust_type());
            writer.write(&format!(
                "{}(",
                codegen.runtime_store_helper(&EXACT_STORE, site)
            ));
            write_integer_store_source(codegen, source, writer)?;
            writer.write(&format!(
                ", {lo}, {hi}, {}, {}, {})",
                js_string(&shape.trap_name()),
                js_string(&position),
                js_string(&extra)
            ));
        }
        Policy::Wrapping => {
            if shape.range.is_some() {
                return write_ranged_wrap_store(
                    shape,
                    |writer| {
                        if let Some((lhs, rhs)) = checked_wrapping_product(codegen, source) {
                            write_checked_product(codegen, lhs, rhs, writer)
                        } else if needs_wide(codegen, source) {
                            let enclosing = codegen.replace_in_wrapping_store_value(true);
                            let written = super::inf::write_wide(codegen, source, writer);
                            codegen.replace_in_wrapping_store_value(enclosing);
                            written
                        } else if types::is_bigint_word(shape.width) {
                            let enclosing = codegen.replace_in_wrapping_store_value(true);
                            let written = if is_ignotum_value(codegen, source) {
                                writer.write("Number(");
                                match generate_expr(codegen, source, writer) {
                                    Ok(()) => {
                                        writer.write(")");
                                        Ok(())
                                    }
                                    Err(error) => Err(error),
                                }
                            } else {
                                generate_integer_value(codegen, source, writer)
                            };
                            codegen.replace_in_wrapping_store_value(enclosing);
                            written
                        } else {
                            write_integer_store_source(codegen, source, writer)
                        }
                    },
                    writer,
                );
            }
            let bits = word_bits(shape.width);
            let signed = shape.width.is_signed_int();
            if let Some((lhs, rhs)) = checked_wrapping_product(codegen, source) {
                writer.write(&format!(
                    "{}(",
                    codegen.runtime_store_helper(&EXACT_WRAP, site)
                ));
                write_checked_product(codegen, lhs, rhs, writer)?;
                writer.write(&format!(", {bits}, {signed})"));
            } else if types::is_bigint_word(shape.width) {
                writer.write(&format!(
                    "{}(",
                    codegen.runtime_store_helper(&EXACT_WRAP, site)
                ));
                if is_ignotum_value(codegen, source) {
                    writer.write("Number(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(")");
                } else if needs_wide(codegen, source) {
                    // The store reduces the admitted tree.
                    let enclosing = codegen.replace_in_wrapping_store_value(true);
                    let written = super::inf::write_wide(codegen, source, writer);
                    codegen.replace_in_wrapping_store_value(enclosing);
                    written?;
                } else {
                    // The wrapping store reduces an admitted tree itself; a sum
                    // it reads exactly (a division operand, a shift operand)
                    // uses the split-carrier helpers.
                    let enclosing = codegen.replace_in_wrapping_store_value(true);
                    let written = generate_integer_value(codegen, source, writer);
                    codegen.replace_in_wrapping_store_value(enclosing);
                    written?;
                }
                writer.write(&format!(", 64, {signed})"));
            } else if needs_wide(codegen, source) {
                let as_n = if signed { "asIntN" } else { "asUintN" };
                writer.write(&format!("Number(BigInt.{as_n}({bits}, "));
                let enclosing = codegen.replace_in_wrapping_store_value(true);
                let written = super::inf::write_wide(codegen, source, writer);
                codegen.replace_in_wrapping_store_value(enclosing);
                written?;
                writer.write("))");
            } else {
                writer.write(&format!(
                    "{}(",
                    codegen.runtime_store_helper(&EXACT_WRAP, site)
                ));
                write_integer_store_source(codegen, source, writer)?;
                writer.write(&format!(", {bits}, {signed})"));
            }
        }
        Policy::Saturating => {
            let (lo, hi) = shape.bounds();
            writer.write(&format!(
                "{}(",
                codegen.runtime_store_helper(&EXACT_CLAMP, site)
            ));
            let wide = types::is_bigint_word(shape.width);
            if wide {
                writer.write("BigInt(");
            }
            write_integer_store_source(codegen, source, writer)?;
            if wide {
                writer.write(")");
            }
            let suffix = if types::is_bigint_word(shape.width) {
                "n"
            } else {
                ""
            };
            writer.write(&format!(", {lo}{suffix}, {hi}{suffix})"));
        }
    }
    Ok(())
}

/// Store the successful value of a failable default, preserving the original site.
pub(super) fn write_default_integer_store(
    codegen: &TsCodegen<'_>,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen.types, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    match shape.policy {
        Policy::Trapping => {
            let (lo, hi) = shape.bounds_js();
            let (position, extra) = store_text(codegen, site, shape.width.rust_type());
            writer.write(&format!(
                "{}(v, {lo}, {hi}, {}, {}, {})",
                codegen.runtime_store_helper(&EXACT_STORE, site),
                js_string(&shape.trap_name()),
                js_string(&position),
                js_string(&extra)
            ));
        }
        Policy::Wrapping => {
            if shape.range.is_some() {
                return write_ranged_wrap_store(
                    shape,
                    |writer| {
                        writer.write("v");
                        Ok(())
                    },
                    writer,
                );
            }
            writer.write(&format!(
                "{}(v, {}, {})",
                codegen.runtime_store_helper(&EXACT_WRAP, site),
                word_bits(shape.width),
                shape.width.is_signed_int()
            ));
        }
        Policy::Saturating => {
            let (lo, hi) = shape.bounds();
            let suffix = if types::is_bigint_word(shape.width) {
                "n"
            } else {
                ""
            };
            writer.write(&format!(
                "{}(v, {lo}{suffix}, {hi}{suffix})",
                codegen.runtime_store_helper(&EXACT_CLAMP, site)
            ));
        }
    }
    Ok(())
}

/// `÷` on two floats is `/` (ruling 15); integer `÷` is emitted by
/// [`try_generate_exact`]. `false` for anything else (decimal `÷` is
/// routed to the exact-decimal helpers by the decimal binop gate before
/// this runs).
pub(crate) fn try_generate_float_true_division(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let is_float = |expr: &HirExpression| {
        matches!(
            expr.ty.map(|ty| peel(codegen.types.get(ty), codegen.types)),
            Some(
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
            )
        )
    };
    if op != HirBinOp::TrueDiv || !is_float(lhs) || !is_float(rhs) {
        return Ok(false);
    }
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(" / ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(true)
}

/// The carrier of an integer-valued `↦` source (ruling 24).
#[derive(Debug, Clone, Copy)]
enum WordSource {
    /// A JS `number` integer of any family.
    Number,
    /// A `wrapping<u64>` word, carried as `number | bigint`.
    Big,
    /// A scaled decimal (`d64` on `bigint`).
    Decimal,
    /// An unbounded `inf`, carried as `bigint`.
    Inf,
    /// A float (`float` of any width): the rounding hint rounds it to a
    /// whole number before the slot policy applies (ruling 24, never fails).
    Float,
}

fn word_source(types: &TypeTable, expr: &HirExpression) -> Option<WordSource> {
    if matches!(
        expr.kind,
        HirExpressionKind::Binary(HirBinOp::Coalesce, _, _)
    ) && is_chain_operand(types, expr)
    {
        return Some(if is_wide_integer(expr, types) {
            WordSource::Big
        } else {
            WordSource::Number
        });
    }
    let Some(ty) = expr.ty else {
        return matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
            .then_some(WordSource::Number);
    };
    if let Some((_, width, _, _)) = types.ranged_int_parts(ty) {
        return Some(if types::is_bigint_word(width) {
            WordSource::Big
        } else {
            WordSource::Number
        });
    }
    match peel(types.get(ty), types) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            Some(WordSource::Decimal)
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => Some(WordSource::Inf),
        Type::SizedNumeric(Primitive::Int, width) => {
            width.is_fixed_int().then_some(WordSource::Number)
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some(WordSource::Float)
        }
        Type::ModularWord(word) if types::is_bigint_word(*word) => Some(WordSource::Big),
        // The bigint word keeps its `Big` carrier above; every other modular or
        // saturating word, and a plain `number`, rides a JS number.
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => Some(WordSource::Number),
        _ => None,
    }
}

/// Whether `source ↦ target` converts an integer or `d64` into a
/// `wrapping<W>` / `saturating<W>` slot (ruling 24): reduce or clamp, never
/// fail.
pub(crate) fn policy_conversion_applies(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    shape_of_type_id(codegen.types, target).is_some_and(|shape| {
        shape.policy != Policy::Trapping
            && (word_source(codegen.types, source).is_some()
                || (shape.policy == Policy::Wrapping
                    && checked_wrapping_product(codegen, source).is_some()))
    })
}

/// Emit `source ↦ wrapping<W>` (exact source mod 2^W) or
/// `source ↦ saturating<W>` (clamp). A decimal source rounds half-even to an
/// integer first.
pub(crate) fn generate_policy_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    rounding: Option<super::Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let types = codegen.types;
    let shape = shape_of_type_id(types, target).ok_or_else(|| CodegenError {
        message: "policy conversion target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    let class = word_source(types, source)
        .or_else(|| {
            (shape.policy == Policy::Wrapping
                && checked_wrapping_product(codegen, source).is_some())
            .then_some(WordSource::Inf)
        })
        .ok_or_else(|| CodegenError {
            message: "policy conversion source is not an integer".to_owned(),
            args: Vec::new(),
        })?;
    match shape.policy {
        Policy::Wrapping => {
            write_wrapping_conversion(codegen, source, shape, class, rounding, writer)
        }
        Policy::Saturating | Policy::Trapping => {
            write_clamping_conversion(codegen, source, shape, class, rounding, writer)
        }
    }
}

/// Render the exact integer image of a policy conversion's source as `bigint`.
fn write_policy_big_source(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    class: WordSource,
    rounding: Option<super::Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match class {
        WordSource::Decimal => {
            writer.write(&format!("{}(", super::dec_to_int_helper(codegen, rounding)));
            write_dec(codegen, source, writer)?;
            writer.write(")");
            Ok(())
        }
        WordSource::Float => {
            let open = rounding.map_or("Math.trunc(", super::Rounding::float_open);
            writer.write(&format!("BigInt({open}"));
            generate_expr(codegen, source, writer)?;
            writer.write("))");
            Ok(())
        }
        WordSource::Big if needs_wide(codegen, source) => {
            super::inf::write_wide(codegen, source, writer)?;
            Ok(())
        }
        WordSource::Big => {
            // `generate_integer_value` already emits a `bigint` for a
            // `Policy::Wrapping` 64-bit operator node; other `number | bigint`
            // sources (locals, calls, trapping ops) need `BigInt(...)`.
            let already_bigint = int_shape(codegen.types, source).is_some_and(|shape| {
                shape.policy == Policy::Wrapping && types::is_bigint_word(shape.width)
            }) && matches!(
                source.kind,
                HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
            );
            if already_bigint {
                generate_integer_value(codegen, source, writer)?;
            } else {
                writer.write("BigInt(");
                generate_integer_value(codegen, source, writer)?;
                writer.write(")");
            }
            Ok(())
        }
        _ => generate_integer_value(codegen, source, writer),
    }
}

/// Reduce an integer source to the wrapping slot's width.
fn write_wrapping_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    shape: IntShape,
    class: WordSource,
    rounding: Option<super::Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if shape.range.is_some() {
        return write_ranged_wrap_store(
            shape,
            |writer| {
                if let Some((lhs, rhs)) = checked_wrapping_product(codegen, source) {
                    write_checked_product(codegen, lhs, rhs, writer)
                } else {
                    write_policy_big_source(codegen, source, class, rounding, writer)
                }
            },
            writer,
        );
    }
    let bits = word_bits(shape.width);
    let signed = shape.width.is_signed_int();
    let as_n = if signed { "asIntN" } else { "asUintN" };
    let big_slot = types::is_bigint_word(shape.width);
    // A product the multiplication's own carrier infers as wide over
    // fixed-width operands stays exact until this store reduces it.
    if let Some((lhs, rhs)) = checked_wrapping_product(codegen, source) {
        writer.write(&format!(
            "{}(",
            codegen.runtime_store_helper(&EXACT_WRAP, &carrier_exit_site())
        ));
        write_checked_product(codegen, lhs, rhs, writer)?;
        writer.write(&format!(", {bits}, {signed})"));
        return Ok(());
    }
    if big_slot {
        writer.write(&format!(
            "{}(",
            codegen.runtime_store_helper(&EXACT_WRAP, &carrier_exit_site())
        ));
        if is_ignotum_value(codegen, source) {
            writer.write("Number(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        } else if matches!(
            class,
            WordSource::Decimal | WordSource::Inf | WordSource::Float
        ) {
            write_policy_big_source(codegen, source, class, rounding, writer)?;
        } else if needs_wide(codegen, source) {
            super::inf::write_wide(codegen, source, writer)?;
        } else {
            generate_operand(codegen, source, writer)?;
        }
        writer.write(&format!(", 64, {signed})"));
        return Ok(());
    }
    match class {
        WordSource::Number if needs_wide(codegen, source) => {
            writer.write(&format!("Number(BigInt.{as_n}({bits}, "));
            super::inf::write_wide(codegen, source, writer)?;
            writer.write("))");
        }
        WordSource::Number => {
            writer.write(&format!(
                "{}(",
                codegen.runtime_store_helper(&EXACT_WRAP, &carrier_exit_site())
            ));
            generate_operand(codegen, source, writer)?;
            writer.write(&format!(", {bits}, {signed})"));
        }
        _ => {
            writer.write(&format!("Number(BigInt.{as_n}({bits}, "));
            write_policy_big_source(codegen, source, class, rounding, writer)?;
            writer.write("))");
        }
    }
    Ok(())
}

/// Clamp an integer source to the saturating slot's bounds.
fn write_clamping_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    shape: IntShape,
    class: WordSource,
    rounding: Option<super::Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lo, hi) = shape.bounds();
    if types::is_bigint_word(shape.width) {
        writer.write(&format!(
            "{}(",
            codegen.runtime_store_helper(&EXACT_CLAMP, &carrier_exit_site())
        ));
        if matches!(class, WordSource::Number) {
            generate_operand(codegen, source, writer)?;
        } else {
            write_policy_big_source(codegen, source, class, rounding, writer)?;
        }
        writer.write(&format!(", {lo}n, {hi}n)"));
        return Ok(());
    }
    writer.write(&format!(
        "{}(",
        codegen.runtime_store_helper(&EXACT_CLAMP, &carrier_exit_site())
    ));
    if matches!(class, WordSource::Number) {
        generate_operand(codegen, source, writer)?;
    } else {
        write_policy_big_source(codegen, source, class, rounding, writer)?;
    }
    writer.write(&format!(", {lo}, {hi})"));
    Ok(())
}

/// Whether `place ↑` / `place ↓` is a checked store: any trapping or
/// saturating `number` integer slot, or a ranged `wrapping<W, lo ‥ hi>` cell
/// whose step reduces into its ring. An unranged `wrapping<W>` word keeps its
/// own modulus path.
pub(crate) fn inc_dec_applies(codegen: &TsCodegen<'_>, target: &HirExpression) -> bool {
    inc_dec_types_apply(codegen.types, target)
}

pub(crate) fn inc_dec_types_apply(types: &TypeTable, target: &HirExpression) -> bool {
    int_shape(types, target)
        .is_some_and(|shape| shape.policy != Policy::Wrapping || shape.range.is_some())
}

/// `place ↑` / `place ↓`: the place plus or minus one, computed exactly and
/// stored back under the slot's policy (trap with the runner's assignment
/// text, or clamp).
pub(crate) fn generate_inc_dec(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    increment: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = int_shape(codegen.types, target).ok_or_else(|| CodegenError {
        message: "increment target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    let value = |read: &str, writer: &mut CodeWriter| {
        write_inc_dec_value(codegen, target, read, increment, shape, writer)
    };
    if !write_bound_element_update(codegen, target, &value, writer)? {
        super::emit_narrow_store_target(codegen, target, writer)?;
        writer.write(" = ");
        value("", writer)?;
    }
    writer.writeln(";");
    Ok(())
}

/// `place ↑` / `↓` on a list or tabula element: the collection and key are
/// bound once, the element is read under the checked-index policy, and the
/// new value (built by `value` from the read text) is stored through the
/// native setter. `false` when `target` is not such an element.
pub(crate) fn write_bound_element_update(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    value: &dyn Fn(&str, &mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Index(object, index) = &target.kind else {
        return Ok(false);
    };
    let map = if is_map_expr(object, codegen) {
        true
    } else if is_array_expr(object, codegen) {
        false
    } else {
        return Ok(false);
    };
    writer.write("((__o, __i) => { ");
    if map {
        writer.write(
            "if (!__o.has(__i)) throw __faberRaise(\"map missing key\",70,false); __o.set(__i, ",
        );
        value("__o.get(__i)", writer)?;
        writer.write("); })(");
    } else {
        writer.write(
            "if (!(__i in __o)) throw __faberRaise(\"array index out of bounds\",70,false); __o[__i] = ",
        );
        value("__o[__i]", writer)?;
        writer.write("; })(");
    }
    generate_expr(codegen, object, writer)?;
    writer.write(", ");
    if map {
        write_map_key_arg(codegen, index, writer)?;
    } else {
        write_bracket_index(codegen, index, writer)?;
    }
    writer.write(")");
    Ok(true)
}

/// The stored value of `place ↑` / `↓`: `read` is the place's read text, or
/// empty to emit the place expression itself.
fn write_inc_dec_value(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    read: &str,
    increment: bool,
    shape: IntShape,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A 64-bit ranged wrapping ring adds in `bigint` so stepping at `u64::MAX`
    // or `i64::MIN` wraps cleanly instead of tripping `exact.add`'s cap.
    if shape.policy == Policy::Wrapping && types::is_bigint_word(shape.width) {
        let step = |writer: &mut CodeWriter| {
            writer.write("(BigInt(");
            if read.is_empty() {
                generate_expr(codegen, target, writer)?;
            } else {
                writer.write(read);
            }
            writer.write(if increment { ") + 1n)" } else { ") - 1n)" });
            Ok(())
        };
        return write_ranged_wrap_store(shape, &step, writer);
    }
    let step = |writer: &mut CodeWriter| {
        writer.write(&format!(
            "{}(",
            codegen.runtime_helper(if increment { &EXACT_ADD } else { &EXACT_SUB })
        ));
        if read.is_empty() {
            generate_expr(codegen, target, writer)?;
        } else {
            writer.write(read);
        }
        writer.write(", 1)");
        Ok(())
    };
    write_stored_integer(codegen, target, shape, &step, writer)
}

/// Wrap an integer value computed for the assigning place `target` in the
/// slot's store policy: a trapping range-check against the width's bounds, a
/// wrapping reduction, or a saturating clamp. The value expression is written
/// by `value`.
pub(super) fn write_stored_integer(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    shape: IntShape,
    value: &dyn Fn(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if shape.policy == Policy::Wrapping {
        if shape.range.is_some() {
            return write_ranged_wrap_store(shape, value, writer);
        }
        let site = carrier_exit_site();
        writer.write(&format!(
            "{}(",
            codegen.runtime_store_helper(&EXACT_WRAP, &site)
        ));
        value(writer)?;
        writer.write(&format!(
            ", {}, {})",
            word_bits(shape.width),
            shape.width.is_signed_int()
        ));
        return Ok(());
    }
    let (lo, hi) = shape.bounds();
    let site = carrier_exit_site();
    writer.write(&format!(
        "{}(",
        if shape.policy == Policy::Saturating {
            codegen.runtime_store_helper(&EXACT_CLAMP, &site)
        } else {
            codegen.runtime_store_helper(&EXACT_STORE, &site)
        }
    ));
    value(writer)?;
    if shape.policy == Policy::Saturating {
        let suffix = if types::is_bigint_word(shape.width) {
            "n"
        } else {
            ""
        };
        writer.write(&format!(", {lo}{suffix}, {hi}{suffix})"));
    } else {
        let (lo, hi) = shape.bounds_js();
        let position = match &target.kind {
            HirExpressionKind::Path(def) => {
                format!("assignment to `{}`", codegen.resolve_expr_def(*def))
            }
            _ => "assignment".to_owned(),
        };
        writer.write(&format!(
            ", {lo}, {hi}, {}, {}, \"\")",
            js_string(&shape.trap_name()),
            js_string(&position)
        ));
    }
    Ok(())
}
