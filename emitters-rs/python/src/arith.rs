//! Exact integer arithmetic over Python's unbounded `int` (d11-6 rulings 9,
//! 10, 14, 17, 19).
//!
//! Python integers never overflow, so a trapping expression's value is exact
//! by construction; narrow intermediates retain the ruling-17 trap outside
//! `[-2^63, 2^64 - 1]`, while inferred wide intermediates use their wider
//! carrier. It also emits floor division with the runner's zero-divisor
//! text, unmasked shifts, and the per-operation reduction of a `wrapping<W>`
//! ring tree that feeds a `wrapping<W>` store (the checker types only such a
//! tree in the word; unobservable, so it stays modular). Every other
//! `wrapping<W>` or `saturating<W>` expression is plain exact `int`: the word
//! reduces or clamps only at the store (`store.rs`).

use crate::PythonCodegen;
use crate::expr::generate_expr;
use crate::types::is_fractus;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirModule, HirReductionOp, HirUnOp,
};
use radix_intrinsics::IntrinsicId;
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};
use radix_types::{Primitive, Type, TypeId};

/// How one integer operation is lowered.
#[derive(Clone, Copy)]
pub(crate) enum IntOp {
    /// Exact `int` operation; `check` adds the 64-bit range trap.
    Exact { check: bool },
    /// `wrapping<W>` ring operation reduced modulo 2^W (typed in the word by
    /// the checker only inside a ring tree that feeds a `wrapping<W>` store).
    Word(NumericWidth),
    /// An `inf` or inferred wide result: Python's `int` holds the exact
    /// value; only the zero-divisor and shift-count checks stay.
    Unbounded,
}

fn is_int_type(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    numerus_integer_width(codegen.types, ty).is_some()
        || matches!(
            codegen.types.get(ty),
            Type::ModularWord(_) | Type::SaturatingWord(_)
        )
}

fn word_width(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> Option<NumericWidth> {
    match codegen.types.get(ty?) {
        Type::ModularWord(width) => Some(*width),
        _ => None,
    }
}

fn is_int_arith(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

/// Whether an operand is an integer value (a typed integer, or an untyped
/// integer constant expression).
fn is_int_operand(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    if let Some(ty) = expr.ty {
        return is_int_type(codegen, ty);
    }
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_)) => true,
        HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, inner) => {
            is_int_operand(codegen, inner)
        }
        HirExpressionKind::Binary(op, l, r) => {
            is_int_arith(*op) && is_int_operand(codegen, l) && is_int_operand(codegen, r)
        }
        _ => false,
    }
}

/// Whether `ty` is the unbounded integer `inf`.
pub(crate) fn is_unbounded_type(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    numerus_integer_width(codegen.types, ty).is_some_and(radix_types::NumericWidth::is_unbounded)
}

pub(crate) fn is_unbounded_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| is_unbounded_type(codegen, ty))
}

fn is_wide_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty
        .and_then(|ty| numerus_integer_width(codegen.types, ty))
        .is_some_and(NumericWidth::is_wide_int)
}

/// Whether `expr` is an operand bounded to at most 64 bits (a literal, or a
/// fixed-width integer/word/ranged type of at most 64 bits). Wider operands
/// (`i128`, `u128`, `inf`) return `false` so they keep their wide route.
fn bounded_product_operand(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) {
        return true;
    }
    let Some(ty) = expr.ty else {
        return false;
    };
    let ty = peel(codegen, ty);
    if let Some(width) = numerus_integer_width(codegen.types, ty) {
        return width.int_bit_width().is_some_and(|bits| bits <= 64);
    }
    match codegen.types.get(ty) {
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => {
            width.int_bit_width().is_some_and(|bits| bits <= 64)
        }
        _ => false,
    }
}

/// Whether `source` is an inferred wide product (`*`) of bounded (`<= 64`-bit)
/// operands feeding a narrow (`<= 64`-bit) `wrapping<W>` destination.
///
/// The checker widens such a product past 64 bits (e.g. `u128`), so
/// `classify_binary` emits it without `_faber_int`. At a `wrapping<W>` store
/// or conversion, however, the exact-carrier cap `[-2^63, 2^64 - 1]` governs
/// the product before the destination reduces it, matching clif-jit.
pub(crate) fn is_checked_wrapping_product(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
) -> bool {
    let HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) = &source.kind else {
        return false;
    };
    is_wide_expr(codegen, source)
        && bounded_product_operand(codegen, lhs)
        && bounded_product_operand(codegen, rhs)
}

/// Whether the result type already bounds the value inside 32 bits, so the
/// 64-bit range trap cannot fire (the range rule's type).
fn result_fits(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty
        .and_then(|ty| numerus_integer_width(codegen.types, ty))
        .is_some_and(|width| {
            matches!(
                width,
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::U8
                    | NumericWidth::U16
                    | NumericWidth::U32
            )
        })
}

/// Exact carrier range of `_faber_int`: `[-2^63, 2^64 - 1]`.
const EXACT_INT_MIN: i128 = i64::MIN as i128;
const EXACT_INT_MAX: i128 = u64::MAX as i128;

fn type_int_bounds(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<(i128, i128)> {
    if let Some(width) = numerus_integer_width(codegen.types, ty) {
        return width.integer_range();
    }
    match codegen.types.get(peel(codegen, ty)) {
        Type::ModularWord(width) | Type::SaturatingWord(width) => width.integer_range(),
        Type::Bits(width) if width.bits() <= 64 => {
            let max = if width.bits() == 64 {
                i128::from(u64::MAX)
            } else {
                (1_i128 << width.bits()) - 1
            };
            Some((0, max))
        }
        _ => None,
    }
}

/// Conservative integer value interval `[lo, hi]` guaranteed to contain the
/// runtime value of `expr` (never over-claims for intermediate exact
/// arithmetic).
pub(crate) fn expr_int_bounds(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
) -> Option<(i128, i128)> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            let value = i128::from(*value);
            Some((value, value))
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            let (lo, hi) = expr_int_bounds(codegen, inner)?;
            Some((hi.checked_neg()?, lo.checked_neg()?))
        }
        HirExpressionKind::Path(def_id) => {
            let (lo, hi) = expr.ty.and_then(|ty| type_int_bounds(codegen, ty))?;
            let lo = if codegen.is_nonneg_binding(*def_id) {
                lo.max(0)
            } else {
                lo
            };
            Some((lo, hi))
        }
        HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..) => expr.ty.and_then(|ty| type_int_bounds(codegen, ty)),
        HirExpressionKind::Conversion {
            target: radix_hir::HirConversionTarget::Type(target),
            ..
        } => type_int_bounds(codegen, *target),
        HirExpressionKind::Binary(HirBinOp::Mod, _, rhs) => {
            let divisor = i128::from(positive_int_literal(rhs)?);
            Some((0, divisor - 1))
        }
        HirExpressionKind::Binary(HirBinOp::Div, lhs, rhs) => {
            let divisor = i128::from(positive_int_literal(rhs)?);
            let (lo, hi) = expr_int_bounds(codegen, lhs)?;
            Some((lo.div_euclid(divisor), hi.div_euclid(divisor)))
        }
        HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
            let (a, b) = expr_int_bounds(codegen, lhs)?;
            let (c, d) = expr_int_bounds(codegen, rhs)?;
            Some((a.checked_add(c)?, b.checked_add(d)?))
        }
        HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
            let (a, b) = expr_int_bounds(codegen, lhs)?;
            let (c, d) = expr_int_bounds(codegen, rhs)?;
            Some((a.checked_sub(d)?, b.checked_sub(c)?))
        }
        HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
            let (a, b) = expr_int_bounds(codegen, lhs)?;
            let (c, d) = expr_int_bounds(codegen, rhs)?;
            let products = [
                a.checked_mul(c)?,
                a.checked_mul(d)?,
                b.checked_mul(c)?,
                b.checked_mul(d)?,
            ];
            let lo = products.into_iter().min()?;
            let hi = products.into_iter().max()?;
            Some((lo, hi))
        }
        HirExpressionKind::Binary(HirBinOp::Shr, lhs, rhs) => {
            let shift = nonneg_int_literal(rhs)?;
            let shift = u32::try_from(shift).ok().filter(|n| *n < 127)?;
            let (lo, hi) = expr_int_bounds(codegen, lhs)?;
            Some((lo >> shift, hi >> shift))
        }
        HirExpressionKind::Binary(HirBinOp::BitAnd, lhs, rhs) => {
            let (a, b) = expr_int_bounds(codegen, lhs)?;
            let (c, d) = expr_int_bounds(codegen, rhs)?;
            (a >= 0 && c >= 0).then_some((0, b.min(d)))
        }
        _ => None,
    }
}

/// Whether `expr` is provably inside `_faber_int`'s exact 64-bit carrier
/// `[-2^63, 2^64 - 1]`, so the runtime range trap cannot fire.
fn fits_exact_carrier(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr_int_bounds(codegen, expr)
        .is_some_and(|(lo, hi)| lo >= EXACT_INT_MIN && hi <= EXACT_INT_MAX)
}

/// Classify an integer binary operation, or `None` for non-integer operands.
pub(crate) fn classify_binary(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<IntOp> {
    if !is_int_arith(op) || !is_int_operand(codegen, lhs) || !is_int_operand(codegen, rhs) {
        return None;
    }
    if let Some(width) = word_width(codegen, expr.ty) {
        return Some(IntOp::Word(width));
    }
    if is_unbounded_expr(codegen, expr) || is_wide_expr(codegen, expr) {
        return Some(IntOp::Unbounded);
    }
    Some(IntOp::Exact {
        // Floor `/` and `%` never leave the operands' range; expressions
        // provably inside `[-2^63, 2^64 - 1]` cannot trip `_faber_int`.
        check: !matches!(op, HirBinOp::Div | HirBinOp::Mod)
            && !result_fits(codegen, expr)
            && !fits_exact_carrier(codegen, expr),
    })
}

/// Whether `expr = lhs % rhs` is a float remainder (F9 ruling 29). Python's
/// `%` already floors floats; only a zero divisor differs (Python raises, the
/// ruling gives NaN), so it routes through `_faber_fmod`.
pub(crate) fn is_float_rem(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    op == HirBinOp::Mod
        && classify_binary(codegen, expr, op, lhs, rhs).is_none()
        && expr.ty.is_some_and(|ty| {
            matches!(
                peel_type(codegen, ty),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
            )
        })
}

/// Classify an integer unary operation (`-`, `∼`).
pub(crate) fn classify_unary(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    inner: &HirExpression,
) -> Option<IntOp> {
    if !matches!(op, HirUnOp::Neg | HirUnOp::BitNot) || !is_int_operand(codegen, inner) {
        return None;
    }
    if let Some(width) = word_width(codegen, expr.ty) {
        return Some(IntOp::Word(width));
    }
    if is_unbounded_expr(codegen, expr) || is_wide_expr(codegen, expr) {
        return Some(IntOp::Unbounded);
    }
    let literal = matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Int(_)));
    Some(IntOp::Exact {
        check: (!literal || op != HirUnOp::Neg) && !result_fits(codegen, expr),
    })
}

/// The integer method twins with no operator: `absolutum` and `potentia`.
#[derive(Clone, Copy)]
pub(crate) enum IntMethod {
    Absolute,
    Power,
    /// `potentia` with an `inf` result: exact, no range trap.
    UnboundedPower,
}

/// Classify `recv.method(args)` as an exact integer `absolutum`/`potentia`.
/// The checker types the call with its range; Python's `int` holds the exact
/// value, so `|x|` is `abs(x)` and `xⁿ` is the range-trapped `_faber_pow`.
pub(crate) fn classify_method(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    method: &str,
    recv: &HirExpression,
    args: &[radix_hir::HirCallArg],
) -> Option<IntMethod> {
    let trapping = |e: &HirExpression| {
        e.ty.is_some_and(|ty| numerus_integer_width(codegen.types, ty).is_some())
    };
    let literal =
        recv.ty.is_none() && matches!(recv.kind, HirExpressionKind::Literal(HirLiteral::Int(_)));
    if !trapping(expr) || !(trapping(recv) || literal) {
        return None;
    }
    match (crate::intrinsic::canonical_id(method), args.len()) {
        (Some(IntrinsicId::Abs), 0) => Some(IntMethod::Absolute),
        (Some(IntrinsicId::Power), 1) if is_int_operand(codegen, &args[0].expr) => Some(
            if is_unbounded_expr(codegen, expr) || is_wide_expr(codegen, expr) {
                IntMethod::UnboundedPower
            } else {
                IntMethod::Power
            },
        ),
        _ => None,
    }
}

pub(crate) fn write_int_method(
    codegen: &PythonCodegen<'_>,
    kind: IntMethod,
    recv: &HirExpression,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match kind {
        IntMethod::Absolute => writer.write("__import__(\"builtins\").abs("),
        IntMethod::Power => writer.write("_faber_pow("),
        IntMethod::UnboundedPower => writer.write("_faber_ipow("),
    }
    generate_expr(codegen, recv, writer)?;
    for arg in args {
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Classify a float `potentia`: IEEE `pow` (ruling 28). Returns whether the
/// result narrows to `f32`.
pub(crate) fn classify_float_pow(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    method: &str,
    args: &[radix_hir::HirCallArg],
) -> Option<bool> {
    let ty_id = expr.ty?;
    let ty = peel_type(codegen, ty_id);
    ((method == "power" || method == "__faber_glyph_power:direct")
        && args.len() == 1
        && matches!(
            ty,
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        ))
    .then(|| is_f32(codegen, ty_id))
}

pub(crate) fn write_float_pow(
    codegen: &PythonCodegen<'_>,
    narrow: bool,
    recv: &HirExpression,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_fpow(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    if narrow {
        writer.write(", True");
    }
    writer.write(")");
    Ok(())
}

/// How a list `.summa()` accumulates.
#[derive(Clone, Copy)]
pub(crate) enum SumKind {
    /// Trapping integer elements: exact total, 64-bit cap check per addition.
    Int,
    /// Float elements: IEEE accumulation, rounded per addition for `f32`.
    Float { f32: bool },
    /// `inf` or decimal elements: an exact carrier total (Python's `sum`).
    Unbounded,
    /// Word-family elements (`modulus<W>` / `saturating<W>`): the exact
    /// total, which must stay inside the runner's exact-carrier range
    /// (`i64::MIN` through `u64::MAX`) at every step or the run traps.
    Word,
}

pub(crate) fn peel(codegen: &PythonCodegen<'_>, mut ty: TypeId) -> TypeId {
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    ty
}

/// The type of `ty` after peeling aliases and refs, with a float cell read as
/// the bare float of its width (N7e D2): every type-driven lookup treats
/// `saturating<W>` and `trapping<W>` as that float; only the store tells them
/// apart.
pub(crate) fn peel_type<'a>(codegen: &PythonCodegen<'a>, ty: TypeId) -> &'a Type {
    match codegen.types.get(peel(codegen, ty)) {
        Type::PolicyFloat(_, width) => crate::types::bare_float_type(*width),
        other => other,
    }
}

/// Whether a type is an anonymous `record<…>`: a by-label mapping whose
/// fields are read and written as keys.
pub(crate) fn is_record(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(codegen.types.get(peel(codegen, ty)), Type::Record(_))
}

pub(crate) fn is_f32(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        peel_type(codegen, ty),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    )
}

/// Classify `recv.summa()` over a list of integers or floats (ruling 21: the
/// integer total is exact and checked against the 64-bit cap only; the store
/// node applies the slot's policy).
pub(crate) fn classify_sum(
    codegen: &PythonCodegen<'_>,
    method: &str,
    recv: &HirExpression,
    args: &[radix_hir::HirCallArg],
) -> Option<SumKind> {
    if crate::intrinsic::canonical_id(method) != Some(IntrinsicId::Sum) || !args.is_empty() {
        return None;
    }
    let elem = match codegen.types.get(peel(codegen, recv.ty?)) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => elem,
        // A rank-one tensor rides a Python list and sums like one.
        Type::Tensor(elem, shape) if matches!(codegen.types.get_index(*shape), radix_types::IndexExpr::Tuple(axes) if axes.len() == 1) => {
            elem
        }
        _ => return None,
    };
    let elem = peel(codegen, *elem);
    // A word (`modulus<W>` / `saturating<W>`) element sums exactly, but the
    // runner's exact-carrier range caps the total at every step (the
    // `runner-sums-modular-word-u64-lista-exact-total-traps` row).
    if matches!(
        codegen.types.get(elem),
        Type::ModularWord(_) | Type::SaturatingWord(_)
    ) {
        return Some(SumKind::Word);
    }
    // Decimal list elements share scale 8, so their carrier sum is exact.
    // Keep tensor handling separate: the other backends decline decimal tensors.
    if matches!(
        codegen.types.get(peel(codegen, recv.ty?)),
        Type::Array(_) | Type::BoundedArray { .. }
    ) && matches!(codegen.types.get(elem), Type::SizedNumeric(Primitive::Int, width) if width.is_decimal())
    {
        return Some(SumKind::Unbounded);
    }
    // An `inf` element sums exactly like the unbounded ether: no cap.
    if is_unbounded_type(codegen, elem) {
        return Some(SumKind::Unbounded);
    }
    if numerus_integer_width(codegen.types, elem).is_some() {
        return Some(SumKind::Int);
    }
    matches!(
        peel_type(codegen, elem),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    )
    .then(|| SumKind::Float {
        f32: is_f32(codegen, elem),
    })
}

pub(crate) fn write_sum(
    codegen: &PythonCodegen<'_>,
    kind: SumKind,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match kind {
        SumKind::Int => writer.write("_faber_sum("),
        SumKind::Float { .. } => writer.write("_faber_fsum("),
        SumKind::Unbounded => writer.write("sum("),
        SumKind::Word => writer.write("_faber_word_sum("),
    }
    generate_expr(codegen, recv, writer)?;
    if matches!(kind, SumKind::Float { f32: true }) {
        writer.write(", True");
    }
    writer.write(")");
    Ok(())
}

/// How a `÷` lowers.
#[derive(Clone, Copy)]
pub(crate) enum TrueDiv {
    /// Integer operands: float quotient, `f32` for 8/16-bit operands (ruling 23).
    Int { f32: bool },
    /// A float operand: IEEE division.
    Float,
}

pub(crate) fn classify_true_div(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> TrueDiv {
    if is_int_operand(codegen, lhs) && is_int_operand(codegen, rhs) {
        TrueDiv::Int {
            f32: expr.ty.is_some_and(|ty| is_f32(codegen, ty)),
        }
    } else {
        TrueDiv::Float
    }
}

/// Whether `/` divides floats (IEEE: a zero divisor gives NaN or a signed
/// infinity, never a trap; only integer division traps).
pub(crate) fn is_float_division(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let float = |e: &HirExpression| {
        e.ty.is_some_and(|ty| is_fractus(codegen, ty))
            || matches!(
                &e.kind,
                HirExpressionKind::Literal(
                    HirLiteral::Infinity
                        | HirLiteral::NaN
                        | HirLiteral::Float(_)
                        | HirLiteral::FloatText { .. },
                )
            )
    };
    op == HirBinOp::Div && (float(expr) || float(lhs) || float(rhs))
}

pub(crate) fn write_float_div(
    codegen: &PythonCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_true_div(codegen, TrueDiv::Float, lhs, rhs, writer)
}

/// Positive integer literal (`v > 0`): safe as a direct divisor/modulus
/// without a zero-divisor check or signed `MIN // -1` overflow.
pub(crate) fn positive_int_literal(expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) if *value > 0 => Some(*value),
        _ => None,
    }
}

/// Non-negative integer literal: safe as a direct shift count without a
/// negative-shift trap.
pub(crate) fn nonneg_int_literal(expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        _ => None,
    }
}

/// Nonzero float literal after rounding to its emitted precision (`f32`
/// literals round through `f32`, which can underflow a tiny `f64` to `0.0`):
/// when the emitted divisor is nonzero, Python's `/` cannot raise
/// `ZeroDivisionError`, so `_faber_fdiv` is unnecessary.
pub(crate) fn nonzero_float_literal(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    nonzero_float_literal_inner(codegen, expr, false)
}

fn nonzero_float_literal_inner(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    narrow_f32: bool,
) -> bool {
    let narrow_f32 = narrow_f32 || expr.ty.is_some_and(|ty| is_f32(codegen, ty));
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => {
            if narrow_f32 {
                #[allow(clippy::cast_possible_truncation)]
                let rounded = f64::from(*value as f32);
                rounded != 0.0
            } else {
                *value != 0.0
            }
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            nonzero_float_literal_inner(codegen, inner, narrow_f32)
        }
        _ => false,
    }
}

/// Bitmask for an unsigned power-of-two modular range `[0, 2^W - 1]`.
/// In Python's two's-complement `int`, `value & mask` equals `value % (mask + 1)`
/// for every integer, positive or negative.
pub(crate) fn unsigned_wrap_mask(lo: i128, hi: i128) -> Option<u128> {
    if lo != 0 || hi <= 0 {
        return None;
    }
    let mask = u128::try_from(hi).ok()?;
    mask.checked_add(1)
        .is_some_and(u128::is_power_of_two)
        .then_some(mask)
}

pub(crate) fn write_true_div(
    codegen: &PythonCodegen<'_>,
    class: TrueDiv,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(class, TrueDiv::Float) && nonzero_float_literal(codegen, rhs) {
        writer.write("(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(" / ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    writer.write(match class {
        TrueDiv::Int { .. } => "_faber_tdiv(",
        TrueDiv::Float => "_faber_fdiv(",
    });
    // An `inf` operand converts by the `↦ float` rule first (ruling 36): a
    // magnitude beyond the float range is infinite, not an exception.
    for (index, operand) in [lhs, rhs].into_iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        if matches!(class, TrueDiv::Int { .. }) && is_unbounded_expr(codegen, operand) {
            writer.write("_faber_i2f(");
            generate_expr(codegen, operand, writer)?;
            writer.write(")");
        } else {
            generate_expr(codegen, operand, writer)?;
        }
    }
    if matches!(class, TrueDiv::Int { f32: true }) {
        writer.write(", True");
    }
    writer.write(")");
    Ok(())
}

/// Print arguments whose display differs from Python's `str`.
#[derive(Clone, Copy)]
pub(crate) enum Display {
    Bool,
    F32,
    Decimal,
    /// A plain `f64`: whole values show `N.0`, never an exponent (D2.6).
    Float,
    /// A container or user type shown by the runtime `_faber_show` (D2.8).
    Dynamic,
    /// The dynamic carrier: text behind a value prints unquoted and a genus
    /// prints as its JSON-shaped fields (`_faber_valor_show`).
    Value,
}

pub(crate) fn display_kind(codegen: &PythonCodegen<'_>, arg: &HirExpression) -> Option<Display> {
    let ty = peel(codegen, arg.ty?);
    match peel_type(codegen, ty) {
        Type::Primitive(Primitive::Bool) => Some(Display::Bool),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(Display::F32),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some(Display::Float)
        }
        // D2.6: a decimal displays in its shortest form.
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(Display::Decimal),
        _ if crate::valor::is_valor_display(codegen, ty) => Some(Display::Value),
        _ if crate::show::is_dynamic(codegen, ty) => Some(Display::Dynamic),
        _ => None,
    }
}

pub(crate) fn write_display(
    codegen: &PythonCodegen<'_>,
    kind: Display,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match kind {
        Display::Bool => {
            let tokens = codegen.display_tokens();
            writer.write(&format!("(\"{}\" if ", tokens.true_));
            generate_expr(codegen, arg, writer)?;
            writer.write(&format!(" else \"{}\")", tokens.false_));
        }
        Display::Decimal => {
            writer.write("_faber_dec_fmt(");
            crate::expr::write_dec(codegen, arg, writer)?;
            writer.write(")");
        }
        Display::F32 => {
            writer.write("_faber_f32_text(");
            generate_expr(codegen, arg, writer)?;
            writer.write(")");
        }
        Display::Float => {
            writer.write("_faber_float_text(");
            generate_expr(codegen, arg, writer)?;
            writer.write(")");
        }
        Display::Dynamic => {
            writer.write("_faber_show(");
            generate_expr(codegen, arg, writer)?;
            if let Some(hint) = arg.ty.and_then(|ty| crate::show::display_hint(codegen, ty)) {
                writer.write(", False, ");
                writer.write(&hint);
            }
            writer.write(")");
        }
        Display::Value => {
            writer.write("_faber_valor_show(");
            generate_expr(codegen, arg, writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

fn word_bounds(width: NumericWidth) -> Result<(i128, i128), CodegenError> {
    width.integer_range().ok_or_else(|| CodegenError {
        message: "modular word has no integer range".to_owned(),
        args: Vec::new(),
    })
}

fn int_token(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::BitAnd => "&",
        HirBinOp::BitOr => "|",
        _ => "^",
    }
}

pub(crate) fn write_int_binary(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    class: IntOp,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let word = matches!(class, IntOp::Word(_));
    // `÷` and `%` keep the modulus wording when either operand is a word:
    // the runner rejects a zero divisor on the word carriers before the
    // exact ether division runs (the store applies only the width policy).
    let word_div =
        matches!(op, HirBinOp::Div | HirBinOp::Mod) && codegen.word_route(expr.id).is_some();
    let call = |writer: &mut CodeWriter, name: &str, extra: &str| -> Result<(), CodegenError> {
        writer.write(name);
        writer.write("(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(extra);
        writer.write(")");
        Ok(())
    };
    let infix = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        writer.write("(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(" ");
        writer.write(int_token(op));
        writer.write(" ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
        Ok(())
    };
    let kind = if word || word_div {
        ", \"modulus\""
    } else {
        ""
    };
    match (op, class) {
        // A positive literal divisor can never divide by zero or trigger
        // signed `MIN // -1`, so Python's floor `//` and `%` apply directly.
        (HirBinOp::Div, _) if positive_int_literal(rhs).is_some() => {
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(" // ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        (HirBinOp::Mod, _) if positive_int_literal(rhs).is_some() => {
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(" % ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        // A signed word's `MIN / -1` leaves the range and reduces back to `MIN`.
        (HirBinOp::Div, IntOp::Word(width)) if word_bounds(width)?.0 < 0 => {
            let (lo, hi) = word_bounds(width)?;
            writer.write("_faber_wrap(");
            call(writer, "_faber_div", kind)?;
            writer.write(&format!(", {lo}, {hi})"));
            Ok(())
        }
        (HirBinOp::Div, _) => call(writer, "_faber_div", kind),
        (HirBinOp::Mod, _) => call(writer, "_faber_mod", kind),
        (HirBinOp::Shr, _) if nonneg_int_literal(rhs).is_some() => {
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(" >> ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        (HirBinOp::Shr, _) => call(writer, "_faber_shr", ""),
        (HirBinOp::Shl, IntOp::Word(width)) => {
            let (lo, hi) = word_bounds(width)?;
            if let Some(mask) = unsigned_wrap_mask(lo, hi)
                && let Some(shift) = nonneg_int_literal(rhs)
                && shift < u64::from(mask.count_ones())
            {
                writer.write("((");
                generate_expr(codegen, lhs, writer)?;
                writer.write(&format!(" << {shift}) & 0x{mask:x})"));
                return Ok(());
            }
            // The helper masks to the unsigned image; a signed word reduces
            // that image back into its representatives.
            if lo < 0 {
                writer.write("_faber_wrap(");
                call(writer, "_faber_wshl", &format!(", {}", hi - lo))?;
                writer.write(&format!(", {lo}, {hi})"));
                Ok(())
            } else {
                call(writer, "_faber_wshl", &format!(", {hi}"))
            }
        }
        // An `inf` shift is `a * 2^n`: only a negative count traps.
        (HirBinOp::Shl, IntOp::Unbounded) if nonneg_int_literal(rhs).is_some() => {
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(" << ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        (HirBinOp::Shl, IntOp::Unbounded) => call(writer, "_faber_ishl", ""),
        // The helper range-checks itself.
        (HirBinOp::Shl, IntOp::Exact { .. }) => call(writer, "_faber_shl", ""),
        (_, IntOp::Word(width)) => {
            let (lo, hi) = word_bounds(width)?;
            if let Some(mask) = unsigned_wrap_mask(lo, hi) {
                writer.write("(");
                infix(writer)?;
                writer.write(&format!(" & 0x{mask:x})"));
            } else {
                writer.write("_faber_wrap(");
                infix(writer)?;
                writer.write(&format!(", {lo}, {hi})"));
            }
            Ok(())
        }
        (_, IntOp::Exact { check: true }) => {
            writer.write("_faber_int(");
            infix(writer)?;
            writer.write(")");
            Ok(())
        }
        (_, IntOp::Exact { check: false } | IntOp::Unbounded) => infix(writer),
    }
}

pub(crate) fn write_int_unary(
    codegen: &PythonCodegen<'_>,
    class: IntOp,
    op: HirUnOp,
    inner: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let token = if op == HirUnOp::Neg { "-" } else { "~" };
    let (open, close) = match class {
        IntOp::Word(width) => {
            let (lo, hi) = word_bounds(width)?;
            if let Some(mask) = unsigned_wrap_mask(lo, hi) {
                ("(".to_owned(), format!(" & 0x{mask:x})"))
            } else {
                ("_faber_wrap(".to_owned(), format!(", {lo}, {hi})"))
            }
        }
        IntOp::Exact { check: true } => ("_faber_int(".to_owned(), ")".to_owned()),
        IntOp::Exact { check: false } | IntOp::Unbounded => (String::new(), String::new()),
    };
    writer.write(&open);
    writer.write("(");
    writer.write(token);
    generate_expr(codegen, inner, writer)?;
    writer.write(")");
    writer.write(&close);
    Ok(())
}

/// The helper functions a unit's integer operations call.
#[derive(Default, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct Helpers {
    int: bool,
    div: bool,
    modulo: bool,
    shl: bool,
    shr: bool,
    pow: bool,
    wshl: bool,
    sum: bool,
    fsum: bool,
    word_sum: bool,
    tdiv: bool,
    fdiv: bool,
    fmod: bool,
    fpow: bool,
    f32_round: bool,
    f32_text: bool,
    ishl: bool,
    ipow: bool,
    pub(crate) i2f: bool,
    pub(crate) wrap: bool,
}

impl Helpers {
    fn note_binary(&mut self, op: HirBinOp, class: IntOp, rhs: &HirExpression) {
        match (op, class) {
            (HirBinOp::Div | HirBinOp::Mod, _) if positive_int_literal(rhs).is_some() => {}
            (HirBinOp::Div, _) => self.div = true,
            (HirBinOp::Mod, _) => self.modulo = true,
            (HirBinOp::Shr, _) | (HirBinOp::Shl, IntOp::Unbounded)
                if nonneg_int_literal(rhs).is_some() => {}
            (HirBinOp::Shr, _) => self.shr = true,
            (HirBinOp::Shl, IntOp::Word(width)) => {
                let inlined = width
                    .integer_range()
                    .and_then(|(lo, hi)| unsigned_wrap_mask(lo, hi))
                    .is_some_and(|mask| {
                        nonneg_int_literal(rhs)
                            .is_some_and(|shift| shift < u64::from(mask.count_ones()))
                    });
                if !inlined {
                    self.wshl = true;
                }
            }
            (HirBinOp::Shl, IntOp::Unbounded) => self.ishl = true,
            (HirBinOp::Shl, IntOp::Exact { .. }) => {
                self.shl = true;
                self.int = true;
            }
            (_, IntOp::Word(width)) => {
                let inlined = width
                    .integer_range()
                    .and_then(|(lo, hi)| unsigned_wrap_mask(lo, hi))
                    .is_some();
                if !inlined {
                    self.wrap = true;
                }
            }
            (_, IntOp::Exact { check }) => self.int |= check,
            (_, IntOp::Unbounded) => {}
        }
    }

    fn note_unary(&mut self, class: IntOp) {
        match class {
            IntOp::Word(_) => self.wrap = true,
            IntOp::Exact { check } => self.int |= check,
            IntOp::Unbounded => {}
        }
    }

    /// A scalar math result in an `f32` slot narrows through `_faber_f32`.
    pub(crate) fn note_f32_round(&mut self) {
        self.f32_round = true;
    }

    /// A composite display may print an `f32` lane with `_faber_f32_text`.
    pub(crate) fn note_f32_text(&mut self) {
        self.f32_text = true;
    }

    /// Whether a helper this unit needs raises `FaberTrap` (the checked
    /// integer overflow, division, shift and negative-exponent checks): the
    /// unit must carry the `FaberTrap` class.
    pub(crate) fn raises_faber_trap(self) -> bool {
        self.int
            || self.div
            || self.modulo
            || self.shl
            || self.shr
            || self.pow
            || self.wshl
            || self.word_sum
            || self.tdiv
            || self.ishl
            || self.ipow
    }
}

/// Which integer helpers any expression in the unit needs.
pub(crate) fn module_helpers(codegen: &PythonCodegen<'_>, hir: &HirModule) -> Helpers {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        helpers: Helpers,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Binary(HirBinOp::TrueDiv, l, r) => {
                    if expr.ty.is_some_and(|ty| is_f32(self.codegen, ty)) {
                        self.helpers.f32_round = true;
                    }
                    match classify_true_div(self.codegen, expr, l, r) {
                        TrueDiv::Int { f32 } => {
                            self.helpers.tdiv = true;
                            self.helpers.f32_round |= f32;
                            self.helpers.i2f |= is_unbounded_expr(self.codegen, l)
                                || is_unbounded_expr(self.codegen, r);
                        }
                        TrueDiv::Float => {
                            if !nonzero_float_literal(self.codegen, r) {
                                self.helpers.fdiv = true;
                            }
                        }
                    }
                }
                HirExpressionKind::Binary(op, l, r) => {
                    if expr.ty.is_some_and(|ty| is_f32(self.codegen, ty))
                        && matches!(
                            op,
                            HirBinOp::Add
                                | HirBinOp::Sub
                                | HirBinOp::Mul
                                | HirBinOp::Div
                                | HirBinOp::Mod
                        )
                    {
                        self.helpers.f32_round = true;
                    }
                    if let Some(class) = classify_binary(self.codegen, expr, *op, l, r) {
                        self.helpers.note_binary(*op, class, r);
                    } else if is_float_division(self.codegen, expr, *op, l, r)
                        && !nonzero_float_literal(self.codegen, r)
                    {
                        self.helpers.fdiv = true;
                    }
                    self.helpers.fmod |= is_float_rem(self.codegen, expr, *op, l, r);
                }
                HirExpressionKind::Unary(op, inner) => {
                    if let Some(class) = classify_unary(self.codegen, expr, *op, inner) {
                        self.helpers.note_unary(class);
                    }
                }
                HirExpressionKind::Reduction { op, .. } => {
                    // A bounded integer `sum` folds through `_faber_sum`.
                    if matches!(op, HirReductionOp::Sum)
                        && expr.ty.is_some_and(|ty| {
                            numerus_integer_width(self.codegen.types, ty)
                                .is_some_and(|width| !width.is_unbounded())
                        })
                    {
                        self.helpers.sum = true;
                        self.helpers.int = true;
                    }
                    if matches!(op, HirReductionOp::Sum | HirReductionOp::Product)
                        && let Some(ty) = expr.ty
                    {
                        if is_f32(self.codegen, ty) {
                            self.helpers.f32_round = true;
                        } else if is_int_type(self.codegen, ty) {
                            self.helpers.int = true;
                        }
                    }
                }
                HirExpressionKind::Scan { op, .. } => {
                    let element = expr.ty.and_then(|ty| {
                        match self.codegen.types.get(crate::arith::peel(self.codegen, ty)) {
                            Type::Tensor(element, _) => Some(*element),
                            _ => None,
                        }
                    });
                    match (
                        *op,
                        element
                            .map(|ty| self.codegen.types.get(crate::arith::peel(self.codegen, ty))),
                    ) {
                        (HirReductionOp::Count, _)
                        | (
                            HirReductionOp::Sum | HirReductionOp::Product,
                            Some(Type::Primitive(Primitive::Int)),
                        ) => self.helpers.int = true,
                        (
                            HirReductionOp::Sum | HirReductionOp::Product,
                            Some(
                                Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                                | Type::PolicyFloat(_, NumericWidth::F32),
                            ),
                        ) => self.helpers.f32_round = true,
                        _ => {}
                    }
                }
                HirExpressionKind::FormatCall(_, args) => {
                    for arg in args {
                        if let Some(Display::F32) = display_kind(self.codegen, arg) {
                            self.helpers.f32_text = true;
                        }
                    }
                }
                HirExpressionKind::Conversion { source, target, .. } => {
                    self.helpers.i2f |= crate::convert::needs_int_to_float(self.codegen, expr);
                    self.helpers.f32_round |= crate::convert::needs_f32_round(self.codegen, expr);
                    if crate::convert::text_source(self.codegen, expr).is_some_and(|source| {
                        matches!(display_kind(self.codegen, source), Some(Display::F32))
                    }) {
                        self.helpers.f32_text = true;
                    }
                    if let radix_hir::HirConversionTarget::Type(target_ty) = target
                        && matches!(
                            self.codegen.types.get(peel(self.codegen, *target_ty)),
                            Type::ModularWord(width)
                                if width.int_bit_width().is_some_and(|bits| bits <= 64)
                        )
                        && is_checked_wrapping_product(self.codegen, source)
                    {
                        self.helpers.int = true;
                    }
                }
                HirExpressionKind::ConversionAssign { source, target, .. } => {
                    self.helpers.f32_round |= crate::convert::needs_f32_round(self.codegen, expr);
                    let dest = expr.ty.or(target.ty);
                    if dest.is_some_and(|ty| {
                        matches!(
                            self.codegen.types.get(peel(self.codegen, ty)),
                            Type::ModularWord(width)
                                if width.int_bit_width().is_some_and(|bits| bits <= 64)
                        )
                    }) && is_checked_wrapping_product(self.codegen, source)
                    {
                        self.helpers.int = true;
                    }
                }
                HirExpressionKind::MethodCall(recv, name, _, args, _) => {
                    let name = self.codegen.resolve_symbol(*name);
                    if let Some(kind) = classify_sum(self.codegen, name, recv, args) {
                        match kind {
                            SumKind::Int => {
                                self.helpers.sum = true;
                                self.helpers.int = true;
                            }
                            SumKind::Float { f32 } => {
                                self.helpers.fsum = true;
                                self.helpers.f32_round |= f32;
                            }
                            SumKind::Unbounded => {}
                            SumKind::Word => self.helpers.word_sum = true,
                        }
                    }
                    if let Some(f32) = classify_float_pow(self.codegen, expr, name, args) {
                        self.helpers.fpow = true;
                        self.helpers.f32_round |= f32;
                    }
                    match classify_method(self.codegen, expr, name, recv, args) {
                        Some(IntMethod::Power) => {
                            self.helpers.pow = true;
                            self.helpers.int = true;
                        }
                        Some(IntMethod::UnboundedPower) => self.helpers.ipow = true,
                        _ => {}
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        helpers: Helpers::default(),
    };
    finder.visit_program(hir);
    finder.helpers
}

pub(crate) fn write_int_helpers(writer: &mut CodeWriter, helpers: Helpers) {
    // Every raise these helpers perform is a Faber-raised trap: the shared
    // carrier, the program-logic exit class, and the runner's wording.
    let trap = |msg: &str| {
        format!(
            "raise FaberTrap({msg}, {})",
            crate::trap::program_logic_class()
        )
    };
    if helpers.int {
        writer.writeln("def _faber_int(value):");
        writer.indented(|writer| {
            writer.writeln("if -9223372036854775808 <= value <= 18446744073709551615:");
            writer.indented(|writer| writer.writeln("return value"));
            writer.writeln(&trap("\"integer overflow\""));
        });
        writer.newline();
    }
    for (used, name, body) in [
        (helpers.div, "div", "a // b"),
        (helpers.modulo, "mod", "a % b"),
    ] {
        if !used {
            continue;
        }
        writer.writeln(&format!("def _faber_{name}(a, b, kind=\"integer\"):"));
        writer.indented(|writer| {
            writer.writeln("if b == 0:");
            writer.indented(|writer| {
                writer.writeln(&trap("f\"{kind} division failed\""));
            });
            writer.writeln(&format!("return {body}"));
        });
        writer.newline();
    }
    if helpers.shl {
        writer.writeln("def _faber_shl(a, n):");
        writer.indented(|writer| {
            writer.writeln("if n < 0:");
            writer.indented(|writer| writer.writeln(&trap("\"negative shift count\"")));
            writer.writeln("if a == 0:");
            writer.indented(|writer| writer.writeln("return 0"));
            writer.writeln("if n > 64:");
            writer.indented(|writer| writer.writeln(&trap("\"integer overflow\"")));
            writer.writeln("return _faber_int(a << n)");
        });
        writer.newline();
    }
    if helpers.pow {
        writer.writeln("def _faber_pow(base, exponent):");
        writer.indented(|writer| {
            writer.writeln("if exponent < 0:");
            writer.indented(|writer| {
                writer.writeln(&trap("\"integer power failed: negative exponent\""));
            });
            writer.writeln("accumulator = 1");
            writer.writeln("while exponent > 0:");
            writer.indented(|writer| {
                writer.writeln("if exponent % 2 != 0:");
                writer.indented(|writer| {
                    writer.writeln("accumulator = _faber_int(accumulator * base)");
                });
                writer.writeln("exponent //= 2");
                writer.writeln("if exponent > 0:");
                writer.indented(|writer| writer.writeln("base = _faber_int(base * base)"));
            });
            writer.writeln("return accumulator");
        });
        writer.newline();
    }
    if helpers.ishl {
        writer.writeln("def _faber_ishl(a, n):");
        writer.indented(|writer| {
            writer.writeln("if n < 0:");
            writer.indented(|writer| writer.writeln(&trap("\"negative shift count\"")));
            writer.writeln("return a << n");
        });
        writer.newline();
    }
    if helpers.ipow {
        writer.writeln("def _faber_ipow(base, exponent):");
        writer.indented(|writer| {
            writer.writeln("if exponent < 0:");
            writer.indented(|writer| {
                writer.writeln(&trap("\"integer power failed: negative exponent\""));
            });
            writer.writeln("return base ** exponent");
        });
        writer.newline();
    }
    write_float_helpers(writer, helpers);
    write_series_helpers(writer, helpers);
}

/// The `i2f`, `shr`, `f32`, `fpow` and `f32_text` helper definitions.
fn write_float_helpers(writer: &mut CodeWriter, helpers: Helpers) {
    let trap = |msg: &str| {
        format!(
            "raise FaberTrap({msg}, {})",
            crate::trap::program_logic_class()
        )
    };
    if helpers.i2f {
        // `inf ↦ float` (ruling 40): nearest-even, infinite beyond the range.
        writer.writeln("def _faber_i2f(value):");
        writer.indented(|writer| {
            writer.writeln("try:");
            writer.indented(|writer| writer.writeln("return float(value)"));
            writer.writeln("except OverflowError:");
            writer.indented(|writer| {
                writer.writeln("return float(\"inf\") if value > 0 else float(\"-inf\")");
            });
        });
        writer.newline();
    }
    if helpers.shr {
        writer.writeln("def _faber_shr(a, n):");
        writer.indented(|writer| {
            writer.writeln("if n < 0:");
            writer.indented(|writer| writer.writeln(&trap("\"negative shift count\"")));
            writer.writeln("return a >> n");
        });
        writer.newline();
    }
    if helpers.f32_round || helpers.f32_text {
        writer.writeln("import struct as _faber_f32_struct");
        writer.writeln("def _faber_f32(value):");
        writer.indented(|writer| {
            writer.writeln("try:");
            writer.indented(|writer| {
                writer.writeln("return _faber_f32_struct.unpack(\"f\", _faber_f32_struct.pack(\"f\", value))[0]");
            });
            writer.writeln("except OverflowError:");
            writer.indented(|writer| {
                writer.writeln("return float(\"inf\") if value > 0 else float(\"-inf\")");
            });
        });
        writer.newline();
    }
    if helpers.fpow {
        writer.writeln("import math as _faber_fpow_math");
        writer.writeln("def _faber_fpow(base, exponent, narrow=False, math=_faber_fpow_math):");
        writer.indented(|writer| {
            writer.writeln("try:");
            writer.indented(|writer| writer.writeln("result = math.pow(base, exponent)"));
            writer.writeln("except OverflowError:");
            writer.indented(|writer| {
                writer.writeln("odd = exponent % 2.0 == 1.0");
                writer.writeln("result = -math.inf if base < 0.0 and odd else math.inf");
            });
            writer.writeln("except ValueError:");
            writer.indented(|writer| {
                writer.writeln("if base == 0.0:");
                writer.indented(|writer| {
                    writer.writeln("odd = exponent % 2.0 == 1.0");
                    writer.writeln("result = math.copysign(math.inf, base) if odd else math.inf");
                });
                writer.writeln("else:");
                writer.indented(|writer| writer.writeln("result = math.nan"));
            });
            writer.writeln("return _faber_f32(result) if narrow else result");
        });
        writer.newline();
    }
    if helpers.f32_text {
        writer.writeln("def _faber_f32_text(value):");
        writer.indented(|writer| {
            writer.writeln("from decimal import Decimal");
            writer.writeln("rounded = _faber_f32(value)");
            writer
                .writeln("if rounded != rounded or rounded in (float(\"inf\"), float(\"-inf\")):");
            writer.indented(|writer| {
                writer.writeln(
                    "return \"NaN\" if rounded != rounded else (\"inf\" if rounded > 0 else \"-inf\")",
                );
            });
            writer.writeln("for digits in range(1, 10):");
            writer.indented(|writer| {
                writer.writeln("text = \"%.*g\" % (digits, rounded)");
                writer.writeln("if _faber_f32(float(text)) == rounded:");
                writer.indented(|writer| writer.writeln("break"));
            });
            writer.writeln("text = format(Decimal(text), \"f\")");
            writer.writeln("return text if \".\" in text else text + \".0\"");
        });
        writer.newline();
    }
}

/// The `sum`, `fsum`, `tdiv`, `fdiv`, `fmod` and `wshl` helper definitions.
fn write_series_helpers(writer: &mut CodeWriter, helpers: Helpers) {
    let trap = |msg: &str| {
        format!(
            "raise FaberTrap({msg}, {})",
            crate::trap::program_logic_class()
        )
    };
    if helpers.sum {
        writer.writeln("def _faber_sum(values, bits=0, signed=False):");
        writer.indented(|writer| {
            writer.writeln("total = 0");
            writer.writeln("for value in values:");
            writer.indented(|writer| {
                writer.writeln("total += value");
                writer.writeln("if bits:");
                writer.indented(|writer| {
                    writer.writeln("lo = -(1 << (bits - 1)) if signed else 0");
                    writer.writeln("hi = (1 << (bits - (1 if signed else 0))) - 1");
                    writer.writeln("if total < lo or total > hi:");
                    writer.indented(|writer| writer.writeln(&trap("\"integer overflow\"")));
                });
                writer.writeln("else:");
                writer.indented(|writer| writer.writeln("total = _faber_int(total)"));
            });
            writer.writeln("return total");
        });
        writer.newline();
    }
    if helpers.fsum {
        writer.writeln("def _faber_fsum(values, narrow=False):");
        writer.indented(|writer| {
            writer.writeln("total = 0.0");
            writer.writeln("for value in values:");
            writer.indented(|writer| {
                writer.writeln("total += value");
                writer.writeln("if narrow:");
                writer.indented(|writer| writer.writeln("total = _faber_f32(total)"));
            });
            writer.writeln("return total");
        });
        writer.newline();
    }
    if helpers.word_sum {
        // Word-family `summa`: the exact total, checked against the runner's
        // exact-carrier range at every step like the runner's
        // `sum_numeric_array` word branch. The `FaberTrap` carrier keeps the
        // trap outside `FaberError`, so `cape` cannot catch it.
        writer.writeln("def _faber_word_sum(values):");
        writer.indented(|writer| {
            writer.writeln("total = 0");
            writer.writeln("for value in values:");
            writer.indented(|writer| {
                writer.writeln("total += value");
                writer.writeln("if total < -(1 << 63) or total >= 1 << 64:");
                writer.indented(|writer| {
                    writer.writeln(&trap("\"integer overflow\""));
                });
            });
            writer.writeln("return total");
        });
        writer.newline();
    }
    if helpers.tdiv {
        writer.writeln("def _faber_tdiv(a, b, narrow=False):");
        writer.indented(|writer| {
            writer.writeln("if b == 0:");
            writer.indented(|writer| {
                writer.writeln(&trap("\"integer division failed\""));
            });
            writer.writeln("quotient = float(a) / float(b)");
            writer.writeln("return _faber_f32(quotient) if narrow else quotient");
        });
        writer.newline();
    }
    if helpers.fdiv {
        writer.writeln("def _faber_fdiv(a, b):");
        writer.indented(|writer| {
            writer.writeln("try:");
            writer.indented(|writer| writer.writeln("return a / b"));
            writer.writeln("except ZeroDivisionError:");
            writer.indented(|writer| {
                writer.writeln("if a != a or a == 0:");
                writer.indented(|writer| writer.writeln("return float(\"nan\")"));
                writer.writeln("import math");
                writer.writeln("negative = (a < 0) != (math.copysign(1.0, b) < 0)");
                writer.writeln("return float(\"-inf\") if negative else float(\"inf\")");
            });
        });
        writer.newline();
    }
    if helpers.fmod {
        writer.writeln("def _faber_fmod(a, b):");
        writer.indented(|writer| {
            writer.writeln("if b == 0:");
            writer.indented(|writer| writer.writeln("return float(\"nan\")"));
            writer.writeln("return a % b");
        });
        writer.newline();
    }
    if helpers.wshl {
        writer.writeln("def _faber_wshl(a, n, mask):");
        writer.indented(|writer| {
            writer.writeln("if n < 0:");
            writer.indented(|writer| writer.writeln(&trap("\"negative shift count\"")));
            writer.writeln("return (a << n) & mask if n < mask.bit_length() else 0");
        });
        writer.newline();
    }
}
