//! Exact integer emission for the Go backend (d11-6 rulings 14, 15, 17, 19,
//! 22, 23; unit U6g).
//!
//! An integer expression computes the exact mathematical result, whose type
//! comes from typecheck (`expr.ty`), never from the destination. Go has no
//! 128-bit integer, so a tree of integer operators generally uses the
//! `rt.Exact*` runtime helpers (the `exact` namespace of `faber/rt`): operands
//! are lifted into the exact carrier, operators check the `[-2^63, 2^64 - 1]`
//! range, and only the root leaves the carrier. Pure signed `+`/`*` trees first
//! try native `int64`; any overflow retries the complete tree in the carrier.
//! The root exits through its own type or through an implicit store node (the
//! slot's policy: trap, reduce, or clamp).

use super::convert::RangeExit;
use super::{
    CodegenError, GoCodegen, HirExpression, HirExpressionKind, HirLiteral, Primitive, Type,
    generate_expr, generate_narrowed_use_expr, normalize_receiver_type, types, write_assign_index,
};
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::names::MissingDefError;
use radix_codegen_shared::runtime_api::{
    DEC_OF, DEC_TO_INT, EXACT_ABS, EXACT_ADD, EXACT_AND, EXACT_APPROX, EXACT_CLAMP_I,
    EXACT_CLAMP_U, EXACT_CMP, EXACT_DIV, EXACT_DIV_M, EXACT_EQ_F, EXACT_FITS_I, EXACT_FITS_U,
    EXACT_FLOAT, EXACT_GE_F, EXACT_GT_F, EXACT_I, EXACT_LE_F, EXACT_LT_F, EXACT_MOD, EXACT_MOD_M,
    EXACT_MUL, EXACT_MUL_REM, EXACT_NEG, EXACT_NOT, EXACT_OR, EXACT_SHL, EXACT_SHR, EXACT_STORE,
    EXACT_STR, EXACT_SUB, EXACT_TRAP_ADD_I64, EXACT_U, EXACT_WRAP, EXACT_X, EXACT_XOR, INF_APPROX,
    INF_CMP, INF_EQ_F, INF_F32, INF_F64, INF_GE_F, INF_GT_F, INF_LE_F, INF_LT_F, INF_STR,
    RuntimeItem,
};
use radix_hir::{HirBinOp, HirStoreKind, HirStoreSite, HirUnOp};
use radix_types::NumericWidth;

/// Overflow policy of an integer slot or expression type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Policy {
    Trapping,
    Wrapping,
    Saturating,
}

/// The integer shape of a type: its width, policy and whether it is bare `int`.
#[derive(Debug, Clone, Copy)]
pub(super) struct IntShape {
    pub(super) bare: bool,
    pub(super) width: NumericWidth,
    pub(super) policy: Policy,
}

impl IntShape {
    pub(super) fn signed(self) -> bool {
        self.width.is_signed_int()
    }

    pub(super) fn go_type(self) -> &'static str {
        if self.bare {
            return "int";
        }
        self.sized_go_type()
    }

    /// The Go sized type of the width: bare `int` is `int64` here, so a store
    /// instantiation always names a width the runtime maps to Faber text.
    pub(super) fn sized_go_type(self) -> &'static str {
        match self.width {
            NumericWidth::I8 => "int8",
            NumericWidth::I16 => "int16",
            NumericWidth::I32 => "int32",
            NumericWidth::I64 => "int64",
            NumericWidth::U8 => "uint8",
            NumericWidth::U16 => "uint16",
            NumericWidth::U32 => "uint32",
            _ => "uint64",
        }
    }

    /// Signed inclusive bounds as Go literals.
    pub(super) fn signed_bounds(self) -> (String, String) {
        // `inf` has no bounds; the `reject_unbounded_integer` gate stops it first.
        let (lo, hi) = self.width.integer_range().unwrap_or((0, 0));
        (lo.to_string(), hi.to_string())
    }

    pub(super) fn unsigned_max(self) -> String {
        self.width.unsigned_max().unwrap_or(u64::MAX).to_string()
    }
}

fn type_shape(ty: &Type) -> Option<IntShape> {
    match ty {
        Type::Primitive(Primitive::Int) => Some(IntShape {
            bare: true,
            width: NumericWidth::I64,
            policy: Policy::Trapping,
        }),
        Type::Primitive(Primitive::Signed) => Some(IntShape {
            bare: false,
            width: NumericWidth::I64,
            policy: Policy::Trapping,
        }),
        Type::Primitive(Primitive::Unsigned) => Some(IntShape {
            bare: false,
            width: NumericWidth::U64,
            policy: Policy::Trapping,
        }),
        Type::SizedNumeric(Primitive::Int, width)
            if !width.is_wide_int() && width.integer_range().is_some() =>
        {
            Some(IntShape {
                bare: false,
                width: *width,
                policy: Policy::Trapping,
            })
        }
        Type::ModularWord(width) if width.integer_range().is_some() => Some(IntShape {
            bare: false,
            width: *width,
            policy: Policy::Wrapping,
        }),
        Type::SaturatingWord(width) if width.integer_range().is_some() => Some(IntShape {
            bare: false,
            width: *width,
            policy: Policy::Saturating,
        }),
        // A ranged cell reads as its width under its policy; the range applies
        // at the store (`exact_ranged::generate_ranged_store`).
        Type::RangedInt { policy, width, .. } | Type::WitnessRangedInt { policy, width, .. }
            if !width.is_wide_int() && width.integer_range().is_some() =>
        {
            Some(IntShape {
                bare: false,
                width: *width,
                policy: super::exact_ranged::go_policy(*policy),
            })
        }
        _ => None,
    }
}

pub(super) fn shape_of_type_id(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<IntShape> {
    type_shape(normalize_receiver_type(
        codegen.types.get(ty),
        codegen.types,
    ))
}

pub(super) fn int_shape(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<IntShape> {
    if let HirExpressionKind::Path(def) = expr.kind
        && codegen
            .promoted_integer_bindings
            .borrow()
            .contains_key(&def)
    {
        return Some(IntShape {
            bare: false,
            width: NumericWidth::U64,
            policy: Policy::Trapping,
        });
    }
    expr.ty.and_then(|ty| shape_of_type_id(codegen, ty))
}

fn signed_i64_shape(shape: IntShape) -> bool {
    shape.policy == Policy::Trapping
        && shape.signed()
        && shape
            .width
            .integer_range()
            .is_some_and(|(lo, hi)| lo >= i128::from(i64::MIN) && hi <= i128::from(i64::MAX))
}

/// A side-effect-free signed leaf whose value is representable in i64.
fn signed_i64_leaf(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let leaf = match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Literal(HirLiteral::Int(n)) => *n <= i64::MAX as u64,
        HirExpressionKind::Unary(HirUnOp::Neg, value) => {
            matches!(value.kind, HirExpressionKind::Literal(HirLiteral::Int(n)) if n <= (1_u64 << 63))
        }
        _ => false,
    };
    leaf && int_shape(codegen, expr).is_some_and(signed_i64_shape)
}

pub(super) fn exact_ranged_none(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    super::exact_ranged::slot_range(codegen.types, ty).is_none()
}

/// An operand already representable in signed `i64` without widening or
/// narrowing an intermediate arithmetic subexpression.
pub(super) fn is_native_i64_operand(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if super::inf::uses_big_int(codegen, expr)
        || wide_origin_tree(codegen, expr)
        || super::reduction::wide_product_tree(codegen, expr)
        || is_exact_root(codegen, expr)
        || codegen.hoisted_snapshot(expr).is_some_and(|(_, kind)| {
            matches!(
                kind,
                crate::failable_hoist::SnapshotKind::WideInt
                    | crate::failable_hoist::SnapshotKind::ExactInt
            )
        })
    {
        return false;
    }
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            i64::try_from(*value).is_ok()
                && (expr.ty.is_none()
                    || int_shape(codegen, expr)
                        .is_some_and(|shape| shape.policy == Policy::Trapping))
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            matches!(
                operand.kind,
                HirExpressionKind::Literal(HirLiteral::Int(value)) if value <= (1_u64 << 63)
            ) && (expr.ty.is_none() || int_shape(codegen, expr).is_some_and(signed_i64_shape))
        }
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..) => {
            int_shape(codegen, expr).is_some_and(signed_i64_shape)
        }
        _ => false,
    }
}

/// Emit a direct trapping signed `i64` addition natively at the store
/// boundary, evaluating each operand once and preserving the exact overflow
/// message and source site without entering `*big.Int` or `ExactX`.
fn try_generate_native_checked_i64_add(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: IntShape,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if target.width != NumericWidth::I64
        || !target.signed()
        || target.policy != Policy::Trapping
        || codegen.hoisted_snapshot(source).is_some()
    {
        return Ok(false);
    }
    let HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) = &source.kind else {
        return Ok(false);
    };
    let source_ok = int_shape(codegen, source)
        .is_some_and(|shape| shape.policy == Policy::Trapping && shape.signed())
        || source
            .ty
            .and_then(|ty| super::inf::wide_width(codegen, ty))
            .is_some_and(|width| {
                width.is_signed_int() && width.int_bit_width().is_some_and(|bits| bits >= 65)
            });
    if !source_ok || !is_native_i64_operand(codegen, lhs) || !is_native_i64_operand(codegen, rhs) {
        return Ok(false);
    }
    let (position, extra) = store_text(codegen, site, target.width.rust_type());
    let trap_fn = codegen.rt_store_helper(&EXACT_TRAP_ADD_I64, site)?;
    let ret_ty = target.go_type();
    writer.write(&format!("func() {ret_ty} {{ __l := int64("));
    generate_narrowed_use_expr(codegen, lhs, writer)?;
    writer.write("); __r := int64(");
    generate_narrowed_use_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "); __s := __l + __r; if (__r > 0 && __s < __l) || (__r < 0 && __s > __l) {{ {trap_fn}(__l, __r, {}",
        go_string(&position)
    ));
    if !extra.is_empty() {
        writer.write(&format!(", {}", go_string(&extra)));
    }
    if target.bare {
        writer.write(") }; return int(__s) }()");
    } else {
        writer.write(") }; return __s }()");
    }
    Ok(true)
}

/// An operand that lifts into the exact carrier: an integer-typed expression,
/// words included, or a bare integer literal the checker left untyped.
pub(super) fn is_int_operand(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match expr.ty {
        Some(_) => int_shape(codegen, expr).is_some(),
        None => {
            matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                || matches!(
                    &expr.kind,
                    HirExpressionKind::Unary(
                        HirUnOp::Neg,
                        operand
                    ) if operand.ty.is_none()
                        && matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                )
        }
    }
}

pub(super) fn is_float_operand(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        )
    )
}

fn exact_fn(op: HirBinOp) -> Option<&'static RuntimeItem> {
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

/// Whether `expr = lhs op rhs` is an exact integer operation: the checker
/// typed it as a trapping integer and both operands are integers.
pub(crate) fn is_exact_binary(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    exact_fn(op).is_some()
        && int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_int_operand(codegen, lhs)
        && is_int_operand(codegen, rhs)
}

/// The exact integer method twins with no operator: `absolutum` and
/// `potentia`. The checker types the call with its range (`|i8|` is `u8`, `xⁿ`
/// its interval, a variable exponent the 64-bit cap); the value itself is
/// computed exactly in the carrier.
pub(super) fn exact_method_fn(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<&'static RuntimeItem> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    let name = match (codegen.resolve_symbol(*method), args.len()) {
        ("abs", 0) => &EXACT_ABS,
        _ => return None,
    };
    (int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && int_shape(codegen, receiver).is_some()
        && args.iter().all(|arg| is_int_operand(codegen, &arg.expr)))
    .then_some(name)
}

/// D11.8 / M3: `wrapping<W>` `/` and `%`. A zero divisor is an ordinary
/// failure with the word's own message (`modular division failed`), never Go's
/// native "integer divide by zero" panic. Signed words also floor on the
/// representatives (Go's native operators truncate); Go's `MIN / -1` already
/// wraps to `MIN` without a panic. Returns whether it emitted.
pub(super) fn generate_wrapping_word_division(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(op, HirBinOp::Div | HirBinOp::Mod) {
        return Ok(false);
    }
    let Some(shape) = int_shape(codegen, expr).filter(|shape| shape.policy == Policy::Wrapping)
    else {
        return Ok(false);
    };
    let ty = shape.go_type();
    writer.write(&format!("func() {ty} {{ var a, b {ty} = "));
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    let trap = crate::trap_form::fail(codegen, "modular division failed");
    writer.write(&format!("; if b == 0 {{ {trap} }}; "));
    let tail = match (shape.signed(), op) {
        (false, HirBinOp::Div) => "return a / b }()",
        (false, _) => "return a % b }()",
        (true, HirBinOp::Div) => {
            "q := a / b; if a%b != 0 && ((a < 0) != (b < 0)) { q-- }; return q }()"
        }
        (true, _) => "r := a % b; if r != 0 && ((r < 0) != (b < 0)) { r += b }; return r }()",
    };
    writer.write(tail);
    Ok(true)
}

/// Whether `expr = op operand` is an exact integer `-x` or `∼x`. A negated
/// literal stays a plain Go constant.
pub(super) fn is_exact_unary(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
) -> bool {
    matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
        && !(op == HirUnOp::Neg
            && matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_))))
        && int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_int_operand(codegen, operand)
}

/// Whether a `Conversio { implicit }` node stores an integer into an integer
/// slot (the slot's policy applies).
pub(super) fn implicit_store_applies(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> bool {
    shape_of_type_id(codegen, target).is_some()
        && (is_int_operand(codegen, source) || super::inf::uses_big_int(codegen, source))
}

pub(super) fn ranged_float_failure(
    codegen: &GoCodegen<'_>,
    width: NumericWidth,
    tail: &str,
) -> String {
    let bits = if width == NumericWidth::F32 { 32 } else { 64 };
    let trap = crate::trap_form::fail_raw(codegen, &format!("m + {}", go_string(tail)));
    format!(
        "m := strconv.FormatFloat(float64(v), 'g', -1, {bits}); if m == \"+Inf\" {{ m = \"inf\" }} else if m == \"-Inf\" {{ m = \"-inf\" }}; {trap}"
    )
}

/// Emit the range check after conversion to the cell's width.
pub(super) fn ranged_float_expr(
    types: &radix_types::TypeTable,
    target: radix_types::TypeId,
    value: &str,
    failure: &str,
    fallible: bool,
) -> Option<String> {
    let (policy, width, lo, hi, inclusive) = types.ranged_float_parts(target)?;
    if !matches!(width, NumericWidth::F32 | NumericWidth::F64) {
        return None;
    }
    let go_ty = if width == NumericWidth::F32 {
        "float32"
    } else {
        "float64"
    };
    let ret_ty = if fallible {
        format!("({go_ty}, error)")
    } else {
        go_ty.to_owned()
    };
    let suffix = if fallible { ", nil" } else { "" };
    let literal = |v: f64| {
        if v.is_infinite() {
            let sign = if v.is_sign_negative() { "-" } else { "" };
            format!("func() {go_ty} {{ z := {go_ty}(0); return {sign}1/z }}()")
        } else if v == 0.0 && v.is_sign_negative() {
            format!("func() {go_ty} {{ z := {go_ty}(0); return -z }}()")
        } else {
            format!("{go_ty}({v:.17e})")
        }
    };
    let lo = literal(f64::from_bits(lo));
    let hi_value = f64::from_bits(hi);
    let hi_test = literal(hi_value);
    let cmp = if inclusive { "<=" } else { "<" };
    let body = match policy {
        radix_types::FloatPolicy::Trapping => {
            format!("if !(v >= {lo} && v {cmp} {hi_test}) {{ {failure} }}")
        }
        radix_types::FloatPolicy::Saturating => {
            let upper = if inclusive {
                hi_value
            } else if width == NumericWidth::F32 {
                f64::from((hi_value as f32).next_down())
            } else {
                hi_value.next_down()
            };
            let upper = literal(upper);
            format!(
                "if v != v {{ {failure} }}; if v < {lo} {{ return {lo}{suffix} }}; if v > {upper} {{ return {upper}{suffix} }}"
            )
        }
    };
    Some(format!(
        "func() {ret_ty} {{ raw := float64({value}); v := {go_ty}(raw); {body}; return v{suffix} }}()"
    ))
}

/// The width of a `trapping<f32>` or `trapping<f64>` float cell, looking
/// through aliases. `f16`/`bf16` cells have no Go carrier and fail closed
/// in the type speller before a store is reached.
pub(super) fn trapping_float_cell(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<NumericWidth> {
    let mut ty = ty;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::PolicyFloat(
            radix_types::FloatPolicy::Trapping,
            width @ (NumericWidth::F32 | NumericWidth::F64),
        ) => Some(*width),
        _ => None,
    }
}

/// Width of a saturating float cell, including aliases.
pub(super) fn saturating_float_cell(
    codegen: &GoCodegen<'_>,
    mut ty: radix_types::TypeId,
) -> Option<NumericWidth> {
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::PolicyFloat(
            radix_types::FloatPolicy::Saturating,
            width @ (NumericWidth::F32 | NumericWidth::F64),
        ) => Some(*width),
        _ => None,
    }
}

/// Apply a saturating cell policy to an already evaluated float expression.
pub(super) fn saturating_float_expr(width: NumericWidth, value: &str, failure: &str) -> String {
    let (go_ty, max) = if width == NumericWidth::F32 {
        ("float32", "3.4028234663852886e38")
    } else {
        ("float64", "1.7976931348623157e308")
    };
    format!(
        "func() {go_ty} {{ v := float64({value}); if v != v {{ {failure} }}; if v > {max} {{ return {go_ty}({max}) }}; if v < -{max} {{ return {go_ty}(-{max}) }}; return {go_ty}(v) }}()"
    )
}

pub(super) fn saturating_float_conversion_failure(
    codegen: &GoCodegen<'_>,
    width: NumericWidth,
) -> String {
    let message = format!("NaN does not fit in `saturating<{}>`", width.rust_type());
    crate::trap_form::fail(codegen, &message)
}

pub(super) fn saturating_float_store_applies(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> bool {
    saturating_float_cell(codegen, target).is_some()
        && (is_float_operand(codegen, source)
            || matches!(
                (&source.ty, &source.kind),
                (
                    None,
                    HirExpressionKind::Literal(
                        HirLiteral::Int(_)
                            | HirLiteral::Infinity
                            | HirLiteral::NaN
                            | HirLiteral::Float(_)
                    )
                )
            ))
}

pub(super) fn generate_saturating_float_store(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = saturating_float_cell(codegen, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not a saturating float cell".to_owned(),
        args: Vec::new(),
    })?;
    let (position, extra) = store_text(codegen, site, width.rust_type());
    let message = format!(
        "NaN does not fit in `saturating<{}>` ({position}){extra}",
        width.rust_type()
    );
    let failure = crate::trap_form::fail(codegen, &message);
    let mut value = CodeWriter::new();
    generate_expr(codegen, source, &mut value)?;
    writer.write(&saturating_float_expr(width, &value.finish(), &failure));
    Ok(())
}

/// Whether a `Conversio { implicit }` node stores a float (or an untyped
/// numeric literal) into a `trapping` float cell: the one place the cell is
/// checked (N7e D1).
pub(super) fn float_store_applies(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> bool {
    trapping_float_cell(codegen, target).is_some()
        && (is_float_operand(codegen, source)
            || matches!(
                (&source.ty, &source.kind),
                (
                    None,
                    HirExpressionKind::Literal(
                        HirLiteral::Int(_)
                            | HirLiteral::Infinity
                            | HirLiteral::NaN
                            | HirLiteral::Float(_),
                    )
                )
            ))
}

/// The implicit float store node: the value converts to the cell's width and
/// a non-finite result panics naming value, type and slot, with the runner's
/// text (`inf does not fit in `f32` (declaration of `u`)`). Inline, no helper
/// block: `v - v` is NaN exactly when `v` is infinite or NaN.
pub(super) fn generate_float_store(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = trapping_float_cell(codegen, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not a trapping float cell".to_owned(),
        args: Vec::new(),
    })?;
    let go_type = if width == NumericWidth::F32 {
        "float32"
    } else {
        "float64"
    };
    let (position, extra) = store_text(codegen, site, width.rust_type());
    let tail = go_string(&format!(
        " does not fit in `{}` ({position}){extra}",
        width.rust_type()
    ));
    let trap = crate::trap_form::fail_raw(codegen, &format!("m + {tail}"));
    writer.write(&format!("func() {go_type} {{ s := float64("));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        "); v := {go_type}(s); if v-v != 0 {{ m := \"NaN\"; if v > 0 {{ m = \"inf\" }} else if v < 0 {{ m = \"-inf\" }}; {trap} }}; return v }}()"
    ));
    Ok(())
}

/// Whether `expr` is a strict `+ - ×` (with `/` `%` and unary `-`) arithmetic
/// tree whose leaves include a wrapping or saturating word path (d11-6 ruling
/// 17a's runner exception): the tree computes exactly past the 64-bit exact
/// carrier and only the destination store applies a width. Word operators
/// (`⊻`, shifts), calls and conversions are boundaries that keep the capped
/// exact carrier, so a compound xor-and-multiply still traps with the
/// runner's cap wording.
pub(crate) fn wide_wrapping_tree(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod,
            lhs,
            rhs,
        ) => {
            is_int_operand(codegen, lhs)
                && is_int_operand(codegen, rhs)
                && (wide_wrapping_tree(codegen, lhs) || wide_wrapping_tree(codegen, rhs))
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => wide_wrapping_tree(codegen, operand),
        _ => {
            matches!(expr.kind, HirExpressionKind::Path(_))
                && int_shape(codegen, expr).is_some_and(|shape| shape.policy != Policy::Trapping)
        }
    }
}

/// Whether a node's own type is an inferred wide integer (`i128`, `i256`, a
/// `signed[65..]` width): the checker's range rule grew the intermediate past
/// the exact carrier, so the node's value needs the unbounded carrier. `inf`
/// nodes are excluded: they already ride the `inf` paths.
fn is_signed_mul_rem(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Binary(HirBinOp::Mod, lhs, rhs) = &expr.kind else {
        return false;
    };
    let HirExpressionKind::Binary(HirBinOp::Mul, a, b) = &lhs.kind else {
        return false;
    };
    is_exact_binary(codegen, expr, HirBinOp::Mod, lhs, rhs)
        && is_exact_binary(codegen, lhs, HirBinOp::Mul, a, b)
        && [a.as_ref(), b.as_ref(), rhs.as_ref()]
            .into_iter()
            .all(|value| signed_i64_leaf(codegen, value))
}

fn wide_int_node(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int()
        )
    })
}

fn exceeds_exact_64_cap(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    radix_codegen_shared::exact_int_envelope::analyze_exact_int_envelope(expr, codegen.types)
        .may_exceed_exact_64_cap()
}

/// Whether `expr` is an integer arithmetic tree whose intermediate envelope
/// leaves the 64-bit exact carrier (`[-2^63, 2^64 - 1]`). The tree computes in
/// Go's `*big.Int` carrier (`rt.Inf*`) so intermediate widening preserves the
/// exact value and only the destination store applies width limits.
pub(crate) fn wide_int_tree(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if codegen.in_wrapping_word_store.get()
        || is_signed_mul_rem(codegen, expr)
        || !int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
    {
        return false;
    }
    match &expr.kind {
        HirExpressionKind::Binary(
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::Shl
            | HirBinOp::Shr
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor,
            lhs,
            rhs,
        ) => {
            is_int_operand(codegen, lhs)
                && is_int_operand(codegen, rhs)
                && (wide_int_node(codegen, expr)
                    || wide_int_tree(codegen, lhs)
                    || wide_int_tree(codegen, rhs)
                    || exceeds_exact_64_cap(codegen, expr))
        }
        HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, operand) => {
            is_int_operand(codegen, operand)
                && (wide_int_node(codegen, expr)
                    || wide_int_tree(codegen, operand)
                    || exceeds_exact_64_cap(codegen, expr))
        }
        _ => false,
    }
}

/// Whether `expr` is either wide-tree shape: a wrapping-word-origin tree or a
/// tree with an inferred wide integer node. Both keep their exact value past
/// the 64-bit exact carrier and let the destination store apply the width.
pub(crate) fn wide_origin_tree(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    wide_wrapping_tree(codegen, expr) || wide_int_tree(codegen, expr)
}

/// Saturating exact interval of one wrapping-word-origin arithmetic tree, the
/// same static interval the checker's range rule joins for the value. `None`
/// for trees whose interval this cannot join (a leaf that is not a word path
/// or integer literal, a saturated step, a zero-crossing divisor).
fn wrapping_origin_interval(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<(i128, i128)> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            Some((i128::from(*value), i128::from(*value)))
        }
        HirExpressionKind::Path(_) => {
            let shape = int_shape(codegen, expr)?;
            if shape.policy == Policy::Trapping {
                return None;
            }
            let (lo, hi) = shape.signed_bounds();
            Some((lo.parse::<i128>().ok()?, hi.parse::<i128>().ok()?))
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

/// The store shape a wrapping-word-origin tree checks against: a bare `int`
/// slot whose source interval fits `u64` but not `i64` stores the range-rule
/// carrier `u64` (the value's own nonnegative envelope), so a quotient like
/// `2^63` that exceeds bare `int` but fits `u64` lands exactly. Every other
/// slot keeps its declared shape.
pub(super) fn wrapping_origin_check_shape(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    shape: IntShape,
) -> Option<IntShape> {
    if !shape.bare || !shape.signed() {
        return None;
    }
    let (lo, hi) = wrapping_origin_interval(codegen, source)?;
    let (slot_lo, slot_hi) = shape.signed_bounds();
    let slot_lo = slot_lo.parse::<i128>().ok()?;
    let slot_hi = slot_hi.parse::<i128>().ok()?;
    if (lo >= slot_lo && hi <= slot_hi) || lo < 0 || hi > i128::from(u64::MAX) {
        return None;
    }
    Some(IntShape {
        bare: false,
        width: NumericWidth::U64,
        policy: Policy::Trapping,
    })
}

/// The integer shape of a list `.sum()` result when the sum is exact: an
/// integer list element, including word elements whose policy applies once at
/// the store. The result is typed by the range rule at the 64-bit cap (ruling
/// 21): bare `int` for signed elements, `u64` for unsigned.
fn list_sum_shape(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<IntShape> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    if !args.is_empty()
        || radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            != Some(radix_intrinsics::IntrinsicId::Sum)
    {
        return None;
    }
    let receiver_ty = receiver.ty?;
    let (Type::Array(elem) | Type::BoundedArray { element: elem, .. }) =
        normalize_receiver_type(codegen.types.get(receiver_ty), codegen.types)
    else {
        return None;
    };
    let elem_shape = shape_of_type_id(codegen, *elem)?;
    let signed = elem_shape.signed();
    Some(IntShape {
        bare: signed,
        width: if signed {
            NumericWidth::I64
        } else {
            NumericWidth::U64
        },
        policy: Policy::Trapping,
    })
}

/// Whether `expr` is an exact integer method: `absolutum`/`potentia` over
/// integers, or a list `.sum()` over integers.
pub(super) fn is_exact_method(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    exact_method_fn(codegen, expr).is_some() || list_sum_shape(codegen, expr).is_some()
}

/// The exact total of a list `.sum()`: held in the exact carrier and checked
/// against the 64-bit cap per addition (ruling 21). It stays in the carrier; the
/// consumer (store, conversion, print) decides how it narrows.
fn generate_exact_list_sum_operand(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    shape: IntShape,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lift_item, lift_ty) = if shape.signed() {
        (&EXACT_I, "int64")
    } else {
        (&EXACT_U, "uint64")
    };
    let lift = format!("{}({lift_ty}(value))", codegen.rt_helper(lift_item)?);
    let int_zero = format!("{}(0)", codegen.rt_helper(&EXACT_I)?);
    let add = codegen.rt_helper(&EXACT_ADD)?;
    writer.write(&format!(
        "func() {} {{ total := {int_zero}; for _, value := range ",
        codegen.rt_helper(&EXACT_X)?
    ));
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(&format!(
        " {{ total = {add}(total, {lift}) }}; return total }}()"
    ));
    Ok(())
}

/// The exact value of an integer expression as a `rt.ExactX` Go expression.
pub(crate) fn generate_exact_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((temp, kind)) = codegen.hoisted_snapshot(expr) {
        if kind == crate::failable_hoist::SnapshotKind::ExactInt {
            writer.write(&temp);
            return Ok(());
        }
        let signed = int_shape(codegen, expr).is_none_or(IntShape::signed);
        writer.write(&lift_open(codegen, signed)?);
        generate_narrowed_use_expr(codegen, expr, writer)?;
        writer.write("))");
        return Ok(());
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if is_exact_binary(codegen, expr, *op, lhs, rhs) =>
        {
            // A remainder bounds a product of two signed i64 leaves, even
            // when the product itself needs i128. Keep the product wide until
            // after the remainder, without changing the ordinary exact-carrier
            // overflow rule for other expressions.
            if *op == HirBinOp::Mod
                && !codegen.in_wrapping_word_store.get()
                && let HirExpressionKind::Binary(HirBinOp::Mul, a, b) = &lhs.kind
                && is_exact_binary(codegen, lhs, HirBinOp::Mul, a, b)
                && [a.as_ref(), b.as_ref(), rhs.as_ref()]
                    .into_iter()
                    .all(|value| signed_i64_leaf(codegen, value))
            {
                writer.write(&codegen.rt_helper(&EXACT_MUL_REM)?);
                writer.write("(");
                generate_exact_operand(codegen, a, writer)?;
                writer.write(", ");
                generate_exact_operand(codegen, b, writer)?;
                writer.write(", ");
                generate_exact_operand(codegen, rhs, writer)?;
                writer.write(")");
                return Ok(());
            }
            // A `/` or `%` feeding a `wrapping<W>` store takes the word's own
            // zero-divisor wording (`modular division failed`); the plain
            // exact rows keep the number wording. The wrapping store sets
            // the flag around this recursion.
            let helper = if codegen.in_wrapping_word_store.get()
                && matches!(*op, HirBinOp::Div | HirBinOp::Mod)
            {
                match *op {
                    HirBinOp::Div => &EXACT_DIV_M,
                    _ => &EXACT_MOD_M,
                }
            } else {
                exact_fn(*op).unwrap_or(&EXACT_ADD)
            };
            writer.write(&codegen.rt_helper(helper)?);
            writer.write("(");
            generate_exact_operand(codegen, lhs, writer)?;
            writer.write(", ");
            generate_exact_operand(codegen, rhs, writer)?;
            writer.write(")");
        }
        HirExpressionKind::MethodCall(receiver, ..) if list_sum_shape(codegen, expr).is_some() => {
            let shape = list_sum_shape(codegen, expr).ok_or_else(|| CodegenError {
                message: "list sum lost its integer shape".to_owned(),
                args: Vec::new(),
            })?;
            generate_exact_list_sum_operand(codegen, receiver, shape, writer)?;
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _)
            if exact_method_fn(codegen, expr).is_some() =>
        {
            writer.write(&codegen.rt_helper(exact_method_fn(codegen, expr).unwrap_or(&EXACT_ABS))?);
            writer.write("(");
            generate_exact_operand(codegen, receiver, writer)?;
            for arg in args {
                writer.write(", ");
                generate_exact_operand(codegen, &arg.expr, writer)?;
            }
            writer.write(")");
        }
        HirExpressionKind::Unary(op, operand) if is_exact_unary(codegen, expr, *op, operand) => {
            let helper = if *op == HirUnOp::Neg {
                &EXACT_NEG
            } else {
                &EXACT_NOT
            };
            writer.write(&codegen.rt_helper(helper)?);
            writer.write("(");
            generate_exact_operand(codegen, operand, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand)
            if matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                && is_int_operand(codegen, expr) =>
        {
            writer.write(&codegen.rt_helper(&EXACT_NEG)?);
            writer.write("(");
            generate_exact_operand(codegen, operand, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            walk_coordinates,
            coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
            ..
        } if super::reduction::is_exact_reduction(codegen, expr) => {
            let parts = super::reduction::ReductionParts {
                op: *op,
                source,
                lockstep,
                walk_coordinates,
                coordinates,
                group: group.as_deref(),
                filum: *filum,
                binding: binding.as_ref(),
                mutable: *mutable,
                prelude,
                raw_binding: raw_binding.as_ref(),
                filter: filter.as_deref(),
                body: body.as_ref(),
                identity: identity.as_deref(),
            };
            super::reduction::generate_exact_reduction_expr(codegen, expr, &parts, writer)?;
        }
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            let lift = if i64::try_from(*value).is_ok() {
                &EXACT_I
            } else {
                &EXACT_U
            };
            writer.write(&format!("{}({value})", codegen.rt_helper(lift)?));
        }
        _ => {
            let signed = int_shape(codegen, expr).is_none_or(IntShape::signed);
            writer.write(&lift_open(codegen, signed)?);
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write("))");
        }
    }
    Ok(())
}

/// The opening of a lift of a Go integer into the exact carrier: the lift
/// helper and the Go cast that matches its signedness (`rt.ExactI(int64(`).
fn lift_open(codegen: &GoCodegen<'_>, signed: bool) -> Result<String, CodegenError> {
    let (item, cast) = if signed {
        (&EXACT_I, "int64")
    } else {
        (&EXACT_U, "uint64")
    };
    Ok(format!("{}({cast}(", codegen.rt_helper(item)?))
}

/// The witness for a call that leaves the exact carrier with no implicit store
/// node of its own: an expression result through its own range-rule type, a
/// checked narrowing, a word conversion, and `↑`/`↓`. Each stores into a bounded
/// cell, so the store-family helpers are spelled here; the witness carries no
/// text (the position phrase is written by the caller).
pub(super) fn carrier_exit_site() -> HirStoreSite {
    HirStoreSite {
        kind: HirStoreKind::Assignment,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    }
}

pub(super) fn go_string(text: &str) -> String {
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

/// The trapping store helper instantiated at the width of `shape`
/// (`rt.ExactStore[int64]`): the instantiation carries the bounds and the
/// width text the trap names, so a call site passes neither.
fn trapping_store_fn(
    codegen: &GoCodegen<'_>,
    site: &HirStoreSite,
    shape: IntShape,
) -> Result<String, CodegenError> {
    Ok(format!(
        "{}[{}]",
        codegen.rt_store_helper(&EXACT_STORE, site)?,
        shape.sized_go_type()
    ))
}

/// Leave the exact carrier through a trapping range check for `shape`.
fn write_range_checked(
    codegen: &GoCodegen<'_>,
    site: &HirStoreSite,
    shape: IntShape,
    position: &str,
    extra: &str,
    writer: &mut CodeWriter,
    exact: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if shape.bare {
        // ExactStore is instantiated at the sized carrier (`int64` for bare
        // `int`), so only the unsized Go binding needs an outer conversion.
        writer.write("int(");
    }
    writer.write(&format!("{}(", trapping_store_fn(codegen, site, shape)?));
    exact(writer)?;
    writer.write(&format!(", {}", go_string(position)));
    if !extra.is_empty() {
        writer.write(&format!(", {}", go_string(extra)));
    }
    writer.write(")");
    if shape.bare {
        writer.write(")");
    }
    Ok(())
}

/// PERF: A signed tree whose leaves are pure can use native arithmetic until
/// any `int64` overflow, then retry the whole tree in the exact carrier. A
/// native result already fits an `i64` store; an overflowing intermediate must
/// not trap or narrow before the remaining operators have run.
fn native_signed_tree(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Add | HirBinOp::Mul, lhs, rhs) => {
            int_shape(codegen, expr)
                .is_some_and(|shape| shape.signed() && shape.policy == Policy::Trapping)
                && native_signed_tree(codegen, lhs)
                && native_signed_tree(codegen, rhs)
        }
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i64::try_from(*value).is_ok(),
        HirExpressionKind::Path(_) => int_shape(codegen, expr)
            .is_some_and(|shape| shape.signed() && shape.policy == Policy::Trapping),
        _ => false,
    }
}

fn generate_native_signed_value(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    overflows: &mut Vec<String>,
) -> Result<String, CodegenError> {
    let HirExpressionKind::Binary(op @ (HirBinOp::Add | HirBinOp::Mul), lhs, rhs) = &expr.kind
    else {
        let mut value = CodeWriter::new();
        generate_narrowed_use_expr(codegen, expr, &mut value)?;
        return Ok(format!("int64({})", value.finish()));
    };
    let lhs = generate_native_signed_value(codegen, lhs, writer, overflows)?;
    let rhs = generate_native_signed_value(codegen, rhs, writer, overflows)?;
    let index = overflows.len();
    let value = format!("__v{index}");
    let overflow = format!("__o{index}");
    let operator = super::ops::binop_to_go(*op)?;
    writer.write(&format!("{value} := {lhs} {operator} {rhs}; "));
    let check = if *op == HirBinOp::Add {
        format!("({rhs} > 0 && {value} < {lhs}) || ({rhs} < 0 && {value} > {lhs})")
    } else {
        format!(
            "({lhs} == -1 && {rhs} == -9223372036854775808) || ({rhs} == -1 && {lhs} == -9223372036854775808) || ({lhs} != 0 && {value} / {lhs} != {rhs})"
        )
    };
    writer.write(&format!("{overflow} := {check}; "));
    overflows.push(overflow);
    Ok(value)
}

fn try_generate_native_signed_store(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: IntShape,
    site: &HirStoreSite,
    position: &str,
    extra: &str,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if target.width != NumericWidth::I64
        || !target.signed()
        || target.policy != Policy::Trapping
        || !matches!(
            source.kind,
            HirExpressionKind::Binary(HirBinOp::Add | HirBinOp::Mul, _, _)
        )
        || !native_signed_tree(codegen, source)
    {
        return Ok(false);
    }
    writer.write(&format!("func() {} {{ ", target.go_type()));
    let mut overflows = Vec::new();
    let value = generate_native_signed_value(codegen, source, writer, &mut overflows)?;
    writer.write(&format!("if {} {{ return ", overflows.join(" || ")));
    write_range_checked(codegen, site, target, position, extra, writer, |writer| {
        generate_exact_operand(codegen, source, writer)
    })?;
    writer.write(&format!(" }}; return {}({value}) }}()", target.go_type()));
    Ok(true)
}

/// An exact integer operation used as an ordinary value: its result leaves the
/// carrier through the expression's own type.
pub(super) fn generate_exact_root(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = int_shape(codegen, expr).ok_or_else(|| CodegenError {
        message: "exact integer expression lost its integer type".to_owned(),
        args: Vec::new(),
    })?;
    if wide_origin_tree(codegen, expr) {
        return super::inf::generate_store_from_inf(
            codegen,
            expr,
            shape,
            &carrier_exit_site(),
            writer,
        );
    }
    if try_generate_native_signed_store(
        codegen,
        expr,
        shape,
        &carrier_exit_site(),
        "expression result",
        "",
        writer,
    )? {
        return Ok(());
    }
    write_range_checked(
        codegen,
        &carrier_exit_site(),
        shape,
        "expression result",
        "",
        writer,
        |writer| generate_exact_operand(codegen, expr, writer),
    )
}

/// A computed integer root flowing into a trapping integer type without an
/// implicit store node (a conditional branch): the exact value leaves the
/// carrier through the receiving type, so the store into the slot applies its
/// policy once to the chosen value. Returns whether it emitted.
pub(super) fn try_generate_exact_root_for_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    expected: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(shape) =
        shape_of_type_id(codegen, expected).filter(|shape| shape.policy == Policy::Trapping)
    else {
        return Ok(false);
    };
    if !is_exact_root(codegen, expr) {
        return Ok(false);
    }
    if wide_origin_tree(codegen, expr) {
        super::inf::generate_store_from_inf(codegen, expr, shape, &carrier_exit_site(), writer)?;
        return Ok(true);
    }
    if try_generate_native_signed_store(
        codegen,
        expr,
        shape,
        &carrier_exit_site(),
        "expression result",
        "",
        writer,
    )? {
        return Ok(true);
    }
    write_range_checked(
        codegen,
        &carrier_exit_site(),
        shape,
        "expression result",
        "",
        writer,
        |writer| generate_exact_operand(codegen, expr, writer),
    )?;
    Ok(true)
}

/// Whether `expr` is a computed integer root (an exact operator over integers).
pub(super) fn is_exact_root(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => is_exact_binary(codegen, expr, *op, lhs, rhs),
        HirExpressionKind::Unary(op, operand) => is_exact_unary(codegen, expr, *op, operand),
        HirExpressionKind::MethodCall(..) => is_exact_method(codegen, expr),
        HirExpressionKind::Reduction { source, .. }
            if matches!(source.kind, HirExpressionKind::Range { .. }) =>
        {
            super::reduction::is_exact_reduction(codegen, expr)
        }
        _ => false,
    }
}

/// `(a op b) ↦ T` over a computed integer root: the conversion consumes the
/// exact value, not the root narrowed to its range-rule type. Textus and float
/// targets read the exact carrier; a trapping integer target is a checked
/// narrowing of it (`⊥` recovers).
pub(super) fn try_generate_exact_root_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !is_exact_root(codegen, source) {
        return Ok(false);
    }
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);
    if wide_origin_tree(codegen, source) {
        match target_ty {
            Type::Primitive(Primitive::String) => {
                writer.write(&codegen.rt_helper(&INF_STR)?);
                writer.write("(");
                super::inf::write_operand(codegen, source, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
                let go_ty = types::type_to_go(codegen, target)?;
                let item = if go_ty == "float32" {
                    &INF_F32
                } else {
                    &INF_F64
                };
                writer.write(&format!("{go_ty}({}(", codegen.rt_helper(item)?));
                super::inf::write_operand(codegen, source, writer)?;
                writer.write("))");
                return Ok(true);
            }
            ty => {
                let Some(shape) = type_shape(ty).filter(|shape| shape.policy == Policy::Trapping)
                else {
                    return Ok(false);
                };
                super::inf::generate_checked_narrowing(
                    codegen,
                    source,
                    target,
                    shape,
                    RangeExit::Trap(recovery),
                    writer,
                )?;
                return Ok(true);
            }
        }
    }
    match target_ty {
        Type::Primitive(Primitive::String) => {
            writer.write(&codegen.rt_helper(&EXACT_STR)?);
            writer.write("(");
            generate_exact_operand(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
            writer.write(&types::type_to_go(codegen, target)?);
            writer.write(&format!("({}(", codegen.rt_helper(&EXACT_FLOAT)?));
            generate_exact_operand(codegen, source, writer)?;
            writer.write("))");
        }
        ty => {
            let Some(shape) = type_shape(ty).filter(|shape| shape.policy == Policy::Trapping)
            else {
                return Ok(false);
            };
            generate_checked_exact_narrowing(
                codegen,
                source,
                target,
                shape,
                RangeExit::Trap(recovery),
                writer,
            )?;
        }
    }
    Ok(true)
}

/// A magnitude-checked narrowing of a computed integer root into the trapping
/// integer `shape`: a value that does not fit leaves through `exit`.
pub(super) fn generate_checked_exact_narrowing(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    shape: IntShape,
    exit: RangeExit<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = shape.go_type();
    exit.write_open(go_ty, writer);
    writer.write(" x := ");
    generate_exact_operand(codegen, source, writer)?;
    let fits = if shape.signed() {
        let (lo, hi) = shape.signed_bounds();
        format!("{}(x, {lo}, {hi})", codegen.rt_helper(&EXACT_FITS_I)?)
    } else {
        format!(
            "{}(x, {})",
            codegen.rt_helper(&EXACT_FITS_U)?,
            shape.unsigned_max()
        )
    };
    writer.write(&format!("; if !{fits} {{ "));
    exit.write_failure(
        codegen,
        target,
        &format!(
            "integer conversion value is outside {} range",
            shape.width.rust_type()
        ),
        writer,
    )?;
    writer.write(" }; return ");
    writer.write(go_ty);
    let site = carrier_exit_site();
    writer.write(&format!(
        "({}(x, \"\"))",
        trapping_store_fn(codegen, &site, shape)?
    ));
    exit.write_close(writer);
    Ok(())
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

/// Whether an integer source tree contains a `wrapping<W>` operand, following
/// aliases through the expression nodes whose arithmetic can stay in that
/// word's Go carrier until the destination store.
fn wrapping_word_origin(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Wrapping) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) => {
            wrapping_word_origin(codegen, lhs) || wrapping_word_origin(codegen, rhs)
        }
        HirExpressionKind::Unary(_, operand) => wrapping_word_origin(codegen, operand),
        _ => false,
    }
}

/// The integer operators that can be evaluated directly in a wrapping
/// machine-word carrier. Go's unsigned overflow is the reduction modulo 2^W;
/// restricting this path to integer word operations keeps checked arithmetic
/// and division on their existing exact-carrier paths.
fn wrapping_native_tree(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    carrier: IntShape,
    shift_count: bool,
) -> bool {
    if shift_count {
        return matches!(
            expr.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_)) | HirExpressionKind::Path(_)
        ) && is_int_operand(codegen, expr);
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if matches!(
                op,
                HirBinOp::Add
                    | HirBinOp::Sub
                    | HirBinOp::Mul
                    | HirBinOp::BitAnd
                    | HirBinOp::BitOr
                    | HirBinOp::BitXor
                    | HirBinOp::Shl
                    | HirBinOp::Shr
            ) =>
        {
            int_shape(codegen, expr)
                .is_some_and(|shape| shape.bare == carrier.bare && shape.width == carrier.width)
                && is_int_operand(codegen, lhs)
                && is_int_operand(codegen, rhs)
                && wrapping_native_tree(codegen, lhs, carrier, false)
                && wrapping_native_tree(
                    codegen,
                    rhs,
                    carrier,
                    matches!(op, HirBinOp::Shl | HirBinOp::Shr),
                )
        }
        HirExpressionKind::Literal(HirLiteral::Int(_)) => is_int_operand(codegen, expr),
        HirExpressionKind::Path(_) => int_shape(codegen, expr)
            .is_some_and(|shape| shape.bare == carrier.bare && shape.width == carrier.width),
        _ => false,
    }
}

fn generate_wrapping_native_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind {
        writer.write("(");
        generate_wrapping_native_operand(codegen, lhs, writer)?;
        writer.write(" ");
        writer.write(super::ops::binop_to_go(*op)?);
        writer.write(" ");
        generate_wrapping_native_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_narrowed_use_expr(codegen, expr, writer)
}

/// The implicit store node (d11-6 ruling 17b): the exact source value lands
/// in the slot under the slot's policy. Trapping checks the range and panics
/// naming value, type and slot (the runner's `implicit_store_out_of_range`
/// text), `wrapping<W>` reduces, `saturating<W>` clamps.
pub(super) fn generate_implicit_store(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_implicit_store_with_carrier(codegen, source, target, site, false, writer)
}

pub(super) fn generate_implicit_store_with_carrier(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    site: &HirStoreSite,
    binding_promoted: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    // A ranged cell stores through its range: the width intersection, the
    // empty-range trap and the policy all ride `rt.ExactRanged`.
    if let Some((policy, width, range)) = super::exact_ranged::slot_range(codegen.types, target) {
        return super::exact_ranged::generate_ranged_store(
            codegen, source, target, policy, width, range, site, writer,
        );
    }
    let origin = site.inferred_from.map(|span| (span.start, span.end));
    let promoted = match site.kind {
        HirStoreKind::Declaration if origin.is_some() => {
            let promoted = wide_origin_tree(codegen, source)
                && wrapping_origin_check_shape(codegen, source, shape).is_some();
            if let (true, Some(origin)) = (promoted, origin) {
                codegen.promoted_integer_origins.borrow_mut().insert(origin);
            }
            promoted
        }
        HirStoreKind::Assignment => binding_promoted,
        _ => false,
    };
    let shape = if promoted {
        IntShape {
            bare: false,
            width: NumericWidth::U64,
            policy: Policy::Trapping,
        }
    } else {
        shape
    };
    // A direct trapping signed `i64` addition whose operands are already signed
    // `i64`-range values runs natively at the store boundary, evaluating each
    // operand once and trapping with the exact sum without `*big.Int`/`ExactX`.
    if try_generate_native_checked_i64_add(codegen, source, shape, site, writer)? {
        return Ok(());
    }
    // A big-integer source cannot lift into ExactX before the destination
    // applies its checked narrowing, wrap, or clamp policy.
    if super::inf::uses_big_int(codegen, source) {
        return super::inf::generate_store_from_inf(codegen, source, shape, site, writer);
    }
    // A strict `+ - ×` tree over wrapping words, or a tree with an inferred
    // wide integer node, keeps its exact value past the 64-bit exact carrier
    // (ruling 17a's runner exception and the range rule's wide intermediates):
    // the unbounded `inf` arithmetic builds it and the trapping store alone
    // applies the width, so a value past the slot reports the slot's own
    // "does not fit in" text instead of the carrier's "integer overflow". A
    // bare `int` slot whose wrapping-origin interval fits `u64` but not `i64`
    // stores the range-rule carrier `u64`.
    if (shape.policy == Policy::Trapping && wide_origin_tree(codegen, source))
        || (shape.policy == Policy::Saturating && wide_int_tree(codegen, source))
    {
        return super::inf::generate_store_from_inf(codegen, source, shape, site, writer);
    }
    let exact = |writer: &mut CodeWriter| generate_exact_operand(codegen, source, writer);
    if shape.policy == Policy::Wrapping
        && shape.width == NumericWidth::U64
        && wrapping_word_origin(codegen, source)
        && wrapping_native_tree(codegen, source, shape, false)
    {
        writer.write(shape.go_type());
        writer.write("(");
        generate_wrapping_native_operand(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    match shape.policy {
        Policy::Trapping => {
            let (position, extra) = store_text(codegen, site, shape.width.rust_type());
            if try_generate_native_signed_store(
                codegen, source, shape, site, &position, &extra, writer,
            )? {
                return Ok(());
            }
            write_range_checked(codegen, site, shape, &position, &extra, writer, exact)
        }
        Policy::Wrapping | Policy::Saturating => {
            write_policy_store(codegen, site, shape, writer, exact)
        }
    }
}

/// The position phrase and inferred-slot note of a store trap message.
pub(super) fn store_text(
    codegen: &GoCodegen<'_>,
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
pub(super) fn decimal_store_applies(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> bool {
    super::decimal::is_decimal(codegen, source)
        && radix_types::numeric_width::effective_width(codegen.types, target)
            .is_some_and(NumericWidth::is_decimal)
}

/// The implicit decimal store node (D11.7): the exact value rounds half-even
/// to scale 8 and traps outside the `d64` carrier.
pub(super) fn generate_decimal_store(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (position, extra) = store_text(codegen, site, "d64");
    super::decimal::write_stored(codegen, source, &position, &extra, writer)
}

/// Leave the exact carrier through a non-trapping slot policy: `wrapping<W>`
/// reduces, `saturating<W>` clamps.
fn write_policy_store(
    codegen: &GoCodegen<'_>,
    site: &HirStoreSite,
    shape: IntShape,
    writer: &mut CodeWriter,
    exact: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.write(shape.go_type());
    if shape.policy == Policy::Wrapping {
        writer.write(&format!(
            "({}(",
            codegen.rt_store_helper(&EXACT_WRAP, site)?
        ));
        // The division inside reads the word's own zero-divisor wording: the
        // value's HIR type is the bare width, so the flag is the only carrier
        // of the word policy to the `/` and `%` rows.
        let previous = codegen.in_wrapping_word_store.replace(true);
        let emitted = exact(writer);
        codegen.in_wrapping_word_store.set(previous);
        emitted?;
        writer.write("))");
    } else if shape.signed() {
        let (lo, hi) = shape.signed_bounds();
        writer.write(&format!(
            "({}(",
            codegen.rt_store_helper(&EXACT_CLAMP_I, site)?
        ));
        exact(writer)?;
        writer.write(&format!(", {lo}, {hi}))"));
    } else {
        writer.write(&format!(
            "({}(",
            codegen.rt_store_helper(&EXACT_CLAMP_U, site)?
        ));
        exact(writer)?;
        writer.write(&format!(", {}))", shape.unsigned_max()));
    }
    Ok(())
}

/// Whether `source ∷ target` ascribes an integer to a word type.
pub(super) fn word_ascription_applies(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> bool {
    matches!(
        codegen.types.get(target),
        Type::ModularWord(_) | Type::SaturatingWord(_)
    ) && implicit_store_applies(codegen, source, target)
}

/// Source carrier for a non-failing conversion into a word.
pub(super) enum WordConversioSource {
    Integer,
    Decimal(NumericWidth),
}

/// Ruling 24: `x ↦ wrapping<W>` / `x ↦ saturating<W>` never fails. The
/// source is an integer of any family (words included) or a decimal.
pub(super) fn word_conversio_source(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> Option<WordConversioSource> {
    let target_shape = shape_of_type_id(codegen, target)?;
    if target_shape.policy == Policy::Trapping {
        return None;
    }
    if let Some(Type::SizedNumeric(Primitive::Int, width)) = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        && width.is_decimal()
    {
        return Some(WordConversioSource::Decimal(*width));
    }
    is_int_operand(codegen, source).then_some(WordConversioSource::Integer)
}

pub(super) fn generate_word_from_integer_value(
    codegen: &GoCodegen<'_>,
    value_expr: &str,
    target: radix_types::TypeId,
    source_signed: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target)
        .filter(|shape| matches!(shape.policy, Policy::Wrapping | Policy::Saturating))
        .ok_or_else(|| CodegenError {
            message: "word conversion target is not an integer word".to_owned(),
            args: Vec::new(),
        })?;
    write_policy_store(codegen, &carrier_exit_site(), shape, writer, |writer| {
        writer.write(&codegen.rt_helper(if source_signed { &EXACT_I } else { &EXACT_U })?);
        writer.write(if source_signed { "(int64(" } else { "(uint64(" });
        writer.write(value_expr);
        writer.write("))");
        Ok(())
    })
}

pub(super) fn generate_word_from_decimal_value(
    codegen: &GoCodegen<'_>,
    value_expr: &str,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target)
        .filter(|shape| matches!(shape.policy, Policy::Wrapping | Policy::Saturating))
        .ok_or_else(|| CodegenError {
            message: "word conversion target is not an integer word".to_owned(),
            args: Vec::new(),
        })?;
    write_policy_store(codegen, &carrier_exit_site(), shape, writer, |writer| {
        writer.write(&codegen.rt_helper(&EXACT_I)?);
        writer.write("(");
        writer.write(&codegen.rt_helper(&DEC_TO_INT)?);
        writer.write("(");
        writer.write(&codegen.rt_helper(&DEC_OF)?);
        writer.write("(int64(");
        writer.write(value_expr);
        writer.write("))))");
        Ok(())
    })
}

/// Emit a ruling-24 conversion into a word type: reduce mod 2^W or clamp the
/// exact source value (a decimal first rounds half-even to an integer).
pub(super) fn generate_word_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    decimal: Option<NumericWidth>,
    rounding: Option<super::convert::Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "word conversio target is not an integer word".to_owned(),
        args: Vec::new(),
    })?;
    write_policy_store(codegen, &carrier_exit_site(), shape, writer, |writer| {
        if decimal.is_none() {
            return generate_exact_operand(codegen, source, writer);
        }
        writer.write(&format!(
            "{}({}(",
            codegen.rt_helper(&EXACT_I)?,
            super::convert::dec_to_int_helper(codegen, rounding)?
        ));
        super::decimal::write_dec(codegen, source, writer)?;
        writer.write("))");
        Ok(())
    })
}

/// `int ∷ wrapping<W>` / `int ∷ saturating<W>`: the exact source value lands
/// under the word's policy.
pub(super) fn generate_word_ascription(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "word ascription target is not an integer word".to_owned(),
        args: Vec::new(),
    })?;
    write_policy_store(codegen, &carrier_exit_site(), shape, writer, |writer| {
        generate_exact_operand(codegen, source, writer)
    })
}

/// Whether `place ↑` / `place ↓` is the checked store of d11-6 row 4 (any
/// integer slot). Everything else keeps the plain Go `++` / `--`.
pub(crate) fn inc_dec_applies(codegen: &GoCodegen<'_>, target: &HirExpression) -> bool {
    int_shape(codegen, target).is_some() || super::inf::inc_dec_applies(codegen, target)
}

/// `place ↑` / `place ↓` (d11-6 row 4): the place plus or minus one, computed
/// exactly and stored back under the slot's policy, so a trapping slot traps
/// with the runner's assignment text, `wrapping<W>` reduces and
/// `saturating<W>` clamps.
pub(crate) fn generate_inc_dec(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
    increment: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    super::reject_narrowed_union_subplace(codegen, target)?;
    if super::narrowed_union_path_type(codegen, target).is_some() {
        return Err(CodegenError::not_yet(
            "increment of a narrowed Go union member",
            Vec::new(),
        ));
    }
    if super::inf::inc_dec_applies(codegen, target) {
        return super::inf::generate_inc_dec(codegen, target, increment, writer);
    }
    let shape = int_shape(codegen, target).ok_or_else(|| CodegenError {
        message: "increment target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    // An indexed place binds its object and index once, so a side-effecting
    // index (`a[f()]↑`) is evaluated a single time.
    if let HirExpressionKind::Index(object, index) = &target.kind
        && matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Map(_, _) | Type::Array(_) | Type::BoundedArray { .. })
        )
    {
        let obj = codegen.temp_name('t', target.id.0);
        let idx = codegen.temp_name('z', target.id.0);
        writer.write(&format!("{{ {obj} := "));
        generate_expr(codegen, object, writer)?;
        writer.write(&format!("; {idx} := "));
        write_assign_index(codegen, object, index, writer)?;
        writer.write("; ");
        let place = format!("{obj}[{idx}]");
        let lifted = format!("{}{place}))", lift_open(codegen, shape.signed())?);
        if let Some((policy, range_width, range)) = target
            .ty
            .and_then(|ty| super::exact_ranged::slot_range(codegen.types, ty))
        {
            return super::exact_ranged::generate_ranged_inc_dec(
                codegen,
                &place,
                range_width,
                increment,
                policy,
                range,
                "assignment",
                writer,
            );
        }
        write_inc_dec_store(
            codegen,
            shape,
            increment,
            &place,
            "assignment",
            writer,
            |writer| {
                writer.write(&lifted);
                Ok(())
            },
        )?;
        writer.write(" }");
        return Ok(());
    }
    let mut place = CodeWriter::new();
    generate_expr(codegen, target, &mut place)?;
    let place = place.finish();
    let position = match &target.kind {
        // Trap messages quote the source spelling: `resolve_def` now carries
        // the `p_`/`l_` prefix, so read the catalog directly here.
        HirExpressionKind::Path(def) => format!(
            "assignment to `{}`",
            codegen
                .names
                .resolve_def(*def)
                .unwrap_or(MissingDefError::MARKER)
        ),
        HirExpressionKind::Field(_, field) => {
            format!("assignment to `{}`", codegen.resolve_symbol(*field))
        }
        _ => "assignment".to_owned(),
    };
    if let Some((policy, range_width, range)) = target
        .ty
        .and_then(|ty| super::exact_ranged::slot_range(codegen.types, ty))
    {
        return super::exact_ranged::generate_ranged_inc_dec(
            codegen,
            &place,
            range_width,
            increment,
            policy,
            range,
            &position,
            writer,
        );
    }
    write_inc_dec_store(
        codegen,
        shape,
        increment,
        &place,
        &position,
        writer,
        |writer| generate_exact_operand(codegen, target, writer),
    )
}

/// `place = <store>(place ± 1)` for one integer slot. A `wrapping<W>` slot is
/// plain Go arithmetic on its sized carrier: it wraps exactly and stays right
/// at `u64`, where the exact carrier cannot hold `max + 1`. Trapping and
/// saturating slots go through the exact carrier.
fn write_inc_dec_store(
    codegen: &GoCodegen<'_>,
    shape: IntShape,
    increment: bool,
    place: &str,
    position: &str,
    writer: &mut CodeWriter,
    operand: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.write(place);
    writer.write(" = ");
    if shape.policy == Policy::Wrapping {
        let op = if increment { "+" } else { "-" };
        writer.write(&format!("{}({place} {op} 1)", shape.go_type()));
        return Ok(());
    }
    let step = codegen.rt_helper(if increment { &EXACT_ADD } else { &EXACT_SUB })?;
    let one = format!("{}(1)", codegen.rt_helper(&EXACT_I)?);
    let exact = |writer: &mut CodeWriter| {
        writer.write(&step);
        writer.write("(");
        operand(writer)?;
        writer.write(&format!(", {one})"));
        Ok(())
    };
    let site = carrier_exit_site();
    if shape.policy == Policy::Trapping {
        write_range_checked(codegen, &site, shape, position, "", writer, exact)
    } else {
        write_policy_store(codegen, &site, shape, writer, exact)
    }
}

/// How a cross-family or cross-carrier comparison is emitted.
enum ComparePlan {
    /// Two integers with different carriers: compare through the exact carrier.
    IntInt,
    /// Integer on the left, float on the right.
    IntFloat,
    /// Float on the left, integer on the right.
    FloatInt,
    /// `≈` / `≉` between two integers: the exact tolerance rule.
    IntApprox,
}

fn is_untyped_negative_integer_literal(expr: &HirExpression) -> bool {
    expr.ty.is_none()
        && matches!(
            &expr.kind,
            HirExpressionKind::Unary(HirUnOp::Neg, operand)
                if operand.ty.is_none()
                    && matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
        )
}

fn integer_carriers_differ(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let negative_constant_vs_unsigned = (is_untyped_negative_integer_literal(lhs)
        && int_shape(codegen, rhs).is_some_and(|shape| !shape.signed()))
        || (is_untyped_negative_integer_literal(rhs)
            && int_shape(codegen, lhs).is_some_and(|shape| !shape.signed()));
    negative_constant_vs_unsigned
        || match (int_shape(codegen, lhs), int_shape(codegen, rhs)) {
            (Some(a), Some(b)) => (a.bare, a.width, a.policy) != (b.bare, b.width, b.policy),
            // An untyped literal takes the other operand's carrier, except a
            // negative constant compared with an unsigned word: it cannot be
            // represented by that Go carrier and must use the exact join.
            _ => false,
        }
}

fn compare_plan(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<ComparePlan> {
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        // xt-ap: `≈` between integers is exact; a float or decimal operand
        // keeps the caller's float tolerance formula.
        return (is_int_operand(codegen, lhs) && is_int_operand(codegen, rhs))
            .then_some(ComparePlan::IntApprox);
    }
    let ordering = matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    );
    let equality = matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq);
    let ordinary_equality = matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    );
    if !(ordering || equality || ordinary_equality) {
        return None;
    }
    let (lhs_int, rhs_int) = (is_int_operand(codegen, lhs), is_int_operand(codegen, rhs));
    if lhs_int && rhs_int {
        // Differing carriers, or an exact operation whose value may lie past
        // its own type (`i64::MIN / -1`), compare through the exact carrier.
        // Plain-operand equality keeps its lossless sign-split join; a word
        // (`wrapping`/`saturating`) has a distinct Go type the join cannot
        // cast between, so its equality compares through the exact carrier.
        let exact_operand = is_exact_node(codegen, lhs) || is_exact_node(codegen, rhs);
        let negative_unsigned_join = (is_untyped_negative_integer_literal(lhs)
            && int_shape(codegen, rhs).is_some_and(|shape| !shape.signed()))
            || (is_untyped_negative_integer_literal(rhs)
                && int_shape(codegen, lhs).is_some_and(|shape| !shape.signed()));
        let word_operand = [lhs, rhs]
            .into_iter()
            .any(|e| int_shape(codegen, e).is_some_and(|s| s.policy != Policy::Trapping));
        let differ = integer_carriers_differ(codegen, lhs, rhs);
        return ((differ && (ordering || word_operand))
            || exact_operand
            || (negative_unsigned_join && (equality || ordinary_equality)))
            .then_some(ComparePlan::IntInt);
    }
    if lhs_int && is_float_operand(codegen, rhs) {
        return Some(ComparePlan::IntFloat);
    }
    if rhs_int && is_float_operand(codegen, lhs) {
        return Some(ComparePlan::FloatInt);
    }
    None
}

/// An exact integer operation node (its value is not clipped to its type):
/// the same predicate as `is_exact_root`, named for the comparison and
/// call-argument sites.
pub(crate) fn is_exact_node(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    is_exact_root(codegen, expr)
}

pub(crate) fn is_exact_compare_lhs(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    matches!(
        compare_plan(codegen, op, lhs, rhs),
        Some(ComparePlan::IntApprox | ComparePlan::IntInt | ComparePlan::IntFloat)
    )
}

fn comparison_glyph(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::ApproxEq | HirBinOp::Eq | HirBinOp::StrictEq => "==",
        HirBinOp::ApproxNotEq | HirBinOp::NotEq | HirBinOp::StrictNotEq => "!=",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        _ => ">=",
    }
}

/// Exact comparisons across integer carriers and against floats (ruling 22):
/// the integer is never rounded to `float64`. NaN is false under every
/// ordering and under `≅`.
pub(super) fn try_generate_exact_compare(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(plan) = compare_plan(codegen, op, lhs, rhs) else {
        return Ok(false);
    };
    match plan {
        ComparePlan::IntApprox => {
            let wide = wide_origin_tree(codegen, lhs) || wide_origin_tree(codegen, rhs);
            if op == HirBinOp::FuzzyNotEq {
                writer.write("!");
            }
            if wide {
                writer.write(&codegen.rt_helper(&INF_APPROX)?);
                writer.write("(");
                super::inf::write_operand(codegen, lhs, writer)?;
                writer.write(", ");
                super::inf::write_operand(codegen, rhs, writer)?;
                writer.write(")");
            } else {
                writer.write(&codegen.rt_helper(&EXACT_APPROX)?);
                writer.write("(");
                generate_exact_operand(codegen, lhs, writer)?;
                writer.write(", ");
                generate_exact_operand(codegen, rhs, writer)?;
                writer.write(")");
            }
        }
        ComparePlan::IntInt => {
            // A strict wide wrapping-origin side keeps its exact value past the
            // 64-bit exact carrier, so both sides read through the unbounded
            // `inf` comparison; plain sides keep the lossless exact carrier.
            let wide = wide_origin_tree(codegen, lhs) || wide_origin_tree(codegen, rhs);
            let (item, operand): (
                _,
                fn(&GoCodegen<'_>, &HirExpression, &mut CodeWriter) -> Result<(), CodegenError>,
            ) = if wide {
                (
                    &INF_CMP,
                    |codegen: &GoCodegen<'_>, expr: &HirExpression, writer: &mut CodeWriter| {
                        super::inf::write_operand(codegen, expr, writer)
                    },
                )
            } else {
                (&EXACT_CMP, generate_exact_operand)
            };
            writer.write(&format!("({}(", codegen.rt_helper(item)?));
            operand(codegen, lhs, writer)?;
            writer.write(", ");
            operand(codegen, rhs, writer)?;
            writer.write(&format!(") {} 0)", comparison_glyph(op)));
        }
        ComparePlan::IntFloat | ComparePlan::FloatInt => {
            let int_left = matches!(plan, ComparePlan::IntFloat);
            let (int, float) = if int_left { (lhs, rhs) } else { (rhs, lhs) };
            // `f op x` is `x op' f` with the ordering mirrored.
            let effective = if int_left {
                op
            } else {
                match op {
                    HirBinOp::Lt => HirBinOp::Gt,
                    HirBinOp::Gt => HirBinOp::Lt,
                    HirBinOp::LtEq => HirBinOp::GtEq,
                    HirBinOp::GtEq => HirBinOp::LtEq,
                    other => other,
                }
            };
            let wide = wide_origin_tree(codegen, int);
            let (negate, item) = if wide {
                match effective {
                    HirBinOp::Lt => (false, &INF_LT_F),
                    HirBinOp::Gt => (false, &INF_GT_F),
                    HirBinOp::LtEq => (false, &INF_LE_F),
                    HirBinOp::GtEq => (false, &INF_GE_F),
                    HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => {
                        (true, &INF_EQ_F)
                    }
                    _ => (false, &INF_EQ_F),
                }
            } else {
                match effective {
                    HirBinOp::Lt => (false, &EXACT_LT_F),
                    HirBinOp::Gt => (false, &EXACT_GT_F),
                    HirBinOp::LtEq => (false, &EXACT_LE_F),
                    HirBinOp::GtEq => (false, &EXACT_GE_F),
                    HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => {
                        (true, &EXACT_EQ_F)
                    }
                    _ => (false, &EXACT_EQ_F),
                }
            };
            if negate {
                writer.write("!");
            }
            writer.write(&codegen.rt_helper(item)?);
            writer.write("(");
            if wide {
                super::inf::write_operand(codegen, int, writer)?;
            } else {
                generate_exact_operand(codegen, int, writer)?;
            }
            writer.write(", float64(");
            generate_expr(codegen, float, writer)?;
            writer.write("))");
        }
    }
    Ok(true)
}

/// `÷` on integers (ruling 23): both operands convert to the float type the
/// checker chose (`f32` for 8/16-bit operands, else `f64`) and divide. An
/// integer zero divisor traps. `false` when either operand is not an integer;
/// float and decimal `÷` then lowers exactly like `/`.
pub(super) fn try_generate_true_division(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !(is_int_operand(codegen, lhs) && is_int_operand(codegen, rhs)) {
        return Ok(false);
    }
    let float_ty = match expr.ty {
        Some(ty) => types::type_to_go(codegen, ty)?,
        None => "float64".to_owned(),
    };
    // A computed operand divides by its exact value, not its narrowed root.
    let operand = |operand: &HirExpression, writer: &mut CodeWriter| {
        if is_exact_root(codegen, operand) {
            writer.write(&codegen.rt_helper(&EXACT_FLOAT)?);
            writer.write("(");
            generate_exact_operand(codegen, operand, writer)?;
            writer.write(")");
            Ok(())
        } else {
            generate_narrowed_use_expr(codegen, operand, writer)
        }
    };
    writer.write(&format!("func() {float_ty} {{ left := "));
    operand(lhs, writer)?;
    writer.write("; right := ");
    operand(rhs, writer)?;
    let trap = crate::trap_form::fail(codegen, "integer division failed");
    writer.write(&format!(
        "; if right == 0 {{ {trap} }}; return {float_ty}(left) / {float_ty}(right) }}()"
    ));
    Ok(true)
}
